"""ReAct loop with per-session memory, built on LangGraph."""

import logging
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent

from core.agent_prompt import AGENT_SYSTEM_PROMPT, MAX_STEPS_MESSAGE
from tools.github import GitHubTool
from tools.search_docs import SearchDocsTool

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_STEPS = 5
MAX_HISTORY_MESSAGES = 10
FAILURE_MESSAGE = "The answer service is temporarily unavailable. Please try again shortly."


@dataclass
class AgentResult:
    """What one run of the loop produced."""

    answer: str
    tool_trace: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    hit_step_limit: bool = False


def build_model(model_name: str = MODEL_NAME) -> ChatGoogleGenerativeAI:
    """Create the chat model, reading the key from the environment."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment")

    # langchain-google-genai looks for GOOGLE_API_KEY; we store ours under
    # GEMINI_API_KEY, so mirror it rather than keeping two secrets in .env.
    os.environ.setdefault("GOOGLE_API_KEY", api_key)

    # Note: gemini-3.5-flash-lite uses fixed sampling defaults and ignores
    # temperature. Kept so the setting applies if we move to a model that
    # honours it.
    return ChatGoogleGenerativeAI(model=model_name, temperature=0.0)


def _trim_history(state: dict[str, Any]) -> dict[str, Any]:
    """Send the model only the most recent turns of a long conversation.

    Returns llm_input_messages rather than messages, so the full history stays
    in the checkpoint and only what the model sees is shortened. Trimming starts
    on a human message because dropping an AI message that requested a tool
    would orphan the tool result and the next model call would fail - which is
    why the kept count is often below the limit rather than exactly on it.
    """
    messages = state["messages"]
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return {}

    kept = trim_messages(
        messages,
        strategy="last",
        token_counter=len,  # count messages, not tokens
        max_tokens=MAX_HISTORY_MESSAGES,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
    logger.info("Trimmed history from %d to %d messages", len(messages), len(kept))
    return {"llm_input_messages": kept}


class Agent:
    """Runs a LangGraph ReAct agent over the docs and GitHub tools."""

    def __init__(
        self,
        model: ChatGoogleGenerativeAI,
        search_tool: SearchDocsTool,
        github_tool: GitHubTool,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        async_checkpointer: BaseCheckpointSaver[Any] | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.model = model
        self.search_tool = search_tool
        self.github_tool = github_tool
        self.checkpointer = checkpointer
        self.async_checkpointer = async_checkpointer
        self.max_steps = max_steps

    def run(self, question: str, session_id: str | None = None) -> AgentResult:
        """Answer a question, continuing the session's conversation if given."""
        # LangGraph owns the loop, so there is no central place to intercept
        # tool calls. Both lists are per-run and closed over by the tool
        # wrappers, which keeps them correct under concurrent requests and
        # populated even when the run ends early.
        citations: list[dict[str, Any]] = []
        trace: list[str] = []

        graph = create_react_agent(
            self.model,
            self._build_tools(citations, trace),
            prompt=AGENT_SYSTEM_PROMPT,
            pre_model_hook=_trim_history,
            checkpointer=self.checkpointer,
        )

        config: RunnableConfig = {
            # LangGraph counts every node visit, and one reasoning round is two
            # visits (model, then tools), plus a final model call to answer.
            "recursion_limit": 2 * self.max_steps + 1,
            # A checkpointed graph always needs a thread id. Without a session,
            # use a throwaway one so the run is effectively stateless.
            "configurable": {"thread_id": session_id or str(uuid4())},
        }

        try:
            state = graph.invoke({"messages": [("user", question)]}, config=config)
        except GraphRecursionError:
            logger.warning("Hit the %d-step limit; tools used: %s", self.max_steps, trace)
            return AgentResult(
                answer=MAX_STEPS_MESSAGE,
                tool_trace=trace,
                citations=citations,
                steps=self.max_steps,
                hit_step_limit=True,
            )
        except Exception:
            logger.exception("Agent run failed")
            return AgentResult(
                answer=FAILURE_MESSAGE,
                tool_trace=trace,
                citations=citations,
            )

        messages = state["messages"]
        answer = self._text_of(messages[-1]).strip() or FAILURE_MESSAGE
        steps = self._steps_this_turn(messages)

        logger.info(
            "Answered in %d step(s), tools used: %s, history %d messages",
            steps,
            trace or "none",
            len(messages),
        )
        return AgentResult(
            answer=answer,
            tool_trace=trace,
            citations=citations,
            steps=steps,
        )

    async def stream(
        self, question: str, session_id: str | None = None
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield (kind, payload) pairs as the agent works: tool, token, done, error."""
        citations: list[dict[str, Any]] = []
        trace: list[str] = []

        graph = create_react_agent(
            self.model,
            self._build_tools(citations, trace),
            prompt=AGENT_SYSTEM_PROMPT,
            pre_model_hook=_trim_history,
            checkpointer=self.async_checkpointer,
        )

        config: RunnableConfig = {
            "recursion_limit": 2 * self.max_steps + 1,
            "configurable": {"thread_id": session_id or str(uuid4())},
        }

        try:
            async for event in graph.astream(
                {"messages": [("user", question)]},
                config=config,
                stream_mode=["updates", "messages"],
            ):
                # A list of stream modes yields (mode, chunk) pairs, but the
                # SDK's type hint is too loose for MyPy to see that.
                mode, chunk = cast(tuple[str, Any], event)

                if mode == "messages":
                    token, _meta = chunk
                    if isinstance(token, AIMessageChunk):
                        text = self._text_of(token)
                        if text:
                            yield "token", {"text": text}

                elif mode == "updates":
                    for payload in (chunk or {}).values():
                        for message in (payload or {}).get("messages", []) or []:
                            for call in getattr(message, "tool_calls", None) or []:
                                yield "tool", {"name": str(call.get("name", ""))}

        except GraphRecursionError:
            logger.warning("Hit the %d-step limit; tools used: %s", self.max_steps, trace)
            yield "token", {"text": MAX_STEPS_MESSAGE}
            yield (
                "done",
                {
                    "tool_trace": trace,
                    "citations": citations,
                    "hit_step_limit": True,
                },
            )
            return

        except Exception:
            logger.exception("Agent stream failed")
            yield "error", {"message": FAILURE_MESSAGE}
            return

        logger.info("Streamed answer, tools used: %s", trace or "none")
        yield (
            "done",
            {
                "tool_trace": trace,
                "citations": citations,
                "hit_step_limit": False,
            },
        )

    def _build_tools(self, citations: list[dict[str, Any]], trace: list[str]) -> list[BaseTool]:
        """Wrap our tools for LangGraph, closed over this run's collectors."""
        search_tool = self.search_tool
        github_tool = self.github_tool
        add_citations = self._add_citations

        @tool
        def search_internal_docs(query: str) -> str:
            """Search this company's internal engineering documentation and return the
            most relevant passages, each labelled with its source filename. The corpus
            covers API specifications, architecture decision records (ADRs), deployment
            runbooks, ingestion procedures and operational SOPs. Use this tool whenever
            a question concerns how this company's own systems are designed, configured
            or operated - for example authentication and token lifetimes, rollback
            thresholds, deployment steps, or where a particular document lives. Do not
            use it for general programming knowledge, for questions about public
            libraries, or for anything unrelated to this company's systems.

            Args:
                query: The search phrase, in natural language. Use the wording of the
                    user's question or a focused rephrasing of it, for example
                    'token expiry' or 'rollback error rate threshold'.
            """
            trace.append("search_internal_docs")
            try:
                text, matches = search_tool.search_with_metadata(query)
            except Exception:
                logger.exception("search_internal_docs raised")
                return "The documentation search failed. That information is unavailable."
            add_citations(citations, matches)
            return text

        @tool
        def get_recent_commits(repository: str, branch: str | None = None) -> str:
            """Fetch the most recent commits on a GitHub repository branch, with the
            commit message, author and timestamp for each. Use this for questions about
            recent code changes, who last worked on something, when a change landed, or
            what has been happening in a repository lately. This returns live data from
            GitHub, so it reflects the current state rather than what the documentation
            says. Do not use it for questions about how systems are designed or
            documented - use the documentation search for those.

            Args:
                repository: The repository, as 'owner/name', for example
                    'internal-docs-qa/internal-docs-qa'. If only a name is given, the
                    default owner is assumed.
                branch: The branch to read commits from. Defaults to the repository's
                    default branch.
            """
            trace.append("get_recent_commits")
            try:
                return github_tool.get_recent_commits(repository, branch)
            except Exception:
                logger.exception("get_recent_commits raised")
                return "The GitHub lookup failed. That information is unavailable."

        return [search_internal_docs, get_recent_commits]

    @staticmethod
    def _text_of(message: Any) -> str:
        """Flatten LangChain's content blocks into plain text."""
        content = message.content
        if isinstance(content, str):
            return content

        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    @staticmethod
    def _steps_this_turn(messages: list[Any]) -> int:
        """Count model turns since the latest question, not the whole session."""
        last_human = 0
        for index, message in enumerate(messages):
            if isinstance(message, HumanMessage):
                last_human = index
        return sum(1 for message in messages[last_human:] if isinstance(message, AIMessage))

    @staticmethod
    def _add_citations(citations: list[dict[str, Any]], matches: list[dict[str, Any]]) -> None:
        """Add the matches we haven't already cited in this run."""
        seen = {(entry["path"], entry["chunk_index"]) for entry in citations}
        for match in matches:
            meta = match["metadata"]
            key = (meta["path"], meta["chunk_index"])
            if key not in seen:
                seen.add(key)
                citations.append(meta)
