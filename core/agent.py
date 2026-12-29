"""ReAct loop: the model decides which tools to call, this runs them."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from core.agent_prompt import AGENT_SYSTEM_PROMPT, MAX_STEPS_MESSAGE
from tools.github import GitHubTool
from tools.search_docs import SearchDocsTool

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_STEPS = 5
FAILURE_MESSAGE = "The answer service is temporarily unavailable. Please try again shortly."


@dataclass
class AgentResult:
    """What one run of the loop produced."""

    answer: str
    tool_trace: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    hit_step_limit: bool = False


class Agent:
    """Runs the reason-act loop until the model answers or the step cap is hit."""

    def __init__(
        self,
        client: genai.Client,
        search_tool: SearchDocsTool,
        github_tool: GitHubTool,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.client = client
        self.max_steps = max_steps

        # The docs tool is held separately because it yields chunk metadata as
        # well as text, and the API needs that metadata for citations.
        self.search_tool = search_tool

        self.tools: dict[str, Callable[..., str]] = {
            github_tool.name: github_tool.get_recent_commits,
        }

        self.gemini_tools: list[Any] = [
            types.Tool(
                function_declarations=[
                    search_tool.declaration,
                    github_tool.declaration,
                ]
            )
        ]

    def run(self, question: str) -> AgentResult:
        """Answer a question, calling tools as the model asks for them."""
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=question)])
        ]
        trace: list[str] = []
        citations: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            try:
                response = self.client.models.generate_content(
                    model=MODEL_NAME,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=AGENT_SYSTEM_PROMPT,
                        temperature=0.0,
                        tools=self.gemini_tools,
                    ),
                )
            except Exception:
                logger.exception("Model call failed on step %d", step)
                return AgentResult(
                    answer=FAILURE_MESSAGE,
                    tool_trace=trace,
                    citations=citations,
                    steps=step,
                )

            calls = response.function_calls

            if not calls:
                answer = (response.text or "").strip() or FAILURE_MESSAGE
                logger.info("Answered in %d step(s), tools used: %s", step, trace or "none")
                return AgentResult(
                    answer=answer,
                    tool_trace=trace,
                    citations=citations,
                    steps=step,
                )

            candidates = response.candidates
            if not candidates or candidates[0].content is None:
                logger.warning("Model asked for tools but returned no content")
                return AgentResult(
                    answer=FAILURE_MESSAGE,
                    tool_trace=trace,
                    citations=citations,
                    steps=step,
                )

            contents.append(candidates[0].content)

            results: list[types.Part] = []
            for call in calls:
                name = call.name or ""
                args = dict(call.args or {})
                trace.append(name)
                output = self._run_tool(name, args, citations)
                results.append(
                    types.Part.from_function_response(name=name, response={"result": output})
                )

            contents.append(types.Content(role="user", parts=results))

        logger.warning("Hit the %d-step limit; tools used: %s", self.max_steps, trace)
        return AgentResult(
            answer=MAX_STEPS_MESSAGE,
            tool_trace=trace,
            citations=citations,
            steps=self.max_steps,
            hit_step_limit=True,
        )

    def _run_tool(self, name: str, args: dict[str, Any], citations: list[dict[str, Any]]) -> str:
        """Run one tool the model asked for, turning any failure into text."""
        if name == self.search_tool.name:
            logger.info("Running %s with %s", name, args)
            try:
                text, matches = self.search_tool.search_with_metadata(**args)
            except Exception:
                logger.exception("Tool %s raised", name)
                return f"The tool '{name}' failed. That information is unavailable."
            self._add_citations(citations, matches)
            return text

        function = self.tools.get(name)
        if function is None:
            logger.warning("Model asked for unknown tool %r", name)
            return f"There is no tool called '{name}'."

        logger.info("Running %s with %s", name, args)
        try:
            return str(function(**args))
        except Exception:
            logger.exception("Tool %s raised", name)
            return f"The tool '{name}' failed. That information is unavailable."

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
