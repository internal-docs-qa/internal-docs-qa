"""Manual check for US-303: routing, synthesis, and no-tool answers."""

import logging
import os

from dotenv import load_dotenv
from google import genai

from core.agent import Agent
from core.embedder import Embedder
from services.vector_store import VectorStore
from tools.github import GitHubTool
from tools.search_docs import SearchDocsTool

load_dotenv()

logging.basicConfig(level=logging.INFO)
for noisy in (
    "httpx",
    "httpcore",
    "google_genai",
    "sentence_transformers",
    "transformers",
    "huggingface_hub",
):
    logging.getLogger(noisy).setLevel(logging.WARNING)

CASES = [
    ("AC 1 - single tool", "What does our architecture say about the vector store?"),
    (
        "AC 2 - multi-tool synthesis",
        "What is our deployment strategy, and who made the last commit to "
        "internal-docs-qa/internal-docs-qa?",
    ),
    ("AC 3 - no tool", "Hello, who are you?"),
    ("bonus - nothing in the docs", "What is our holiday policy?"),
    ("bonus - bad repo", "Who made the last commit to internal-docs-qa/nonexistent?"),
]


def main() -> None:
    embedder = Embedder()
    store = VectorStore()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    agent = Agent(
        client=client,
        search_tool=SearchDocsTool(embedder=embedder, store=store),
        github_tool=GitHubTool(),
    )

    for label, question in CASES:
        print()
        print("=" * 70)
        print(label)
        print("=" * 70)
        print(f"Q: {question}\n")

        result = agent.run(question)

        print(f"A: {result.answer}\n")
        print(f"tools:  {result.tool_trace or '(none)'}")
        print(f"steps:  {result.steps}")
        if result.hit_step_limit:
            print("NOTE:   hit the step limit")

    print()
    print("=" * 70)
    print("step limit (max_steps=1)")
    print("=" * 70)
    capped = Agent(
        client=client,
        search_tool=SearchDocsTool(embedder=embedder, store=store),
        github_tool=GitHubTool(),
        max_steps=1,
    )
    result = capped.run(
        "What is our deployment strategy, and who made the last commit to "
        "internal-docs-qa/internal-docs-qa?"
    )
    print(f"A: {result.answer}")
    print(f"tools:  {result.tool_trace}")
    print(f"limit:  {result.hit_step_limit}")


if __name__ == "__main__":
    main()
