"""Prompt templates for grounded question answering."""

from typing import Any


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Turn retrieved chunks into a labelled context block."""
    if not chunks:
        return "(no relevant documents found)"

    blocks: list[str] = []
    for chunk in chunks:
        filename = chunk["metadata"]["filename"]
        blocks.append(f"[source: {filename}]\n{chunk['text']}")

    return "\n\n---\n\n".join(blocks)
