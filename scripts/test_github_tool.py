"""Manual check for US-302: live fetch, schema, and error handling."""

import logging

from tools.github import GitHubTool

logging.basicConfig(level=logging.INFO)
for noisy in ("httpx", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    tool = GitHubTool()

    print("=" * 70)
    print("SCHEMA")
    print("=" * 70)
    print(f"name:        {tool.declaration.name}")
    print(f"description: {tool.declaration.description}")
    print()
    print(tool.declaration.parameters)

    print()
    print("=" * 70)
    print("AC 1 - LIVE DATA FETCH")
    print("=" * 70)
    print(tool.get_recent_commits("internal-docs-qa/internal-docs-qa"))

    print()
    print("--- short name, default owner applied ---")
    print(tool.get_recent_commits("internal-docs-qa"))

    print()
    print("--- explicit branch ---")
    print(tool.get_recent_commits("internal-docs-qa/internal-docs-qa", branch="main"))

    print()
    print("=" * 70)
    print("AC 3 - ERROR HANDLING")
    print("=" * 70)
    print("--- unknown repository ---")
    print(tool.get_recent_commits("internal-docs-qa/does-not-exist"))

    print()
    print("--- unknown branch ---")
    print(tool.get_recent_commits("internal-docs-qa/internal-docs-qa", branch="nope"))


if __name__ == "__main__":
    main()
