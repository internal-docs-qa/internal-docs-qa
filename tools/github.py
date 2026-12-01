"""Live repository data exposed as a tool an LLM can choose to call."""

import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

TOOL_NAME = "get_recent_commits"

TOOL_DESCRIPTION = (
    "Fetch the most recent commits on a GitHub repository branch, with the "
    "commit message, author and timestamp for each. Use this for questions "
    "about recent code changes, who last worked on something, when a change "
    "landed, or what has been happening in a repository lately. This returns "
    "live data from GitHub, so it reflects the current state rather than what "
    "the documentation says. Do not use it for questions about how systems are "
    "designed or documented - use the documentation search for those."
)

REPOSITORY_DESCRIPTION = (
    "The repository, as 'owner/name', for example 'internal-docs-qa/internal-docs-qa'. "
    "If only a name is given, the default owner is assumed."
)

BRANCH_DESCRIPTION = "The branch to read commits from. Defaults to the repository's default branch."

API_ROOT = "https://api.github.com"
DEFAULT_OWNER = os.environ.get("GITHUB_DEFAULT_OWNER", "internal-docs-qa")
DEFAULT_COUNT = 3
TIMEOUT_SECONDS = 10


class GitHubTool:
    """Wraps the GitHub commits API so an LLM can invoke it by name."""

    name = TOOL_NAME
    description = TOOL_DESCRIPTION

    def __init__(self) -> None:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise RuntimeError("GITHUB_TOKEN is not set in the environment")

        self.client = httpx.Client(
            base_url=API_ROOT,
            timeout=TIMEOUT_SECONDS,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

    def get_recent_commits(
        self,
        repository: str,
        branch: str | None = None,
        count: int = DEFAULT_COUNT,
    ) -> str:
        """Fetch recent commits and format them as text for a model to read."""
        full_name = repository if "/" in repository else f"{DEFAULT_OWNER}/{repository}"
        logger.info("Tool %s called for %s (branch=%s)", self.name, full_name, branch)

        params: dict[str, Any] = {"per_page": count}
        if branch:
            params["sha"] = branch

        try:
            response = self.client.get(f"/repos/{full_name}/commits", params=params)
        except httpx.TimeoutException:
            logger.warning("GitHub request timed out for %s", full_name)
            return "GitHub did not respond in time. The commit history is unavailable right now."
        except httpx.HTTPError:
            logger.exception("GitHub request failed for %s", full_name)
            return "Could not reach GitHub. The commit history is unavailable right now."

        failure = self._describe_failure(response, full_name, branch)
        if failure:
            return failure

        commits = response.json()
        if not commits:
            return f"{full_name} has no commits on that branch."

        return self._format(full_name, branch, commits)

    def _describe_failure(
        self, response: httpx.Response, full_name: str, branch: str | None
    ) -> str | None:
        """Turn an error response into a sentence the model can act on."""
        if response.is_success:
            return None

        logger.warning("GitHub returned %d for %s", response.status_code, full_name)

        if response.status_code == 404:
            if branch:
                return (
                    f"No repository '{full_name}' or branch '{branch}' was found. "
                    "Check the owner, repository name and branch."
                )
            return (
                f"No repository named '{full_name}' was found. Check the owner and repository name."
            )

        if response.status_code == 401:
            return "The GitHub credentials were rejected. Commit history is unavailable."

        if response.status_code == 403 and response.headers.get("x-ratelimit-remaining") == "0":
            return "The GitHub rate limit has been reached. Commit history is unavailable for now."

        if response.status_code == 403:
            return f"Access to '{full_name}' was refused. It may be private."

        return f"GitHub returned an unexpected error ({response.status_code}) for '{full_name}'."

    def _format(self, full_name: str, branch: str | None, commits: list[dict[str, Any]]) -> str:
        """Render commits as numbered lines a model can quote from."""
        where = f"{full_name} ({branch})" if branch else full_name
        lines = [f"Recent commits on {where}:"]

        for index, entry in enumerate(commits, start=1):
            commit = entry["commit"]
            subject = commit["message"].split("\n")[0]
            author = commit["author"]["name"]
            when = commit["author"]["date"]
            lines.append(f"{index}. {subject}\n   {author}, {when}")

        return "\n".join(lines)

    @property
    def declaration(self) -> types.FunctionDeclaration:
        """The schema the model reads to decide whether to call this tool."""
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "repository": types.Schema(
                        type=types.Type.STRING,
                        description=REPOSITORY_DESCRIPTION,
                    ),
                    "branch": types.Schema(
                        type=types.Type.STRING,
                        description=BRANCH_DESCRIPTION,
                    ),
                },
                required=["repository"],
            ),
        )
