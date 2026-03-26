"""
GitHub App authentication via PyGithub.
Authenticates as a GitHub App installation to access org repositories.
"""

from github import Github, GithubIntegration, Auth
from app.config import settings


def get_github_client(installation_id: int) -> Github:
    """
    Create a PyGithub client authenticated as a specific GitHub App installation.

    Args:
        installation_id: The GitHub App installation ID for the target org.

    Returns:
        An authenticated Github client with access to the installation's repos.
    """
    # Parse the private key — handle escaped newlines from .env
    private_key = settings.github_private_key.replace("\\n", "\n")

    # Authenticate as the GitHub App
    auth = Auth.AppAuth(
        app_id=int(settings.github_app_id),
        private_key=private_key,
    )
    integration = GithubIntegration(auth=auth)

    # Get an installation-scoped access token
    installation_auth = integration.get_access_token(installation_id)

    return Github(auth=Auth.Token(installation_auth.token))


def get_repo_files(
    github_client: Github,
    repo_full_name: str,
    path: str = "",
    ref: str | None = None,
) -> list[dict]:
    """
    Recursively fetch all files from a GitHub repo at the given path.

    Args:
        github_client: Authenticated Github client.
        repo_full_name: Full repo name (e.g., "org/repo").
        path: Subdirectory path to start from (e.g., "src/api").
        ref: Branch/tag/commit SHA. Defaults to repo's default branch.

    Returns:
        List of dicts with { path, content_bytes, size } for each file.
    """
    repo = github_client.get_repo(repo_full_name)
    files = []

    contents = repo.get_contents(path, ref=ref or repo.default_branch)

    # get_contents returns a single item or list depending on whether path is a file or dir
    if not isinstance(contents, list):
        contents = [contents]

    # Use a stack to avoid deep recursion
    stack = list(contents)

    while stack:
        item = stack.pop()
        if item.type == "dir":
            # Fetch children and add to stack
            children = repo.get_contents(item.path, ref=ref or repo.default_branch)
            if not isinstance(children, list):
                children = [children]
            stack.extend(children)
        else:
            # Only include files, skip items too large (>1MB) to avoid API limits
            if item.size and item.size <= 1_000_000:
                files.append({
                    "path": item.path,
                    "content_bytes": item.decoded_content,
                    "size": item.size,
                })

    return files
