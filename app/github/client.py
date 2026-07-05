"""
GitHub App authentication via PyGithub.
Authenticates as a GitHub App installation to access org repositories.
"""

import base64
from github import Github, GithubIntegration, Auth
from app.config import settings
import concurrent.futures
import io
import tarfile
import requests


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


# ---------------------------------------------------------------------------
# Skip patterns
# ---------------------------------------------------------------------------
 
# Apply to every file regardless of extension/language.
UNIVERSAL_SKIP_PATTERNS = (
    "build/", "dist/", "coverage/", "generated/", ".egg-info/",
)
 
# Apply only to files whose path ends with one of the given extensions.
EXTENSION_SKIP_PATTERNS = {
    (".ts", ".tsx"): (
        "node_modules/", ".next/", "__tests__/", "__mocks__/",
        ".test.", ".spec.", ".stories.",
    ),
    (".py", ".pyi"): (
        "__pycache__/", ".venv/", "venv/", "env/",
        "test_", "_test.py", "tests/", "conftest.py", "setup.py",
        "migrations/",
    ),
    (".java",): (
        "test/", "tests/", "Test.java", "Tests.java",
        ".gradle/", "src/test/", "examples/",
    ),
    (".go",): (
        "vendor/", "_test.go", "testdata/", "mocks/",
    ),
}
 
# Flat, extension-agnostic list used ONLY to prune directory traversal in
# the truncated-tree fallback. Broader than strictly necessary on purpose -
# over-pruning a directory you never wanted is free, under-pruning costs
# real API calls walking into e.g. node_modules/.
DIR_PRUNE_PATTERNS = UNIVERSAL_SKIP_PATTERNS + (
    "node_modules/", "__pycache__/", ".venv/", "venv/", "env/",
    "vendor/", "__tests__/", "__mocks__/", "tests/", "test/",
    ".gradle/", "testdata/", "mocks/",
)
 
 
def _skip_patterns_for_path(file_path: str) -> tuple[str, ...]:
    """Resolve the skip patterns relevant to a file based on its extension."""
    patterns = UNIVERSAL_SKIP_PATTERNS
    for extensions, ext_patterns in EXTENSION_SKIP_PATTERNS.items():
        if file_path.endswith(extensions):
            patterns = patterns + ext_patterns
            break
    return patterns
 
 
def _is_skipped(file_path: str) -> bool:
    return any(pattern in file_path for pattern in _skip_patterns_for_path(file_path))
 
 
def _is_skipped_dir(dir_path: str) -> bool:
    dir_path_with_slash = dir_path + "/"
    return any(pattern in dir_path_with_slash for pattern in DIR_PRUNE_PATTERNS)
 
# ---------------------------------------------------------------------------
# Strategy selection (archive download vs. concurrent blob fetch)
# ---------------------------------------------------------------------------
 
SMALL_CANDIDATE_COUNT = 20          # below this, just fetch individually
LARGE_REPO_SIZE_KB = 150_000        # ~150MB
ARCHIVE_HARD_CAP_KB = 300_000       # ~300MB - never archive past this
SPARSE_BYTE_RATIO = 0.10            # matched bytes <10% of repo = sparse
 
 
def _choose_fetch_strategy(repo_size_kb: int, candidates: list) -> str:
    """
    Decide whether to fetch matching files via a single archive download
    or via concurrent individual blob fetches.
 
    Uses byte size of matched content (not file count) vs. total repo
    size, since a repo's size can be dominated by large binary assets
    unrelated to how much content we actually want.
    """
    num_candidates = len(candidates)
 
    if num_candidates <= SMALL_CANDIDATE_COUNT:
        return "blobs"
 
    if repo_size_kb > ARCHIVE_HARD_CAP_KB:
        # Repo itself is too large to safely pull as a single archive,
        # regardless of how much of it we actually want.
        return "blobs"
 
    matched_size_kb = sum(item.size or 0 for item in candidates) / 1024
    byte_ratio = matched_size_kb / repo_size_kb if repo_size_kb else 1.0
 
    if repo_size_kb > LARGE_REPO_SIZE_KB and byte_ratio < SPARSE_BYTE_RATIO:
        # We only want a small slice of a large repo's actual bytes -
        # downloading the whole archive wastes far more than it saves.
        return "blobs"
 
    return "archive"
 
 
# ---------------------------------------------------------------------------
# Tree listing (with truncation fallback)
# ---------------------------------------------------------------------------
 
def _walk_tree_non_recursive(repo, branch_or_sha: str) -> list:
    """
    Walk the repo tree one directory at a time (metadata only, no file
    content), pruning known-junk directories before descending into them.
    Used as a fallback when a single recursive get_git_tree call gets
    truncated by the GitHub API (very large repos).
    """
    root = repo.get_git_tree(sha=branch_or_sha, recursive=False)
    all_entries = list(root.tree)
    stack = [
        item for item in root.tree
        if item.type == "tree" and not _is_skipped_dir(item.path)
    ]
 
    while stack:
        dir_item = stack.pop()
        subtree = repo.get_git_tree(sha=dir_item.sha, recursive=False)
        for item in subtree.tree:
            # subtree entries have paths relative to dir_item; rewrite to
            # full paths from repo root for consistent filtering later.
            item.path = f"{dir_item.path}/{item.path}"
        all_entries.extend(subtree.tree)
        stack.extend(
            item for item in subtree.tree
            if item.type == "tree" and not _is_skipped_dir(item.path)
        )
 
    return all_entries
 
 
# ---------------------------------------------------------------------------
# Content fetching
# ---------------------------------------------------------------------------
 
def _fetch_blobs_concurrently(repo, candidates: list, max_workers: int = 8) -> list[dict]:
    """
    Fetch many individual blobs in parallel (bounded concurrency). Doesn't
    reduce API call count, but cuts wall-clock time and is safer against
    rate limits than unbounded parallelism.
    """
    def _fetch_one(item):
        blob = repo.get_git_blob(item.sha)
        return {
            "path": item.path,
            "content_bytes": base64.b64decode(blob.content),
            "size": item.size,
        }
 
    files = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_fetch_one, candidates):
            files.append(result)
    return files
 
 
def _fetch_blobs_via_archive(repo, branch_or_sha: str, candidates: list) -> list[dict]:
    """
    Fetch content for many files in one shot by streaming the repo's
    tarball archive instead of issuing one get_git_blob call per file.
    Streams the archive (never buffers the whole thing in memory).
    """
    wanted_paths = {item.path for item in candidates}
    size_by_path = {item.path: item.size for item in candidates}
 
    # get_archive_link returns a signed, already-authenticated redirect URL.
    archive_url = repo.get_archive_link("tarball", ref=branch_or_sha)
 
    files = []
    with requests.get(archive_url, stream=True) as response:
        response.raise_for_status()
        # "r|gz" = streaming mode: reads sequentially, never seeks, never
        # buffers the whole archive in memory.
        with tarfile.open(fileobj=response.raw, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
 
                # Tarball wraps everything in a top-level "{repo}-{sha}/"
                # dir - strip it so paths match `candidates`.
                relative_path = (
                    member.name.split("/", 1)[1] if "/" in member.name else member.name
                )
 
                if relative_path not in wanted_paths:
                    continue
 
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
 
                files.append({
                    "path": relative_path,
                    "content_bytes": extracted.read(),
                    "size": size_by_path.get(relative_path),
                })
 
    return files
 
 
# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
 
def get_repo_files(
    github_client: Github,
    repo_full_name: str,
    path: str = "",
    ref: str | None = None,
    extensions: tuple[str, ...] | None = None,
    max_files: int | None = None,
) -> list[dict]:
    """
    Fetch files from a GitHub repo at the given path, filtered by
    extension and skip patterns before any content is downloaded.
 
    Args:
        github_client: Authenticated Github client.
        repo_full_name: Full repo name (e.g., "org/repo").
        path: Subdirectory path to start from (e.g., "src/api"). Empty
            string means the whole repo.
        ref: Branch/tag/commit SHA. Defaults to repo's default branch.
        extensions: If given, only files whose path ends with one of
            these suffixes are considered (e.g. (".md", ".mdx")).
        max_files: If given, only fetch content for at most this many
            matching files. Applied after extension/skip filtering but
            before content is downloaded, so files beyond the limit never
            cost a network call.
 
    Returns:
        List of dicts with { path, content_bytes, size } for each
        matching, non-skipped file (at most `max_files` of them).
    """
    repo = github_client.get_repo(repo_full_name)
    branch_or_sha = ref or repo.default_branch
 
    tree = repo.get_git_tree(sha=branch_or_sha, recursive=True)
 
    if tree.truncated:
        print(
            f"[get_repo_files] WARNING: tree for {repo_full_name} was truncated "
            "by the GitHub API; falling back to pruned directory-by-directory listing."
        )
        entries = _walk_tree_non_recursive(repo, branch_or_sha)
    else:
        entries = tree.tree
 
    prefix = path.strip("/")
 
    candidates = []
    for item in entries:
        if item.type != "blob":
            continue
        if prefix and not (item.path == prefix or item.path.startswith(prefix + "/")):
            continue
        if extensions and not item.path.endswith(extensions):
            continue
        if _is_skipped(item.path):
            continue
        # Skip items too large (>1MB) to avoid API limits.
        if item.size is None or item.size > 1_000_000:
            continue
        candidates.append(item)
 
    repo_size_kb = repo.size  # already on the repo object, no extra call
 
    total_matched = len(candidates)
    if max_files is not None and len(candidates) > max_files:
        candidates = candidates[:max_files]
 
    if max_files is not None:
        # A capped fetch is almost always for testing/sampling - downloading
        # a full repo archive just to extract a handful of files is wasteful
        # and slow, so skip the heuristic and go straight to per-file fetches.
        strategy = "blobs"
    else:
        strategy = _choose_fetch_strategy(repo_size_kb, candidates)
 
    print(
        f"[get_repo_files] {repo_full_name}: {len(candidates)} candidates "
        f"(of {total_matched} matching) / {len(entries)} total entries, "
        f"repo size {repo_size_kb}KB -> using '{strategy}' strategy"
    )
 
    if strategy == "archive":
        files = _fetch_blobs_via_archive(repo, branch_or_sha, candidates)
    else:
        files = _fetch_blobs_concurrently(repo, candidates)
 
    return files