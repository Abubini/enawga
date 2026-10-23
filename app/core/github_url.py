"""Understand the ways people paste a GitHub repository link."""
import re

_URL = re.compile(
    r"^(?:https?://)?(?:git@)?(?:www\.)?github\.com[/:]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:[/?#].*)?$"
)
_SHORT = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?$")


def parse_repo_url(url: str) -> tuple[str, str] | None:
    """
    Returns (owner, repo) for links like:
      https://github.com/owner/repo          https://github.com/owner/repo/        https://github.com/owner/repo.git
      https://github.com/owner/repo/tree/main/docs      git@github.com:owner/repo.git      owner/repo
    or None when it doesn't look like a repository.
    """
    url = (url or "").strip()
    match = _URL.match(url) or _SHORT.match(url)
    if not match:
        return None
    owner, repo = match.group(1), match.group(2)
    if not owner or not repo or repo in (".", ".."):
        return None
    return owner, repo