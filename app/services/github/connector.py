"""GitHub API connector: validate token, discover docs, register webhooks, fetch file content."""
import httpx
import hmac
import hashlib
from fastapi import HTTPException
from app.config import settings

from urllib.parse import urlparse

from app.core import observability as obs

GITHUB_API = "https://api.github.com"
DOC_EXTENSIONS = {".md", ".mdx", ".rst", ".txt"}
DOC_DIRECTORIES = {"docs", "documentation", "doc", "wiki", "guides", "manual"}

def webhook_public_url() -> str:
    """The address GitHub should call when someone pushes."""
    base = getattr(settings, "PUBLIC_API_URL", "") or settings.FRONTEND_URL.replace("3000", "8000")
    return f"{base.rstrip('/')}/webhooks/github"


def is_publicly_reachable(url: str) -> bool:
    """GitHub can only deliver webhooks to a public https:// address (not localhost or a private network)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or host == "localhost" or host.endswith(".local"):
        return False
    if host.startswith(("127.", "10.", "192.168.", "0.")) or host.startswith(tuple(f"172.{i}." for i in range(16, 32))):
        return False
    return True

def is_doc_path(path: str) -> bool:
    """Single rule for 'is this a documentation file?' - used by discovery, webhooks and polling."""
    ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext not in DOC_EXTENSIONS:
        return False
    parts = path.lower().split("/")
    in_doc_dir = any(part in DOC_DIRECTORIES for part in parts[:-1])
    is_root_doc = len(parts) == 1 and any(
        parts[0].startswith(n) for n in ("readme", "changelog", "contributing", "license")
    )
    return in_doc_dir or is_root_doc

class GitHubConnector:
    def __init__(self, token: str):
        self.token = token
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def _get(self, url: str) -> dict:
        async with httpx.AsyncClient(timeout=100) as client:
            resp = await client.get(url, headers=self.headers)
            if resp.status_code == 401:
                raise HTTPException(status_code=400, detail="Invalid GitHub token")
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail="Repository not found or not accessible")
            resp.raise_for_status()
            return resp.json()

    async def _post(self, url: str, payload: dict) -> dict:
        async with httpx.AsyncClient(timeout=100) as client:
            resp = await client.post(url, headers=self.headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def validate_token(self) -> dict:
        """Validate token and return authenticated user info."""
        return await self._get(f"{GITHUB_API}/user")

    async def get_repo(self, owner: str, repo: str) -> dict:
        return await self._get(f"{GITHUB_API}/repos/{owner}/{repo}")

    async def get_default_branch(self, owner: str, repo: str) -> str:
        repo_data = await self.get_repo(owner, repo)
        return repo_data.get("default_branch", "main")

    async def get_tree(self, owner: str, repo: str, branch: str | None = None) -> list[dict]:
        """Get full file tree recursively."""
        if not branch:
            branch = await self.get_default_branch(owner, repo)
        data = await self._get(
            f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
        )
        return data.get("tree", [])

    async def discover_doc_files(self, owner: str, repo: str, branch: str | None = None) -> list[str]:
        """Return paths of doc-like files in the repo."""
        tree = await self.get_tree(owner, repo, branch)
        doc_files = []
        for item in tree:
            if item.get("type") != "blob":
                continue
            path: str = item.get("path", "")
            if is_doc_path(path):
                doc_files.append(path)
        return doc_files

    @obs.traced("github_get_file")
    async def get_file_content(self, owner: str, repo: str, path: str, ref: str | None = None) -> tuple[str, str]:
        """Returns (content, sha) for a file."""
        url = f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}"
        if ref:
            url += f"?ref={ref}"
        data = await self._get(url)
        import base64
        content = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return content, data["sha"]

    async def get_commit(self, owner: str, repo: str, sha: str) -> dict:
        return await self._get(f"{GITHUB_API}/repos/{owner}/{repo}/commits/{sha}")
    
        # ── Connect-time checks with explanations a person can act on ──────────────

    def token_kind(self) -> str:
        if self.token.startswith("github_pat_"):
            return "fine-grained"
        if self.token.startswith(("ghp_", "gho_", "ghu_")):
            return "classic"
        return "unknown"

    def _no_access_message(self, owner: str, repo: str, scopes: str) -> str:
        who = f"'{owner}/{repo}'"
        kind = self.token_kind()
        if kind == "fine-grained":
            return (
                f"GitHub says {who} was not found for this token. Check the spelling, then open the token on GitHub "
                f"(Settings → Developer settings → Fine-grained tokens) and make sure: 1) 'Resource owner' is {owner}, "
                f"2) 'Repository access' includes {repo} (or All repositories). If {owner} is an organization, an "
                f"organization owner may need to approve the token."
            )
        if kind == "classic":
            return (
                f"GitHub says {who} was not found for this token. Check the spelling. A private repository needs the "
                f"'repo' scope (this token has: {scopes or 'no scopes'}). If {owner} is an organization that uses SAML "
                f"SSO, open the token on GitHub and click Configure SSO → Authorize."
            )
        return (
            f"GitHub says {who} was not found for this token. Check the spelling and that the token can access this "
            f"repository (private repositories need the 'repo' scope, or a fine-grained token that includes this repository)."
        )

    @obs.traced("github_check_repo_access")
    async def check_repo_access(self, owner: str, repo: str) -> dict:
        """Step 1 of connecting: can this token see the repository? Returns the repository info."""
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{GITHUB_API}/repos/{owner}/{repo}", headers=self.headers)
        if resp.status_code == 401:
            raise HTTPException(
                status_code=400,
                detail="GitHub rejected this token (invalid, expired or revoked). Create a new token and try again.",
            )
        if resp.status_code == 403:
            if resp.headers.get("x-ratelimit-remaining") == "0":
                raise HTTPException(status_code=429, detail="GitHub's rate limit was reached. Try again in a few minutes.")
            raise HTTPException(
                status_code=403,
                detail=(
                    "GitHub denied access to this repository. If it belongs to an organization that uses SAML SSO, open "
                    "the token on GitHub and click Configure SSO → Authorize."
                ),
            )
        if resp.status_code == 404:
            raise HTTPException(
                status_code=404,
                detail=self._no_access_message(owner, repo, resp.headers.get("x-oauth-scopes", "")),
            )
        resp.raise_for_status()
        return resp.json()

    @obs.traced("github_discover_docs")
    async def discover_doc_files_checked(self, owner: str, repo: str, branch: str) -> list[str]:
        """Step 2: can the token read the files? Returns the documentation files found."""
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/{branch}?recursive=1", headers=self.headers
            )
        if resp.status_code == 409:
            raise HTTPException(
                status_code=400,
                detail="This repository is empty (no commits yet). Push your documentation first, then connect it.",
            )
        if resp.status_code in (403, 404):
            if self.token_kind() == "fine-grained":
                fix = "Edit the token on GitHub and set Repository permissions → Contents: Read-only."
            else:
                fix = "Make sure the token has the 'repo' scope (public_repo is enough for public repositories)."
            raise HTTPException(
                status_code=403,
                detail=f"The token can see '{owner}/{repo}' but cannot read its files (or the branch '{branch}' doesn't exist). {fix}",
            )
        resp.raise_for_status()
        tree = resp.json().get("tree", [])
        return [i["path"] for i in tree if i.get("type") == "blob" and is_doc_path(i.get("path", ""))]

    async def get_branch_sha(self, owner: str, repo: str, branch: str) -> str | None:
        """Latest commit on the branch (the starting point for change tracking). None if it can't be read."""
        try:
            data = await self._get(f"{GITHUB_API}/repos/{owner}/{repo}/branches/{branch}")
            return data["commit"]["sha"]
        except Exception:
            return None

    async def register_webhook(self, owner: str, repo: str, secret: str) -> int:
        """Register a push webhook on the repo. Returns the webhook ID."""
        payload = {
            "name": "web",
            "active": True,
            "events": ["push"],
            "config": {
                "url": webhook_public_url(),
                "content_type": "json",
                "secret": secret,
                "insecure_ssl": "0",
            },
        }
        data = await self._post(f"{GITHUB_API}/repos/{owner}/{repo}/hooks", payload)
        return data["id"]

    async def delete_webhook(self, owner: str, repo: str, webhook_id: int):
        async with httpx.AsyncClient(timeout=100) as client:
            await client.delete(
                f"{GITHUB_API}/repos/{owner}/{repo}/hooks/{webhook_id}",
                headers=self.headers,
            )

    @staticmethod
    def verify_webhook_signature(payload_bytes: bytes, signature: str, secret: str) -> bool:
        expected = "sha256=" + hmac.new(
            secret.encode(), payload_bytes, hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected, signature)
