"""GitHub API connector: validate token, discover docs, register webhooks, fetch file content."""
import httpx
import hmac
import hashlib
from fastapi import HTTPException
from app.config import settings

GITHUB_API = "https://api.github.com"
DOC_EXTENSIONS = {".md", ".mdx", ".rst", ".txt"}
DOC_DIRECTORIES = {"docs", "documentation", "doc", "wiki", "guides", "manual"}


class GitHubConnector:
    def __init__(self, token: str):
        self.token = token
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def _get(self, url: str) -> dict:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, headers=self.headers)
            if resp.status_code == 401:
                raise HTTPException(status_code=400, detail="Invalid GitHub token")
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail="Repository not found or not accessible")
            resp.raise_for_status()
            return resp.json()

    async def _post(self, url: str, payload: dict) -> dict:
        async with httpx.AsyncClient(timeout=15) as client:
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
            ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
            if ext not in DOC_EXTENSIONS:
                continue
            # Accept files in doc directories or root-level README/CHANGELOG
            parts = path.lower().split("/")
            in_doc_dir = any(part in DOC_DIRECTORIES for part in parts[:-1])
            is_root_doc = len(parts) == 1 and any(
                parts[0].startswith(n) for n in ("readme", "changelog", "contributing", "license")
            )
            if in_doc_dir or is_root_doc:
                doc_files.append(path)
        return doc_files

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

    async def register_webhook(self, owner: str, repo: str, secret: str) -> int:
        """Register a webhook on the repo. Returns webhook ID."""
        payload = {
            "name": "web",
            "active": True,
            "events": ["push"],
            "config": {
                "url": settings.TELEBIRR_NOTIFY_URL.replace("telebirr", "github").replace("notify", "webhook"),
                "content_type": "json",
                "secret": secret,
                "insecure_ssl": "0",
            },
        }
        # Use dedicated webhook URL
        webhook_url = f"{settings.FRONTEND_URL.replace('3000', '8000')}/webhooks/github"
        payload["config"]["url"] = webhook_url
        data = await self._post(f"{GITHUB_API}/repos/{owner}/{repo}/hooks", payload)
        return data["id"]

    async def delete_webhook(self, owner: str, repo: str, webhook_id: int):
        async with httpx.AsyncClient(timeout=15) as client:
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
