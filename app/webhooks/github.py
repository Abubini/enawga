"""GitHub webhook handler: process push events, detect doc vs code changes."""
import hmac
import hashlib
import json
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Request, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.config import settings

from app.core.db.database import get_db
from app.core.db.models import GitHubRepo, GitHubDocFile, GitHubCommitEvent, Project, Notification
from app.core.encryption import decrypt_value
from app.core.rag.llm import suggest_affected_doc
from app.workers.jobs import enqueue_github_incremental_ingest
from app.core.email.sender import send_code_change_notification_email

from app.services.github.connector import is_doc_path, DOC_EXTENSIONS

router = APIRouter()

DOC_EXTENSIONS = {".md", ".mdx", ".rst", ".txt"}
SOURCE_EXTENSIONS = {".py", ".js", ".ts", ".go", ".java", ".rb", ".rs", ".cpp", ".c"}


def _classify_files(files: list[str]) -> tuple[list[str], list[str]]:
    """Returns (doc_files, code_files)."""
    doc_files, code_files = [], []
    for f in files:
        ext = "." + f.rsplit(".", 1)[-1].lower() if "." in f else ""
        if is_doc_path(f):
            doc_files.append(f)
        elif ext in SOURCE_EXTENSIONS:
            code_files.append(f)
    return doc_files, code_files


@router.post("/github")
async def github_webhook(request: Request, db: AsyncSession = Depends(get_db)):
    payload_bytes = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")
    event_type = request.headers.get("X-GitHub-Event", "")

    if event_type == "ping":
        return {"message": "pong"}

    if event_type != "push":
        return {"message": f"Ignoring event: {event_type}"}

    payload = json.loads(payload_bytes)
    repo_url = payload.get("repository", {}).get("html_url", "")
    commit_sha = payload.get("after", "")
    commit_message = payload.get("head_commit", {}).get("message", "")

    all_changed_files = list({
        f
        for commit in payload.get("commits", [])
        for f in (
            commit.get("added", []) +
            commit.get("modified", []) +
            commit.get("removed", [])
        )
    })

    # Find matching repo
    repo = await db.scalar(select(GitHubRepo).where(
        GitHubRepo.repo_url == repo_url, GitHubRepo.sync_active.is_(True)))
    if not repo:
        return {"message": "Repo not tracked"}

    # Verify signature
    if repo.webhook_secret:
        secret = decrypt_value(repo.webhook_secret)
        expected = "sha256=" + hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

    project = await db.get(Project, repo.project_id)
    if not project:
        return {"message": "Project not found"}

    doc_files, code_files = _classify_files(all_changed_files)

    # Determine event type
    if doc_files and not code_files:
        event_kind = "doc_updated"
    elif code_files and not doc_files:
        event_kind = "code_changed"
    elif doc_files and code_files:
        event_kind = "mixed"
    else:
        event_kind = "ignored"

    # Record event
    event = GitHubCommitEvent(
        id=str(uuid.uuid4()),
        repo_id=repo.id,
        commit_sha=commit_sha,
        commit_message=commit_message,
        event_type=event_kind,
        files_changed=all_changed_files,
        doc_files_updated=doc_files,
    )
    db.add(event)

    repo.last_commit_sha = commit_sha

    if event_kind in ("doc_updated", "mixed") and doc_files:
        github_token = decrypt_value(repo.github_token)
        await enqueue_github_incremental_ingest(
            repo_id=repo.id,
            project_id=project.id,
            namespace_id=project.namespace_id,
            owner=repo.owner,
            repo_name=repo.repo_name,
            changed_doc_files=doc_files,
            commit_sha=commit_sha,
            github_token=github_token,
        )

    if event_kind in ("code_changed", "mixed") and code_files:
        # Get indexed doc files for suggestion
        doc_file_records_result = await db.execute(
            select(GitHubDocFile).where(GitHubDocFile.repo_id == repo.id)
        )
        indexed_docs = [d.file_path for d in doc_file_records_result.scalars().all()]
        suggested_doc = await suggest_affected_doc(code_files, indexed_docs) if indexed_docs else "README.md"

        # Create in-app notification
        notif = Notification(
            id=str(uuid.uuid4()),
            user_id=project.user_id,
            type="code_change",
            title=f"Code changed in {repo.repo_name}",
            body=f"{len(code_files)} source file(s) changed. Docs may need updating.",
            notification_metadata={
                "repo_id": repo.id,
                "repo_name": repo.repo_name,
                "commit_sha": commit_sha,
                "commit_message": commit_message,
                "code_files": code_files[:10],
                "suggested_doc": suggested_doc,
            },
        )
        db.add(notif)
        event.notification_sent = True

        # Webhook notification
        if repo.notification_webhook_url:
            import httpx
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    await client.post(
                        repo.notification_webhook_url,
                        json={
                            "event": "code_changed",
                            "repo": f"{repo.owner}/{repo.repo_name}",
                            "commit_sha": commit_sha,
                            "commit_message": commit_message,
                            "changed_files": code_files,
                            "suggested_doc": suggested_doc,
                        },
                    )
            except Exception:
                pass

    await db.commit()
    return {"status": "processed", "event_type": event_kind}


@router.post("/telebirr")
async def telebirr_webhook(request: Request, db: AsyncSession = Depends(get_db)):
    """Telebirr payment notification callback."""
        # This callback does not verify Telebirr's signature yet, so it must stay closed until payments go live.
    if not settings.BILLING_PAYMENT_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")
    from app.core.db.models import Subscription
    from sqlalchemy import select

    try:
        payload = await request.json()
    except Exception:
        payload = dict(await request.form())

    out_trade_no = payload.get("outTradeNo") or payload.get("out_trade_no")
    telebirr_trade_no = payload.get("tradeNo") or payload.get("trade_no")
    status_code = str(payload.get("tradeStatus") or payload.get("trade_status") or "")

    if not out_trade_no:
        raise HTTPException(status_code=400, detail="Missing outTradeNo")

    sub = await db.scalar(select(Subscription).where(Subscription.out_trade_no == out_trade_no))
    if not sub:
        raise HTTPException(status_code=404, detail="Subscription not found")

    if status_code in ("1", "SUCCESS", "TRADE_SUCCESS"):
        from datetime import timedelta
        sub.status = "active"
        sub.telebirr_trade_no = telebirr_trade_no
        sub.activated_at = datetime.now(timezone.utc)

        # Pro monthly=30d, annual=365d; Enterprise monthly=30d, annual=365d
        is_annual = sub.amount_etb >= 10000
        sub.expires_at = datetime.now(timezone.utc) + timedelta(days=365 if is_annual else 30)

        user = await db.get(__import__("app.core.db.models", fromlist=["User"]).User, sub.user_id)
        if user:
            user.plan = sub.plan
            from app.core.email.sender import send_plan_activation_email
            await send_plan_activation_email(
                user.email, user.name, sub.plan,
                sub.expires_at.strftime("%Y-%m-%d"),
            )

    elif status_code in ("2", "FAIL", "TRADE_CLOSED"):
        sub.status = "failed"

    await db.commit()
    return {"result_code": "0", "result_msg": "success"}
