"""Shared analytics helpers: per-project token usage and frequently-asked-question detection + CSV export."""
import csv
import io
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, case, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.core.db.models import ChatLog
from app.core.rag.cache import normalize_question
from app.core.rag.reranker import CONFIDENCE_THRESHOLD

from app.core.rag.markers import is_unanswered, clean_answer
from app.core.rag.smalltalk import classify_smalltalk

FAQ_MIN_ALLOWED = 10        # a question must be asked at least this often to ever count as "frequently asked"
FAQ_DEFAULT_MIN = 25        # default: it has to be asked a LOT, not just a few times
FAQ_DEFAULT_DAYS = 90
FAQ_MAX_ROWS = 100_000      # safety cap on how many conversations are scanned


LANGUAGE_NAMES = {
    "en": "English", "am": "Amharic", "om": "Oromo", "ti": "Tigrinya", "so": "Somali", "sw": "Swahili", "ar": "Arabic",
    "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
    "zh": "Chinese", "hi": "Hindi", "tr": "Turkish", "ja": "Japanese", "ko": "Korean", "nl": "Dutch",
}


def language_name(code: str | None) -> str:
    if not code or code == "unknown":
        return "Unknown"
    return LANGUAGE_NAMES.get(code.lower(), code.upper())


def snippet(text: str | None, size: int = 160) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= size else text[: size - 1] + "…"


async def usage_totals(db: AsyncSession, namespaces: list[str], now: datetime | None = None) -> dict[str, dict]:
    """Tokens and conversations per project (keyed by namespace): this month, last 30 days and all time."""
    if not namespaces:
        return {}
    now = now or datetime.now(timezone.utc)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    last_30 = now - timedelta(days=30)
    A = ChatLog
    tokens = func.coalesce(A.tokens_used, 0)

    def total(column_filter=None, count=False):
        value = 1 if count else tokens
        if column_filter is None:
            return func.coalesce(func.sum(value), 0)
        return func.coalesce(func.sum(case((column_filter, value), else_=0)), 0)

    rows = (await db.execute(
        select(
            A.namespace_id,
            total(A.created_at >= month_start), total(A.created_at >= month_start, count=True),
            total(A.created_at >= last_30), total(A.created_at >= last_30, count=True),
            total(), total(count=True),
            func.max(A.created_at),
        ).where(A.namespace_id.in_(namespaces), A.role == "assistant").group_by(A.namespace_id)
    )).all()
    return {
        ns: {
            "tokens_month": int(tm), "conversations_month": int(qm),
            "tokens_30d": int(t30), "conversations_30d": int(q30),
            "tokens_total": int(tt), "conversations_total": int(qt),
            "last_activity": last,
        }
        for ns, tm, qm, t30, q30, tt, qt, last in rows
    }


async def load_faq(
    db: AsyncSession, namespaces: list[str], names: dict[str, str], days: int = FAQ_DEFAULT_DAYS,
    min_count: int = FAQ_DEFAULT_MIN,
) -> list[dict]:
    """
    Questions asked at least `min_count` times in the last `days` days, most asked first.
    Spelling-insensitive for case, punctuation and extra spaces ("How do I install?" == "how do i install").
    Small talk (hello / thanks) is excluded: only questions that went through document search count.
    """
    if not namespaces:
        return []
    since = datetime.now(timezone.utc) - timedelta(days=days)
    A, U = ChatLog, aliased(ChatLog)
    pair = and_(U.session_id == A.session_id, U.created_at == A.created_at, U.role == "user", U.namespace_id == A.namespace_id)
    rows = (await db.execute(
        select(U.content, A.content, A.created_at, A.session_id, A.retrieval_score, A.namespace_id, A.detected_language)
        .select_from(A).join(U, pair)
        .where(A.namespace_id.in_(namespaces), A.role == "assistant", A.retrieval_score.is_not(None), A.created_at >= since)
        .order_by(A.created_at.desc()).limit(FAQ_MAX_ROWS)
    )).all()

    groups: dict[tuple[str, str], dict] = {}
    for question, answer, when, session, score, ns, lang in rows:   # newest first, so the first row seen is the latest wording
        key = (ns, normalize_question(question))
        if not key[1] or classify_smalltalk(question):   # greetings that slipped through search are not FAQs
            continue
        g = groups.get(key)
        if g is None:
            g = groups[key] = {
                "question": question.strip(), "answer": answer, "namespace": ns, "count": 0,
                "sessions": set(), "first": when, "last": when, "scores": [], "unanswered": 0, "language": lang,
            }
        g["count"] += 1
        g["unanswered"] += 1 if is_unanswered(answer) else 0
        g["sessions"].add(session)
        g["scores"].append(score)
        g["first"] = min(g["first"], when)
        g["last"] = max(g["last"], when)

    items = []
    for g in groups.values():
        if g["count"] < min_count:
            continue
        items.append({
            "question": g["question"],
            "project": names.get(g["namespace"], ""),
            "times_asked": g["count"],
            "unique_visitors": len(g["sessions"]),
            "first_asked": g["first"],
            "last_asked": g["last"],
            "avg_match_pct": round(100 * sum(g["scores"]) / len(g["scores"])),
            "answered_pct": round(100 * (g["count"] - g["unanswered"]) / g["count"]),
            "language": g["language"] or "unknown",
            "latest_answer": snippet(clean_answer(g["answer"]), 400),
        })
    items.sort(key=lambda i: (-i["times_asked"], i["question"].lower()))
    return items


def _safe_cell(value) -> str:
    """Stop spreadsheet formula injection: a question like '=HYPERLINK(...)' must stay plain text in Excel/Sheets."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def faq_to_csv(items: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([
        "Question", "Language", "Project", "Times asked", "Unique visitors", "First asked (UTC)", "Last asked (UTC)",
        "Avg match quality (%)", "Answered (%)", "Latest answer",
    ])
    for i in items:
        writer.writerow([
            _safe_cell(i["question"]), language_name(i["language"]), _safe_cell(i["project"]), i["times_asked"],
            i["unique_visitors"], i["first_asked"].strftime("%Y-%m-%d %H:%M"), i["last_asked"].strftime("%Y-%m-%d %H:%M"),
            i["avg_match_pct"], i["answered_pct"], _safe_cell(i["latest_answer"]),
        ])
    return out.getvalue()