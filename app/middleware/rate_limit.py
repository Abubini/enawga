"""Redis sliding window rate limiting."""
import math
import time
import uuid
from fastapi import HTTPException, Request
from app.core.redis_client import get_redis
from app.config import settings


def get_client_ip(request: Request) -> str:
    """Real client IP. Only trusts proxy headers when TRUST_PROXY_HEADERS=true."""
    if settings.TRUST_PROXY_HEADERS:
        cf_ip = request.headers.get("cf-connecting-ip")
        if cf_ip:
            return cf_ip.strip()
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _human_wait(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


async def check_rate_limit(key: str, limit: int, window_seconds: int, what: str = "requests") -> None:
    redis = await get_redis()
    now = time.time()

    await redis.zremrangebyscore(key, 0, now - window_seconds)
    count = await redis.zcard(key)

    if count >= limit:
        # Rejected attempts are NOT recorded, so the wait never grows while the user retries.
        oldest = await redis.zrange(key, 0, 0, withscores=True)
        retry_after = window_seconds
        if oldest:
            retry_after = max(1, math.ceil(oldest[0][1] + window_seconds - now))
        raise HTTPException(
            status_code=429,
            detail=f"Too many {what}. Please try again in {_human_wait(retry_after)}.",
            headers={"Retry-After": str(retry_after)},
        )

    pipe = redis.pipeline()
    pipe.zadd(key, {str(uuid.uuid4()): now})
    pipe.expire(key, window_seconds)
    await pipe.execute()


async def rate_limit_by_ip(request: Request, key_prefix: str, limit: int, window_seconds: int) -> None:
    key = f"ratelimit:{key_prefix}:{get_client_ip(request)}"
    await check_rate_limit(key, limit, window_seconds)