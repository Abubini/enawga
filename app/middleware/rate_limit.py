"""Redis sliding window rate limiting."""
import time
import uuid
from fastapi import HTTPException, Request
from app.core.redis_client import get_redis


async def check_rate_limit(key: str, limit: int, window_seconds: int) -> None:
    redis = await get_redis()
    now = time.time()
    pipe = redis.pipeline()
    pipe.zremrangebyscore(key, 0, now - window_seconds)
    pipe.zadd(key, {str(uuid.uuid4()): now})
    pipe.zcount(key, now - window_seconds, now)
    pipe.expire(key, window_seconds)
    results = await pipe.execute()
    count = results[2]
    if count > limit:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")


async def rate_limit_by_ip(request: Request, key_prefix: str, limit: int, window_seconds: int) -> None:
    ip = request.client.host if request.client else "unknown"
    key = f"ratelimit:{key_prefix}:{ip}"
    await check_rate_limit(key, limit, window_seconds)
