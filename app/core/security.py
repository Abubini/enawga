"""Login sessions (one per device) and short e-mailed codes. Everything lives in Redis."""
import hashlib
import secrets

from fastapi import HTTPException, Response

from app.config import settings
from app.core.auth.jwt import create_access_token, create_refresh_token, decode_refresh_token
from app.core.db.models import User
from app.core.redis_client import get_redis

REFRESH_TTL = settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400
MAX_CODE_ATTEMPTS = 5


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


async def start_session(user: User, response: Response) -> str:
    """Create a session for this device and return its access token."""
    token = create_refresh_token(user.id)
    redis = await get_redis()
    await redis.set(f"refresh:{user.id}:{decode_refresh_token(token)['jti']}", _digest(token), ex=REFRESH_TTL)
    response.set_cookie(
        key="refresh_token", value=token, httponly=True, path="/auth", max_age=REFRESH_TTL,
        secure=settings.APP_ENV == "production", samesite=settings.COOKIE_SAMESITE,
    )
    return create_access_token(user.id, user.email, user.plan, user.is_verified)


async def check_session(token: str) -> tuple[str, str]:
    """Return (user_id, redis_key) of a valid refresh token."""
    payload = decode_refresh_token(token)
    key = f"refresh:{payload['sub']}:{payload.get('jti')}"
    if await (await get_redis()).get(key) != _digest(token):
        raise HTTPException(401, "Session expired. Please log in again.")
    return payload["sub"], key


async def revoke_sessions(user_id: str) -> None:
    """Sign the user out on every device."""
    redis = await get_redis()
    async for key in redis.scan_iter(match=f"refresh:{user_id}:*"):
        await redis.delete(key)


async def issue_code(key: str, ttl: int) -> str:
    code = str(secrets.randbelow(900000) + 100000)
    redis = await get_redis()
    await redis.set(f"code:{key}", code, ex=ttl)
    await redis.delete(f"tries:{key}")
    return code


async def check_code(key: str, code: str) -> None:
    """A code is single-use and dies after too many wrong guesses."""
    redis = await get_redis()
    stored = await redis.get(f"code:{key}")
    if stored:
        tries = await redis.incr(f"tries:{key}")
        await redis.expire(f"tries:{key}", 3600)
        if tries > MAX_CODE_ATTEMPTS:
            await redis.delete(f"code:{key}")
            raise HTTPException(429, "Too many wrong attempts. Request a new code.")
    if not stored or not secrets.compare_digest(stored.encode(), code.encode()):
        raise HTTPException(400, "Invalid or expired code")
    await redis.delete(f"code:{key}", f"tries:{key}")