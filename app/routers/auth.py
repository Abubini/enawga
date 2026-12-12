"""Authentication router: register, verify, login, OAuth, password reset, refresh, logout."""
import hashlib
import secrets
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.db.database import get_db
from app.core.db.models import User
from app.core.db.schemas import (
    RegisterRequest, VerifyEmailRequest, LoginRequest,
    ForgotPasswordRequest, ResetPasswordRequest, ChangePasswordRequest,
    TokenResponse, UserResponse,
)
from app.core.auth.jwt import create_access_token, create_refresh_token, decode_refresh_token
from app.core.auth.password import hash_password, verify_password
from app.core.auth.dependencies import get_current_active_user
from app.core.auth.oauth import get_google_client, fetch_google_user
from app.core.email.sender import send_verification_email, send_password_reset_email
from app.core.redis_client import get_redis
from app.middleware.rate_limit import rate_limit_by_ip
from app.config import settings, rate_limit

router = APIRouter()

REFRESH_TTL_SECONDS = settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400

def _set_refresh_cookie(response: Response, token: str):
    response.set_cookie(
        key="refresh_token",
        value=token,
        httponly=True,
        secure=settings.APP_ENV == "production",
        samesite=settings.COOKIE_SAMESITE,
        max_age=REFRESH_TTL_SECONDS,
        path="/auth/refresh",
    )


# ── Register ───────────────────────────────────────────────────────────────────

@router.post("/register", status_code=201)
async def register(body: RegisterRequest, request: Request, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "register", **rate_limit("register"))

    email = body.email.lower().strip()
    existing = await db.scalar(select(User).where(User.email == email))
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        id=str(uuid.uuid4()),
        email=email,
        password_hash=hash_password(body.password),
        name=body.name,
        is_verified=False,
        plan="free",
    )
    db.add(user)
    await db.flush()

    # Generate OTP and store in Redis
    otp = str(secrets.randbelow(900000) + 100000)  # 6-digit
    redis = await get_redis()
    await redis.set(f"verify:{user.id}", otp, ex=settings.EMAIL_VERIFY_TTL_SECONDS)

    await send_verification_email(email, body.name, otp)

    return {"user_id": user.id, "email": email, "message": "Verification email sent"}


@router.post("/verify-email")
async def verify_email(body: VerifyEmailRequest, response: Response, db: AsyncSession = Depends(get_db)):
    redis = await get_redis()
    stored_otp = await redis.get(f"verify:{body.user_id}")
    if not stored_otp or stored_otp != body.otp:
        raise HTTPException(status_code=400, detail="Invalid or expired OTP")

    user = await db.get(User, body.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.is_verified = True
    await redis.delete(f"verify:{body.user_id}")

    access = create_access_token(user.id, user.email, user.plan, True)
    refresh = create_refresh_token(user.id)
    refresh_hash = hashlib.sha256(refresh.encode()).hexdigest()
    await redis.set(f"refresh:{user.id}", refresh_hash, ex=REFRESH_TTL_SECONDS)

    _set_refresh_cookie(response, refresh)
    return TokenResponse(access_token=access, user=UserResponse.model_validate(user))


@router.post("/resend-verify")
async def resend_verify(request: Request, user_id: str, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "resend_verify", **rate_limit("resend_verify"))
    user = await db.get(User, user_id)
    if not user or user.is_verified:
        return {"message": "If the account exists and is unverified, an email was sent"}
    otp = str(secrets.randbelow(900000) + 100000)
    redis = await get_redis()
    await redis.set(f"verify:{user.id}", otp, ex=settings.EMAIL_VERIFY_TTL_SECONDS)
    await send_verification_email(user.email, user.name, otp)
    return {"message": "Verification email resent"}


# ── Login ──────────────────────────────────────────────────────────────────────

@router.post("/login")
async def login(body: LoginRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "login", **rate_limit("login"))

    email = body.email.lower().strip()
    user = await db.scalar(select(User).where(User.email == email))
    if not user or not user.password_hash:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not user.is_verified:
        raise HTTPException(status_code=401, detail="Email not verified")
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    access = create_access_token(user.id, user.email, user.plan, user.is_verified)
    refresh = create_refresh_token(user.id)
    refresh_hash = hashlib.sha256(refresh.encode()).hexdigest()
    redis = await get_redis()
    await redis.set(f"refresh:{user.id}", refresh_hash, ex=REFRESH_TTL_SECONDS)

    _set_refresh_cookie(response, refresh)
    return TokenResponse(access_token=access, user=UserResponse.model_validate(user))


@router.post("/refresh")
async def refresh_token(request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="No refresh token")

    payload = decode_refresh_token(token)
    user_id = payload["sub"]

    redis = await get_redis()
    stored_hash = await redis.get(f"refresh:{user_id}")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    if not stored_hash or stored_hash != token_hash:
        raise HTTPException(status_code=401, detail="Invalid refresh token")

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    new_access = create_access_token(user.id, user.email, user.plan, user.is_verified)
    new_refresh = create_refresh_token(user.id)
    new_hash = hashlib.sha256(new_refresh.encode()).hexdigest()
    await redis.set(f"refresh:{user.id}", new_hash, ex=REFRESH_TTL_SECONDS)
    _set_refresh_cookie(response, new_refresh)

    return {"access_token": new_access, "token_type": "bearer"}


@router.post("/logout")
async def logout(response: Response, user: User = Depends(get_current_active_user)):
    redis = await get_redis()
    await redis.delete(f"refresh:{user.id}")
    response.delete_cookie("refresh_token")
    return {"message": "Logged out"}


# ── Password Reset ────────────────────────────────────────────────────────────

@router.post("/forgot-password")
async def forgot_password(body: ForgotPasswordRequest, request: Request, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, f"forgot:{body.email}", **rate_limit("forgot_password"))
    # Always return 200 to prevent email enumeration
    user = await db.scalar(select(User).where(User.email == body.email.lower()))
    if user and user.is_verified:
        raw_token = secrets.token_hex(32)
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        redis = await get_redis()
        await redis.set(f"reset:{token_hash}", user.id, ex=settings.PASSWORD_RESET_TTL_SECONDS)
        reset_url = f"{settings.FRONTEND_URL}/reset-password?token={raw_token}"
        await send_password_reset_email(user.email, user.name, reset_url)
    return {"message": "If the email is registered, a reset link has been sent"}


@router.post("/reset-password")
async def reset_password(body: ResetPasswordRequest, db: AsyncSession = Depends(get_db)):
    token_hash = hashlib.sha256(body.token.encode()).hexdigest()
    redis = await get_redis()
    user_id = await redis.get(f"reset:{token_hash}")
    if not user_id:
        raise HTTPException(status_code=400, detail="Invalid or expired reset token")

    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.password_hash = hash_password(body.new_password)
    await redis.delete(f"reset:{token_hash}")
    await redis.delete(f"refresh:{user.id}")  # Invalidate all sessions
    return {"message": "Password reset successful. Please log in with your new password."}


@router.post("/change-password")
async def change_password(body: ChangePasswordRequest, user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    if not user.password_hash or not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    return {"message": "Password changed successfully"}


# ── Google OAuth ───────────────────────────────────────────────────────────────

@router.get("/google/login")
async def google_login():
    redis = await get_redis()
    state = secrets.token_hex(16)
    await redis.set(f"oauth_state:{state}", "pending", ex=settings.OAUTH_STATE_TTL_SECONDS)
    g_client = get_google_client()
    url, _ = g_client.create_authorization_url(
        settings.GOOGLE_AUTH_URL,
        state=state,
        scope="openid email profile",
    )
    return RedirectResponse(url)


@router.get("/google/callback")
async def google_callback(code: str, state: str, response: Response, db: AsyncSession = Depends(get_db)):
    redis = await get_redis()
    stored = await redis.get(f"oauth_state:{state}")
    if not stored:
        raise HTTPException(status_code=400, detail="Invalid OAuth state")
    await redis.delete(f"oauth_state:{state}")

    g_client = get_google_client()
    token = await g_client.fetch_token(
        settings.GOOGLE_TOKEN_URL,
        code=code,
    )
    profile = await fetch_google_user(token["access_token"])

    email = profile["email"].lower()
    google_id = profile["id"]

    user = await db.scalar(select(User).where(User.email == email))
    if not user:
        user = User(
            id=str(uuid.uuid4()),
            email=email,
            name=profile.get("name", email),
            avatar_url=profile.get("picture"),
            is_verified=True,
            plan="free",
            oauth_provider="google",
            oauth_provider_id=google_id,
        )
        db.add(user)
        await db.flush()
    else:
        user.oauth_provider = "google"
        user.oauth_provider_id = google_id
        user.is_verified = True

    access = create_access_token(user.id, user.email, user.plan, True)
    refresh = create_refresh_token(user.id)
    refresh_hash = hashlib.sha256(refresh.encode()).hexdigest()
    await redis.set(f"refresh:{user.id}", refresh_hash, ex=REFRESH_TTL_SECONDS)
    _set_refresh_cookie(response, refresh)

    return RedirectResponse(f"{settings.FRONTEND_URL}/auth/callback#token={access}")
