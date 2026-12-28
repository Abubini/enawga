"""Authentication: register, verify, login, sessions, password, Google OAuth."""
import hashlib
import secrets
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings, rate_limit
from app.core.account import create_reset_link
from app.core.auth.dependencies import get_current_active_user
from app.core.auth.jwt import decode_refresh_token
from app.core.auth.oauth import get_google_client, fetch_google_user
from app.core.auth.password import hash_password, verify_password
from app.core.db.database import get_db
from app.core.db.models import User
from app.core.db.schemas import (
    RegisterRequest, VerifyEmailRequest, LoginRequest, ForgotPasswordRequest,
    ResetPasswordRequest, ChangePasswordRequest, TokenResponse, UserResponse,
)
from app.core.email.sender import send_verification_email, send_password_reset_email
from app.core.redis_client import get_redis
from app.core.security import check_code, check_session, issue_code, revoke_sessions, start_session
from app.middleware.rate_limit import rate_limit_by_ip

router = APIRouter()
SUSPENDED = "Your account is suspended. Contact support."


async def _find(db: AsyncSession, email: str) -> User | None:
    return await db.scalar(select(User).where(User.email == email.lower().strip()))


async def _send_verification(user: User) -> None:
    code = await issue_code(f"verify:{user.id}", settings.EMAIL_VERIFY_TTL_SECONDS)
    await send_verification_email(user.email, user.name, code)


async def _signed_in(user: User, response: Response) -> TokenResponse:
    access = await start_session(user, response)
    return TokenResponse(access_token=access, user=UserResponse.model_validate(user))


@router.post("/register", status_code=201)
async def register(body: RegisterRequest, request: Request, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "register", **rate_limit("register"))
    email = body.email.lower().strip()
    user = await _find(db, email)
    if user and (user.is_verified or user.suspended_at or user.purge_requested_at):
        raise HTTPException(409, "Email already registered")
    if user:  # never verified: start over instead of locking the address forever
        user.name, user.password_hash = body.name, hash_password(body.password)
    else:
        user = User(id=str(uuid.uuid4()), email=email, password_hash=hash_password(body.password),
                    name=body.name, is_verified=False, plan="free")
        db.add(user)
    await db.flush()
    await _send_verification(user)
    return {"user_id": user.id, "email": email, "message": "Verification email sent"}


@router.post("/verify-email")
async def verify_email(body: VerifyEmailRequest, response: Response, db: AsyncSession = Depends(get_db)):
    await check_code(f"verify:{body.user_id}", body.otp)
    user = await db.get(User, body.user_id)
    if not user or user.suspended_at or user.purge_requested_at:
        raise HTTPException(404, "User not found")
    user.is_verified = True
    return await _signed_in(user, response)


@router.post("/resend-verify")
async def resend_verify(request: Request, user_id: str, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "resend_verify", **rate_limit("resend_verify"))
    user = await db.get(User, user_id)
    if user and not user.is_verified and not user.suspended_at:
        await _send_verification(user)
    return {"message": "If the account exists and is unverified, an email was sent"}


@router.post("/login")
async def login(body: LoginRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, "login", **rate_limit("login"))
    user = await _find(db, body.email)
    # Password first, so account state is only revealed to someone who knows it
    if not user or user.purge_requested_at or not user.password_hash \
            or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid credentials")
    if user.suspended_at:
        raise HTTPException(403, SUSPENDED)
    if not user.is_verified:
        raise HTTPException(401, "Email not verified")
    if user.must_change_password:
        await send_password_reset_email(user.email, user.name, await create_reset_link(user.id))
        raise HTTPException(403, "For your security, set a new password. We've emailed you a link.")
    return await _signed_in(user, response)


@router.post("/refresh")
async def refresh_token(request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(401, "No refresh token")
    user_id, key = await check_session(token)
    user = await db.get(User, user_id)
    if not user or user.suspended_at or user.purge_requested_at:
        raise HTTPException(401, "Session expired. Please log in again.")
    await (await get_redis()).expire(key, 30)  # short overlap so two open tabs don't log each other out
    return {"access_token": await start_session(user, response), "token_type": "bearer"}


@router.post("/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get("refresh_token")
    if token:
        try:
            payload = decode_refresh_token(token)
            await (await get_redis()).delete(f"refresh:{payload['sub']}:{payload.get('jti')}")
        except HTTPException:
            pass
    response.delete_cookie("refresh_token", path="/auth")
    return {"message": "Logged out"}


@router.post("/logout-all")
async def logout_all(response: Response, user: User = Depends(get_current_active_user)):
    await revoke_sessions(user.id)
    response.delete_cookie("refresh_token", path="/auth")
    return {"message": "Signed out on all devices"}


@router.post("/forgot-password")
async def forgot_password(body: ForgotPasswordRequest, request: Request, db: AsyncSession = Depends(get_db)):
    await rate_limit_by_ip(request, f"forgot:{body.email}", **rate_limit("forgot_password"))
    user = await _find(db, body.email)
    if user and user.is_verified and not user.suspended_at and not user.purge_requested_at:
        await send_password_reset_email(user.email, user.name, await create_reset_link(user.id))
    return {"message": "If the email is registered, a reset link has been sent"}


@router.post("/reset-password")
async def reset_password(body: ResetPasswordRequest, db: AsyncSession = Depends(get_db)):
    key = f"reset:{hashlib.sha256(body.token.encode()).hexdigest()}"
    redis = await get_redis()
    user_id = await redis.get(key)
    user = await db.get(User, user_id) if user_id else None
    if not user or user.suspended_at or user.purge_requested_at:
        raise HTTPException(400, "Invalid or expired reset token")
    if user.password_hash and verify_password(body.new_password, user.password_hash):
        raise HTTPException(400, "Choose a password you haven't been using.")
    user.password_hash = hash_password(body.new_password)
    user.must_change_password = False
    await redis.delete(key)
    await revoke_sessions(user.id)
    return {"message": "Password reset successful. Please log in with your new password."}


@router.post("/change-password")
async def change_password(
    body: ChangePasswordRequest, request: Request, response: Response,
    user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db),
):
    await rate_limit_by_ip(request, "change_password", **rate_limit("login"))
    if not user.password_hash or not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    if body.new_password == body.current_password:
        raise HTTPException(400, "The new password must be different.")
    user.password_hash = hash_password(body.new_password)
    await revoke_sessions(user.id)  # other devices are signed out, this one stays
    return {"message": "Password changed", "access_token": await start_session(user, response)}


@router.get("/google/login")
async def google_login():
    state = secrets.token_hex(16)
    await (await get_redis()).set(f"oauth_state:{state}", "pending", ex=settings.OAUTH_STATE_TTL_SECONDS)
    url, _ = get_google_client().create_authorization_url(
        settings.GOOGLE_AUTH_URL, state=state, scope="openid email profile")
    return RedirectResponse(url)


@router.get("/google/callback")
async def google_callback(code: str, state: str, db: AsyncSession = Depends(get_db)):
    redis = await get_redis()
    if not await redis.delete(f"oauth_state:{state}"):
        raise HTTPException(400, "Invalid OAuth state")
    token = await get_google_client().fetch_token(settings.GOOGLE_TOKEN_URL, code=code)
    profile = await fetch_google_user(token["access_token"])
    email = profile["email"].lower()

    user = await _find(db, email)
    if user and (user.suspended_at or user.purge_requested_at):
        return RedirectResponse(f"{settings.FRONTEND_URL}/login?suspended=1")
    if not user:
        user = User(id=str(uuid.uuid4()), email=email, name=profile.get("name", email),
                    avatar_url=profile.get("picture"), is_verified=True, plan="free")
        db.add(user)
    elif not user.is_verified or user.must_change_password:
        # Drop a password that someone else may have set or know; "Forgot password" creates a new one
        user.password_hash, user.must_change_password = None, False
    user.oauth_provider, user.oauth_provider_id, user.is_verified = "google", profile["id"], True
    await db.flush()

    response = RedirectResponse(settings.FRONTEND_URL)
    access = await start_session(user, response)
    response.headers["location"] = f"{settings.FRONTEND_URL}/auth/callback#token={access}"
    return response