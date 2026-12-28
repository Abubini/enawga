from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import Optional, List, Literal
from datetime import datetime
import re

from app.core.github_url import parse_repo_url


# ── Auth ──────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=1, max_length=100)


class VerifyEmailRequest(BaseModel):
    otp: str = Field(min_length=6, max_length=6)
    user_id: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(min_length=8, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserResponse"


class UserResponse(BaseModel):
    id: str
    email: str
    name: str
    avatar_url: Optional[str]
    plan: str
    is_verified: bool
    created_at: datetime
    has_password: bool

    class Config:
        from_attributes = True

class DeleteAccountRequest(BaseModel):
    confirm_email: str
    code: str = Field(min_length=6, max_length=6)
    password: Optional[str] = Field(default=None, max_length=128)


# ── Billing ───────────────────────────────────────────────────────────────────

class CreatePaymentRequest(BaseModel):
    plan: str = Field(pattern="^(pro|enterprise)$")
    billing_cycle: str = Field(default="monthly", pattern="^(monthly|annual)$")


class PaymentResponse(BaseModel):
    to_pay_url: str
    out_trade_no: str


class SubscriptionResponse(BaseModel):
    id: str
    plan: str
    amount_etb: float
    status: str
    cancel_at_period_end: bool
    activated_at: Optional[datetime]
    expires_at: Optional[datetime]
    created_at: datetime
    billing_cycle: str
    starts_at: Optional[datetime]
    source: str

    class Config:
        from_attributes = True

class CurrentSubscriptionResponse(SubscriptionResponse):
    days_left: int
    in_grace: bool
    grace_ends_at: datetime
    can_renew: bool
    renewable_from: datetime
    scheduled: Optional[SubscriptionResponse] = None
    paused_plan: Optional[str] = None
    paused_days: int = 0
    paused_cancelled: bool = False

class ResourceSelection(BaseModel):
    """Project ids that should be live, per kind."""
    github: List[str] = []
    hosted: List[str] = []
    api: List[str] = []

class SubscribeResponse(BaseModel):
    outcome: str
    message: str
    subscription: SubscriptionResponse


# ── Projects / Documents ──────────────────────────────────────────────────────

class ProjectResponse(BaseModel):
    id: str
    name: str
    type: str
    namespace_id: str
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_size: int
    mime_type: str
    chunk_count: Optional[int]
    status: str
    error_message: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class IngestionStatusResponse(BaseModel):
    document_id: str
    status: str
    stage: Optional[str] = None
    progress_pct: Optional[int] = None


# ── Instant Chat ──────────────────────────────────────────────────────────────

class InstantSessionResponse(BaseModel):
    session_id: str
    status: str


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class InstantChatRequest(BaseModel):
    session_id: str
    message: str
    history: List[ChatMessage] = []


# ── Hosted Bot ────────────────────────────────────────────────────────────────

class CreateBotRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    welcome_message: str = Field(default="Hi! How can I help you?")
    theme_color: str = Field(default="#4F46E5", pattern="^#[0-9A-Fa-f]{6}$")
    github_repo_id: Optional[str] = None  # publish a connected GitHub repo instead of creating an upload-based bot


class UpdateBotSettingsRequest(BaseModel):
    name: Optional[str] = None
    welcome_message: Optional[str] = None
    theme_color: Optional[str] = Field(default=None, pattern="^#[0-9A-Fa-f]{6}$")
    logo_url: Optional[str] = None
    password: Optional[str] = None  # set to "" to remove password


class BotResponse(BaseModel):
    id: str
    slug: str
    public_url: str
    name: str
    welcome_message: str
    theme_color: str
    logo_url: Optional[str]
    is_active: bool
    has_password: bool = False 
    created_at: datetime

    class Config:
        from_attributes = True


class PublicChatRequest(BaseModel):
    message: str
    session_id: str
    history: List[ChatMessage] = []


class VerifyBotPasswordRequest(BaseModel):
    password: str


# ── API Service ───────────────────────────────────────────────────────────────

class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: Optional[str] = None
    github_repo_id: Optional[str] = None  # enable the API on a connected GitHub repo instead of creating a new project


class APIProjectResponse(BaseModel):
    id: str
    name: str
    namespace_id: str
    status: str
    created_at: datetime
    api_key: Optional[str] = None  # Only returned on creation

    class Config:
        from_attributes = True


class CreateAPIKeyRequest(BaseModel):
    label: str = Field(min_length=1, max_length=100)


class APIKeyResponse(BaseModel):
    id: str
    key_prefix: str
    label: str
    is_public: bool
    last_used_at: Optional[datetime]
    created_at: datetime
    key: Optional[str] = None  # Only on creation

    class Config:
        from_attributes = True


class DeveloperChatRequest(BaseModel):
    message: str
    session_id: str
    history: List[ChatMessage] = []


# ── GitHub ────────────────────────────────────────────────────────────────────

class ConnectRepoRequest(BaseModel):
    repo_url: str
    github_token: str
    tracking_mode: str = Field(default="webhook", pattern="^(webhook|polling)$")
    notification_webhook_url: Optional[str] = None

    @field_validator("repo_url")
    @classmethod
    def validate_repo_url(cls, v: str) -> str:
        parsed = parse_repo_url(v)
        if not parsed:
            raise ValueError("That doesn't look like a GitHub repository. Use a link like https://github.com/owner/repo")
        return f"https://github.com/{parsed[0]}/{parsed[1]}"


class GitHubRepoResponse(BaseModel):
    id: str
    repo_url: str
    owner: str
    repo_name: str
    tracking_mode: str
    last_commit_sha: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class UpdateRepoSettingsRequest(BaseModel):
    poll_interval: Optional[int] = Field(default=None, ge=300, le=86400)
    notification_webhook_url: Optional[str] = None


# ── Usage ─────────────────────────────────────────────────────────────────────

class UsageResponse(BaseModel):
    year_month: str
    total_tokens: int
    total_queries: int
    token_limit: int
    tokens_remaining: int


# ── Notifications ─────────────────────────────────────────────────────────────

class NotificationResponse(BaseModel):
    id: str
    type: str
    title: str
    body: str
    metadata: dict = Field(validation_alias="notification_metadata")
    is_read: bool
    created_at: datetime

    class Config:
        from_attributes = True

class GrantPlanRequest(BaseModel):
    plan: Literal["pro", "enterprise"]
    months: Literal[1, 3, 6, 12]
    reason: Optional[str] = Field(default=None, max_length=500)


class RevokeGrantRequest(BaseModel):
    reason: str = Field(min_length=5, max_length=500)