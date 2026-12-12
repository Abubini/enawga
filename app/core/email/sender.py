import resend
from app.config import settings

resend.api_key = settings.RESEND_API_KEY


async def send_email(to: str, subject: str, html: str) -> None:
    import asyncio

    def _send():
        resend.Emails.send({
            "from": settings.EMAIL_FROM,
            "to": [to],
            "subject": subject,
            "html": html,
        })

    await asyncio.to_thread(_send)


async def send_verification_email(to: str, name: str, otp: str) -> None:
    from app.core.email.templates import verification_email_html
    await send_email(
        to=to,
        subject=f"Verify your {settings.APP_NAME} account",
        html=verification_email_html(name, otp),
    )


async def send_password_reset_email(to: str, name: str, reset_url: str) -> None:
    from app.core.email.templates import password_reset_email_html
    await send_email(
        to=to,
        subject=f"Reset your {settings.APP_NAME} password",
        html=password_reset_email_html(name, reset_url),
    )


async def send_plan_activation_email(to: str, name: str, plan: str, expires_at: str) -> None:
    from app.core.email.templates import plan_activation_email_html
    await send_email(
        to=to,
        subject=f"Your {plan.title()} plan is now active",
        html=plan_activation_email_html(name, plan, expires_at),
    )


async def send_renewal_reminder_email(to: str, name: str, plan: str, days_until_expiry: int) -> None:
    from app.core.email.templates import renewal_reminder_email_html
    await send_email(
        to=to,
        subject=f"Your {plan.title()} subscription renews in {days_until_expiry} days",
        html=renewal_reminder_email_html(name, plan, days_until_expiry),
    )


async def send_code_change_notification_email(
    to: str,
    name: str,
    repo_name: str,
    commit_message: str,
    changed_files: list[str],
    suggested_doc: str,
) -> None:
    from app.core.email.templates import code_change_notification_html
    await send_email(
        to=to,
        subject=f"[{repo_name}] Code changed — docs may need updating",
        html=code_change_notification_html(name, repo_name, commit_message, changed_files, suggested_doc),
    )
