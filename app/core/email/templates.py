from app.config import settings
from html import escape

def _base(title: str, body: str) -> str:
    return f"""
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>{settings.APP_NAME}</title></head>
<body style="font-family:sans-serif;max-width:600px;margin:0 auto;padding:20px;color:#333;">
  <div style="background:#4F46E5;padding:20px;border-radius:8px 8px 0 0;">
    <h1 style="color:white;margin:0;font-size:20px;">RAG Support Platform</h1>
  </div>
  <div style="background:#f9f9f9;padding:30px;border-radius:0 0 8px 8px;border:1px solid #eee;">
    {body}
  </div>
  <p style="color:#999;font-size:12px;text-align:center;margin-top:20px;">
    {settings.APP_NAME} · {settings.COMPANY_LOCATION}
  </p>
</body>
</html>
"""


def verification_email_html(name: str, otp: str) -> str:
    body = f"""
    <h2>Hi {name},</h2>
    <p>Your verification code is:</p>
    <div style="background:#4F46E5;color:white;font-size:32px;font-weight:bold;
                text-align:center;padding:20px;border-radius:8px;letter-spacing:8px;">
      {otp}
    </div>
    <p style="color:#666;margin-top:20px;">This code expires in 24 hours. Do not share it with anyone.</p>
    """
    return _base("Verify your account", body)


def password_reset_email_html(name: str, reset_url: str) -> str:
    body = f"""
    <h2>Hi {name},</h2>
    <p>You requested a password reset. Click the button below to set a new password.</p>
    <a href="{reset_url}" style="display:inline-block;background:#4F46E5;color:white;
       padding:12px 24px;border-radius:6px;text-decoration:none;font-weight:bold;">
      Reset Password
    </a>
    <p style="color:#666;margin-top:20px;">This link expires in 1 hour. If you did not request this, ignore this email.</p>
    """
    return _base("Reset your password", body)


def plan_activation_email_html(name: str, plan: str, expires_at: str) -> str:
    body = f"""
    <h2>Hi {name},</h2>
    <p>Your <strong>{plan.title()} plan</strong> is now active!</p>
    <p>Your subscription is valid until <strong>{expires_at}</strong>.</p>
    <p>You now have access to all {plan.title()} features. Log in to get started.</p>
    """
    return _base(f"{plan.title()} Plan Activated", body)


def renewal_reminder_email_html(name: str, plan: str, when: str, cancelled: bool = False) -> str:
    if cancelled:
        action, note = "Resume plan", "You cancelled this plan, so your account moves to Free when it ends."
    else:
        action = "Renew now"
        note = (f"If you don't renew, your account moves to the Free plan "
                f"{settings.BILLING_GRACE_DAYS} days after the end date.")
    body = f"""
    <h2>Hi {escape(name)},</h2>
    <p>Your <strong>{plan.title()} plan</strong> ends in <strong>{when}</strong>.</p>
    <a href="{settings.FRONTEND_URL}/app/billing" style="display:inline-block;background:#4F46E5;
       color:white;padding:12px 24px;border-radius:6px;text-decoration:none;font-weight:bold;">
      {action}
    </a>
    <p style="color:#666;margin-top:20px;">{note}</p>
    """
    return _base("Subscription reminder", body)


def code_change_notification_html(
    name: str, repo: str, commit_msg: str, files: list[str], suggested_doc: str
) -> str:
    files_html = "".join(f"<li><code>{f}</code></li>" for f in files[:10])
    body = f"""
    <h2>Hi {name},</h2>
    <p>Source code was changed in <strong>{repo}</strong> — your documentation may need updating.</p>
    <p><strong>Commit:</strong> {commit_msg}</p>
    <p><strong>Changed files:</strong></p>
    <ul>{files_html}</ul>
    <p><strong>Suggested doc to update:</strong> <code>{suggested_doc}</code></p>
    """
    return _base(f"[{repo}] Docs may need updating", body)

def usage_alert_email_html(name: str, title: str, text: str) -> str:
    body = f"""
    <h2>Hi {escape(name)},</h2>
    <p>{text}</p>
    <p><a href="{settings.FRONTEND_URL}/app/billing">View plans</a></p>
    """
    return _base(title, body)
