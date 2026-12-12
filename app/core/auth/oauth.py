from authlib.integrations.httpx_client import AsyncOAuth2Client
from app.config import settings

GOOGLE_CONF_URL = settings.GOOGLE_CONF_URL
GOOGLE_USERINFO_URL = settings.GOOGLE_USERINFO_URL


def get_google_client() -> AsyncOAuth2Client:
    return AsyncOAuth2Client(
        client_id=settings.GOOGLE_CLIENT_ID,
        client_secret=settings.GOOGLE_CLIENT_SECRET,
        redirect_uri=f"{settings.FRONTEND_URL}/auth/google/callback",
    )


async def fetch_google_user(access_token: str) -> dict:
    import httpx
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        resp.raise_for_status()
        return resp.json()
