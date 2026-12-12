import uuid
import hashlib
import json
import base64
from datetime import datetime, timezone
from fastapi import HTTPException

from app.config import settings

try:
    from Crypto.PublicKey import RSA
    from Crypto.Cipher import PKCS1_v1_5
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False

PLAN_PRICES = settings.PLAN_PRICES


def build_signature(params: dict, app_key: str) -> str:
    """Build SHA-256 signature: sort params alphabetically, append &key={appKey}, SHA-256."""
    sorted_params = sorted((k, v) for k, v in params.items() if k != "sign")
    query = "&".join(f"{k}={v}" for k, v in sorted_params)
    query += f"&key={app_key}"
    return hashlib.sha256(query.encode("utf-8")).hexdigest().upper()


def rsa_encrypt(data: dict, public_key_pem: str) -> str:
    """RSA-2048 encrypt the payload with chunking (245 bytes max per chunk)."""
    if not CRYPTO_AVAILABLE:
        raise RuntimeError("pycryptodome not installed — cannot encrypt Telebirr payload")
    key = RSA.import_key(public_key_pem)
    cipher = PKCS1_v1_5.new(key)
    payload = json.dumps(data).encode("utf-8")
    chunk_size = 245
    encrypted_chunks = []
    for i in range(0, len(payload), chunk_size):
        chunk = payload[i: i + chunk_size]
        encrypted_chunks.append(cipher.encrypt(chunk))
    return base64.b64encode(b"".join(encrypted_chunks)).decode()


class TelebirrClient:
    def __init__(self):
        self.app_id = settings.TELEBIRR_APP_ID
        self.app_key = settings.TELEBIRR_APP_KEY
        self.public_key = settings.TELEBIRR_PUBLIC_KEY
        self.short_code = settings.TELEBIRR_SHORT_CODE
        self.notify_url = settings.TELEBIRR_NOTIFY_URL
        self.receive_name = settings.TELEBIRR_RECEIVE_NAME

    async def create_payment(self, plan: str, billing_cycle: str, user_id: str) -> dict:
        """Initiate a Telebirr payment. Returns {to_pay_url, out_trade_no}."""
        plan_key = f"{plan}_{billing_cycle}"
        if plan_key not in PLAN_PRICES:
            raise HTTPException(status_code=400, detail=f"Unknown plan/cycle combination: {plan_key}")

        amount = PLAN_PRICES[plan_key]
        out_trade_no = uuid.uuid4().hex
        nonce = uuid.uuid4().hex
        timestamp = str(int(datetime.now(timezone.utc).timestamp() * 1000))
        return_url = f"{settings.FRONTEND_URL}/billing/success"

        params = {
            "appId": self.app_id,
            "appKey": self.app_key,
            "shortCode": self.short_code,
            "nonce": nonce,
            "timestamp": timestamp,
            "outTradeNo": out_trade_no,
            "totalAmount": amount,
            "subject": f"RAG Platform {plan.title()} Plan - {billing_cycle.title()}",
            "timeoutExpress": "30",
            "notifyUrl": self.notify_url,
            "returnUrl": return_url,
            "receiveName": self.receive_name,
        }

        sign = build_signature(params, self.app_key)
        params["sign"] = sign

        # Try using the telebirr library first, fall back to manual
        try:
            from telebirr import Telebirr
            t = Telebirr(
                app_id=self.app_id,
                app_key=self.app_key,
                public_key=self.public_key,
                notify_url=self.notify_url,
                receive_name=self.receive_name,
                return_url=return_url,
                short_code=self.short_code,
                subject=params["subject"],
                timeout_express="30",
                total_amount=amount,
                nonce=nonce,
                out_trade_no=out_trade_no,
            )
            response = t.send_request()
        except Exception:
            # Manual RSA encrypt + POST
            ussd_detail = rsa_encrypt(params, self.public_key)
            import httpx
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    settings.TELEBIRR_PAY_URL,
                    json={"appId": self.app_id, "ussd_detail": ussd_detail},
                    timeout=settings.TELEBIRR_TIMEOUT_SECONDS,
                )
            response = resp.json()

        if response.get("code") != "0":
            raise HTTPException(
                status_code=502,
                detail=f"Telebirr error: {response.get('msg', 'Unknown error')}",
            )

        return {
            "to_pay_url": response["data"]["toPayUrl"],
            "out_trade_no": out_trade_no,
        }


telebirr_client = TelebirrClient()
