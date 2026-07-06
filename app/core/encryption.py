"""Fernet symmetric encryption for sensitive DB fields (GitHub tokens, webhook secrets)."""
from cryptography.fernet import Fernet
from app.config import settings
import base64
import hashlib

_fernet: Fernet | None = None


def _get_fernet() -> Fernet:
    global _fernet
    if _fernet is None:
        key = settings.ENCRYPTION_KEY
        if not key:
            # Derive a stable key from SECRET_KEY for dev environments
            derived = hashlib.sha256(settings.SECRET_KEY.encode()).digest()
            key = base64.urlsafe_b64encode(derived).decode()
        _fernet = Fernet(key.encode() if isinstance(key, str) else key)
    return _fernet


def encrypt_value(plaintext: str) -> str:
    """Encrypt a string and return base64-encoded ciphertext."""
    return _get_fernet().encrypt(plaintext.encode()).decode()


def decrypt_value(ciphertext: str) -> str:
    """Decrypt a base64-encoded ciphertext string."""
    return _get_fernet().decrypt(ciphertext.encode()).decode()
