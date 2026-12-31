import os
import secrets
from decimal import Decimal, InvalidOperation

_PLACEHOLDER_MARKERS = (
    "change-me",
    "replace-with",
    "dev-secret",
    "dev-jwt",
    "static-salt",
)


def _is_weak_secret(value: str) -> bool:
    if not value or len(value) < 32:
        return True
    low = value.lower()
    return any(marker in low for marker in _PLACEHOLDER_MARKERS)


class Config:
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY") or secrets.token_hex(32)
    JWT_ACCESS_TOKEN_EXPIRES = 3600
    JWT_REFRESH_TOKEN_EXPIRES = 86400 * 7
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///master.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "data/datasets")
    MODEL_FOLDER = os.getenv("MODEL_FOLDER", "data/models")
    PLOT_FOLDER = os.getenv("PLOT_FOLDER", "data/plots")
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024
    CELERY_BROKER_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    CELERY_RESULT_BACKEND = CELERY_BROKER_URL
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI") or (
        os.getenv("REDIS_URL") if os.getenv("FLASK_ENV") == "production" and os.getenv("REDIS_URL") else "memory://"
    )
    WEB3_PROVIDER_URI = os.getenv("WEB3_PROVIDER_URI", "http://localhost:8545")
    CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS", "")
    CONTRACT_ABI_PATH = os.getenv("CONTRACT_ABI_PATH", "contracts/build/abi.json")
    SHIPMENT_REGISTRY_ADDRESS = os.getenv("SHIPMENT_REGISTRY_ADDRESS", "")
    SHIPMENT_REGISTRY_ABI_PATH = os.getenv("SHIPMENT_REGISTRY_ABI_PATH", "contracts/build/shipment_registry_abi.json")
    ADMIN_PRIVATE_KEY = os.getenv("ADMIN_PRIVATE_KEY", "")
    ENABLE_DEMO_LOGIN = (
        False
        if os.getenv("FLASK_ENV", "development").lower() == "production"
        else os.getenv("ENABLE_DEMO_LOGIN", "false").lower() in ("1", "true", "yes")
    )
    SESSION_COOKIE_SECURE = os.getenv("FLASK_ENV", "development").lower() == "production"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    WTF_CSRF_ENABLED = True
    try:
        STARTER_WALLET_CREDITS = Decimal(os.getenv("STARTER_WALLET_CREDITS", "0.00"))
    except (InvalidOperation, ValueError):
        STARTER_WALLET_CREDITS = Decimal("0.00")


def validate_security_config(config_obj) -> None:
    """Fail fast in production when required secrets or Redis rate-limit storage are missing/weak."""
    env = str(config_obj.get("FLASK_ENV", "development")).lower()
    if env == "production":
        config_obj["ENABLE_DEMO_LOGIN"] = False
        config_obj["SESSION_COOKIE_SECURE"] = True
        config_obj["SESSION_COOKIE_HTTPONLY"] = True
        config_obj["SESSION_COOKIE_SAMESITE"] = config_obj.get("SESSION_COOKIE_SAMESITE") or "Lax"
        for key in ("SECRET_KEY", "JWT_SECRET_KEY"):
            if _is_weak_secret(str(config_obj.get(key, ""))):
                raise RuntimeError(f"Production configuration error: {key} must be a strong non-placeholder secret (>= 32 chars).")
        rl_uri = str(config_obj.get("RATELIMIT_STORAGE_URI") or "").strip().lower()
        if not rl_uri.startswith(("redis://", "rediss://")):
            raise RuntimeError(
                "Production configuration error: RATELIMIT_STORAGE_URI (or REDIS_URL) must use Redis in production."
            )
