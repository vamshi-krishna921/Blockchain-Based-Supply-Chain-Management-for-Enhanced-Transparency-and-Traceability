import hashlib
import secrets
from datetime import datetime, timedelta
from ..extensions import db
from ..models.user import PasswordResetToken, TokenBlocklist, User


def create_user(username, email, password, mobile=None, role="user", wallet=None, is_demo=False):
    u = User(
        username=username,
        email=email,
        mobile=mobile,
        role=role,
        wallet_address=wallet or ("0x" + "0" * 40),
        is_demo=is_demo,
    )
    u.set_password(password)
    db.session.add(u)
    db.session.commit()
    return u


def _hash_reset_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def make_reset_token(user, ttl_seconds: int = 1800) -> str:
    """Create a single-use, expiring cryptographic password reset token."""
    now = datetime.utcnow()
    PasswordResetToken.query.filter_by(user_id=user.id, used_at=None).update({"used_at": now})
    raw_token = secrets.token_urlsafe(32)
    rec = PasswordResetToken(
        user_id=user.id,
        token_hash=_hash_reset_token(raw_token),
        expires_at=now + timedelta(seconds=ttl_seconds),
    )
    db.session.add(rec)
    db.session.commit()
    return raw_token


def verify_reset_token(token: str):
    """Verify a password reset token without consuming it; returns User or None."""
    if not token:
        return None
    rec = PasswordResetToken.query.filter_by(token_hash=_hash_reset_token(token)).first()
    if not rec or rec.used_at is not None or rec.expires_at <= datetime.utcnow():
        return None
    return User.query.get(rec.user_id)


def consume_reset_token(token: str, new_password: str) -> bool:
    """Atomically verify, apply new password, and invalidate a single-use reset token."""
    if not token or not new_password or len(new_password) < 6:
        return False
    now = datetime.utcnow()
    rec = PasswordResetToken.query.filter_by(token_hash=_hash_reset_token(token)).first()
    if not rec or rec.used_at is not None or rec.expires_at <= now:
        return False
    user = User.query.get(rec.user_id)
    if not user:
        return False
    user.set_password(new_password)
    rec.used_at = now
    db.session.commit()
    return True


def revoke(jti):
    db.session.add(TokenBlocklist(jti=jti))
    db.session.commit()
