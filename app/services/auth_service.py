from itsdangerous import URLSafeTimedSerializer
from flask import current_app
from ..extensions import db
from ..models.user import User, TokenBlocklist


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


def make_reset_token(user):
    return URLSafeTimedSerializer(current_app.config["SECRET_KEY"]).dumps(
        {"uid": user.id}, salt="pwd-reset"
    )


def verify_reset_token(token, max_age=1800):
    try:
        data = URLSafeTimedSerializer(current_app.config["SECRET_KEY"]).loads(
            token, salt="pwd-reset", max_age=max_age
        )
        return User.query.get(data["uid"])
    except Exception:
        return None


def revoke(jti):
    db.session.add(TokenBlocklist(jti=jti))
    db.session.commit()
