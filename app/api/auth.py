from datetime import datetime
from flask import Blueprint, request, jsonify
from flask_jwt_extended import (
    create_access_token,
    create_refresh_token,
    jwt_required,
    get_jwt,
)
from ..extensions import db
from ..models.user import User
from ..services import auth_service

bp = Blueprint("auth", __name__)


@bp.post("/auth/register")
def register():
    d = request.json or {}
    if User.query.filter((User.email == d.get("email")) | (User.username == d.get("username"))).first():
        return jsonify(msg="User exists"), 409
    u = auth_service.create_user(
        d["username"],
        d["email"],
        d["password"],
        d.get("mobile"),
        role="user",
        wallet=d.get("wallet"),
    )
    return jsonify(id=u.id, role=u.role), 201


@bp.post("/auth/login")
def login():
    d = request.json or {}
    ident = d.get("identifier", "")
    u = User.query.filter((User.email == ident) | (User.username == ident)).first()
    if not u or not u.is_active or not u.check_password(d.get("password", "")):
        return jsonify(msg="Invalid credentials"), 401
    u.last_login = datetime.utcnow()
    db.session.commit()
    claims = {"role": u.role, "username": u.username}
    access = create_access_token(identity=str(u.id), additional_claims=claims)
    refresh = create_refresh_token(identity=str(u.id), additional_claims=claims)
    return jsonify(
        access_token=access,
        refresh_token=refresh,
        role=u.role,
        id=u.id,
        username=u.username,
    )


@bp.post("/auth/logout")
@jwt_required()
def logout():
    auth_service.revoke(get_jwt()["jti"])
    return jsonify(msg="Logged out")


@bp.post("/auth/forgot-password")
def forgot_password():
    u = User.query.filter_by(email=(request.json or {}).get("email")).first()
    if u:
        auth_service.make_reset_token(u)
    return jsonify(msg="If that email is registered, a password reset link has been issued.")


@bp.post("/auth/reset-password")
def reset_password():
    d = request.json or {}
    new_pw = d.get("new_password", "")
    if len(new_pw) < 6:
        return jsonify(msg="Password must be at least 6 characters"), 400
    if not auth_service.consume_reset_token(d.get("token", ""), new_pw):
        return jsonify(msg="Invalid or expired reset token"), 400
    return jsonify(msg="Password updated")
