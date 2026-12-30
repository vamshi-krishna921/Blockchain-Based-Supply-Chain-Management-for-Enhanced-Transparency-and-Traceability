from functools import wraps
from flask import request, g, session, redirect, url_for, flash
from flask_jwt_extended import verify_jwt_in_request, get_jwt
from ..extensions import db
from ..models.audit import AuditLog


def role_required(*roles):
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            verify_jwt_in_request()
            claims = get_jwt()
            if claims.get("role") not in roles:
                return {"msg": "Forbidden"}, 403
            g.claims = claims
            return fn(*a, **kw)
        return wrapper
    return deco


admin_required = role_required("admin")
user_required = role_required("user", "sender", "transporter", "receiver", "admin")


def dashboard_endpoint_for_role(role: str) -> str:
    """Map a user role to its primary dashboard endpoint (with safe fallbacks)."""
    mapping = {
        "admin": "web.admin_dashboard",
        "sender": "sender.dashboard",
        "transporter": "transporter.dashboard",
        "receiver": "receiver.dashboard",
        "user": "web.user_dashboard",
    }
    return mapping.get((role or "").lower(), "web.user_dashboard")


def web_login_required(*roles):
    """Session-based RBAC guard for server-rendered dashboard pages."""
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            uid = session.get("user_id")
            role = session.get("user_role")
            if not uid:
                flash("Please sign in to continue.", "warning")
                return redirect(url_for("web.login"))
            if roles and role not in roles:
                flash("Access denied: insufficient permissions.", "danger")
                return redirect(url_for(dashboard_endpoint_for_role(role)))
            return fn(*a, **kw)
        return wrapper
    return deco


def audit(action):
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            resp = fn(*a, **kw)
            try:
                uid = None
                try:
                    uid = int(get_jwt().get("sub") or 0)
                except Exception:
                    uid = session.get("user_id")
                db.session.add(
                    AuditLog(
                        user_id=uid,
                        action=action,
                        resource=request.path,
                        ip=request.remote_addr,
                        user_agent=(request.user_agent.string or "")[:250],
                    )
                )
                db.session.commit()
            except Exception:
                db.session.rollback()
            return resp
        return wrapper
    return deco
