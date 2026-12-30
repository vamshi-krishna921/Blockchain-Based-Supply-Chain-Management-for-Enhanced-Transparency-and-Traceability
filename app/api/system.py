import psutil
import time
from flask import Blueprint, request, jsonify
from ..extensions import db
from ..models.audit import AuditLog
from ..models.user import User
from ..utils.decorators import admin_required

bp = Blueprint("system", __name__)


@bp.get("/system/metrics")
@admin_required
def metrics():
    return jsonify(
        cpu=psutil.cpu_percent(interval=0.2),
        memory=psutil.virtual_memory().percent,
        disk=psutil.disk_usage("/").percent,
        uptime=int(time.time() - psutil.boot_time()),
    )


@bp.get("/audit-logs")
@admin_required
def audit_logs():
    page = int(request.args.get("page", 1))
    per = int(request.args.get("per", 50))
    q = AuditLog.query.order_by(AuditLog.created_at.desc()).paginate(page=page, per_page=per)
    return jsonify(
        total=q.total,
        items=[
            {
                "id": a.id,
                "user_id": a.user_id,
                "action": a.action,
                "resource": a.resource,
                "ip": a.ip,
                "tx_hash": a.tx_hash,
                "time": a.created_at.isoformat(),
            }
            for a in q.items
        ],
    )


@bp.get("/admin/users")
@admin_required
def users():
    return jsonify([
        {
            "id": u.id,
            "username": u.username,
            "email": u.email,
            "role": u.role,
            "active": u.is_active,
            "is_demo": u.is_demo,
        }
        for u in User.query.all()
    ])


@bp.patch("/admin/users/<int:uid>")
@admin_required
def update_user(uid):
    u = User.query.get_or_404(uid)
    d = request.json or {}
    if "is_active" in d:
        u.is_active = d["is_active"]
    if "role" in d:
        u.role = d["role"]
    db.session.commit()
    return jsonify(ok=True)


@bp.delete("/admin/users/<int:uid>")
@admin_required
def delete_user(uid):
    u = User.query.get_or_404(uid)
    db.session.delete(u)
    db.session.commit()
    return jsonify(ok=True)
