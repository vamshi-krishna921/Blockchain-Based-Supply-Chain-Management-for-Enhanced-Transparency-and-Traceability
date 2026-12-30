import hashlib
import json
import uuid
from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt
from ..extensions import db
from ..models.supplychain import Product, ChainEvent
from ..utils.decorators import admin_required, user_required, audit

bp = Blueprint("supplychain", __name__)


@bp.post("/products/register")
@admin_required
@audit("PRODUCT_REGISTER")
def register_product():
    d = request.json or {}
    serial = d["serial"]
    if Product.query.filter_by(serial=serial).first():
        return jsonify(error="Duplicate serial"), 409
    metadata = d.get("metadata", {})
    mhash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    claims = get_jwt()

    tx_hash = None
    if getattr(current_app, "chain", None):
        try:
            rcpt = current_app.chain.register_product(serial, mhash)
            tx_hash = rcpt.transactionHash.hex()
        except Exception as e:
            return jsonify(error=str(e)), 500
    else:
        tx_hash = "0x" + hashlib.sha256(f"reg:{serial}:{mhash}".encode()).hexdigest()

    p = Product(
        serial=serial,
        metadata_hash=mhash,
        metadata_json=metadata,
        status="Manufactured",
        current_owner=claims["username"],
        tx_hash=tx_hash,
    )
    db.session.add(p)
    db.session.add(
        ChainEvent(
            event_type="Registered",
            serial=serial,
            from_address="0x0000000000000000000000000000000000000000",
            to_address=claims["username"],
            tx_hash=tx_hash,
        )
    )
    db.session.commit()
    return jsonify(serial=p.serial, metadata_hash=mhash, tx_hash=tx_hash), 201


@bp.post("/products/transfer")
@admin_required
@audit("PRODUCT_TRANSFER")
def transfer_product():
    d = request.json or {}
    serial, new_owner, status = d["serial"], d["new_owner"], d["status"]
    reason = (d.get("reason") or "").strip()
    if not reason:
        return jsonify(error="Admin change reason is required"), 400
    p = Product.query.filter_by(serial=serial).first_or_404()
    prev_owner = p.current_owner

    tx_hash = None
    if getattr(current_app, "chain", None):
        try:
            rcpt = current_app.chain.transfer_product(serial, new_owner, status)
            tx_hash = rcpt.transactionHash.hex()
        except Exception as e:
            return jsonify(error=str(e)), 500
    else:
        tx_hash = "0x" + hashlib.sha256(f"xfer:{serial}:{new_owner}:{uuid.uuid4().hex}".encode()).hexdigest()

    p.current_owner = new_owner
    p.status = status
    p.admin_modified = True
    p.admin_change_reason = reason
    p.tx_hash = tx_hash
    db.session.add(
        ChainEvent(
            event_type="AdminOverride",
            serial=serial,
            from_address=prev_owner,
            to_address=new_owner,
            actor_role="admin",
            reason=reason,
            tx_hash=tx_hash,
        )
    )
    db.session.commit()
    return jsonify(status=p.status, tx_hash=tx_hash)


def _is_authorized_for_product(p: Product, claims: dict) -> bool:
    if claims.get("role") == "admin":
        return True
    uname = claims.get("username")
    return bool(uname and uname in (p.sender_username, p.receiver_username, p.current_owner))


@bp.get("/products/<serial>")
@jwt_required()
def get_product(serial):
    p = Product.query.filter_by(serial=serial).first_or_404()
    if not _is_authorized_for_product(p, get_jwt()):
        return jsonify(error="Forbidden"), 403
    history = []
    if getattr(current_app, "chain", None):
        try:
            history = current_app.chain.get_ownership_history(serial)
        except Exception:
            pass
    if not history:
        events = ChainEvent.query.filter_by(serial=serial).order_by(ChainEvent.created_at.asc()).all()
        history = [
            {
                "event_type": e.event_type,
                "from": e.from_address,
                "to": e.to_address,
                "tx_hash": e.tx_hash,
                "timestamp": e.created_at.isoformat(),
            }
            for e in events
        ]
    return jsonify(
        serial=p.serial,
        status=p.status,
        current_owner=p.current_owner,
        metadata=p.metadata_json,
        metadata_hash=p.metadata_hash,
        tx_hash=p.tx_hash,
        onchain_history=history,
    )


@bp.get("/products")
@jwt_required()
def list_products():
    claims = get_jwt()
    q = Product.query
    if claims.get("role") != "admin":
        uname = claims.get("username")
        q = q.filter(
            (Product.sender_username == uname)
            | (Product.receiver_username == uname)
            | (Product.current_owner == uname)
        )
    return jsonify([
        {
            "serial": p.serial,
            "status": p.status,
            "current_owner": p.current_owner,
            "tx_hash": p.tx_hash,
            "metadata_hash": p.metadata_hash,
            "updated_at": p.updated_at.isoformat() if p.updated_at else None,
        }
        for p in q.order_by(Product.updated_at.desc()).all()
    ])
