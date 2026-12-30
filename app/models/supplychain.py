from datetime import datetime
from ..extensions import db


class Product(db.Model):
    __tablename__ = "products"
    id = db.Column(db.Integer, primary_key=True)
    serial = db.Column(db.String(64), unique=True, nullable=False, index=True)
    metadata_hash = db.Column(db.String(128), nullable=False)
    metadata_json = db.Column(db.JSON)
    status = db.Column(db.String(32), default="Manufactured")
    current_owner = db.Column(db.String(42), nullable=False)
    sender_username = db.Column(db.String(80))
    receiver_username = db.Column(db.String(80))
    is_locked = db.Column(db.Boolean, default=True)
    admin_modified = db.Column(db.Boolean, default=False)
    admin_change_reason = db.Column(db.Text)
    prev_metadata_hash = db.Column(db.String(128))
    tx_hash = db.Column(db.String(66))
    block_number = db.Column(db.BigInteger)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ChainEvent(db.Model):
    __tablename__ = "chain_events"
    id = db.Column(db.Integer, primary_key=True)
    event_type = db.Column(db.String(32), nullable=False)
    serial = db.Column(db.String(64), index=True)
    from_address = db.Column(db.String(42))
    to_address = db.Column(db.String(42))
    actor_role = db.Column(db.String(20))
    reason = db.Column(db.Text)
    tx_hash = db.Column(db.String(66), unique=True, nullable=False)
    block_number = db.Column(db.BigInteger)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
