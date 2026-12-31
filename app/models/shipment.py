import hashlib
import json
from datetime import datetime
from decimal import Decimal
from ..extensions import db

GENESIS_EVENT_HASH = "0" * 64


def _normalize_utc(ts: datetime) -> datetime:
    """Normalize event timestamps to naive UTC (second precision) so DB round-trips match."""
    if ts.tzinfo is not None:
        from datetime import timezone
        ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts.replace(microsecond=0)


def compute_shipment_event_hash(
    shipment_id: int,
    sequence_number: int,
    actor_id: int,
    event_type: str,
    description: str,
    timestamp: datetime,
    route_segment_id: int = None,
    previous_event_hash: str = GENESIS_EVENT_HASH,
) -> str:
    """Compute a deterministic SHA-256 hash for an append-only ShipmentEvent."""
    ts_norm = _normalize_utc(timestamp)
    canonical = json.dumps(
        {
            "shipment_id": shipment_id,
            "route_segment_id": route_segment_id,
            "actor_id": actor_id,
            "sequence_number": sequence_number,
            "event_type": event_type,
            "description": description,
            "timestamp": ts_norm.isoformat(),
            "previous_event_hash": previous_event_hash or GENESIS_EVENT_HASH,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Hub(db.Model):
    __tablename__ = "hubs"
    id = db.Column(db.Integer, primary_key=True)
    hub_name = db.Column(db.String(120), unique=True, nullable=False)
    city = db.Column(db.String(80), nullable=False)
    region = db.Column(db.String(60), nullable=False, index=True)


class Shipment(db.Model):
    __tablename__ = "shipments"
    id = db.Column(db.Integer, primary_key=True)
    tracking_number = db.Column(db.String(64), unique=True, nullable=False, index=True)
    sender_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    receiver_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    source = db.Column(db.String(120), nullable=False)
    destination = db.Column(db.String(120), nullable=False)
    status = db.Column(db.String(32), nullable=False, default="CREATED", index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    sender = db.relationship("User", foreign_keys=[sender_id], backref=db.backref("sent_shipments", lazy="dynamic"))
    receiver = db.relationship("User", foreign_keys=[receiver_id], backref=db.backref("received_shipments", lazy="dynamic"))
    items = db.relationship("ShipmentItem", backref="shipment", cascade="all, delete-orphan", lazy="select")
    segments = db.relationship(
        "RouteSegment",
        backref="shipment",
        order_by="RouteSegment.sequence_number",
        cascade="all, delete-orphan",
        lazy="select",
    )
    events = db.relationship(
        "ShipmentEvent",
        backref="shipment",
        order_by="ShipmentEvent.sequence_number",
        passive_deletes=True,
        lazy="select",
    )


class ShipmentItem(db.Model):
    __tablename__ = "shipment_items"
    id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.id"), nullable=False, index=True)
    product_name = db.Column(db.String(120), nullable=False)
    quantity = db.Column(db.Integer, nullable=False, default=1)
    declared_value = db.Column(db.Float)


class RouteSegment(db.Model):
    __tablename__ = "route_segments"
    id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.id"), nullable=False, index=True)
    sequence_number = db.Column(db.Integer, nullable=False)
    source_hub_id = db.Column(db.Integer, db.ForeignKey("hubs.id"), nullable=False)
    destination_hub_id = db.Column(db.Integer, db.ForeignKey("hubs.id"), nullable=False)
    status = db.Column(db.String(32), nullable=False, default="PENDING")
    transport_fee = db.Column(db.Numeric(14, 2), nullable=False, default=Decimal("0.00"), server_default="0.00")
    payment_status = db.Column(db.String(20), nullable=False, default="UNPAID", server_default="UNPAID")

    __table_args__ = (db.UniqueConstraint("shipment_id", "sequence_number", name="uq_route_segment_seq"),)

    source_hub = db.relationship("Hub", foreign_keys=[source_hub_id])
    destination_hub = db.relationship("Hub", foreign_keys=[destination_hub_id])
    assignments = db.relationship(
        "TransporterAssignment",
        backref="route_segment",
        order_by="TransporterAssignment.assigned_at",
        lazy="select",
    )


class TransporterAssignment(db.Model):
    __tablename__ = "transporter_assignments"
    id = db.Column(db.Integer, primary_key=True)
    route_segment_id = db.Column(db.Integer, db.ForeignKey("route_segments.id"), nullable=False, index=True)
    transporter_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    assignment_status = db.Column(db.String(20), nullable=False, default="PENDING")
    assigned_at = db.Column(db.DateTime, default=datetime.utcnow)

    transporter = db.relationship("User", foreign_keys=[transporter_id], backref=db.backref("assignments", lazy="dynamic"))


class ShipmentEvent(db.Model):
    __tablename__ = "shipment_events"
    id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.id", ondelete="RESTRICT"), nullable=False, index=True)
    route_segment_id = db.Column(db.Integer, db.ForeignKey("route_segments.id"), nullable=True, index=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    sequence_number = db.Column(db.Integer, nullable=False)
    event_type = db.Column(db.String(40), nullable=False)
    description = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    previous_event_hash = db.Column(db.String(64))
    event_hash = db.Column(db.String(64))
    blockchain_status = db.Column(db.String(20), nullable=False, default="PENDING")
    blockchain_tx_hash = db.Column(db.String(66), unique=True, nullable=True)
    block_number = db.Column(db.BigInteger, nullable=True)

    __table_args__ = (db.UniqueConstraint("shipment_id", "sequence_number", name="uq_shipment_event_seq"),)

    actor = db.relationship("User", foreign_keys=[actor_id])
