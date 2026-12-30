import uuid
from datetime import datetime, timezone

from ..extensions import db
from ..models import Hub, RouteSegment, Shipment, ShipmentItem, User
from .chain_service import record_shipment_event

SAMPLE_INDIAN_HUBS = [
    ("Mumbai JNPT Port Hub", "Mumbai", "West India"),
    ("Delhi NCR Logistics Hub", "New Delhi", "North India"),
    ("Bengaluru Tech Freight Hub", "Bengaluru", "South India"),
    ("Chennai Ennore Port Hub", "Chennai", "South India"),
    ("Kolkata Haldia Hub", "Kolkata", "East India"),
]


def seed_sample_hubs() -> int:
    """Idempotently seed five Indian regional demonstration hubs."""
    added = 0
    for hub_name, city, region in SAMPLE_INDIAN_HUBS:
        if not Hub.query.filter_by(hub_name=hub_name).first():
            db.session.add(Hub(hub_name=hub_name, city=city, region=region))
            added += 1
    if added:
        db.session.commit()
    return added


def _generate_tracking_number() -> str:
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    for _ in range(10):
        candidate = f"SHP-{date_part}-{uuid.uuid4().hex[:6].upper()}"
        if not Shipment.query.filter_by(tracking_number=candidate).first():
            return candidate
    raise RuntimeError("Could not generate a unique tracking number.")


def create_sender_shipment(
    sender_id: int,
    receiver_id: int,
    source: str,
    destination: str,
    items: list[dict],
    segments: list[dict],
    registry=None,
) -> Shipment:
    """Create a Shipment with items, ordered RouteSegments, and initial ShipmentEvent."""
    source_clean = (source or "").strip()
    dest_clean = (destination or "").strip()
    if not source_clean or not dest_clean:
        raise ValueError("Source and destination are required.")

    receiver = db.session.get(User, receiver_id)
    if not receiver or not receiver.is_active or receiver.role != "receiver":
        raise ValueError("Selected receiver must be an active receiver account.")

    if not items:
        raise ValueError("At least one shipment item is required.")
    parsed_items = []
    for idx, item in enumerate(items, 1):
        pname = (item.get("product_name") or "").strip()
        if not pname:
            raise ValueError(f"Item #{idx}: product name is required.")
        try:
            qty = int(item.get("quantity", 0))
        except (TypeError, ValueError):
            raise ValueError(f"Item #{idx}: quantity must be an integer.")
        if qty <= 0:
            raise ValueError(f"Item #{idx}: quantity must be positive.")
        raw_val = item.get("declared_value")
        declared_val = None
        if raw_val is not None and str(raw_val).strip() != "":
            try:
                declared_val = float(raw_val)
            except (TypeError, ValueError):
                raise ValueError(f"Item #{idx}: declared value must be numeric.")
            if declared_val < 0:
                raise ValueError(f"Item #{idx}: declared value cannot be negative.")
        parsed_items.append({"product_name": pname, "quantity": qty, "declared_value": declared_val})

    if not segments:
        raise ValueError("At least one route segment is required.")
    parsed_segments = []
    for seq, seg in enumerate(segments, 1):
        try:
            src_hub_id = int(seg.get("source_hub_id"))
            dst_hub_id = int(seg.get("destination_hub_id"))
        except (TypeError, ValueError):
            raise ValueError(f"Segment #{seq}: valid source and destination hubs are required.")
        if src_hub_id == dst_hub_id:
            raise ValueError(f"Segment #{seq}: source and destination hubs must be different.")
        src_hub = db.session.get(Hub, src_hub_id)
        dst_hub = db.session.get(Hub, dst_hub_id)
        if not src_hub or not dst_hub:
            raise ValueError(f"Segment #{seq}: selected hub does not exist.")
        parsed_segments.append({"sequence_number": seq, "source_hub_id": src_hub_id, "destination_hub_id": dst_hub_id})

    tracking_no = _generate_tracking_number()
    try:
        ship = Shipment(
            tracking_number=tracking_no,
            sender_id=sender_id,
            receiver_id=receiver.id,
            source=source_clean,
            destination=dest_clean,
            status="CREATED",
        )
        db.session.add(ship)
        db.session.flush()

        for it in parsed_items:
            db.session.add(ShipmentItem(shipment_id=ship.id, **it))

        for sg in parsed_segments:
            db.session.add(RouteSegment(shipment_id=ship.id, status="PENDING", **sg))

        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    record_shipment_event(
        shipment_id=ship.id,
        actor_id=sender_id,
        event_type="ShipmentCreated",
        description=f"Shipment {ship.tracking_number} created ({source_clean} -> {dest_clean}) with {len(parsed_items)} item(s) and {len(parsed_segments)} segment(s).",
        registry=registry,
    )
    return ship


def get_sender_shipment(shipment_id: int, sender_id: int) -> Shipment:
    """Return Shipment if owned by sender_id; raise LookupError/PermissionError otherwise."""
    ship = db.session.get(Shipment, shipment_id)
    if not ship:
        raise LookupError("Shipment not found.")
    if ship.sender_id != sender_id:
        raise PermissionError("You are not authorized to view this shipment.")
    return ship
