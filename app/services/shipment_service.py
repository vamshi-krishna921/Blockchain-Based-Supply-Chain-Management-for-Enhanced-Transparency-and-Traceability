import uuid
from datetime import datetime, timezone

from ..extensions import db
from ..models import Hub, RouteSegment, Shipment, ShipmentEvent, ShipmentItem, TransporterAssignment, User
from .chain_service import _anchor_existing_event, build_shipment_event, record_shipment_event, verify_shipment_event
from .wallet_service import payout_segment_in_tx, release_invoice_escrow_in_tx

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


def assign_transporter_to_segment(
    shipment_id: int,
    sender_id: int,
    segment_id: int,
    transporter_id: int,
    registry=None,
) -> TransporterAssignment:
    """Assign a transporter to a shipment route segment without deleting prior rejected history."""
    ship = get_sender_shipment(shipment_id, sender_id)
    if ship.status == "DELIVERED":
        raise ValueError("Cannot assign transporters to a delivered shipment.")
    seg = db.session.get(RouteSegment, segment_id)
    if not seg or seg.shipment_id != ship.id:
        raise ValueError("Invalid route segment for this shipment.")
    if seg.status == "COMPLETED":
        raise ValueError("Cannot reassign a completed segment.")

    transporter = db.session.get(User, transporter_id)
    if not transporter or not transporter.is_active or transporter.role != "transporter":
        raise ValueError("Selected user must be an active transporter account.")

    active_existing = TransporterAssignment.query.filter(
        TransporterAssignment.route_segment_id == seg.id,
        TransporterAssignment.assignment_status.in_(["PENDING", "ACCEPTED"]),
    ).first()
    if active_existing:
        raise ValueError("This segment already has a pending or accepted transporter assignment.")

    try:
        assignment = TransporterAssignment(
            route_segment_id=seg.id,
            transporter_id=transporter.id,
            assignment_status="PENDING",
        )
        if ship.status in ("CREATED", "REJECTED", "ACCEPTED"):
            ship.status = "ASSIGNED"
        db.session.add(assignment)
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    record_shipment_event(
        shipment_id=ship.id,
        route_segment_id=seg.id,
        actor_id=sender_id,
        event_type="TransporterAssigned",
        description=f"Segment #{seg.sequence_number} assigned to transporter {transporter.username}.",
        registry=registry,
    )
    return assignment


def list_transporter_assignments(transporter_id: int) -> list[TransporterAssignment]:
    return (
        TransporterAssignment.query.filter_by(transporter_id=transporter_id)
        .order_by(TransporterAssignment.assigned_at.desc())
        .all()
    )


def get_transporter_assignment(assignment_id: int, transporter_id: int) -> TransporterAssignment:
    assignment = db.session.get(TransporterAssignment, assignment_id)
    if not assignment:
        raise LookupError("Assignment not found.")
    if assignment.transporter_id != transporter_id:
        raise PermissionError("You are not authorized to access this assignment.")
    return assignment


def respond_to_assignment(
    assignment_id: int,
    transporter_id: int,
    decision: str,
    reason: str = "",
    registry=None,
) -> TransporterAssignment:
    """Accept or reject a pending TransporterAssignment, preserving assignment history."""
    assignment = get_transporter_assignment(assignment_id, transporter_id)
    if assignment.assignment_status != "PENDING":
        raise ValueError("Only pending assignments can be accepted or rejected.")

    dec = (decision or "").strip().lower()
    if dec not in ("accept", "reject"):
        raise ValueError("Invalid assignment decision.")

    seg = assignment.route_segment
    ship = seg.shipment

    if dec == "reject":
        reason_clean = (reason or "").strip()
        if not reason_clean:
            raise ValueError("A rejection reason is required.")
        try:
            assignment.assignment_status = "REJECTED"
            if ship.status not in ("IN_TRANSIT", "AT_HUB", "DELIVERED"):
                ship.status = "REJECTED"
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise
        record_shipment_event(
            shipment_id=ship.id,
            route_segment_id=seg.id,
            actor_id=transporter_id,
            event_type="AssignmentRejected",
            description=f"Segment #{seg.sequence_number} rejected: {reason_clean}",
            registry=registry,
        )
        return assignment

    try:
        assignment.assignment_status = "ACCEPTED"
        db.session.flush()
        if ship.status in ("CREATED", "ASSIGNED", "REJECTED"):
            all_segments_accepted = all(
                TransporterAssignment.query.filter_by(
                    route_segment_id=s.id, assignment_status="ACCEPTED"
                ).first()
                is not None
                for s in ship.segments
            )
            ship.status = "ACCEPTED" if all_segments_accepted else "ASSIGNED"
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    record_shipment_event(
        shipment_id=ship.id,
        route_segment_id=seg.id,
        actor_id=transporter_id,
        event_type="AssignmentAccepted",
        description=f"Segment #{seg.sequence_number} accepted by transporter.",
        registry=registry,
    )
    return assignment


ALLOWED_MILESTONE_EVENTS = (
    "PickupConfirmed",
    "InTransit",
    "ArrivedAtHub",
    "SegmentCompleted",
)


def update_segment_milestone(
    segment_id: int,
    transporter_id: int,
    event_type: str,
    description: str = "",
    registry=None,
) -> ShipmentEvent:
    """Record a milestone event for an ACCEPTED transporter on a non-completed segment."""
    if event_type not in ALLOWED_MILESTONE_EVENTS:
        raise ValueError("Unsupported milestone event type.")

    seg = db.session.get(RouteSegment, segment_id)
    if not seg:
        raise LookupError("Route segment not found.")

    accepted = TransporterAssignment.query.filter_by(
        route_segment_id=seg.id,
        transporter_id=transporter_id,
        assignment_status="ACCEPTED",
    ).first()
    if not accepted:
        raise PermissionError("Only a transporter with an ACCEPTED assignment can update this segment.")

    if seg.status == "COMPLETED":
        raise ValueError("Completed segments cannot be updated again.")

    if seg.sequence_number > 1:
        prev_seg = RouteSegment.query.filter_by(
            shipment_id=seg.shipment_id, sequence_number=seg.sequence_number - 1
        ).first()
        if prev_seg and prev_seg.status != "COMPLETED":
            raise ValueError("Previous route segment must be completed before updating this segment.")

    dup = ShipmentEvent.query.filter_by(
        shipment_id=seg.shipment_id,
        route_segment_id=seg.id,
        event_type=event_type,
    ).first()
    if dup:
        raise ValueError(f"Milestone '{event_type}' has already been recorded for this segment.")

    ship = seg.shipment
    desc_clean = (description or "").strip() or f"Segment #{seg.sequence_number}: {event_type}"

    try:
        if event_type in ("PickupConfirmed", "InTransit"):
            seg.status = "IN_TRANSIT"
            ship.status = "IN_TRANSIT"
        elif event_type == "ArrivedAtHub":
            seg.status = "AT_HUB"
            ship.status = "AT_HUB"
        elif event_type == "SegmentCompleted":
            seg.status = "COMPLETED"
            all_done = all(s.status == "COMPLETED" for s in ship.segments)
            ship.status = "AT_HUB" if all_done else "IN_TRANSIT"
            payout_segment_in_tx(seg, transporter_id)
        ev = build_shipment_event(
            shipment_id=ship.id,
            route_segment_id=seg.id,
            actor_id=transporter_id,
            event_type=event_type,
            description=desc_clean,
        )
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    return _anchor_existing_event(ev, registry=registry)


def list_receiver_shipments(receiver_id: int) -> list[Shipment]:
    return (
        Shipment.query.filter_by(receiver_id=receiver_id)
        .order_by(Shipment.created_at.desc())
        .all()
    )


def get_receiver_shipment(shipment_id: int, receiver_id: int) -> Shipment:
    """Return Shipment if addressed to receiver_id; raise LookupError/PermissionError otherwise."""
    ship = db.session.get(Shipment, shipment_id)
    if not ship:
        raise LookupError("Shipment not found.")
    if ship.receiver_id != receiver_id:
        raise PermissionError("You are not authorized to view this shipment.")
    return ship


def verify_shipment_history(shipment: Shipment, registry=None) -> dict[int, dict]:
    """Verify every event in shipment.events without mutating any persisted record."""
    return {ev.id: verify_shipment_event(ev.id, registry=registry) for ev in shipment.events}


def confirm_shipment_delivery(
    shipment_id: int,
    receiver_id: int,
    comments: str = "",
    registry=None,
) -> Shipment:
    """Confirm delivery for a receiver's shipment after all route segments are completed."""
    ship = get_receiver_shipment(shipment_id, receiver_id)
    if ship.status == "DELIVERED" or ShipmentEvent.query.filter_by(
        shipment_id=ship.id, event_type="DeliveryConfirmed"
    ).first():
        raise ValueError("Delivery has already been confirmed for this shipment.")
    if not ship.segments or not all(seg.status == "COMPLETED" for seg in ship.segments):
        raise ValueError("Delivery can only be confirmed after all route segments are completed.")

    note = (comments or "").strip()
    desc = f"Delivery confirmed by receiver." + (f" Notes: {note}" if note else "")

    try:
        ship.status = "DELIVERED"
        release_invoice_escrow_in_tx(ship)
        ev = build_shipment_event(
            shipment_id=ship.id,
            actor_id=receiver_id,
            event_type="DeliveryConfirmed",
            description=desc,
        )
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    _anchor_existing_event(ev, registry=registry)
    return ship
