from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from flask import current_app
from sqlalchemy.exc import IntegrityError

from ..extensions import db
from ..models import RouteSegment, Shipment, ShipmentEscrow, TransporterAssignment, User, Wallet, WalletTransaction

MAX_MONETARY_AMOUNT = Decimal("100000000.00")

ALLOWED_TXN_TYPES = (
    "ADMIN_CREDIT",
    "INVOICE_ESCROW_LOCK",
    "INVOICE_ESCROW_RELEASE",
    "TRANSPORT_ESCROW_LOCK",
    "SEGMENT_PAYOUT",
)


def parse_positive_decimal(raw_amount) -> Decimal:
    """Parse monetary amount strictly as a positive 2-decimal-place Decimal."""
    if raw_amount is None or isinstance(raw_amount, bool):
        raise ValueError("Invalid monetary amount.")
    if isinstance(raw_amount, float):
        raise ValueError("Floating-point values are not permitted for monetary amounts.")
    raw_str = str(raw_amount).strip()
    if not raw_str:
        raise ValueError("Monetary amount is required.")
    try:
        dec = Decimal(raw_str)
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid monetary amount format.")
    if not dec.is_finite() or dec <= Decimal("0.00"):
        raise ValueError("Amount must be strictly greater than zero.")
    if dec > MAX_MONETARY_AMOUNT:
        raise ValueError("Amount exceeds maximum permitted limit.")
    quantized = dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if quantized <= Decimal("0.00"):
        raise ValueError("Amount must be at least 0.01.")
    return quantized


def parse_non_negative_decimal(raw_amount) -> Decimal:
    """Parse monetary amount strictly as a non-negative 2-decimal-place Decimal."""
    if raw_amount is None or isinstance(raw_amount, bool):
        raise ValueError("Invalid monetary amount.")
    if isinstance(raw_amount, float):
        raise ValueError("Floating-point values are not permitted for monetary amounts.")
    raw_str = str(raw_amount).strip()
    if raw_str == "":
        return Decimal("0.00")
    try:
        dec = Decimal(raw_str)
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid monetary amount format.")
    if not dec.is_finite() or dec < Decimal("0.00"):
        raise ValueError("Amount cannot be negative.")
    if dec > MAX_MONETARY_AMOUNT:
        raise ValueError("Amount exceeds maximum permitted limit.")
    return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _get_starter_credits() -> Decimal:
    try:
        raw = current_app.config.get("STARTER_WALLET_CREDITS", Decimal("0.00"))
        val = Decimal(str(raw)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return val if val > Decimal("0.00") else Decimal("0.00")
    except Exception:
        return Decimal("0.00")


def get_or_create_wallet(user_id: int) -> Wallet:
    """Idempotently return the user's Wallet, creating it with optional one-time starter credits."""
    user = db.session.get(User, user_id)
    if not user:
        raise LookupError("User not found.")

    wallet = Wallet.query.filter_by(user_id=user.id).first()
    if wallet:
        return wallet

    starter = _get_starter_credits()
    try:
        wallet = Wallet(user_id=user.id, balance=starter, currency="SIM_INR")
        db.session.add(wallet)
        db.session.flush()
        if starter > Decimal("0.00"):
            db.session.add(
                WalletTransaction(
                    wallet_id=wallet.id,
                    txn_type="ADMIN_CREDIT",
                    amount=starter,
                    balance_after=starter,
                    idempotency_key=f"starter-credit-{user.id}",
                    description="Initial starter simulated credits",
                )
            )
        db.session.commit()
        return wallet
    except IntegrityError:
        db.session.rollback()
        existing = Wallet.query.filter_by(user_id=user.id).first()
        if existing:
            return existing
        raise
    except Exception:
        db.session.rollback()
        raise


def get_wallet_balance(user_id: int) -> Decimal:
    wallet = get_or_create_wallet(user_id)
    return Decimal(wallet.balance).quantize(Decimal("0.01"))


def list_wallet_transactions(user_id: int, limit: int = 50) -> list[WalletTransaction]:
    wallet = get_or_create_wallet(user_id)
    return (
        WalletTransaction.query.filter_by(wallet_id=wallet.id)
        .order_by(WalletTransaction.created_at.desc(), WalletTransaction.id.desc())
        .limit(limit)
        .all()
    )


def admin_credit_wallet(
    admin_id: int,
    user_id: int,
    amount,
    description: str,
    idempotency_key: str,
) -> WalletTransaction:
    """Atomically credit a user's simulated wallet as an authenticated Admin."""
    admin = db.session.get(User, admin_id)
    if not admin or not admin.is_active or admin.role != "admin":
        raise PermissionError("Only an active Admin can credit wallets.")

    target_user = db.session.get(User, user_id)
    if not target_user or not target_user.is_active:
        raise LookupError("Target user not found or inactive.")

    dec_amount = parse_positive_decimal(amount)
    desc_clean = (description or "").strip()
    key_clean = (idempotency_key or "").strip()
    if not desc_clean:
        raise ValueError("Transaction description is required.")
    if not key_clean:
        raise ValueError("Idempotency key is required.")

    wallet = get_or_create_wallet(target_user.id)

    try:
        if WalletTransaction.query.filter_by(idempotency_key=key_clean).first():
            raise ValueError("Duplicate idempotency key: transaction already exists.")

        locked_wallet = Wallet.query.filter_by(id=wallet.id).with_for_update().first()
        current_balance = Decimal(locked_wallet.balance).quantize(Decimal("0.01"))
        if current_balance < Decimal("0.00"):
            raise ValueError("Wallet balance is invalid.")

        new_balance = (current_balance + dec_amount).quantize(Decimal("0.01"))
        locked_wallet.balance = new_balance

        txn = WalletTransaction(
            wallet_id=locked_wallet.id,
            txn_type="ADMIN_CREDIT",
            amount=dec_amount,
            balance_after=new_balance,
            idempotency_key=key_clean,
            description=desc_clean[:255],
        )
        db.session.add(txn)
        db.session.commit()
        return txn
    except Exception:
        db.session.rollback()
        raise


def get_or_create_shipment_escrow(shipment_id: int) -> ShipmentEscrow:
    escrow = ShipmentEscrow.query.filter_by(shipment_id=shipment_id).first()
    if escrow:
        return escrow
    escrow = ShipmentEscrow(
        shipment_id=shipment_id,
        invoice_amount=Decimal("0.00"),
        invoice_status="UNFUNDED",
        transport_amount=Decimal("0.00"),
        transport_status="UNFUNDED",
    )
    db.session.add(escrow)
    db.session.flush()
    return escrow


def configure_shipment_payments(
    shipment_id: int,
    sender_id: int,
    invoice_amount,
    segment_fees: dict[int, object],
) -> ShipmentEscrow:
    """Configure agreed product invoice amount and per-segment transport fees before funding."""
    ship = db.session.get(Shipment, shipment_id)
    if not ship:
        raise LookupError("Shipment not found.")
    if ship.sender_id != sender_id:
        raise PermissionError("Only the shipment sender can configure payments.")
    if ship.status == "DELIVERED":
        raise ValueError("Cannot configure payments on a delivered shipment.")

    dec_invoice = parse_positive_decimal(invoice_amount)
    parsed_fees = {}
    for seg in ship.segments:
        raw_fee = segment_fees.get(seg.id, "0.00")
        parsed_fees[seg.id] = parse_non_negative_decimal(raw_fee)

    try:
        escrow = get_or_create_shipment_escrow(ship.id)
        if escrow.invoice_status != "UNFUNDED" and dec_invoice != Decimal(escrow.invoice_amount).quantize(Decimal("0.01")):
            raise ValueError("Cannot modify product invoice amount after invoice escrow is funded.")
        if escrow.transport_status != "UNFUNDED":
            for seg in ship.segments:
                if parsed_fees[seg.id] != Decimal(seg.transport_fee or 0).quantize(Decimal("0.01")):
                    raise ValueError("Cannot modify segment transport fees after transportation escrow is funded.")

        if escrow.invoice_status == "UNFUNDED":
            escrow.invoice_amount = dec_invoice
        if escrow.transport_status == "UNFUNDED":
            total_transport = Decimal("0.00")
            for seg in ship.segments:
                seg.transport_fee = parsed_fees[seg.id]
                total_transport += parsed_fees[seg.id]
            escrow.transport_amount = total_transport.quantize(Decimal("0.01"))

        db.session.commit()
        return escrow
    except Exception:
        db.session.rollback()
        raise


def _check_idempotent_replay(
    idempotency_key: str,
    wallet_id: int,
    txn_type: str,
    amount: Decimal,
    shipment_id: int = None,
    route_segment_id: int = None,
) -> bool:
    """Return True if exact same operation already recorded; raise ValueError on conflict."""
    existing = WalletTransaction.query.filter_by(idempotency_key=idempotency_key).first()
    if not existing:
        return False
    same_op = (
        existing.wallet_id == wallet_id
        and existing.txn_type == txn_type
        and Decimal(existing.amount).quantize(Decimal("0.01")) == amount
        and existing.shipment_id == shipment_id
        and existing.route_segment_id == route_segment_id
    )
    if not same_op:
        raise ValueError("Conflicting idempotency key for a different financial operation.")
    return True


def fund_transport_escrow(shipment_id: int, sender_id: int, idempotency_key: str = None) -> ShipmentEscrow:
    """Atomically debit Sender wallet and lock transportation escrow for the shipment."""
    ship = db.session.get(Shipment, shipment_id)
    if not ship:
        raise LookupError("Shipment not found.")
    if ship.sender_id != sender_id:
        raise PermissionError("Only the shipment sender can fund transportation escrow.")

    sender_wallet = get_or_create_wallet(sender_id)
    escrow = get_or_create_shipment_escrow(ship.id)
    total_transport = sum((Decimal(s.transport_fee or 0) for s in ship.segments), Decimal("0.00")).quantize(Decimal("0.01"))
    if total_transport <= Decimal("0.00"):
        raise ValueError("Total transportation charge must be greater than zero before funding.")

    key = (idempotency_key or "").strip() or f"transport-lock-{ship.id}"
    try:
        if _check_idempotent_replay(key, sender_wallet.id, "TRANSPORT_ESCROW_LOCK", total_transport, shipment_id=ship.id):
            return escrow
        if escrow.transport_status != "UNFUNDED":
            raise ValueError("Transportation escrow is already funded.")

        locked_wallet = Wallet.query.filter_by(id=sender_wallet.id).with_for_update().first()
        bal = Decimal(locked_wallet.balance).quantize(Decimal("0.01"))
        if bal < total_transport:
            raise ValueError("Insufficient wallet balance to fund transportation escrow.")

        new_bal = (bal - total_transport).quantize(Decimal("0.01"))
        locked_wallet.balance = new_bal
        escrow.transport_amount = total_transport
        escrow.transport_status = "LOCKED"

        db.session.add(
            WalletTransaction(
                wallet_id=locked_wallet.id,
                txn_type="TRANSPORT_ESCROW_LOCK",
                amount=total_transport,
                balance_after=new_bal,
                shipment_id=ship.id,
                idempotency_key=key,
                description=f"Transportation escrow locked for {ship.tracking_number}",
            )
        )
        db.session.commit()
        return escrow
    except Exception:
        db.session.rollback()
        raise


def fund_invoice_escrow(shipment_id: int, receiver_id: int, idempotency_key: str = None) -> ShipmentEscrow:
    """Atomically debit Receiver wallet and lock product invoice escrow for the shipment."""
    ship = db.session.get(Shipment, shipment_id)
    if not ship:
        raise LookupError("Shipment not found.")
    if ship.receiver_id != receiver_id:
        raise PermissionError("Only the assigned receiver can fund the invoice escrow.")

    recv_wallet = get_or_create_wallet(receiver_id)
    escrow = get_or_create_shipment_escrow(ship.id)
    inv_amount = Decimal(escrow.invoice_amount or 0).quantize(Decimal("0.01"))
    if inv_amount <= Decimal("0.00"):
        raise ValueError("Product invoice amount has not been configured by the sender.")

    key = (idempotency_key or "").strip() or f"invoice-lock-{ship.id}"
    try:
        if _check_idempotent_replay(key, recv_wallet.id, "INVOICE_ESCROW_LOCK", inv_amount, shipment_id=ship.id):
            return escrow
        if escrow.invoice_status != "UNFUNDED":
            raise ValueError("Product invoice escrow is already funded.")

        locked_wallet = Wallet.query.filter_by(id=recv_wallet.id).with_for_update().first()
        bal = Decimal(locked_wallet.balance).quantize(Decimal("0.01"))
        if bal < inv_amount:
            raise ValueError("Insufficient wallet balance to fund product invoice escrow.")

        new_bal = (bal - inv_amount).quantize(Decimal("0.01"))
        locked_wallet.balance = new_bal
        escrow.invoice_status = "LOCKED"

        db.session.add(
            WalletTransaction(
                wallet_id=locked_wallet.id,
                txn_type="INVOICE_ESCROW_LOCK",
                amount=inv_amount,
                balance_after=new_bal,
                shipment_id=ship.id,
                idempotency_key=key,
                description=f"Product invoice escrow locked for {ship.tracking_number}",
            )
        )
        db.session.commit()
        return escrow
    except Exception:
        db.session.rollback()
        raise


def payout_segment_in_tx(segment: RouteSegment, transporter_id: int) -> WalletTransaction | None:
    """Credit the active accepted transporter for a completed segment inside the caller's transaction."""
    fee = Decimal(segment.transport_fee or 0).quantize(Decimal("0.01"))
    escrow = ShipmentEscrow.query.filter_by(shipment_id=segment.shipment_id).first()

    if fee <= Decimal("0.00"):
        if escrow and escrow.transport_status in ("LOCKED", "PARTIAL"):
            payable_left = any(
                Decimal(s.transport_fee or 0) > Decimal("0.00") and s.payment_status != "PAID"
                for s in segment.shipment.segments
                if s.id != segment.id
            )
            if not payable_left:
                escrow.transport_status = "SETTLED"
        return None

    if not escrow or escrow.transport_status not in ("LOCKED", "PARTIAL"):
        raise ValueError("Transportation escrow must be funded before completing a payable segment.")
    if segment.status != "COMPLETED":
        raise ValueError("Segment must be COMPLETED before payout.")
    if segment.payment_status == "PAID":
        raise ValueError("This segment has already been paid.")

    active_accepted = TransporterAssignment.query.filter_by(
        route_segment_id=segment.id,
        transporter_id=transporter_id,
        assignment_status="ACCEPTED",
    ).first()
    if not active_accepted:
        raise PermissionError("Only the active accepted transporter can receive segment payout.")

    t_wallet = get_or_create_wallet(transporter_id)
    key = f"seg-payout-{segment.id}"
    if _check_idempotent_replay(
        key, t_wallet.id, "SEGMENT_PAYOUT", fee, shipment_id=segment.shipment_id, route_segment_id=segment.id
    ):
        raise ValueError("Segment payout has already been processed.")

    locked_wallet = Wallet.query.filter_by(id=t_wallet.id).with_for_update().first()
    bal = Decimal(locked_wallet.balance).quantize(Decimal("0.01"))
    new_bal = (bal + fee).quantize(Decimal("0.01"))
    locked_wallet.balance = new_bal
    segment.payment_status = "PAID"

    txn = WalletTransaction(
        wallet_id=locked_wallet.id,
        txn_type="SEGMENT_PAYOUT",
        amount=fee,
        balance_after=new_bal,
        shipment_id=segment.shipment_id,
        route_segment_id=segment.id,
        idempotency_key=key,
        description=f"Segment #{segment.sequence_number} payout for {segment.shipment.tracking_number}",
    )
    db.session.add(txn)

    payable_left = any(
        Decimal(s.transport_fee or 0) > Decimal("0.00") and s.payment_status != "PAID"
        for s in segment.shipment.segments
        if s.id != segment.id
    )
    escrow.transport_status = "SETTLED" if not payable_left else "PARTIAL"
    return txn


def release_invoice_escrow_in_tx(shipment: Shipment) -> WalletTransaction:
    """Release locked product invoice escrow to Sender wallet inside the caller's delivery transaction."""
    escrow = ShipmentEscrow.query.filter_by(shipment_id=shipment.id).first()
    if not escrow or escrow.invoice_status != "LOCKED":
        raise ValueError("Product invoice escrow must be LOCKED before delivery can be confirmed.")

    for seg in shipment.segments:
        if Decimal(seg.transport_fee or 0) > Decimal("0.00") and seg.payment_status != "PAID":
            raise ValueError("All payable route segments must be paid before confirming delivery.")

    inv_amount = Decimal(escrow.invoice_amount or 0).quantize(Decimal("0.01"))
    if inv_amount <= Decimal("0.00"):
        raise ValueError("Invalid invoice escrow amount.")

    s_wallet = get_or_create_wallet(shipment.sender_id)
    key = f"invoice-release-{shipment.id}"
    if _check_idempotent_replay(key, s_wallet.id, "INVOICE_ESCROW_RELEASE", inv_amount, shipment_id=shipment.id):
        raise ValueError("Invoice escrow has already been released.")

    locked_wallet = Wallet.query.filter_by(id=s_wallet.id).with_for_update().first()
    bal = Decimal(locked_wallet.balance).quantize(Decimal("0.01"))
    new_bal = (bal + inv_amount).quantize(Decimal("0.01"))
    locked_wallet.balance = new_bal
    escrow.invoice_status = "RELEASED"

    txn = WalletTransaction(
        wallet_id=locked_wallet.id,
        txn_type="INVOICE_ESCROW_RELEASE",
        amount=inv_amount,
        balance_after=new_bal,
        shipment_id=shipment.id,
        idempotency_key=key,
        description=f"Product invoice escrow released for {shipment.tracking_number}",
    )
    db.session.add(txn)
    return txn
