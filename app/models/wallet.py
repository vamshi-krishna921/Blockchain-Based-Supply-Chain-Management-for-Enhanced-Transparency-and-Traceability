from datetime import datetime
from decimal import Decimal
from ..extensions import db


class Wallet(db.Model):
    __tablename__ = "wallets"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False, index=True)
    balance = db.Column(db.Numeric(14, 2), nullable=False, default=Decimal("0.00"))
    currency = db.Column(db.String(16), nullable=False, default="SIM_INR")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (db.CheckConstraint("balance >= 0", name="ck_wallets_balance_nonneg"),)

    user = db.relationship("User", backref=db.backref("wallet", uselist=False))
    transactions = db.relationship(
        "WalletTransaction",
        backref="wallet",
        order_by="WalletTransaction.created_at.desc()",
        lazy="dynamic",
    )


class WalletTransaction(db.Model):
    __tablename__ = "wallet_transactions"
    id = db.Column(db.Integer, primary_key=True)
    wallet_id = db.Column(db.Integer, db.ForeignKey("wallets.id"), nullable=False, index=True)
    txn_type = db.Column(db.String(32), nullable=False, index=True)
    amount = db.Column(db.Numeric(14, 2), nullable=False)
    balance_after = db.Column(db.Numeric(14, 2), nullable=False)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.id"), nullable=True, index=True)
    route_segment_id = db.Column(db.Integer, db.ForeignKey("route_segments.id"), nullable=True)
    idempotency_key = db.Column(db.String(80), unique=True, nullable=False)
    description = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    __table_args__ = (db.CheckConstraint("amount > 0", name="ck_wallet_txns_amount_pos"),)


class ShipmentEscrow(db.Model):
    __tablename__ = "shipment_escrows"
    id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.id"), unique=True, nullable=False, index=True)
    invoice_amount = db.Column(db.Numeric(14, 2), nullable=False, default=Decimal("0.00"))
    invoice_status = db.Column(db.String(20), nullable=False, default="UNFUNDED")
    transport_amount = db.Column(db.Numeric(14, 2), nullable=False, default=Decimal("0.00"))
    transport_status = db.Column(db.String(20), nullable=False, default="UNFUNDED")
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    shipment = db.relationship("Shipment", backref=db.backref("escrow", uselist=False))
