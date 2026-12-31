"""add phase 5b1 wallet, wallet_transactions, shipment_escrows, and route_segment fee cols

Revision ID: d3e4f5a6b7c8
Revises: c2d3e4f5a6b7
Create Date: 2026-12-31 05:20:00.000000

"""
from alembic import op
import sqlalchemy as sa


revision = "d3e4f5a6b7c8"
down_revision = "c2d3e4f5a6b7"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("wallets"):
        op.create_table(
            "wallets",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("balance", sa.Numeric(precision=14, scale=2), nullable=False),
            sa.Column("currency", sa.String(length=16), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.CheckConstraint("balance >= 0", name="ck_wallets_balance_nonneg"),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("user_id"),
        )
        op.create_index("ix_wallets_user_id", "wallets", ["user_id"], unique=True)

    if not inspector.has_table("wallet_transactions"):
        op.create_table(
            "wallet_transactions",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("wallet_id", sa.Integer(), nullable=False),
            sa.Column("txn_type", sa.String(length=32), nullable=False),
            sa.Column("amount", sa.Numeric(precision=14, scale=2), nullable=False),
            sa.Column("balance_after", sa.Numeric(precision=14, scale=2), nullable=False),
            sa.Column("shipment_id", sa.Integer(), nullable=True),
            sa.Column("route_segment_id", sa.Integer(), nullable=True),
            sa.Column("idempotency_key", sa.String(length=80), nullable=False),
            sa.Column("description", sa.String(length=255), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.CheckConstraint("amount > 0", name="ck_wallet_txns_amount_pos"),
            sa.ForeignKeyConstraint(["route_segment_id"], ["route_segments.id"]),
            sa.ForeignKeyConstraint(["shipment_id"], ["shipments.id"]),
            sa.ForeignKeyConstraint(["wallet_id"], ["wallets.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("idempotency_key"),
        )
        op.create_index("ix_wallet_transactions_shipment_id", "wallet_transactions", ["shipment_id"], unique=False)
        op.create_index("ix_wallet_transactions_txn_type", "wallet_transactions", ["txn_type"], unique=False)
        op.create_index("ix_wallet_transactions_wallet_id", "wallet_transactions", ["wallet_id"], unique=False)

    if not inspector.has_table("shipment_escrows"):
        op.create_table(
            "shipment_escrows",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("shipment_id", sa.Integer(), nullable=False),
            sa.Column("invoice_amount", sa.Numeric(precision=14, scale=2), nullable=False),
            sa.Column("invoice_status", sa.String(length=20), nullable=False),
            sa.Column("transport_amount", sa.Numeric(precision=14, scale=2), nullable=False),
            sa.Column("transport_status", sa.String(length=20), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["shipment_id"], ["shipments.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("shipment_id"),
        )
        op.create_index("ix_shipment_escrows_shipment_id", "shipment_escrows", ["shipment_id"], unique=True)

    seg_cols = {c["name"] for c in inspector.get_columns("route_segments")}
    with op.batch_alter_table("route_segments", schema=None) as batch_op:
        if "transport_fee" not in seg_cols:
            batch_op.add_column(
                sa.Column("transport_fee", sa.Numeric(precision=14, scale=2), nullable=False, server_default="0.00")
            )
        if "payment_status" not in seg_cols:
            batch_op.add_column(
                sa.Column("payment_status", sa.String(length=20), nullable=False, server_default="UNPAID")
            )


def downgrade():
    with op.batch_alter_table("route_segments", schema=None) as batch_op:
        batch_op.drop_column("payment_status")
        batch_op.drop_column("transport_fee")

    op.drop_index("ix_shipment_escrows_shipment_id", table_name="shipment_escrows")
    op.drop_table("shipment_escrows")

    op.drop_index("ix_wallet_transactions_wallet_id", table_name="wallet_transactions")
    op.drop_index("ix_wallet_transactions_txn_type", table_name="wallet_transactions")
    op.drop_index("ix_wallet_transactions_shipment_id", table_name="wallet_transactions")
    op.drop_table("wallet_transactions")

    op.drop_index("ix_wallets_user_id", table_name="wallets")
    op.drop_table("wallets")
