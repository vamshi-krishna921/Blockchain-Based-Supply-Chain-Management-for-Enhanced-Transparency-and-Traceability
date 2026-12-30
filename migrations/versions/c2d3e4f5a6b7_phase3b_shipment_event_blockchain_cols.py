"""add phase 3b blockchain anchoring columns to shipment_events

Revision ID: c2d3e4f5a6b7
Revises: b1a2c3d4e5f6
Create Date: 2026-12-30 15:40:00.000000

"""
from alembic import op
import sqlalchemy as sa


revision = "c2d3e4f5a6b7"
down_revision = "b1a2c3d4e5f6"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = {c["name"] for c in inspector.get_columns("shipment_events")}

    with op.batch_alter_table("shipment_events", schema=None) as batch_op:
        if "blockchain_status" not in existing:
            batch_op.add_column(
                sa.Column("blockchain_status", sa.String(length=20), nullable=False, server_default="PENDING")
            )
        if "blockchain_tx_hash" not in existing:
            batch_op.add_column(sa.Column("blockchain_tx_hash", sa.String(length=66), nullable=True))
            batch_op.create_unique_constraint("uq_shipment_events_blockchain_tx_hash", ["blockchain_tx_hash"])
        if "block_number" not in existing:
            batch_op.add_column(sa.Column("block_number", sa.BigInteger(), nullable=True))


def downgrade():
    with op.batch_alter_table("shipment_events", schema=None) as batch_op:
        batch_op.drop_constraint("uq_shipment_events_blockchain_tx_hash", type_="unique")
        batch_op.drop_column("block_number")
        batch_op.drop_column("blockchain_tx_hash")
        batch_op.drop_column("blockchain_status")
