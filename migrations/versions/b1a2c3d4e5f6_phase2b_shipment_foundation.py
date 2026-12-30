"""add phase 2b shipment foundation and widen user role

Revision ID: b1a2c3d4e5f6
Revises: 8ef8972740dc
Create Date: 2026-12-30 15:35:00.000000

"""
from alembic import op
import sqlalchemy as sa


revision = "b1a2c3d4e5f6"
down_revision = "8ef8972740dc"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column(
            "role",
            existing_type=sa.String(length=10),
            type_=sa.String(length=20),
            existing_nullable=True,
        )

    if not inspector.has_table("hubs"):
        op.create_table(
            "hubs",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("hub_name", sa.String(length=120), nullable=False),
            sa.Column("city", sa.String(length=80), nullable=False),
            sa.Column("region", sa.String(length=60), nullable=False),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("hub_name"),
        )
        op.create_index("ix_hubs_region", "hubs", ["region"], unique=False)

    if not inspector.has_table("shipments"):
        op.create_table(
            "shipments",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("tracking_number", sa.String(length=64), nullable=False),
            sa.Column("sender_id", sa.Integer(), nullable=False),
            sa.Column("receiver_id", sa.Integer(), nullable=False),
            sa.Column("source", sa.String(length=120), nullable=False),
            sa.Column("destination", sa.String(length=120), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["receiver_id"], ["users.id"]),
            sa.ForeignKeyConstraint(["sender_id"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("tracking_number"),
        )
        op.create_index("ix_shipments_receiver_id", "shipments", ["receiver_id"], unique=False)
        op.create_index("ix_shipments_sender_id", "shipments", ["sender_id"], unique=False)
        op.create_index("ix_shipments_status", "shipments", ["status"], unique=False)
        op.create_index("ix_shipments_tracking_number", "shipments", ["tracking_number"], unique=True)

    if not inspector.has_table("shipment_items"):
        op.create_table(
            "shipment_items",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("shipment_id", sa.Integer(), nullable=False),
            sa.Column("product_name", sa.String(length=120), nullable=False),
            sa.Column("quantity", sa.Integer(), nullable=False),
            sa.Column("declared_value", sa.Float(), nullable=True),
            sa.ForeignKeyConstraint(["shipment_id"], ["shipments.id"]),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_shipment_items_shipment_id", "shipment_items", ["shipment_id"], unique=False)

    if not inspector.has_table("route_segments"):
        op.create_table(
            "route_segments",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("shipment_id", sa.Integer(), nullable=False),
            sa.Column("sequence_number", sa.Integer(), nullable=False),
            sa.Column("source_hub_id", sa.Integer(), nullable=False),
            sa.Column("destination_hub_id", sa.Integer(), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.ForeignKeyConstraint(["destination_hub_id"], ["hubs.id"]),
            sa.ForeignKeyConstraint(["shipment_id"], ["shipments.id"]),
            sa.ForeignKeyConstraint(["source_hub_id"], ["hubs.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("shipment_id", "sequence_number", name="uq_route_segment_seq"),
        )
        op.create_index("ix_route_segments_shipment_id", "route_segments", ["shipment_id"], unique=False)

    if not inspector.has_table("transporter_assignments"):
        op.create_table(
            "transporter_assignments",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("route_segment_id", sa.Integer(), nullable=False),
            sa.Column("transporter_id", sa.Integer(), nullable=False),
            sa.Column("assignment_status", sa.String(length=20), nullable=False),
            sa.Column("assigned_at", sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(["route_segment_id"], ["route_segments.id"]),
            sa.ForeignKeyConstraint(["transporter_id"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_transporter_assignments_route_segment_id", "transporter_assignments", ["route_segment_id"], unique=False)
        op.create_index("ix_transporter_assignments_transporter_id", "transporter_assignments", ["transporter_id"], unique=False)

    if not inspector.has_table("shipment_events"):
        op.create_table(
            "shipment_events",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("shipment_id", sa.Integer(), nullable=False),
            sa.Column("route_segment_id", sa.Integer(), nullable=True),
            sa.Column("actor_id", sa.Integer(), nullable=False),
            sa.Column("sequence_number", sa.Integer(), nullable=False),
            sa.Column("event_type", sa.String(length=40), nullable=False),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column("timestamp", sa.DateTime(), nullable=False),
            sa.Column("previous_event_hash", sa.String(length=64), nullable=True),
            sa.Column("event_hash", sa.String(length=64), nullable=True),
            sa.ForeignKeyConstraint(["actor_id"], ["users.id"]),
            sa.ForeignKeyConstraint(["route_segment_id"], ["route_segments.id"]),
            sa.ForeignKeyConstraint(["shipment_id"], ["shipments.id"], ondelete="RESTRICT"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("shipment_id", "sequence_number", name="uq_shipment_event_seq"),
        )
        op.create_index("ix_shipment_events_route_segment_id", "shipment_events", ["route_segment_id"], unique=False)
        op.create_index("ix_shipment_events_shipment_id", "shipment_events", ["shipment_id"], unique=False)


def downgrade():
    op.drop_index("ix_shipment_events_shipment_id", table_name="shipment_events")
    op.drop_index("ix_shipment_events_route_segment_id", table_name="shipment_events")
    op.drop_table("shipment_events")

    op.drop_index("ix_transporter_assignments_transporter_id", table_name="transporter_assignments")
    op.drop_index("ix_transporter_assignments_route_segment_id", table_name="transporter_assignments")
    op.drop_table("transporter_assignments")

    op.drop_index("ix_route_segments_shipment_id", table_name="route_segments")
    op.drop_table("route_segments")

    op.drop_index("ix_shipment_items_shipment_id", table_name="shipment_items")
    op.drop_table("shipment_items")

    op.drop_index("ix_shipments_tracking_number", table_name="shipments")
    op.drop_index("ix_shipments_status", table_name="shipments")
    op.drop_index("ix_shipments_sender_id", table_name="shipments")
    op.drop_index("ix_shipments_receiver_id", table_name="shipments")
    op.drop_table("shipments")

    op.drop_index("ix_hubs_region", table_name="hubs")
    op.drop_table("hubs")

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column(
            "role",
            existing_type=sa.String(length=20),
            type_=sa.String(length=10),
            existing_nullable=True,
        )
