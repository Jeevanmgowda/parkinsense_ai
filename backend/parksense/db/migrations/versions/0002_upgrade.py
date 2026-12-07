"""Add occupancy_snapshots, emission_savings, scenario_runs, alerts, and indexes."""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_upgrade"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _has_table(inspector, name: str) -> bool:
    return name in inspector.get_table_names()


def _has_index(inspector, table: str, index_name: str) -> bool:
    return any(ix.get("name") == index_name for ix in inspector.get_indexes(table))


def upgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)

    if not _has_table(insp, "occupancy_snapshots"):
        op.create_table(
            "occupancy_snapshots",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("public_id", sa.String(36), nullable=False, unique=True),
            sa.Column("lot_id", sa.Integer(), sa.ForeignKey("parking_lots.id", ondelete="CASCADE"), nullable=False),
            sa.Column("free", sa.Integer(), nullable=False),
            sa.Column("total", sa.Integer(), nullable=False),
            sa.Column("occupancy_pct", sa.Float(), nullable=False),
            sa.Column("source", sa.String(40), nullable=False, server_default="video"),
            sa.Column("data_origin", sa.String(30), nullable=False, server_default="uploaded_video"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_occupancy_snapshots_lot_id", "occupancy_snapshots", ["lot_id"])
        op.create_index("ix_occupancy_snapshots_created_at", "occupancy_snapshots", ["created_at"])

    if not _has_table(insp, "emission_savings"):
        op.create_table(
            "emission_savings",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("public_id", sa.String(36), nullable=False, unique=True),
            sa.Column("lot_id", sa.Integer(), sa.ForeignKey("parking_lots.id", ondelete="CASCADE"), nullable=False),
            sa.Column("slot_id", sa.Integer(), sa.ForeignKey("parking_slots.id", ondelete="SET NULL"), nullable=True),
            sa.Column("search_seconds_unguided", sa.Float(), nullable=False),
            sa.Column("search_seconds_guided", sa.Float(), nullable=False),
            sa.Column("fuel_litres_saved", sa.Float(), nullable=False),
            sa.Column("co2_kg_saved", sa.Float(), nullable=False),
            sa.Column("data_origin", sa.String(30), nullable=False, server_default="uploaded_video"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_emission_savings_lot_id", "emission_savings", ["lot_id"])
        op.create_index("ix_emission_savings_slot_id", "emission_savings", ["slot_id"])
        op.create_index("ix_emission_savings_created_at", "emission_savings", ["created_at"])

    if not _has_table(insp, "scenario_runs"):
        op.create_table(
            "scenario_runs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("public_id", sa.String(36), nullable=False, unique=True),
            sa.Column("lot_id", sa.Integer(), sa.ForeignKey("parking_lots.id", ondelete="SET NULL"), nullable=True),
            sa.Column("name", sa.String(160), nullable=False, server_default="Scenario"),
            sa.Column("params_json", JSONType, nullable=False),
            sa.Column("guided_json", JSONType, nullable=False),
            sa.Column("unguided_json", JSONType, nullable=False),
            sa.Column("savings_json", JSONType, nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_scenario_runs_lot_id", "scenario_runs", ["lot_id"])
        op.create_index("ix_scenario_runs_created_at", "scenario_runs", ["created_at"])

    if not _has_table(insp, "alerts"):
        op.create_table(
            "alerts",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("public_id", sa.String(36), nullable=False, unique=True),
            sa.Column("lot_id", sa.Integer(), sa.ForeignKey("parking_lots.id", ondelete="CASCADE"), nullable=True),
            sa.Column("level", sa.String(20), nullable=False, server_default="info"),
            sa.Column("category", sa.String(40), nullable=False, server_default="system"),
            sa.Column("message", sa.Text(), nullable=False),
            sa.Column("acknowledged", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_alerts_lot_id", "alerts", ["lot_id"])
        op.create_index("ix_alerts_created_at", "alerts", ["created_at"])

    insp = sa.inspect(bind)
    for table, idx, cols in [
        ("occupancy_events", "ix_occupancy_events_lot_timestamp", ["lot_id", "timestamp"]),
        ("occupancy_events", "ix_occupancy_events_slot_timestamp", ["slot_id", "timestamp"]),
        ("occupancy_snapshots", "ix_occupancy_snapshots_lot_created", ["lot_id", "created_at"]),
        ("emission_savings", "ix_emission_savings_lot_created", ["lot_id", "created_at"]),
    ]:
        if _has_table(insp, table) and not _has_index(insp, table, idx):
            op.create_index(idx, table, cols)


def downgrade():
    for idx, table in [
        ("ix_emission_savings_lot_created", "emission_savings"),
        ("ix_occupancy_snapshots_lot_created", "occupancy_snapshots"),
        ("ix_occupancy_events_slot_timestamp", "occupancy_events"),
        ("ix_occupancy_events_lot_timestamp", "occupancy_events"),
    ]:
        op.drop_index(idx, table_name=table)
    op.drop_table("alerts")
    op.drop_table("scenario_runs")
    op.drop_table("emission_savings")
    op.drop_table("occupancy_snapshots")
