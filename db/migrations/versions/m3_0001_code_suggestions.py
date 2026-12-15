"""M3: code_suggestions columns that M3 fills and the ones M4 will.

Revision ID: m3_0001
Revises: m2_0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "m3_0001"
down_revision = "m2_0001"
branch_labels = None
depends_on = None

BANDS = ("auto", "review", "low")


def upgrade():
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = set(insp.get_table_names())

    band = postgresql.ENUM(*BANDS, name="suggestion_band", create_type=False)
    band.create(bind, checkfirst=True)

    if "code_suggestions" not in tables:
        op.create_table(
            "code_suggestions",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
            sa.Column(
                "document_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("documents.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "entity_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("entities.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("icd10_code", sa.String(8), nullable=False),
            sa.Column("description", sa.Text()),
            sa.Column("rank", sa.SmallInteger(), nullable=False),
            sa.Column("raw_score", sa.Float(), nullable=False),
            sa.Column("calibrated_conf", sa.Float(), nullable=True),
            sa.Column("band", band, nullable=True),
            sa.Column("justification_md", sa.Text(), nullable=True),
            sa.Column("grounded", sa.Boolean(), nullable=True),
            sa.Column("evidence_spans", postgresql.JSONB(), nullable=False),
            sa.Column("provenance", postgresql.JSONB(), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
            ),
        )
    else:
        existing_cols = {c["name"]: c for c in insp.get_columns("code_suggestions")}
        pk_cols = set(
            (insp.get_pk_constraint("code_suggestions") or {}).get(
                "constrained_columns"
            )
            or []
        )
        m3_columns = [
            ("id", postgresql.UUID(as_uuid=True), {"nullable": True}),
            ("document_id", postgresql.UUID(as_uuid=True), {"nullable": True}),
            ("entity_id", postgresql.UUID(as_uuid=True), {"nullable": True}),
            ("icd10_code", sa.String(8), {"nullable": True}),
            ("description", sa.Text(), {"nullable": True}),
            ("rank", sa.SmallInteger(), {"nullable": True}),
            ("raw_score", sa.Float(), {"nullable": True}),
            ("calibrated_conf", sa.Float(), {"nullable": True}),
            ("band", band, {"nullable": True}),
            ("justification_md", sa.Text(), {"nullable": True}),
            ("grounded", sa.Boolean(), {"nullable": True}),
            ("evidence_spans", postgresql.JSONB(), {"nullable": True}),
            ("provenance", postgresql.JSONB(), {"nullable": True}),
            (
                "created_at",
                sa.DateTime(timezone=True),
                {"server_default": sa.func.now(), "nullable": True},
            ),
        ]
        m3_names = {name for name, _, _ in m3_columns}
        for name, col_type, kw in m3_columns:
            if name not in existing_cols:
                op.add_column("code_suggestions", sa.Column(name, col_type, **kw))

        for name, info in existing_cols.items():
            if name in m3_names:
                continue
            if name in pk_cols:
                op.alter_column(
                    "code_suggestions",
                    name,
                    server_default=sa.text(
                        "md5(random()::text || clock_timestamp()::text)::uuid"
                    ),
                )
            elif not info.get("nullable", True):
                op.alter_column("code_suggestions", name, nullable=True)

    insp = sa.inspect(bind)
    existing_idx = {ix["name"] for ix in insp.get_indexes("code_suggestions")}
    if "ix_code_suggestions_document_band" not in existing_idx:
        op.create_index(
            "ix_code_suggestions_document_band",
            "code_suggestions",
            ["document_id", "band"],
        )

    existing_uq = {uq["name"] for uq in insp.get_unique_constraints("code_suggestions")}
    if "uq_suggestion_entity_rank" not in existing_uq:
        op.create_unique_constraint(
            "uq_suggestion_entity_rank",
            "code_suggestions",
            ["entity_id", "rank"],
        )

    if "icd10_codes" not in tables:
        op.create_table(
            "icd10_codes",
            sa.Column("code", sa.String(8), primary_key=True),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column("chapter", sa.Text()),
            sa.Column("block", sa.Text()),
            sa.Column("category", sa.String(3), index=True),
            sa.Column("billable", sa.Boolean(), nullable=False),
            sa.Column("excludes1", postgresql.JSONB()),
            sa.Column("synonyms", postgresql.JSONB()),
        )


def downgrade():
    op.drop_table("icd10_codes")
    op.drop_table("code_suggestions")
    postgresql.ENUM(name="suggestion_band").drop(op.get_bind(), checkfirst=True)