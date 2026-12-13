"""M2: documents, entities (with normalized_text), and pipeline_runs (Decision D6).

Revision ID: m2_0001
Revises: None
"""
from alembic import op

revision = "m2_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id UUID PRIMARY KEY,
            doc_type TEXT NOT NULL DEFAULT 'discharge',
            deid_text TEXT,
            status TEXT NOT NULL DEFAULT 'ready',
            version INT NOT NULL DEFAULT 1,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS entities (
            id UUID PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            text TEXT NOT NULL,
            label TEXT NOT NULL,
            start_char INT NOT NULL,
            end_char INT NOT NULL,
            section TEXT,
            assertion TEXT NOT NULL,
            concept_id TEXT,
            ner_conf DOUBLE PRECISION,
            normalized_text TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )
    op.execute(
        "ALTER TABLE entities ADD COLUMN IF NOT EXISTS normalized_text TEXT;"
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id UUID PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            stage TEXT NOT NULL,
            status TEXT NOT NULL,
            model_versions JSONB NOT NULL DEFAULT '{}'::jsonb,
            started_at TIMESTAMPTZ NOT NULL,
            finished_at TIMESTAMPTZ NOT NULL
        );
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS pipeline_runs;")
    op.execute("DROP TABLE IF EXISTS entities;")
    op.execute("DROP TABLE IF EXISTS documents;")