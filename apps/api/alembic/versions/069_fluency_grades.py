"""tailoring_sessions.fluency_grades: per-bullet fluency grades and polish billing

Revision ID: 069
Revises: 068
Create Date: 2026-12-13 00:00:00.000000

{"points": {bullet_id: {"grade_before", "grade_after", "target",
"llm_band_before", "llm_band_after", "deductions_before", "deductions_after",
"outcome", "shortfall_reason"}}, "polish": {"needed", "credits_charged",
"skipped"}} from services/fluency_grader. An envelope rather than a flat
{bullet_id: ...} map because the per-point records alone can't reconstruct
what was actually billed: the polish charge is min(5, ceil(needed/4))
normally, but 0 when the user's balance couldn't cover it, so re-deriving it
from "needed" at read time would report a charge that was never made.
Recording credits_charged alongside the grades keeps the billed fact where
the grades are, and keeps the web app from duplicating the surcharge formula
in TypeScript, where the two would drift. NULL for sessions tailored before
this was persisted.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "069"
down_revision: Union[str, None] = "068"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

UPGRADE_SQL = """
DO $$
BEGIN
  ALTER TABLE public.tailoring_sessions ADD COLUMN IF NOT EXISTS fluency_grades jsonb;
END $$;
"""

DOWNGRADE_SQL = """
DO $$
BEGIN
  ALTER TABLE public.tailoring_sessions DROP COLUMN IF EXISTS fluency_grades;
END $$;
"""


def upgrade() -> None:
    op.execute(UPGRADE_SQL)


def downgrade() -> None:
    op.execute(DOWNGRADE_SQL)
