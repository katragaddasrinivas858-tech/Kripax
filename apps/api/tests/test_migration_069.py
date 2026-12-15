"""Migration 069: tailoring_sessions.fluency_grades holds per-bullet fluency
grades and polish billing, NULL for sessions tailored before it existed."""
import importlib.util
import pathlib
import re
import uuid

import asyncpg
import pytest

VERSIONS = pathlib.Path(__file__).parents[1] / "alembic/versions"
DB = "m069"

spec = importlib.util.spec_from_file_location("m069", VERSIONS / "069_fluency_grades.py")
M069 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M069)


def test_migration_069_chains_from_068():
    assert (M069.revision, M069.down_revision) == ("069", "068")


def test_the_sql_has_no_colon_words_sqlalchemy_would_take_for_parameters():
    for sql in (M069.UPGRADE_SQL, M069.DOWNGRADE_SQL):
        assert not re.search(r"(?<![:\w\\]):\w", sql)


def test_tailoring_session_model_has_the_fluency_grades_column():
    from app.db.models import TailoringSession
    assert "fluency_grades" in TailoringSession.__table__.columns
    assert TailoringSession.__table__.columns["fluency_grades"].nullable


def _on_database(uri: str, name: str) -> str:
    from urllib.parse import urlsplit, urlunsplit

    return urlunsplit(urlsplit(uri)._replace(path="/" + name))


@pytest.fixture
async def conn(pg_uri):
    server = pg_uri.replace("postgresql+asyncpg://", "postgresql://")
    admin = await asyncpg.connect(server)
    await admin.execute(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)")
    await admin.execute(f"CREATE DATABASE {DB}")
    c = await asyncpg.connect(_on_database(server, DB))
    await c.execute("""
        CREATE TABLE tailoring_sessions (id uuid PRIMARY KEY, user_id uuid NOT NULL, jd_id uuid NOT NULL);
    """)
    yield c
    await c.close()
    await admin.execute(f"DROP DATABASE {DB} WITH (FORCE)")
    await admin.close()


async def test_upgrade_adds_a_nullable_jsonb_column(conn):
    await conn.execute(M069.UPGRADE_SQL)
    col = await conn.fetchrow(
        "SELECT data_type, is_nullable FROM information_schema.columns "
        "WHERE table_name = 'tailoring_sessions' AND column_name = 'fluency_grades'"
    )
    assert col["data_type"] == "jsonb"
    assert col["is_nullable"] == "YES"


async def test_an_existing_session_survives_the_upgrade_with_fluency_grades_null(conn):
    session = uuid.uuid4()
    await conn.execute(
        "INSERT INTO tailoring_sessions VALUES ($1, $2, $3)", session, uuid.uuid4(), uuid.uuid4()
    )
    await conn.execute(M069.UPGRADE_SQL)
    assert await conn.fetchval(
        "SELECT fluency_grades FROM tailoring_sessions WHERE id = $1", session
    ) is None


async def test_running_it_twice_changes_nothing_and_downgrade_removes_it(conn):
    await conn.execute(M069.UPGRADE_SQL)
    await conn.execute(M069.UPGRADE_SQL)
    await conn.execute(M069.DOWNGRADE_SQL)
    cols = await conn.fetch(
        "SELECT column_name FROM information_schema.columns WHERE column_name = 'fluency_grades'"
    )
    assert cols == []
