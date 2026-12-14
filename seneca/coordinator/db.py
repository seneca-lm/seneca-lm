"""SQLAlchemy 2.0 relational schema for SENECA Coordinator.

Works seamlessly with PostgreSQL 16 (production on Hetzner CPX21, using
`SELECT ... FOR UPDATE SKIP LOCKED` for contention-free lease allocation)
and SQLite (zero-cost local development & automated pytest suites).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    inspect,
    text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    handle: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    provider: Mapped[str] = mapped_column(String(16), default="anon")  # anon | github | discord
    provider_uid: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    public_key_hex: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    api_key_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    trust_score: Mapped[float] = mapped_column(Float, default=15.0)
    streak: Mapped[int] = mapped_column(Integer, default=0)
    is_quarantined: Mapped[bool] = mapped_column(Boolean, default=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    rounds_accepted: Mapped[int] = mapped_column(Integer, default=0)
    rounds_rejected: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    workers: Mapped[list["Worker"]] = relationship(back_populates="user")


class Worker(Base):
    __tablename__ = "workers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    gpu_name: Mapped[str] = mapped_column(String(128), default="Unknown GPU")
    gpu_vram_gb: Mapped[float] = mapped_column(Float, default=8.0)
    backend: Mapped[str] = mapped_column(String(16), default="cuda")  # cuda | rocm | mps | cpu
    os_name: Mapped[str] = mapped_column(String(32), default="linux")
    ip_hash: Mapped[str] = mapped_column(String(64), index=True)
    tok_per_sec: Mapped[float] = mapped_column(Float, default=0.0)
    last_heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped["User"] = relationship(back_populates="workers")


class Run(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    manifest_json: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(24), default="active")  # active | paused | completed
    current_round: Mapped[int] = mapped_column(Integer, default=0)
    global_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latest_checkpoint_key: Mapped[str] = mapped_column(String(256), default="")
    latest_checkpoint_sha256: Mapped[str] = mapped_column(String(128), default="")
    latest_val_ppl: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DatasetShard(Base):
    __tablename__ = "dataset_shards"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    shard_index: Mapped[int] = mapped_column(Integer, index=True)
    object_key: Mapped[str] = mapped_column(String(256))
    sha256: Mapped[str] = mapped_column(String(128))
    num_tokens: Mapped[int] = mapped_column(Integer, default=33_554_432)
    next_offset_tokens: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)  # pending | leased | completed
    lease_count: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (Index("ix_shards_run_status", "run_id", "status", "shard_index"),)


class Lease(Base):
    __tablename__ = "leases"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    shard_id: Mapped[int] = mapped_column(ForeignKey("dataset_shards.id"), index=True)
    worker_id: Mapped[str] = mapped_column(ForeignKey("workers.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    base_round: Mapped[int] = mapped_column(Integer, default=0)
    subshard_offset_tokens: Mapped[int] = mapped_column(Integer, default=0)
    subshard_tokens: Mapped[int] = mapped_column(Integer, default=16_384_000)
    delta_object_key: Mapped[str] = mapped_column(String(256))
    max_upload_bytes: Mapped[int] = mapped_column(Integer, default=550 * 1024 * 1024)
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)  # active | submitted | expired | revoked
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Submission(Base):
    __tablename__ = "submissions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    lease_id: Mapped[str] = mapped_column(ForeignKey("leases.id"), unique=True, index=True)
    worker_id: Mapped[str] = mapped_column(ForeignKey("workers.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    base_round: Mapped[int] = mapped_column(Integer, default=0)
    target_round: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    delta_object_key: Mapped[str] = mapped_column(String(256))
    delta_sha256: Mapped[str] = mapped_column(String(128))
    delta_bytes: Mapped[int] = mapped_column(Integer, default=0)
    tokens_processed: Mapped[int] = mapped_column(Integer, default=0)
    inner_loss: Mapped[float] = mapped_column(Float, default=0.0)
    tok_per_sec: Mapped[float] = mapped_column(Float, default=0.0)
    # pending | accepted | rejected_numerical | rejected_cosine | rejected_bisection | rejected_stale
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    cosine_sim: Mapped[float | None] = mapped_column(Float, nullable=True)
    norm_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class RoundMetric(Base):
    __tablename__ = "round_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    round_number: Mapped[int] = mapped_column(Integer, index=True)
    global_tokens: Mapped[int] = mapped_column(Integer, default=0)
    mean_inner_loss: Mapped[float] = mapped_column(Float, default=0.0)
    val_ppl_before: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_ppl_after: Mapped[float | None] = mapped_column(Float, nullable=True)
    accepted_count: Mapped[int] = mapped_column(Integer, default=0)
    quarantined_count: Mapped[int] = mapped_column(Integer, default=0)
    bisection_triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    community_tok_per_sec: Mapped[float] = mapped_column(Float, default=0.0)
    checkpoint_key: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BugReport(Base):
    __tablename__ = "bug_reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), default="bug", index=True)  # crash | bug
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)  # open | resolved
    handle: Mapped[str] = mapped_column(String(64), default="")
    summary: Mapped[str] = mapped_column(String(240), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    os_name: Mapped[str] = mapped_column(String(64), default="")
    gpu_name: Mapped[str] = mapped_column(String(120), default="")
    gpu_vram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    backend: Mapped[str] = mapped_column(String(32), default="")
    python_version: Mapped[str] = mapped_column(String(32), default="")
    torch_version: Mapped[str] = mapped_column(String(48), default="")
    seneca_version: Mapped[str] = mapped_column(String(32), default="")
    traceback: Mapped[str] = mapped_column(Text, default="")
    log_tail: Mapped[str] = mapped_column(Text, default="")
    ip_hash: Mapped[str] = mapped_column(String(64), default="", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class ModelSample(Base):
    __tablename__ = "model_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    round_number: Mapped[int] = mapped_column(Integer, index=True)
    global_tokens: Mapped[int] = mapped_column(Integer, default=0)
    val_ppl: Mapped[float | None] = mapped_column(Float, nullable=True)
    samples_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class BenchmarkResult(Base):
    __tablename__ = "benchmark_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    round_number: Mapped[int] = mapped_column(Integer, index=True)
    global_tokens: Mapped[int] = mapped_column(Integer, default=0)
    val_ppl: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_samples: Mapped[int] = mapped_column(Integer, default=200)
    avg_score: Mapped[float] = mapped_column(Float, default=0.0)
    scores_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


def create_db_engine(database_url: str):
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA busy_timeout=15000;")
            cursor.close()
    return engine


def init_db(database_url: str) -> sessionmaker[Session]:
    engine = create_db_engine(database_url)
    Base.metadata.create_all(engine)
    # Safe idempotent migration for pre-existing databases lacking next_offset_tokens
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("dataset_shards")}
        if "next_offset_tokens" not in cols:
            with engine.begin() as conn:
                conn.execute(
                    text("ALTER TABLE dataset_shards ADD COLUMN next_offset_tokens INTEGER NOT NULL DEFAULT 0")
                )
    except Exception:
        pass
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def session_scope(SessionLocal: sessionmaker[Session]) -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
