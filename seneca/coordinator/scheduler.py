"""Contention-free Shard Lease Scheduler, TTL Recovery & VRAM Sub-Shard Sizer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import threading
import uuid

_SQLITE_LEASE_LOCK = threading.Lock()

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from seneca.coordinator.db import DatasetShard, Lease, Run, Submission, User, Worker, utcnow
from seneca.shared.manifest import RunManifest
from seneca.shared.trust import tier_for_score, update_trust_score


def subshard_tokens_for_vram(gpu_vram_gb: float, manifest: RunManifest) -> int:
    """Fallback VRAM-based work-unit sizer when a worker has not reported measured tok/s yet."""
    base = manifest.inner_steps * manifest.effective_batch_tokens
    if gpu_vram_gb >= 22.0:
        return base
    if gpu_vram_gb >= 14.0:
        return max(manifest.effective_batch_tokens * 64, int(base * 0.75))
    return max(manifest.effective_batch_tokens * 32, int(base * 0.5))


def subshard_tokens_for_worker(
    worker: Worker,
    manifest: RunManifest,
    target_round_sec: float = 1400.0,
    max_fleet_tok_s: float = 0.0,
) -> int:
    """Sizes local inner steps using DyLU (arXiv:2401.09135 Eq. 6) + target wall-clock cap.

    Slower GPUs run proportionally fewer inner steps (`v(w) / v_max * H`) so heterogeneous
    clusters (e.g. A100 + RTX 4090 + RTX 3090 + R9700 + 8GB GPU) finish synchronously with minimal staleness!
    """
    eff_batch = max(1, int(manifest.effective_batch_tokens))
    max_steps = max(1, int(manifest.inner_steps))
    tok_s = float(worker.tok_per_sec or 0.0)
    if tok_s > 0.0:
        min_steps = min(max_steps, max(16, max_steps // 4))
        est_wall = int(round((tok_s * target_round_sec) / eff_batch))
        steps = min(max_steps, est_wall)
        if getattr(manifest, "dylu_enabled", True) and max_fleet_tok_s > tok_s * 1.15:
            dylu_steps = int(round((tok_s / max_fleet_tok_s) * max_steps))
            steps = min(steps, dylu_steps)
        steps = max(min_steps, min(max_steps, steps))
        return steps * eff_batch
    return subshard_tokens_for_vram(float(worker.gpu_vram_gb or 8.0), manifest)


def _ensure_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def recover_expired_leases(db: Session, run: Run, manifest: RunManifest) -> int:
    """Reclaims timed-out leases (TTL or missed heartbeat) back to the pending shard pool.

    Workers that vanish without submitting lose 5 Trust Score points, preventing
    shard-hoarding denial-of-service attacks while tolerating normal consumer disconnects.
    """
    now = utcnow()
    hb_cutoff = now - timedelta(seconds=manifest.heartbeat_timeout_sec)

    active_leases = list(
        db.scalars(select(Lease).where(Lease.run_id == run.run_id, Lease.status == "active"))
    )
    reclaimed = 0
    for lease in active_leases:
        exp = _ensure_aware(lease.expires_at)
        hb = _ensure_aware(lease.last_heartbeat_at)
        if now >= exp or hb <= hb_cutoff:
            lease.status = "expired"
            shard = db.get(DatasetShard, lease.shard_id)
            if shard is not None and shard.status == "leased":
                shard.status = "pending"
            user = db.get(User, lease.user_id)
            if user is not None:
                admins = {h.strip().lower() for h in os.getenv("SENECA_ADMIN_HANDLES", "DrLuc").split(",") if h.strip()}
                if user.handle.lower() in admins:
                    user.trust_score = 100.0
                else:
                    new_score, _ = update_trust_score(user.trust_score, "lease_expired", streak=0)
                    user.trust_score = new_score
                    user.streak = 0
            reclaimed += 1
    if reclaimed:
        db.commit()
    return reclaimed


def count_active_leases_for_user(db: Session, user_id: str, run_id: str | None = None) -> int:
    q = select(func.count(Lease.id)).where(Lease.user_id == user_id, Lease.status == "active")
    if run_id is not None:
        q = q.where(Lease.run_id == run_id)
    return int(db.scalar(q) or 0)


def count_active_anon_leases_for_ip(db: Session, ip_hash: str) -> int:
    q = (
        select(func.count(Lease.id))
        .join(Worker, Lease.worker_id == Worker.id)
        .join(User, Lease.user_id == User.id)
        .where(Lease.status == "active", Worker.ip_hash == ip_hash, User.provider == "anon")
    )
    return int(db.scalar(q) or 0)


def allocate_lease(
    db: Session,
    run: Run,
    user: User,
    worker: Worker,
    max_upload_bytes: int = 550 * 1024 * 1024,
    resume_lease_id: str | None = None,
) -> tuple[Lease, DatasetShard, RunManifest]:
    """Atomically assigns the next available DatasetShard slice to a contributor GPU,
    or resumes an existing active lease for the same worker when `resume_lease_id` is valid."""
    manifest = RunManifest.model_validate_json(run.manifest_json)
    recover_expired_leases(db, run, manifest)

    # Fast path: cleanly resume an active, non-stale lease owned by this exact worker across restarts
    if resume_lease_id:
        existing = db.get(Lease, resume_lease_id)
        if (
            existing is not None
            and existing.status == "active"
            and existing.run_id == run.run_id
            and existing.user_id == user.id
            and existing.worker_id == worker.id
            and 0 <= (run.current_round - existing.base_round) <= manifest.max_staleness
        ):
            shard = db.get(DatasetShard, existing.shard_id)
            if shard is not None:
                now = utcnow()
                existing.last_heartbeat_at = now
                existing.expires_at = now + timedelta(seconds=manifest.lease_ttl_sec)
                worker.last_heartbeat_at = now
                user.last_seen_at = now
                db.commit()
                db.refresh(existing)
                db.refresh(shard)
                return existing, shard, manifest

    tier = tier_for_score(user.trust_score)
    active_user_leases = count_active_leases_for_user(db, user.id, run_id=run.run_id)
    if active_user_leases >= tier.max_gpus:
        raise RuntimeError(
            f"Concurrency cap reached ({active_user_leases}/{tier.max_gpus} active GPUs for tier '{tier.name}')"
        )

    if user.provider == "anon":
        active_ip_anon = count_active_anon_leases_for_ip(db, worker.ip_hash)
        if active_ip_anon >= 1:
            raise RuntimeError(
                "Anonymous sandbox allows max 1 active GPU per IP. Link GitHub or Discord for up to 16 GPUs."
            )

    is_pg = db.bind is not None and db.bind.dialect.name == "postgresql"
    lock_ctx = threading.Lock() if is_pg else _SQLITE_LEASE_LOCK
    with lock_ctx:
        stmt = (
            select(DatasetShard)
            .where(DatasetShard.run_id == run.run_id, DatasetShard.status == "pending")
            .order_by(DatasetShard.shard_index.asc())
            .limit(1)
        )
        # Use row-level non-blocking locks on PostgreSQL so 50+ concurrent requests never collide
        if is_pg:
            stmt = stmt.with_for_update(skip_locked=True)

        shard = db.scalar(stmt)
        if shard is None and int(run.global_tokens or 0) < int(manifest.target_tokens or 0):
            # Auto-recycle completed shards for next epoch when all shards are 100% consumed
            # before target_tokens is reached (resets offsets cleanly to 0 for the new epoch!).
            completed_shards = list(
                db.scalars(
                    select(DatasetShard).where(
                        DatasetShard.run_id == run.run_id,
                        DatasetShard.status == "completed",
                    )
                )
            )
            if completed_shards:
                for cs in completed_shards:
                    cs.status = "pending"
                    cs.next_offset_tokens = 0
                db.flush()
                shard = db.scalar(stmt)
        if shard is None:
            raise LookupError("No pending dataset shards available right now")

        now = utcnow()
        # Query fastest active worker in last 20m for DyLU proportional step scaling
        fleet_cutoff = now - timedelta(minutes=20)
        max_fleet_tps = float(
            db.scalar(select(func.max(Worker.tok_per_sec)).where(Worker.last_heartbeat_at >= fleet_cutoff)) or 0.0
        )
        lease_id = f"lse_{uuid.uuid4().hex[:16]}"
        delta_key = f"runs/{run.run_id}/deltas/r{run.current_round:05d}/{lease_id}.snk"
        eff_batch = max(1, int(manifest.effective_batch_tokens))
        start_offset = max(0, int(getattr(shard, "next_offset_tokens", 0) or 0))
        if start_offset >= int(shard.num_tokens):
            start_offset = 0
            shard.next_offset_tokens = 0
        remaining_tokens = max(1, int(shard.num_tokens) - start_offset)
        desired_tokens = subshard_tokens_for_worker(worker, manifest, max_fleet_tok_s=max_fleet_tps)
        raw_subshard = min(remaining_tokens, desired_tokens)
        if raw_subshard >= eff_batch:
            subshard_tokens = (raw_subshard // eff_batch) * eff_batch
        else:
            subshard_tokens = raw_subshard

        shard.status = "leased"
        shard.lease_count += 1

        lease = Lease(
            id=lease_id,
            run_id=run.run_id,
            shard_id=shard.id,
            worker_id=worker.id,
            user_id=user.id,
            base_round=run.current_round,
            subshard_offset_tokens=start_offset,
            subshard_tokens=subshard_tokens,
            delta_object_key=delta_key,
            max_upload_bytes=max_upload_bytes,
            status="active",
            created_at=now,
            last_heartbeat_at=now,
            expires_at=now + timedelta(seconds=manifest.lease_ttl_sec),
        )
        worker.last_heartbeat_at = now
        user.last_seen_at = now

        db.add(lease)
        db.commit()
        db.refresh(lease)
        db.refresh(shard)
        return lease, shard, manifest


def release_lease(
    db: Session,
    lease_id: str,
    user: User,
    reason: str = "client_abort",
) -> Lease:
    """Cleanly releases an active lease back to the pending shard pool when a worker aborts before training
    (e.g., shard or checkpoint download/checksum failure), avoiding TTL stalls and unfair trust penalties."""
    lease = db.get(Lease, lease_id)
    if lease is None or lease.user_id != user.id:
        raise LookupError("Lease not found")
    if lease.status != "active":
        return lease

    lease.status = "released"
    shard = db.get(DatasetShard, lease.shard_id)
    if shard is not None and shard.status == "leased":
        shard.status = "pending"
    db.commit()
    db.refresh(lease)
    return lease


def record_heartbeat(
    db: Session,
    lease_id: str,
    user: User,
    tok_per_sec: float = 0.0,
) -> Lease:
    lease = db.get(Lease, lease_id)
    if lease is None or lease.user_id != user.id:
        raise LookupError("Lease not found")
    if lease.status != "active":
        raise RuntimeError(f"Lease is no longer active (status={lease.status})")

    now = utcnow()
    lease.last_heartbeat_at = now
    worker = db.get(Worker, lease.worker_id)
    if worker is not None:
        worker.last_heartbeat_at = now
        if tok_per_sec > 0:
            worker.tok_per_sec = float(tok_per_sec)
    user.last_seen_at = now
    db.commit()
    db.refresh(lease)
    return lease


def record_submission(
    db: Session,
    lease_id: str,
    user: User,
    delta_sha256: str,
    delta_bytes: int,
    tokens_processed: int,
    inner_loss: float,
    tok_per_sec: float,
) -> tuple[Submission, bool]:
    """Marks a lease submitted and checks whether the current round reached aggregation quorum."""
    lease = db.get(Lease, lease_id)
    if lease is None or lease.user_id != user.id:
        raise LookupError("Lease not found")
    if lease.status != "active":
        raise RuntimeError(f"Cannot submit lease in state '{lease.status}'")
    if delta_bytes <= 0 or delta_bytes > lease.max_upload_bytes:
        raise ValueError(f"Delta size {delta_bytes} bytes outside allowed range (1..{lease.max_upload_bytes})")

    run = db.get(Run, lease.run_id)
    assert run is not None
    manifest = RunManifest.model_validate_json(run.manifest_json)

    staleness = run.current_round - lease.base_round
    if staleness < 0 or staleness > manifest.max_staleness:
        lease.status = "expired"
        shard = db.get(DatasetShard, lease.shard_id)
        if shard is not None:
            shard.status = "pending"
        db.commit()
        raise RuntimeError(f"Submission rejected: staleness {staleness} exceeds max_staleness={manifest.max_staleness}")

    sub = Submission(
        id=f"sub_{uuid.uuid4().hex[:16]}",
        run_id=lease.run_id,
        lease_id=lease.id,
        worker_id=lease.worker_id,
        user_id=user.id,
        base_round=lease.base_round,
        delta_object_key=lease.delta_object_key,
        delta_sha256=delta_sha256.lower(),
        delta_bytes=int(delta_bytes),
        tokens_processed=int(tokens_processed),
        inner_loss=float(inner_loss),
        tok_per_sec=float(tok_per_sec),
        status="pending",
    )
    lease.status = "submitted"
    shard = db.get(DatasetShard, lease.shard_id)
    if shard is not None:
        eff_batch = max(1, int(manifest.effective_batch_tokens))
        advance = max(0, int(tokens_processed))
        new_offset = min(int(shard.num_tokens), int(lease.subshard_offset_tokens or 0) + advance)
        shard.next_offset_tokens = new_offset
        if int(shard.num_tokens) - new_offset >= eff_batch:
            shard.status = "pending"
        else:
            shard.status = "completed"
    worker = db.get(Worker, lease.worker_id)
    if worker is not None:
        worker.last_heartbeat_at = utcnow()
        if tok_per_sec > 0:
            worker.tok_per_sec = float(tok_per_sec)
    user.last_seen_at = utcnow()

    db.add(sub)
    db.commit()
    db.refresh(sub)

    pending_count = int(
        db.scalar(
            select(func.count(Submission.id)).where(
                Submission.run_id == run.run_id,
                Submission.status == "pending",
            )
        )
        or 0
    )
    quorum_reached = pending_count >= manifest.round_quorum
    return sub, quorum_reached


def bootstrap_demo_run(
    db: Session,
    manifest: RunManifest,
    n_shards: int = 128,
    checkpoint_key: str = "",
    checkpoint_sha256: str = "",
) -> Run:
    """Creates a run and seeds its dataset shard catalog if it does not exist yet."""
    existing = db.get(Run, manifest.run_id)
    if existing is not None:
        return existing
    run = Run(
        run_id=manifest.run_id,
        title=manifest.title,
        manifest_json=manifest.model_dump_json(),
        status="active",
        current_round=0,
        global_tokens=0,
        latest_checkpoint_key=checkpoint_key or f"runs/{manifest.run_id}/checkpoints/round_00000.safetensors",
        latest_checkpoint_sha256=checkpoint_sha256,
    )
    db.add(run)
    db.flush()
    for i in range(n_shards):
        db.add(
            DatasetShard(
                run_id=manifest.run_id,
                shard_index=i,
                object_key=f"datasets/{manifest.dataset_name}/shard_{i:05d}.bin",
                sha256=f"shard-{i:05d}",
                num_tokens=33_554_432,
                status="pending",
            )
        )
    db.commit()
    db.refresh(run)
    return run
