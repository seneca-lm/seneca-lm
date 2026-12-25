"""SENECA Stateless Coordinator API (FastAPI).

Designed to run on a ~4-6 EUR/mo Hetzner CPX21 VPS with PostgreSQL 16 + Cloudflare R2:
  - Never proxies model checkpoints or delta blobs (zero RAM spikes, zero egress fees).
  - Issues short-lived S3/R2 Presigned GET/PUT URLs with hard upload size limits.
  - Exposes public read-only JSON feeds for the Cloudflare Pages Live Portal.
  - Exposes internal aggregator endpoints secured by a shared secret for Modal/cloud workers.
"""
from __future__ import annotations

from datetime import timedelta
import math
import os
from pathlib import Path
import re
from typing import Any
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, sessionmaker

from seneca.coordinator.auth import (
    authenticate_bearer,
    hash_ip,
    migrate_anon_to_oauth,
    register_anonymous_user,
    register_or_login_oauth_user,
)
from seneca.coordinator.db import BenchmarkResult, BugReport, DatasetShard, Lease, ModelSample, RoundMetric, Run, Submission, User, Worker, init_db, utcnow
from seneca.coordinator.scheduler import (
    allocate_lease,
    bootstrap_demo_run,
    record_heartbeat,
    record_submission,
    release_lease,
)
from seneca.coordinator.storage import LocalDiskStorage, StorageBackend, build_storage_from_env
from seneca.shared.manifest import RunManifest
from seneca.shared.models import MODEL_PRESETS
from seneca.shared.trust import tier_for_score, update_trust_score


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class AnonAuthReq(BaseModel):
    public_key_hex: str
    signature_hex: str
    challenge: str
    handle: str | None = None


class OAuthReq(BaseModel):
    provider: str  # github | discord
    access_token: str


class LeaseReq(BaseModel):
    run_id: str | None = None
    worker_id: str | None = None
    resume_lease_id: str | None = None
    gpu_name: str = "Unknown GPU"
    gpu_vram_gb: float = Field(default=8.0, ge=1.0, le=256.0)
    backend: str = "cuda"
    os_name: str = "linux"
    est_tok_per_sec: float = Field(default=0.0, ge=0.0, le=1e7)


class HeartbeatReq(BaseModel):
    lease_id: str
    tok_per_sec: float = 0.0


class ReleaseLeaseReq(BaseModel):
    lease_id: str
    reason: str = "client_abort"


class SubmitReq(BaseModel):
    lease_id: str
    delta_sha256: str
    delta_bytes: int
    tokens_processed: int
    inner_loss: float
    tok_per_sec: float = 0.0


class SubmissionVerdict(BaseModel):
    submission_id: str
    status: str  # accepted | rejected_numerical | rejected_cosine | rejected_bisection | rejected_stale
    cosine_sim: float | None = None
    norm_ratio: float | None = None
    reason: str = ""
    spot_checked: bool = False


class BugReportReq(BaseModel):
    kind: str = Field(default="bug", max_length=16)
    handle: str = Field(default="", max_length=64)
    summary: str = Field(default="", max_length=240)
    description: str = Field(default="", max_length=4000)
    os_name: str = Field(default="", max_length=64)
    gpu_name: str = Field(default="", max_length=120)
    gpu_vram_gb: float = Field(default=0.0, ge=0.0, le=512.0)
    backend: str = Field(default="", max_length=32)
    python_version: str = Field(default="", max_length=32)
    torch_version: str = Field(default="", max_length=48)
    seneca_version: str = Field(default="", max_length=32)
    traceback: str = Field(default="", max_length=8000)
    log_tail: str = Field(default="", max_length=12000)


class ModelSamplesReq(BaseModel):
    run_id: str
    round_number: int
    global_tokens: int = 0
    val_ppl: float | None = None
    samples: list[dict[str, str]]


class BenchmarkReq(BaseModel):
    run_id: str
    round_number: int
    global_tokens: int = 0
    val_ppl: float | None = None
    n_samples: int = 200
    avg_score: float = 0.0
    scores: dict[str, float]


class FinalizeRoundReq(BaseModel):
    run_id: str
    new_round: int
    checkpoint_key: str
    checkpoint_sha256: str
    val_ppl_before: float | None = None
    val_ppl_after: float | None = None
    bisection_triggered: bool = False
    verdicts: list[SubmissionVerdict]


class SwitchRunReq(BaseModel):
    run_id: str


class PauseRunReq(BaseModel):
    run_id: str | None = None


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

def create_app(
    database_url: str | None = None,
    storage: StorageBackend | None = None,
    internal_secret: str | None = None,
    allow_dev_oauth: bool | None = None,
    bootstrap_manifest: RunManifest | None = None,
    bootstrap_shards: int = 128,
) -> FastAPI:
    db_url = database_url or os.getenv("SENECA_DATABASE_URL", "sqlite:///./seneca_data/coordinator.db")
    if db_url.startswith("sqlite:///"):
        db_file = Path(db_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    SessionLocal: sessionmaker[Session] = init_db(db_url)
    store: StorageBackend = storage or build_storage_from_env()
    int_secret = internal_secret or os.getenv("SENECA_INTERNAL_SECRET", "seneca-internal-dev-secret")
    dev_oauth = (
        allow_dev_oauth
        if allow_dev_oauth is not None
        else os.getenv("SENECA_ALLOW_DEV_OAUTH", "1").lower() in ("1", "true", "yes")
    )

    # Seed a default run if requested (or when DB has zero runs in local dev)
    with SessionLocal() as db:
        if bootstrap_manifest is not None:
            bootstrap_demo_run(db, bootstrap_manifest, n_shards=bootstrap_shards)
        elif db.scalar(select(func.count(Run.run_id))) == 0:
            n_seed_shards = int(os.getenv("SENECA_BOOTSTRAP_SHARDS", str(bootstrap_shards)))
            default_manifest = RunManifest(
                run_id=os.getenv("SENECA_RUN_ID", "seneca-v4-poc"),
                title=os.getenv("SENECA_RUN_TITLE", "SENECA LoopedLM v4 · 450M"),
                arch=os.getenv("SENECA_RUN_ARCH", "looped_v4_450m"),
                dataset_name=os.getenv("SENECA_DATASET_NAME", "seneca-open-corpus-v1"),
                target_tokens=int(os.getenv("SENECA_TARGET_TOKENS", "50000000000")),
                round_quorum=int(os.getenv("SENECA_ROUND_QUORUM", "8")),
                inner_steps=int(os.getenv("SENECA_INNER_STEPS", "250")),
            )
            bootstrap_demo_run(db, default_manifest, n_shards=n_seed_shards)

    import inspect

    fastapi_kwargs: dict[str, Any] = {
        "title": "SENECA Coordinator API",
        "version": "0.1.0",
        "description": "Resilient, Byzantine-fault-tolerant decentralized LLM training control plane.",
    }
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

    app = FastAPI(**fastapi_kwargs)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.SessionLocal = SessionLocal
    app.state.storage = store
    app.state.internal_secret = int_secret
    app.state.allow_dev_oauth = dev_oauth

    lab_dir = os.getenv("SENECA_LAB_INBOX")
    if lab_dir:
        from seneca.coordinator.lab_intake import Inbox, routes
        import secrets
        public = os.getenv("SENECA_LAB_ACCESS", "invite") == "open"
        expanded = os.getenv("SENECA_LAB_ASYNC_46") == "1"
        inbox = Inbox(lab_dir, public=public, slots=96 if expanded else 24)
        app.include_router(routes(inbox, os.getenv("SENECA_LAB_SALT") or secrets.token_hex(32)))
        if os.getenv("SENECA_LAB_FULL_PILOT") == "1" and os.getenv("SENECA_LAB_REPLAY") == "1":
            from seneca.coordinator.lab_full import routes as full_routes
            app.include_router(full_routes(inbox, rolling=expanded))
            if expanded:
                app.include_router(full_routes(inbox, long=True))

    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def require_user(
        authorization: str | None = Header(default=None),
        db: Session = Depends(get_db),
    ) -> User:
        try:
            return authenticate_bearer(db, authorization)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    def require_internal(x_seneca_internal_secret: str | None = Header(default=None)):
        if x_seneca_internal_secret != int_secret:
            raise HTTPException(status_code=403, detail="Forbidden: invalid internal aggregator secret")

    def _active_run(db: Session, run_id: str | None = None, allow_paused: bool = False) -> Run:
        if run_id:
            run = db.get(Run, run_id)
        else:
            run = db.scalar(select(Run).where(Run.status == "active").order_by(Run.created_at.desc()).limit(1))
            if run is None and allow_paused:
                run = db.scalar(select(Run).order_by(Run.current_round.desc(), Run.created_at.desc()).limit(1))
        if run is None:
            raise HTTPException(status_code=404, detail="No active SENECA training run found")
        return run

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/v1/health")
    def health(db: Session = Depends(get_db)):
        runs = int(db.scalar(select(func.count(Run.run_id))) or 0)
        return {"status": "ok", "service": "seneca-coordinator", "runs": runs}

    # ------------------------------------------------------------------
    # Privacy-First Crash & Bug Reports (Rate-Limited per IP)
    # ------------------------------------------------------------------
    @app.post("/v1/reports")
    def submit_bug_report(req: BugReportReq, request: Request, db: Session = Depends(get_db)):
        from seneca.client.telemetry import scrub_text

        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        client_ip = cf_ip or xff or (request.client.host if request.client else "127.0.0.1")
        ip_h = hash_ip(client_ip)

        window = utcnow() - timedelta(hours=1)
        recent_cnt = int(
            db.scalar(
                select(func.count(BugReport.id)).where(
                    BugReport.ip_hash == ip_h,
                    BugReport.created_at >= window,
                )
            )
            or 0
        )
        if recent_cnt >= 5:
            raise HTTPException(status_code=429, detail="Rate limit reached (max 5 reports per hour). Please try again later.")

        kind = "crash" if req.kind.strip().lower() == "crash" else "bug"
        rep = BugReport(
            id=f"rep_{uuid.uuid4().hex[:14]}",
            kind=kind,
            status="open",
            handle=scrub_text(req.handle, max_len=64),
            summary=scrub_text(req.summary or ("Crash report" if kind == "crash" else "Bug report"), max_len=240),
            description=scrub_text(req.description, max_len=4000),
            os_name=scrub_text(req.os_name, max_len=64),
            gpu_name=scrub_text(req.gpu_name, max_len=120),
            gpu_vram_gb=float(req.gpu_vram_gb or 0.0),
            backend=scrub_text(req.backend, max_len=32),
            python_version=scrub_text(req.python_version, max_len=32),
            torch_version=scrub_text(req.torch_version, max_len=48),
            seneca_version=scrub_text(req.seneca_version, max_len=32),
            traceback=scrub_text(req.traceback, max_len=8000),
            log_tail=scrub_text(req.log_tail, max_len=12000),
            ip_hash=ip_h,
        )
        db.add(rep)
        db.commit()
        return {"report_id": rep.id, "kind": rep.kind, "status": "received"}

    # ------------------------------------------------------------------
    # Auth (Anonymous Ed25519 + GitHub/Discord OAuth + Migration)
    # ------------------------------------------------------------------
    @app.post("/v1/auth/anon")
    def auth_anon(req: AnonAuthReq, db: Session = Depends(get_db)):
        try:
            user, api_key = register_anonymous_user(
                db,
                public_key_hex=req.public_key_hex,
                signature_hex=req.signature_hex,
                challenge=req.challenge,
                preferred_handle=req.handle,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tier = tier_for_score(user.trust_score)
        return {
            "user_id": user.id,
            "handle": user.handle,
            "provider": user.provider,
            "api_key": api_key,
            "trust_score": user.trust_score,
            "rank": tier.name,
            "max_gpus": tier.max_gpus,
            "agg_weight": tier.agg_weight,
        }

    @app.post("/v1/auth/oauth")
    def auth_oauth(req: OAuthReq, request: Request, db: Session = Depends(get_db)):
        client_ip = request.client.host if request.client else ""
        via_proxy = bool(request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"))
        local_dev_ok = dev_oauth and (client_ip in ("127.0.0.1", "::1", "testclient")) and not via_proxy
        try:
            user, api_key = register_or_login_oauth_user(
                db, req.provider, req.access_token, allow_dev_tokens=local_dev_ok
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tier = tier_for_score(user.trust_score)
        return {
            "user_id": user.id,
            "handle": user.handle,
            "provider": user.provider,
            "api_key": api_key,
            "trust_score": user.trust_score,
            "rank": tier.name,
            "max_gpus": tier.max_gpus,
            "agg_weight": tier.agg_weight,
        }

    @app.post("/v1/auth/migrate")
    def auth_migrate(req: OAuthReq, request: Request, user: User = Depends(require_user), db: Session = Depends(get_db)):
        client_ip = request.client.host if request.client else ""
        via_proxy = bool(request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"))
        local_dev_ok = dev_oauth and (client_ip in ("127.0.0.1", "::1", "testclient")) and not via_proxy
        try:
            updated = migrate_anon_to_oauth(db, user, req.provider, req.access_token, allow_dev_tokens=local_dev_ok)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tier = tier_for_score(updated.trust_score)
        return {
            "user_id": updated.id,
            "handle": updated.handle,
            "provider": updated.provider,
            "trust_score": updated.trust_score,
            "rank": tier.name,
            "max_gpus": tier.max_gpus,
        }

    @app.get("/v1/auth/me")
    def auth_me(user: User = Depends(require_user)):
        tier = tier_for_score(user.trust_score)
        return {
            "user_id": user.id,
            "handle": user.handle,
            "provider": user.provider,
            "trust_score": user.trust_score,
            "rank": tier.name,
            "streak": user.streak,
            "total_tokens": user.total_tokens,
            "rounds_accepted": user.rounds_accepted,
            "rounds_rejected": user.rounds_rejected,
            "max_gpus": tier.max_gpus,
            "agg_weight": tier.agg_weight,
        }

    # ------------------------------------------------------------------
    # Worker Loop (Lease -> Heartbeat -> Presigned Upload -> Submit)
    # ------------------------------------------------------------------
    @app.post("/v1/lease")
    def request_lease(
        req: LeaseReq,
        request: Request,
        user: User = Depends(require_user),
        db: Session = Depends(get_db),
    ):
        run = _active_run(db, req.run_id)
        if run.status != "active":
            raise HTTPException(status_code=409, detail=f"Run '{run.run_id}' is currently {run.status}")

        client_ip = request.client.host if request.client else "127.0.0.1"
        ip_h = hash_ip(client_ip)

        worker: Worker | None = db.get(Worker, req.worker_id) if req.worker_id else None
        if worker is None or worker.user_id != user.id:
            worker = Worker(
                id=req.worker_id if (req.worker_id and db.get(Worker, req.worker_id) is None) else f"wrk_{uuid.uuid4().hex[:14]}",
                user_id=user.id,
                gpu_name=req.gpu_name[:120],
                gpu_vram_gb=req.gpu_vram_gb,
                backend=req.backend[:16],
                os_name=req.os_name[:32],
                ip_hash=ip_h,
                tok_per_sec=float(req.est_tok_per_sec or 0.0),
            )
            db.add(worker)
            db.commit()
            db.refresh(worker)
        else:
            worker.gpu_name = req.gpu_name[:120]
            worker.gpu_vram_gb = req.gpu_vram_gb
            worker.ip_hash = ip_h
            if float(worker.tok_per_sec or 0.0) <= 0.0 and float(req.est_tok_per_sec or 0.0) > 0.0:
                worker.tok_per_sec = float(req.est_tok_per_sec)
            worker.last_heartbeat_at = utcnow()
            db.commit()

        try:
            lease, shard, manifest = allocate_lease(
                db, run, user, worker, resume_lease_id=req.resume_lease_id
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        presign_ttl = max(int(manifest.lease_ttl_sec), 14400)
        manifest_out = manifest.model_dump()
        manifest_out["inner_lr"] = round(manifest.scheduled_inner_lr(int(run.global_tokens or 0)), 8)
        ckpt_key = run.latest_checkpoint_key
        ckpt_sha = run.latest_checkpoint_sha256
        if lease.base_round != run.current_round:
            rm = db.scalar(
                select(RoundMetric).where(
                    RoundMetric.run_id == run.run_id,
                    RoundMetric.round_number == lease.base_round,
                )
            )
            if rm is not None and rm.checkpoint_key:
                ckpt_key = rm.checkpoint_key
                ckpt_sha = ""
            else:
                ckpt_key = f"runs/{run.run_id}/checkpoints/round_{lease.base_round:05d}.safetensors"
                ckpt_sha = ""
        return {
            "lease_id": lease.id,
            "worker_id": worker.id,
            "run_id": run.run_id,
            "base_round": lease.base_round,
            "resumed": bool(req.resume_lease_id and lease.id == req.resume_lease_id),
            "expires_at": lease.expires_at.isoformat(),
            "manifest": manifest_out,
            "checkpoint": {
                "object_key": ckpt_key,
                "sha256": ckpt_sha,
                "download_url": store.presign_get(ckpt_key, expires_sec=presign_ttl),
            },
            "shard": {
                "shard_index": shard.shard_index,
                "object_key": shard.object_key,
                "sha256": shard.sha256,
                "subshard_offset_tokens": lease.subshard_offset_tokens,
                "subshard_tokens": lease.subshard_tokens,
                "download_url": store.presign_get(shard.object_key, expires_sec=presign_ttl),
            },
            "upload": {
                "object_key": lease.delta_object_key,
                "max_bytes": lease.max_upload_bytes,
                "upload_url": store.presign_put(
                    lease.delta_object_key,
                    max_bytes=lease.max_upload_bytes,
                    expires_sec=presign_ttl,
                ),
            },
        }

    @app.post("/v1/heartbeat")
    def post_heartbeat(req: HeartbeatReq, user: User = Depends(require_user), db: Session = Depends(get_db)):
        try:
            lease = record_heartbeat(db, req.lease_id, user, tok_per_sec=req.tok_per_sec)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "lease_id": lease.id,
            "status": lease.status,
            "expires_at": lease.expires_at.isoformat(),
        }

    @app.post("/v1/lease/release")
    def post_release_lease(req: ReleaseLeaseReq, user: User = Depends(require_user), db: Session = Depends(get_db)):
        try:
            lease = release_lease(db, req.lease_id, user, reason=req.reason)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"lease_id": lease.id, "status": lease.status}

    @app.post("/v1/submit")
    def post_submit(req: SubmitReq, user: User = Depends(require_user), db: Session = Depends(get_db)):
        if not math.isfinite(float(req.inner_loss)) or float(req.inner_loss) <= 0.05:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid inner_loss ({req.inner_loss}); refusing zero/degenerate delta submission.",
            )
        if int(req.tokens_processed) <= 0:
            raise HTTPException(status_code=400, detail="tokens_processed must be > 0")
        try:
            sub, quorum_reached = record_submission(
                db,
                lease_id=req.lease_id,
                user=user,
                delta_sha256=req.delta_sha256,
                delta_bytes=req.delta_bytes,
                tokens_processed=req.tokens_processed,
                inner_loss=req.inner_loss,
                tok_per_sec=req.tok_per_sec,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "submission_id": sub.id,
            "status": sub.status,
            "quorum_reached": quorum_reached,
        }

    # ------------------------------------------------------------------
    # Public Read-Only Telemetry for Live Website (Cloudflare Pages)
    # ------------------------------------------------------------------
    @app.get("/v1/public/runs")
    def public_runs(db: Session = Depends(get_db)):
        """Lists all SENECA runs (active, paused, completed) with latest metrics & benchmarks for comparison."""
        import json as _json
        all_runs = list(db.scalars(select(Run).order_by(Run.created_at.desc())))
        items = []
        for r in all_runs:
            m = RunManifest.model_validate_json(r.manifest_json)
            arch_cfg = MODEL_PRESETS.get(m.arch)
            last_bench = db.scalar(
                select(BenchmarkResult)
                .where(BenchmarkResult.run_id == r.run_id)
                .order_by(BenchmarkResult.round_number.desc())
                .limit(1)
            )
            last_round = db.scalar(
                select(RoundMetric)
                .where(RoundMetric.run_id == r.run_id)
                .order_by(RoundMetric.round_number.desc())
                .limit(1)
            )
            bench_doc = None
            if last_bench is not None:
                try:
                    sc = _json.loads(last_bench.scores_json or "{}")
                except Exception:
                    sc = {}
                bench_doc = {
                    "round": last_bench.round_number,
                    "avg_score": round(float(last_bench.avg_score), 2),
                    "scores": sc,
                }
            items.append(
                {
                    "run_id": r.run_id,
                    "title": r.title,
                    "status": r.status,
                    "arch": m.arch,
                    "dataset_name": m.dataset_name,
                    "current_round": r.current_round,
                    "global_tokens": r.global_tokens,
                    "target_tokens": m.target_tokens,
                    "progress_pct": round(100.0 * r.global_tokens / max(1, m.target_tokens), 2),
                    "latest_val_ppl": round(float(r.latest_val_ppl), 3) if r.latest_val_ppl is not None else None,
                    "latest_inner_loss": round(float(last_round.mean_inner_loss), 4) if last_round is not None else None,
                    "effective_inner_lr": round(m.scheduled_inner_lr(int(r.global_tokens or 0)), 7),
                    "lr_schedule": m.lr_schedule,
                    "delayed_nesterov_n": m.delayed_nesterov_n,
                    "round_quorum": m.round_quorum,
                    "context": arch_cfg.context if arch_cfg else 4096,
                    "latest_benchmark": bench_doc,
                    "created_at": r.created_at.isoformat(),
                }
            )
        active_id = next((it["run_id"] for it in items if it["status"] == "active"), None)
        return {"active_run_id": active_id, "runs": items}

    @app.get("/v1/public/compare")
    def public_compare(prefix: str = Query(default="seneca-x-"), db: Session = Depends(get_db)):
        """Returns compact per-round learning curves for all runs matching `prefix` for live overlay comparison."""
        q = select(Run).order_by(Run.run_id.asc())
        if prefix:
            q = q.where(Run.run_id.like(f"{prefix}%"))
        runs = list(db.scalars(q))
        series = []
        for r in runs:
            m = RunManifest.model_validate_json(r.manifest_json)
            rms = list(
                db.scalars(
                    select(RoundMetric)
                    .where(RoundMetric.run_id == r.run_id)
                    .order_by(RoundMetric.round_number.asc())
                )
            )
            series.append(
                {
                    "run_id": r.run_id,
                    "title": r.title,
                    "arch": m.arch,
                    "status": r.status,
                    "current_round": r.current_round,
                    "global_tokens": r.global_tokens,
                    "target_tokens": m.target_tokens,
                    "latest_val_ppl": round(float(r.latest_val_ppl), 3) if r.latest_val_ppl is not None else None,
                    "rounds": [
                        {
                            "round": rm.round_number,
                            "global_tokens": rm.global_tokens,
                            "val_ppl_after": round(float(rm.val_ppl_after), 3) if rm.val_ppl_after is not None else None,
                            "mean_inner_loss": round(float(rm.mean_inner_loss), 4) if rm.mean_inner_loss is not None else None,
                        }
                        for rm in rms
                    ],
                }
            )
        return {"prefix": prefix, "series": series}

    @app.post("/v1/internal/runs/switch", dependencies=[Depends(require_internal)])
    def internal_switch_run(req: SwitchRunReq, db: Session = Depends(get_db)):
        target = db.get(Run, req.run_id)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Run '{req.run_id}' not found")
        for other in db.scalars(select(Run).where(Run.status == "active")):
            if other.run_id != target.run_id:
                other.status = "paused"
        target.status = "active"
        db.commit()
        return {"ok": True, "active_run_id": target.run_id, "status": target.status}

    @app.post("/v1/internal/runs/pause", dependencies=[Depends(require_internal)])
    def internal_pause_run(req: PauseRunReq, db: Session = Depends(get_db)):
        paused_ids = []
        if req.run_id:
            target = db.get(Run, req.run_id)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Run '{req.run_id}' not found")
            target.status = "paused"
            paused_ids.append(target.run_id)
        else:
            for r in db.scalars(select(Run).where(Run.status == "active")):
                r.status = "paused"
                paused_ids.append(r.run_id)
        db.commit()
        return {"ok": True, "paused_runs": paused_ids}

    @app.get("/v1/public/manifest")
    def public_manifest(run_id: str | None = None, db: Session = Depends(get_db)):
        run = _active_run(db, run_id, allow_paused=True)
        manifest = RunManifest.model_validate_json(run.manifest_json)
        arch_cfg = MODEL_PRESETS.get(manifest.arch)
        m_dict = manifest.model_dump()
        m_dict["effective_inner_lr"] = round(manifest.scheduled_inner_lr(int(run.global_tokens or 0)), 8)
        return {
            "run_id": run.run_id,
            "title": run.title,
            "status": run.status,
            "manifest": m_dict,
            "architecture": arch_cfg.to_dict() if arch_cfg else {"arch": manifest.arch},
        }

    @app.get("/v1/public/overview")
    def public_overview(run_id: str | None = None, db: Session = Depends(get_db)):
        run = _active_run(db, run_id, allow_paused=True)
        manifest = RunManifest.model_validate_json(run.manifest_json)
        cutoff = utcnow() - timedelta(minutes=20)

        active_workers = list(db.scalars(select(Worker).where(Worker.last_heartbeat_at >= cutoff)))
        active_gpus = len(active_workers)
        live_tok_s = sum(max(0.0, float(w.tok_per_sec)) for w in active_workers)

        total_contributors = int(db.scalar(select(func.count(User.id))) or 0)
        pending_subs = int(
            db.scalar(
                select(func.count(Submission.id)).where(
                    Submission.run_id == run.run_id,
                    Submission.status == "pending",
                )
            )
            or 0
        )
        accepted_subs = int(
            db.scalar(
                select(func.count(Submission.id)).where(
                    Submission.run_id == run.run_id,
                    Submission.status == "accepted",
                )
            )
            or 0
        )
        quarantined_subs = int(
            db.scalar(
                select(func.count(Submission.id)).where(
                    Submission.run_id == run.run_id,
                    Submission.status.like("rejected%"),
                )
            )
            or 0
        )

        return {
            "run_id": run.run_id,
            "title": run.title,
            "status": run.status,
            "arch": manifest.arch,
            "current_round": run.current_round,
            "global_tokens": run.global_tokens,
            "target_tokens": manifest.target_tokens,
            "progress_pct": round(100.0 * run.global_tokens / max(1, manifest.target_tokens), 3),
            "latest_val_ppl": run.latest_val_ppl,
            "active_gpus": active_gpus,
            "community_tok_per_sec": round(live_tok_s, 1),
            "total_contributors": total_contributors,
            "round_quorum": manifest.round_quorum,
            "inner_steps": manifest.inner_steps,
            "effective_batch_tokens": manifest.effective_batch_tokens,
            "pending_submissions": pending_subs,
            "accepted_submissions": accepted_subs,
            "quarantined_submissions": quarantined_subs,
        }

    @app.get("/v1/public/leaderboard")
    def public_leaderboard(limit: int = Query(default=25, ge=1, le=100), db: Session = Depends(get_db)):
        users = list(
            db.scalars(
                select(User)
                .where(User.is_quarantined == False)  # noqa: E712
                .order_by(desc(User.total_tokens), desc(User.trust_score))
                .limit(limit)
            )
        )
        return {
            "contributors": [
                {
                    "handle": u.handle,
                    "provider": u.provider,
                    "trust_score": round(u.trust_score, 1),
                    "rank": tier_for_score(u.trust_score).name,
                    "total_tokens": u.total_tokens,
                    "rounds_accepted": u.rounds_accepted,
                    "streak": u.streak,
                }
                for u in users
            ]
        }

    @app.get("/v1/public/rounds")
    def public_rounds(
        run_id: str | None = None,
        limit: int = Query(default=200, ge=1, le=1000),
        db: Session = Depends(get_db),
    ):
        run = _active_run(db, run_id, allow_paused=True)
        rows = list(
            db.scalars(
                select(RoundMetric)
                .where(RoundMetric.run_id == run.run_id)
                .order_by(RoundMetric.round_number.desc())
                .limit(limit)
            )
        )
        rows.reverse()
        return {
            "run_id": run.run_id,
            "rounds": [
                {
                    "round": r.round_number,
                    "global_tokens": r.global_tokens,
                    "mean_inner_loss": round(r.mean_inner_loss, 4),
                    "val_ppl_before": round(r.val_ppl_before, 3) if r.val_ppl_before is not None else None,
                    "val_ppl_after": round(r.val_ppl_after, 3) if r.val_ppl_after is not None else None,
                    "accepted_count": r.accepted_count,
                    "quarantined_count": r.quarantined_count,
                    "bisection_triggered": r.bisection_triggered,
                    "community_tok_per_sec": round(r.community_tok_per_sec, 1),
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ],
        }

    @app.get("/v1/public/fleet")
    def public_fleet(db: Session = Depends(get_db)):
        """Returns anonymized breakdown of currently active GPUs (last 20 min heartbeats)."""
        cutoff = utcnow() - timedelta(minutes=20)
        active = list(db.scalars(select(Worker).where(Worker.last_heartbeat_at >= cutoff)))
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        for w in active:
            gname = (w.gpu_name or "Unknown GPU").strip()
            back = (w.backend or "cuda").strip().lower()
            key = (gname, back)
            if key not in groups:
                groups[key] = {
                    "gpu_name": gname,
                    "backend": back,
                    "vram_gb": round(float(w.gpu_vram_gb or 0.0), 1),
                    "count": 0,
                    "tok_per_sec": 0.0,
                }
            groups[key]["count"] += 1
            groups[key]["tok_per_sec"] += max(0.0, float(w.tok_per_sec or 0.0))
        fleet = sorted(groups.values(), key=lambda x: (-x["tok_per_sec"], -x["count"]))
        for item in fleet:
            item["tok_per_sec"] = round(item["tok_per_sec"], 1)
        return {
            "total_active_gpus": len(active),
            "total_tok_per_sec": round(sum(item["tok_per_sec"] for item in fleet), 1),
            "fleet": fleet,
        }

    @app.get("/v1/public/samples")
    def public_samples(
        run_id: str | None = None,
        limit: int = Query(default=12, ge=1, le=50),
        db: Session = Depends(get_db),
    ):
        """Returns periodic text generation checkpoints showing live Model Evolution."""
        import json as _json
        run = _active_run(db, run_id, allow_paused=True)
        rows = list(
            db.scalars(
                select(ModelSample)
                .where(ModelSample.run_id == run.run_id)
                .order_by(ModelSample.round_number.desc())
                .limit(limit)
            )
        )
        items = []
        for r in rows:
            try:
                parsed = _json.loads(r.samples_json or "[]")
            except Exception:
                parsed = []
            items.append(
                {
                    "round": r.round_number,
                    "global_tokens": r.global_tokens,
                    "val_ppl": round(r.val_ppl, 2) if r.val_ppl is not None else None,
                    "samples": parsed,
                    "created_at": r.created_at.isoformat(),
                }
            )
        return {"run_id": run.run_id, "snapshots": items}

    @app.post("/v1/internal/model-samples", dependencies=[Depends(require_internal)])
    def internal_save_samples(req: ModelSamplesReq, db: Session = Depends(get_db)):
        import json as _json
        run = _active_run(db, req.run_id)
        existing = db.scalar(
            select(ModelSample).where(
                ModelSample.run_id == run.run_id,
                ModelSample.round_number == req.round_number,
            )
        )
        encoded = _json.dumps(req.samples[:8], ensure_ascii=False)
        if existing is not None:
            existing.global_tokens = req.global_tokens
            existing.val_ppl = req.val_ppl
            existing.samples_json = encoded
            existing.created_at = utcnow()
        else:
            db.add(
                ModelSample(
                    run_id=run.run_id,
                    round_number=req.round_number,
                    global_tokens=req.global_tokens,
                    val_ppl=req.val_ppl,
                    samples_json=encoded,
                )
            )
        db.commit()
        return {"ok": True, "round": req.round_number, "count": len(req.samples[:8])}

    @app.get("/v1/public/benchmarks")
    def public_benchmarks(
        run_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        db: Session = Depends(get_db),
    ):
        """Returns 6-suite zero-shot benchmark evolution over time/tokens."""
        import json as _json
        run = _active_run(db, run_id, allow_paused=True)
        rows = list(
            db.scalars(
                select(BenchmarkResult)
                .where(BenchmarkResult.run_id == run.run_id)
                .order_by(BenchmarkResult.round_number.desc())
                .limit(limit)
            )
        )
        rows.reverse()
        items = []
        for r in rows:
            try:
                sc = _json.loads(r.scores_json or "{}")
            except Exception:
                sc = {}
            items.append(
                {
                    "round": r.round_number,
                    "global_tokens": r.global_tokens,
                    "val_ppl": round(r.val_ppl, 2) if r.val_ppl is not None else None,
                    "n_samples": r.n_samples,
                    "avg_score": round(float(r.avg_score), 2),
                    "scores": sc,
                    "created_at": r.created_at.isoformat(),
                }
            )
        return {"run_id": run.run_id, "benchmarks": items}

    @app.post("/v1/internal/benchmarks", dependencies=[Depends(require_internal)])
    def internal_save_benchmarks(req: BenchmarkReq, db: Session = Depends(get_db)):
        import json as _json
        run = _active_run(db, req.run_id)
        existing = db.scalar(
            select(BenchmarkResult).where(
                BenchmarkResult.run_id == run.run_id,
                BenchmarkResult.round_number == req.round_number,
            )
        )
        encoded = _json.dumps(req.scores)
        if existing is not None:
            existing.global_tokens = req.global_tokens
            existing.val_ppl = req.val_ppl
            existing.n_samples = req.n_samples
            existing.avg_score = req.avg_score
            existing.scores_json = encoded
            existing.created_at = utcnow()
        else:
            db.add(
                BenchmarkResult(
                    run_id=run.run_id,
                    round_number=req.round_number,
                    global_tokens=req.global_tokens,
                    val_ppl=req.val_ppl,
                    n_samples=req.n_samples,
                    avg_score=req.avg_score,
                    scores_json=encoded,
                )
            )
        db.commit()
        return {"ok": True, "round": req.round_number, "avg_score": req.avg_score}

    # ------------------------------------------------------------------
    # Internal Aggregator Endpoints (Modal Serverless L4 / Daemon)
    # ------------------------------------------------------------------
    @app.get("/v1/internal/pending-submissions", dependencies=[Depends(require_internal)])
    def internal_pending(run_id: str | None = None, db: Session = Depends(get_db)):
        run = _active_run(db, run_id)
        manifest = RunManifest.model_validate_json(run.manifest_json)
        subs = list(
            db.scalars(
                select(Submission)
                .where(Submission.run_id == run.run_id, Submission.status == "pending")
                .order_by(Submission.created_at.asc())
            )
        )
        items = []
        for s in subs:
            u = db.get(User, s.user_id)
            items.append(
                {
                    "submission_id": s.id,
                    "user_id": s.user_id,
                    "handle": u.handle if u else "unknown",
                    "trust_score": u.trust_score if u else 0.0,
                    "base_round": s.base_round,
                    "staleness": max(0, run.current_round - s.base_round),
                    "delta_object_key": s.delta_object_key,
                    "delta_sha256": s.delta_sha256,
                    "delta_bytes": s.delta_bytes,
                    "tokens_processed": s.tokens_processed,
                    "inner_loss": s.inner_loss,
                    "tok_per_sec": s.tok_per_sec,
                    "download_url": store.presign_get(s.delta_object_key, expires_sec=3600),
                }
            )
        return {
            "run_id": run.run_id,
            "current_round": run.current_round,
            "quorum": manifest.round_quorum,
            "quorum_reached": len(items) >= manifest.round_quorum,
            "latest_checkpoint_key": run.latest_checkpoint_key,
            "latest_checkpoint_sha256": run.latest_checkpoint_sha256,
            "manifest": manifest.model_dump(),
            "submissions": items,
        }

    @app.post("/v1/internal/finalize-round", dependencies=[Depends(require_internal)])
    def internal_finalize(req: FinalizeRoundReq, db: Session = Depends(get_db)):
        run = _active_run(db, req.run_id)
        accepted = 0
        quarantined = 0
        added_tokens = 0
        losses: list[float] = []
        tok_s_sum = 0.0

        for v in req.verdicts:
            sub = db.get(Submission, v.submission_id)
            if sub is None:
                continue
            sub.status = v.status
            sub.target_round = req.new_round
            sub.cosine_sim = v.cosine_sim
            sub.norm_ratio = v.norm_ratio
            sub.reason = v.reason[:250]

            user = db.get(User, sub.user_id)
            if v.status == "accepted":
                accepted += 1
                added_tokens += sub.tokens_processed
                losses.append(sub.inner_loss)
                tok_s_sum += max(0.0, sub.tok_per_sec)
                if user is not None:
                    user.rounds_accepted += 1
                    user.streak += 1
                    user.total_tokens += sub.tokens_processed
                    new_score, _ = update_trust_score(user.trust_score, "round_accepted", streak=user.streak)
                    if v.spot_checked:
                        new_score, _ = update_trust_score(new_score, "spot_check_pass", streak=user.streak)
                    user.trust_score = new_score
            else:
                quarantined += 1
                if user is not None:
                    user.rounds_rejected += 1
                    admins = {h.strip().lower() for h in os.getenv("SENECA_ADMIN_HANDLES", "DrLuc").split(",") if h.strip()}
                    if user.handle.lower() in admins:
                        user.trust_score = 100.0
                        user.is_quarantined = False
                    else:
                        user.streak = 0
                        ev = "poison_detected" if v.status in ("rejected_cosine", "rejected_bisection") else "numerical_error"
                        new_score, should_quarantine = update_trust_score(user.trust_score, ev, streak=0)
                        user.trust_score = new_score
                        if should_quarantine:
                            user.is_quarantined = True

        run.current_round = req.new_round
        run.global_tokens += added_tokens
        run.latest_checkpoint_key = req.checkpoint_key
        run.latest_checkpoint_sha256 = req.checkpoint_sha256
        if req.val_ppl_after is not None:
            run.latest_val_ppl = req.val_ppl_after

        metric = RoundMetric(
            run_id=run.run_id,
            round_number=req.new_round,
            global_tokens=run.global_tokens,
            mean_inner_loss=(sum(losses) / len(losses)) if losses else 0.0,
            val_ppl_before=req.val_ppl_before,
            val_ppl_after=req.val_ppl_after,
            accepted_count=accepted,
            quarantined_count=quarantined,
            bisection_triggered=req.bisection_triggered,
            community_tok_per_sec=tok_s_sum,
            checkpoint_key=req.checkpoint_key,
        )
        db.add(metric)
        db.commit()
        return {
            "run_id": run.run_id,
            "new_round": run.current_round,
            "global_tokens": run.global_tokens,
            "accepted": accepted,
            "quarantined": quarantined,
        }

    # ------------------------------------------------------------------
    # LocalDiskStorage Presigned HTTP Routes (Dev & Testing Only)
    # ------------------------------------------------------------------
    if isinstance(store, LocalDiskStorage):

        _virtual_slice_re = re.compile(r"^(.+)/slice_(\d{5})_off(\d+)_len(\d+)\.bin$")

        @app.get("/v1/storage/{object_key:path}")
        def storage_get(object_key: str, exp: int, sig: str, request: Request):
            if not store.verify_token("GET", object_key, exp, 0, sig):
                raise HTTPException(status_code=403, detail="Invalid or expired presigned GET URL")
            m_slice = _virtual_slice_re.match(object_key)
            if m_slice and not store.exists(object_key):
                prefix, parent_idx_s, off_s, len_s = m_slice.groups()
                parent_key = f"{prefix}/shard_{int(parent_idx_s):05d}.bin"
                if not store.exists(parent_key):
                    raise HTTPException(status_code=404, detail="Parent shard not found")
                parent_path = store._safe_path(parent_key)
                byte_off = int(off_s) * 2
                byte_len = int(len_s) * 2
                file_size = parent_path.stat().st_size
                if byte_off < 0 or byte_len <= 0 or byte_off >= file_size or byte_len > 64 * 1024 * 1024:
                    raise HTTPException(status_code=400, detail="Invalid virtual shard slice bounds")
                read_len = min(byte_len, file_size - byte_off)
                with open(parent_path, "rb") as fh:
                    fh.seek(byte_off)
                    chunk = fh.read(read_len)
                return Response(content=chunk, media_type="application/octet-stream")
            if not store.exists(object_key):
                raise HTTPException(status_code=404, detail="Object not found")
            path = store._safe_path(object_key)
            if request.headers.get("x-accept-zstd") == "1" and path.suffix == ".safetensors":
                zst_path = path.with_suffix(".safetensors.zst")
                if not zst_path.is_file() or zst_path.stat().st_mtime < path.stat().st_mtime:
                    try:
                        import zstandard as zstd
                        tmp = zst_path.with_suffix(f".zst.tmp.{os.getpid()}")
                        cctx = zstd.ZstdCompressor(level=1, threads=min(8, os.cpu_count() or 2))
                        with open(path, "rb") as fin, open(tmp, "wb") as fout:
                            cctx.copy_stream(fin, fout)
                        tmp.replace(zst_path)
                    except Exception:
                        pass
                if zst_path.is_file():
                    return FileResponse(
                        zst_path,
                        media_type="application/zstd",
                        headers={"X-Content-Zstd": "1"},
                    )
            return FileResponse(path, media_type="application/octet-stream")

        @app.put("/v1/storage/{object_key:path}")
        async def storage_put(
            object_key: str,
            exp: int,
            max_bytes: int,
            sig: str,
            request: Request,
            chunk: int | None = None,
            total_chunks: int | None = None,
        ):
            if not store.verify_token("PUT", object_key, exp, max_bytes, sig):
                raise HTTPException(status_code=403, detail="Invalid or expired presigned PUT URL")
            target = store._safe_path(object_key)
            target.parent.mkdir(parents=True, exist_ok=True)

            if chunk is not None or total_chunks is not None:
                if chunk is None or total_chunks is None or total_chunks < 1 or total_chunks > 512 or not (0 <= chunk < total_chunks):
                    raise HTTPException(status_code=400, detail="Invalid chunk/total_chunks parameters")
                part_path = target.with_name(f"{target.name}.part.{chunk:04d}")
                tmp_part = target.with_name(f"{target.name}.part.{chunk:04d}.tmp.{os.getpid()}")
                written = 0
                try:
                    with open(tmp_part, "wb") as out:
                        async for piece in request.stream():
                            if piece:
                                written += len(piece)
                                if written > max_bytes:
                                    raise HTTPException(status_code=413, detail=f"Chunk exceeds hard cap ({written} > {max_bytes})")
                                out.write(piece)
                    tmp_part.replace(part_path)
                except Exception:
                    tmp_part.unlink(missing_ok=True)
                    raise

                if chunk < total_chunks - 1:
                    return {"stored": object_key, "bytes": written, "chunk": chunk, "total_chunks": total_chunks, "assembled": False}

                parts = [target.with_name(f"{target.name}.part.{i:04d}") for i in range(total_chunks)]
                missing = [i for i, p in enumerate(parts) if not p.is_file()]
                if missing:
                    raise HTTPException(status_code=400, detail=f"Missing upload chunks before finalize: {missing[:10]}")
                total_size = sum(p.stat().st_size for p in parts)
                if total_size > max_bytes:
                    for p in parts:
                        p.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"Payload exceeds hard cap ({total_size} > {max_bytes})")
                assembled_tmp = target.with_name(f"{target.name}.assembled.tmp.{os.getpid()}")
                try:
                    import shutil as _shutil
                    with open(assembled_tmp, "wb") as out:
                        for p in parts:
                            with open(p, "rb") as pin:
                                _shutil.copyfileobj(pin, out, length=4 * 1024 * 1024)
                    assembled_tmp.replace(target)
                except Exception:
                    assembled_tmp.unlink(missing_ok=True)
                    raise
                finally:
                    for p in parts:
                        p.unlink(missing_ok=True)
                return {"stored": object_key, "bytes": total_size, "chunk": chunk, "total_chunks": total_chunks, "assembled": True}

            tmp_full = target.with_name(f"{target.name}.tmp.{os.getpid()}")
            total_written = 0
            try:
                with open(tmp_full, "wb") as out:
                    async for piece in request.stream():
                        if piece:
                            total_written += len(piece)
                            if total_written > max_bytes:
                                raise HTTPException(status_code=413, detail=f"Payload exceeds hard cap ({total_written} > {max_bytes})")
                            out.write(piece)
                tmp_full.replace(target)
            except Exception:
                tmp_full.unlink(missing_ok=True)
                raise
            return {"stored": object_key, "bytes": total_written}

    # ------------------------------------------------------------------
    # Optional Static Mount for Public Live Website & Logo Assets
    # ------------------------------------------------------------------
    repo_root = Path(__file__).resolve().parents[2]
    web_dir = repo_root / "web"
    assets_dir = repo_root / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()


def run_cli():
    import uvicorn

    host = os.getenv("SENECA_HOST", "0.0.0.0")
    port = int(os.getenv("SENECA_PORT", "8000"))
    uvicorn.run("seneca.coordinator.app:app", host=host, port=port, reload=False)

