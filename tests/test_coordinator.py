"""End-to-end Coordinator API, Auth, 50x Concurrency, Lease Recovery & Aggregation tests."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient
import torch

from seneca.aggregator.outer_opt import OuterNesterovOptimizer
from seneca.aggregator.verify import CandidateDelta, verify_and_aggregate
from seneca.coordinator.app import create_app
from seneca.coordinator.db import Lease, User, utcnow
from seneca.coordinator.scheduler import recover_expired_leases
from seneca.coordinator.storage import LocalDiskStorage
from seneca.shared.codec import compute_delta, encode_delta_bytes
from seneca.shared.manifest import RunManifest
from seneca.shared.models import build_model


def _make_test_app(tmp_path: Path, round_quorum: int = 3, n_shards: int = 80):
    manifest = RunManifest(
        run_id="test-tiny-run",
        title="SENECA Tiny Verification Run",
        arch="looped_tiny",
        target_tokens=1_000_000,
        inner_steps=4,
        effective_batch_tokens=256,
        round_quorum=round_quorum,
    )
    storage = LocalDiskStorage(tmp_path / "storage", public_base_url="", signing_secret="test-secret")
    app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'coord.db').as_posix()}",
        storage=storage,
        internal_secret="int-secret",
        allow_dev_oauth=True,
        bootstrap_manifest=manifest,
        bootstrap_shards=n_shards,
    )
    # Seed initial checkpoint
    m = build_model("looped_tiny")
    opt = OuterNesterovOptimizer(m.state_dict())
    ckpt_bytes, _ = opt.export_safetensors_bytes(dtype=torch.bfloat16)
    storage.write_bytes(f"runs/{manifest.run_id}/checkpoints/round_00000.safetensors", ckpt_bytes)
    return app, storage, manifest


def test_anon_sandbox_ip_cap_and_oauth_migration(tmp_path: Path):
    app, _store, _manifest = _make_test_app(tmp_path)
    client = TestClient(app)

    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    challenge = "seneca-test-challenge"
    sig_hex = priv.sign(challenge.encode()).hex()

    r = client.post("/v1/auth/anon", json={"public_key_hex": pub_hex, "signature_hex": sig_hex, "challenge": challenge})
    assert r.status_code == 200
    auth = r.json()
    assert auth["trust_score"] == 15.0
    assert auth["rank"] == "Cadet"
    assert auth["max_gpus"] == 1

    hdr = {"Authorization": f"Bearer {auth['api_key']}"}
    l1 = client.post("/v1/lease", headers=hdr, json={"gpu_name": "RTX 4060", "gpu_vram_gb": 8.0})
    assert l1.status_code == 200
    # 2nd concurrent lease for anonymous Cadet must be blocked (HTTP 429)
    l2 = client.post("/v1/lease", headers=hdr, json={"gpu_name": "RTX 4060 #2", "gpu_vram_gb": 8.0})
    assert l2.status_code == 429

    # Migrate anonymous account to GitHub OAuth -> upgraded to Verified Node (Trust >= 35, 4 GPUs!)
    mig = client.post("/v1/auth/migrate", headers=hdr, json={"provider": "github", "access_token": "dev:perry_rhodan"})
    assert mig.status_code == 200
    assert mig.json()["rank"] == "Verified Node"
    assert mig.json()["trust_score"] >= 35.0
    assert mig.json()["max_gpus"] == 4


def test_50_concurrent_unique_leases_and_ttl_recovery(tmp_path: Path):
    app, _store, manifest = _make_test_app(tmp_path, n_shards=80)
    client = TestClient(app)

    assigned_shards: set[int] = set()
    lease_ids: list[str] = []
    for i in range(50):
        ar = client.post("/v1/auth/oauth", json={"provider": "github", "access_token": f"dev:node_{i}"})
        assert ar.status_code == 200
        hdr = {"Authorization": f"Bearer {ar.json()['api_key']}"}
        lr = client.post("/v1/lease", headers=hdr, json={"gpu_name": "RTX 4090", "gpu_vram_gb": 24.0})
        assert lr.status_code == 200
        data = lr.json()
        assigned_shards.add(data["shard"]["shard_index"])
        lease_ids.append(data["lease_id"])

    # Every single one of the 50 nodes must get a strictly unique shard!
    assert len(assigned_shards) == 50

    # Force first lease to expire and verify automatic TTL recovery + Trust penalty (-5)
    with app.state.SessionLocal() as db:
        lease = db.get(Lease, lease_ids[0])
        assert lease is not None
        user_before = db.get(User, lease.user_id)
        score_before = user_before.trust_score
        lease.expires_at = utcnow() - timedelta(seconds=10)
        db.commit()

        from seneca.coordinator.db import Run

        run = db.get(Run, manifest.run_id)
        reclaimed = recover_expired_leases(db, run, manifest)
        assert reclaimed == 1
        db.refresh(user_before)
        assert user_before.trust_score == score_before - 5.0


def test_full_end_to_end_round_and_presigned_cap(tmp_path: Path):
    app, store, manifest = _make_test_app(tmp_path, round_quorum=3, n_shards=20)
    client = TestClient(app)

    model = build_model("looped_tiny")
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.manual_seed(99)
    true_dir = {k: torch.randn_like(v) * 0.01 for k, v in base_sd.items()}

    # 3 contributors lease, upload Int8+Zstd delta via presigned PUT, and submit
    for i in range(3):
        ar = client.post("/v1/auth/oauth", json={"provider": "discord", "access_token": f"dev:worker_{i}"})
        hdr = {"Authorization": f"Bearer {ar.json()['api_key']}"}
        lease = client.post("/v1/lease", headers=hdr, json={"gpu_name": "Radeon R9700", "gpu_vram_gb": 32.0}).json()

        # Verify heartbeat works
        hb = client.post("/v1/heartbeat", headers=hdr, json={"lease_id": lease["lease_id"], "tok_per_sec": 12500.0})
        assert hb.status_code == 200

        # Build honest pseudo-gradient delta
        end_sd = {k: base_sd[k] - (true_dir[k] + torch.randn_like(base_sd[k]) * 0.001) for k in base_sd}
        delta = compute_delta(base_sd, end_sd)
        blob, sha = encode_delta_bytes(delta)

        # Upload via presigned URL
        up = client.put(lease["upload"]["upload_url"], content=blob)
        assert up.status_code == 200

        sub = client.post(
            "/v1/submit",
            headers=hdr,
            json={
                "lease_id": lease["lease_id"],
                "delta_sha256": sha,
                "delta_bytes": len(blob),
                "tokens_processed": 65536,
                "inner_loss": 2.45 - 0.05 * i,
                "tok_per_sec": 12500.0,
            },
        )
        assert sub.status_code == 200
        if i == 2:
            assert sub.json()["quorum_reached"] is True

    # Aggregator fetches pending, runs 4-layer verifier, and finalizes round #1
    ihdr = {"X-Seneca-Internal-Secret": "int-secret"}
    pend = client.get("/v1/internal/pending-submissions", headers=ihdr).json()
    assert pend["quorum_reached"] is True
    assert len(pend["submissions"]) == 3

    from seneca.shared.codec import decode_delta_bytes

    expected_shapes = {k: tuple(v.shape) for k, v in base_sd.items()}
    cands = [
        CandidateDelta(
            submission_id=s["submission_id"],
            user_id=s["user_id"],
            trust_score=s["trust_score"],
            staleness=s["staleness"],
            delta=decode_delta_bytes(store.read_bytes(s["delta_object_key"]), expected_sha256=s["delta_sha256"], expected_shapes=expected_shapes),
        )
        for s in pend["submissions"]
    ]
    report = verify_and_aggregate(cands, expected_shapes=expected_shapes)
    assert len(report.accepted_ids) == 3

    fin = client.post(
        "/v1/internal/finalize-round",
        headers=ihdr,
        json={
            "run_id": manifest.run_id,
            "new_round": 1,
            "checkpoint_key": f"runs/{manifest.run_id}/checkpoints/round_00001.safetensors",
            "checkpoint_sha256": "a" * 64,
            "val_ppl_before": 14.5,
            "val_ppl_after": 13.8,
            "bisection_triggered": False,
            "verdicts": [
                {"submission_id": v.submission_id, "status": v.status, "cosine_sim": v.cosine_sim, "norm_ratio": v.norm_ratio, "reason": v.reason}
                for v in report.verdicts
            ],
        },
    )
    assert fin.status_code == 200
    assert fin.json()["accepted"] == 3

    # Check Public Live Portal telemetry endpoints
    ov = client.get("/v1/public/overview").json()
    assert ov["current_round"] == 1
    assert ov["global_tokens"] == 3 * 65536
    assert ov["latest_val_ppl"] == 13.8

    lb = client.get("/v1/public/leaderboard").json()["contributors"]
    assert len(lb) == 3
    assert lb[0]["trust_score"] == 38.0  # 35 start + 3 clean round!

    rds = client.get("/v1/public/rounds").json()["rounds"]
    assert len(rds) == 1
    assert rds[0]["val_ppl_after"] == 13.8
