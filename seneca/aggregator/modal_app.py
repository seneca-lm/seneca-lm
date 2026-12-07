"""Modal.com Serverless L4 GPU Aggregator for SENECA (Package A: ~$0-$15/mo).

Why Modal Serverless L4:
  - Scales to zero between DiLoCo rounds (you pay $0 while community GPUs compute).
  - Wakes in ~5-10 seconds on a 24 GB NVIDIA L4 GPU (~$0.80/hr), verifies all deltas
    through all 4 Byzantine defense layers + Secret Holdout Canary Eval + Outer-Nesterov-SGD,
    uploads the new safetensors checkpoint to Cloudflare R2 ($0 egress), and shuts down.
  - At 1 round every 30-45 minutes (~45s GPU time per round), 1,000 rounds cost ~$10 total
    (covered by Modal's $30/mo free starter credit!).

Deploy command:
  modal secret create seneca-aggregator \\
    SENECA_COORDINATOR_URL=https://api.seneca-lm.net \\
    SENECA_INTERNAL_SECRET=... \\
    SENECA_R2_ENDPOINT=https://<account>.r2.cloudflarestorage.com \\
    SENECA_R2_BUCKET=seneca-lm \\
    SENECA_R2_ACCESS_KEY_ID=... \\
    SENECA_R2_SECRET_ACCESS_KEY=...
  modal deploy seneca/aggregator/modal_app.py
"""
from __future__ import annotations

import os

try:
    import modal
except ImportError:  # pragma: no cover - modal is optional for local runs
    modal = None


if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.4.0",
            "safetensors>=0.4.3",
            "zstandard>=0.22.0",
            "numpy>=1.26.0",
            "httpx>=0.27.0",
            "pydantic>=2.7.0",
            "boto3>=1.34.0",
        )
        .add_local_python_source("seneca")
    )

    app = modal.App("seneca-aggregator")

    @app.function(
        image=image,
        gpu="L4",
        timeout=900,
        schedule=modal.Period(minutes=5),
        secrets=[modal.Secret.from_name("seneca-aggregator")],
    )
    def aggregate_if_quorum():
        """Scheduled every 5 minutes; exits in <1s if quorum is not yet reached."""
        from seneca.aggregator.daemon import run_single_aggregation_cycle

        return run_single_aggregation_cycle(
            coordinator_url=os.environ["SENECA_COORDINATOR_URL"],
            internal_secret=os.environ["SENECA_INTERNAL_SECRET"],
            device="cuda",
        )

    @app.function(
        image=image,
        gpu="L4",
        timeout=900,
        secrets=[modal.Secret.from_name("seneca-aggregator")],
    )
    @modal.fastapi_endpoint(method="POST")
    def trigger_webhook(payload: dict):
        """Instant webhook triggered by the Coordinator the moment round_quorum is hit."""
        from seneca.aggregator.daemon import run_single_aggregation_cycle

        if payload.get("secret") != os.environ["SENECA_INTERNAL_SECRET"]:
            return {"error": "forbidden"}
        return run_single_aggregation_cycle(
            coordinator_url=os.environ["SENECA_COORDINATOR_URL"],
            internal_secret=os.environ["SENECA_INTERNAL_SECRET"],
            run_id=payload.get("run_id"),
            device="cuda",
        )
