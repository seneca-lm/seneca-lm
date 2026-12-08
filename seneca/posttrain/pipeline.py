"""1-Command Modular Post-Training Orchestrator for SENECA V4 (`SENECA-mini-preview`).

Example (at 5B or 10B tokens on 2x R9700 GPUs):
    python -m seneca.posttrain.pipeline \
      --checkpoint /home/drluc/.local/state/seneca/storage/runs/seneca-mini-preview/checkpoints/round_00150.safetensors \
      --tokenizer /home/drluc/wtable-prototype/data_v4/tokenizer.json \
      --anneal-dir /home/drluc/wtable-prototype/data_v4/anneal \
      --out-dir /home/drluc/seneca-posttrain/test_5b \
      --stages decay,sft,simpo,grpo,eval \
      --gpus 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def _run(label: str, cmd: list[str]) -> float:
    print(f"\n================ [SENECA V4 POST-TRAIN] {label} ================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        raise SystemExit(f"Stage {label} failed with exit code {res.returncode}")
    print(f"[SENECA V4 POST-TRAIN] {label} finished in {dt / 60:.1f} min", flush=True)
    return dt


def _launch_prefix(gpus: int) -> list[str]:
    py = Path(sys.executable)
    if gpus > 1:
        torchrun = py.with_name("torchrun")
        if torchrun.is_file():
            return [str(torchrun), "--standalone", f"--nproc_per_node={gpus}", "-m"]
    return [str(py), "-m"]


def main() -> int:
    ap = argparse.ArgumentParser(description="SENECA V4 End-to-End Post-Training Pipeline")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Base V4 round_XXXXX.safetensors checkpoint")
    ap.add_argument("--tokenizer", type=Path, required=True, help="V4 49k tokenizer.json")
    ap.add_argument("--anneal-dir", type=Path, default=None, help="V4 anneal shards dir (for Decay + 15% SFT replay)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", default="looped_v4_450m")
    ap.add_argument("--stages", default="decay,sft,simpo,grpo,eval", help="Comma-separated stages to run")
    ap.add_argument("--gpus", type=int, default=2, help="Number of GPUs for DDP stages (1 or 2)")
    ap.add_argument("--decay-steps", type=int, default=1500)
    ap.add_argument("--sft-steps", type=int, default=1500)
    ap.add_argument("--simpo-steps", type=int, default=350)
    ap.add_argument("--grpo-steps", type=int, default=300)
    ap.add_argument("--eval-n", type=int, default=200)
    args = ap.parse_args()

    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.out_dir / "pipeline_status.json"

    stage_ckpts: dict[str, Path] = {"base": args.checkpoint}
    cur_ckpt = args.checkpoint
    ddp_pre = _launch_prefix(args.gpus)
    single_pre = [sys.executable, "-m"]

    def _save_status(active_stage: str, state: str, extra: dict | None = None) -> None:
        doc = {
            "active_stage": active_stage,
            "state": state,
            "checkpoints": {k: str(v) for k, v in stage_ckpts.items()},
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra or {}),
        }
        status_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # 1. WSD Decay / Anneal
    if "decay" in stages:
        if not args.anneal_dir:
            raise SystemExit("--anneal-dir is required when running the 'decay' stage")
        d_dir = args.out_dir / "01_decay"
        if not (d_dir / "model.safetensors").is_file():
            _save_status("decay", "running")
            _run(
                "01_decay",
                ddp_pre
                + [
                    "seneca.posttrain.decay",
                    "--checkpoint", str(cur_ckpt),
                    "--anneal-dir", str(args.anneal_dir),
                    "--out-dir", str(d_dir),
                    "--arch", args.arch,
                    "--steps", str(args.decay_steps),
                    "--variable-loops",
                ],
            )
        cur_ckpt = d_dir / "model.safetensors"
        stage_ckpts["decay"] = cur_ckpt

    # 2. Anti-Forgetting Bilingual SFT + Thinking + Tools
    if "sft" in stages:
        s_dir = args.out_dir / "02_sft"
        if not (s_dir / "model.safetensors").is_file():
            _save_status("sft", "running")
            cmd = ddp_pre + [
                "seneca.posttrain.sft",
                "--checkpoint", str(cur_ckpt),
                "--tokenizer", str(args.tokenizer),
                "--out-dir", str(s_dir),
                "--arch", args.arch,
                "--steps", str(args.sft_steps),
                "--replay-ratio", "0.15",
            ]
            if args.anneal_dir:
                cmd += ["--anneal-dir", str(args.anneal_dir)]
            _run("02_sft", cmd)
        cur_ckpt = s_dir / "model.safetensors"
        stage_ckpts["sft"] = cur_ckpt

    # 3. Gentle SimPO (nll_weight=0.25)
    if "simpo" in stages:
        p_dir = args.out_dir / "03_simpo"
        if not (p_dir / "model.safetensors").is_file():
            _save_status("simpo", "running")
            _run(
                "03_simpo",
                ddp_pre
                + [
                    "seneca.posttrain.simpo",
                    "--checkpoint", str(cur_ckpt),
                    "--tokenizer", str(args.tokenizer),
                    "--out-dir", str(p_dir),
                    "--arch", args.arch,
                    "--steps", str(args.simpo_steps),
                    "--nll-weight", "0.25",
                ],
            )
        cur_ckpt = p_dir / "model.safetensors"
        stage_ckpts["simpo"] = cur_ckpt

    # 4. Anti-Ramble Verifiable GRPO
    if "grpo" in stages:
        g_dir = args.out_dir / "04_grpo"
        if not (g_dir / "model.safetensors").is_file():
            _save_status("grpo", "running")
            _run(
                "04_grpo",
                single_pre
                + [
                    "seneca.posttrain.grpo",
                    "--checkpoint", str(cur_ckpt),
                    "--tokenizer", str(args.tokenizer),
                    "--out-dir", str(g_dir),
                    "--arch", args.arch,
                    "--steps", str(args.grpo_steps),
                    "--kl-beta", "0.08",
                ],
            )
        cur_ckpt = g_dir / "model.safetensors"
        stage_ckpts["grpo"] = cur_ckpt

    # 5. 6-Suite Zero-Shot Progression Eval across all stages
    if "eval" in stages:
        _save_status("eval", "running")
        summary: dict[str, dict] = {}
        for name, ckpt in stage_ckpts.items():
            out_json = args.out_dir / f"eval_{name}.json"
            _run(
                f"eval_{name}",
                single_pre
                + [
                    "seneca.tools.eval_benchmarks",
                    "--checkpoint", str(ckpt),
                    "--tokenizer", str(args.tokenizer),
                    "--arch", args.arch,
                    "--n", str(args.eval_n),
                    "--json-out", str(out_json),
                ],
            )
            if out_json.is_file():
                summary[name] = json.loads(out_json.read_text(encoding="utf-8"))
        (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== SENECA V4 POST-TRAINING 6-SUITE PROGRESSION ===", flush=True)
        for name, doc in summary.items():
            print(f"  {name:8s} | Avg={doc.get('avg_score')}% | {doc.get('scores')}", flush=True)

    _save_status("completed", "done")
    print(f"\n[SENECA V4 POST-TRAIN] Pipeline complete -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
