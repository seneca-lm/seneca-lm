"""Stage 1: WSD Cosine LR Decay / Anneal for SENECA V4 (`SENECA-mini-preview`).

Takes any mid-training DiLoCo checkpoint (e.g. at 5B, 10B, or 25B tokens) and runs a
high-quality Anneal + Cosine LR Decay phase (`2.2e-4 -> 1.5e-5`) over `data_v4/anneal/*.bin`
using 1x or 2x GPU DDP (`torchrun --standalone --nproc_per_node=2 -m seneca.posttrain.decay ...`).

V3 Lesson: A 0.3B-1.0B token WSD Decay phase cuts holdout val_ppl by ~25-30% and
unlocks a major jump on LAMBADA, HellaSwag, PIQA, and ARC-Easy before SFT!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from seneca.posttrain.common import (
    cleanup_ddp,
    cosine_lr,
    evaluate_ppl_shards,
    init_ddp,
    load_token_shards,
    load_v4_checkpoint,
    sample_replay_batch,
    save_v4_checkpoint,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="SENECA V4 Stage 1: WSD Cosine Decay / Anneal")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Source V4 .safetensors checkpoint")
    ap.add_argument("--anneal-dir", type=Path, required=True, help="Directory with uint16 anneal .bin shards")
    ap.add_argument("--val-dir", type=Path, default=None, help="Optional holdout val shard dir (defaults to private_canary/anneal)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", default="looped_v4_450m")
    ap.add_argument("--steps", type=int, default=1500, help="1500 steps @ 131k tok/step = ~200M tok; 4000 = ~525M tok")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--variable-loops", action="store_true", help="Sample loop depth k in [2, 3] to sharpen Loop-FiLM")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ddp, rank, world, local_rank, device = init_ddp()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank * 997)

    shards = load_token_shards(args.anneal_dir)
    if not shards:
        raise SystemExit(f"No .bin shards found in {args.anneal_dir}")
    val_shards = load_token_shards(args.val_dir) if args.val_dir else shards[-1:]

    model = load_v4_checkpoint(args.checkpoint, arch=args.arch, device=device, dtype=torch.float32)
    model.grad_checkpointing = "half" if device.type == "cuda" else False
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    decay_p = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    tok_per_step = args.batch * args.grad_accum * args.seq_len * world
    vp0 = None
    if rank == 0:
        vl0, vp0 = evaluate_ppl_shards(raw_model, val_shards, args.seq_len, device)
        print(
            f"[V4 Decay] START | src={args.checkpoint.name} | world={world} | tok/step={tok_per_step:,} | "
            f"total_tok={tok_per_step * args.steps / 1e6:.1f}M | start val_ppl={vp0:.2f}",
            flush=True,
        )

    t0 = time.monotonic()
    use_amp = device.type == "cuda"
    for step in range(1, args.steps + 1):
        if (args.out_dir / "PAUSE").is_file():
            if rank == 0:
                save_v4_checkpoint(raw_model, args.out_dir, {"stage": "decay_paused", "step": step}, filename="paused.safetensors")
                print(f"[V4 Decay] Paused cleanly at step {step}.", flush=True)
            cleanup_ddp(ddp)
            return 0

        cur_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, warmup=args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        n_loops = rng.choice([2, 2, 3]) if args.variable_loops else raw_model.cfg.n_loops
        for _ in range(args.grad_accum):
            x, y = sample_replay_batch(shards, args.batch, args.seq_len, rng, device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, n_loops=n_loops, deep_supervision=False, run_mtp=True, return_logits=False)
                    (loss / args.grad_accum).backward()
            else:
                _, loss = model(x, y, n_loops=n_loops, deep_supervision=False, run_mtp=True, return_logits=False)
                (loss / args.grad_accum).backward()
            loss_acc += float(loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        if rank == 0 and (step == 1 or step % 25 == 0 or step == args.steps):
            el = max(1e-3, time.monotonic() - t0)
            tps = (step * tok_per_step) / el
            print(f"[V4 Decay] step {step:4d}/{args.steps} | loss={loss_acc:.4f} | lr={cur_lr:.2e} | {tps:,.0f} tok/s", flush=True)
        if rank == 0 and (step % args.eval_every == 0 or step == args.steps):
            vl, vp = evaluate_ppl_shards(raw_model, val_shards, args.seq_len, device)
            print(f"[V4 Decay] === EVAL step {step} | val_loss={vl:.4f} | val_ppl={vp:.2f} ===", flush=True)

    if rank == 0:
        vl1, vp1 = evaluate_ppl_shards(raw_model, val_shards, args.seq_len, device)
        out_path = save_v4_checkpoint(
            raw_model,
            args.out_dir,
            {
                "stage": "decay",
                "source_checkpoint": str(args.checkpoint),
                "steps": args.steps,
                "tokens_decayed": tok_per_step * args.steps,
                "start_val_ppl": round(vp0, 2) if vp0 else None,
                "end_val_ppl": round(vp1, 2),
            },
        )
        print(f"[V4 Decay] DONE | val_ppl {vp0:.2f} -> {vp1:.2f} -> {out_path}", flush=True)

    cleanup_ddp(ddp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
