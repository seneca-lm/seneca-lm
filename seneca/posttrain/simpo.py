"""Stage 3: Gentle Reference-Free SimPO Preference Alignment for SENECA V4.

V3 Lesson: Low LR (5e-6), 350 steps, and a strong NLL anchor (`nll_weight=0.25`) on chosen
completions aligns tone & instruction-following WITHOUT hurting zero-shot benchmark accuracy!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

from seneca.posttrain.common import (
    cleanup_ddp,
    cosine_lr,
    ensure_hf_cache,
    format_chat_turns,
    init_ddp,
    load_v4_checkpoint,
    save_v4_checkpoint,
)


def load_preference_pairs(max_pairs: int = 12_000, seed: int = 2026) -> list[tuple[str, str, str]]:
    ensure_hf_cache()
    from datasets import load_dataset

    pairs: list[tuple[str, str, str]] = []
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs[:16000]")
    for r in ds:
        chosen = r.get("chosen") or []
        rejected = r.get("rejected") or []
        if len(chosen) >= 2 and len(rejected) >= 2:
            prompt = (chosen[0].get("content") or "").strip()
            c_txt = (chosen[1].get("content") or "").strip()
            r_txt = (rejected[1].get("content") or "").strip()
            if prompt and c_txt and r_txt and len(c_txt) <= 1600 and len(r_txt) <= 1600:
                pairs.append((prompt, c_txt, r_txt))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def avg_response_logp(model, tok: Tokenizer, prompt: str, response: str, seq_len: int, device: torch.device, use_amp: bool) -> torch.Tensor:
    segs = format_chat_turns("Reasoning: off", [("user", prompt), ("assistant", response)])
    ids, mask = [], []
    for role, seg in segs:
        s = tok.encode(seg).ids
        ids.extend(s)
        mask.extend([1 if role == "assistant" else 0] * len(s))
    ids = ids[:seq_len]
    mask = mask[:seq_len]
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    m = torch.tensor([mask[1:]], dtype=torch.float32, device=device)
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
    else:
        logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * m).sum() / m.sum().clamp_min(1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="SENECA V4 Stage 3: Gentle Reference-Free SimPO")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", default="looped_v4_450m")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ddp, rank, world, local_rank, device = init_ddp()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank * 71)

    tok = Tokenizer.from_file(str(args.tokenizer))
    pairs = load_preference_pairs(seed=args.seed)
    model = load_v4_checkpoint(args.checkpoint, arch=args.arch, device=device, dtype=torch.float32)
    model.grad_checkpointing = "half" if device.type == "cuda" else False
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    use_amp = device.type == "cuda"
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step - 1, args.steps, args.lr, args.lr * 0.1, warmup=25)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        margin_acc = 0.0
        for _ in range(args.grad_accum):
            p_txt, c_txt, r_txt = pairs[rng.randrange(len(pairs))]
            lp_c = avg_response_logp(model, tok, p_txt, c_txt, args.seq_len, device, use_amp)
            lp_r = avg_response_logp(model, tok, p_txt, r_txt, args.seq_len, device, use_amp)
            margin = lp_c - lp_r
            simpo_loss = -F.logsigmoid(args.beta * margin - args.gamma)
            nll_anchor = -lp_c
            loss = (simpo_loss + args.nll_weight * nll_anchor) / args.grad_accum
            loss.backward()
            loss_acc += float(loss.detach().item())
            margin_acc += float(margin.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if rank == 0 and (step == 1 or step % 25 == 0 or step == args.steps):
            print(f"[V4 SimPO] step {step:4d}/{args.steps} | loss={loss_acc:.4f} | margin={margin_acc:+.4f} | lr={cur_lr:.2e} | {time.monotonic()-t0:.0f}s", flush=True)

    if rank == 0:
        out_path = save_v4_checkpoint(
            raw_model,
            args.out_dir,
            {"stage": "simpo", "source_checkpoint": str(args.checkpoint), "steps": args.steps, "nll_weight": args.nll_weight},
        )
        print(f"[V4 SimPO] DONE -> {out_path}", flush=True)

    cleanup_ddp(ddp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
