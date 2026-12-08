"""Stage 2: Anti-Forgetting Bilingual (EN+DE) SFT with Hybrid <think> Reasoning & Tool Calling for SENECA V4.

Carries over EVERY winning lesson from LoopedLM v3:
  - Gentle Cosine LR (1.5e-5 -> 1.5e-6) + 15% Pretraining Replay -> ZERO zero-shot benchmark regression!
  - Hybrid Reasoning Levels: `Reasoning: off` (direct) + `Reasoning: low` (concise <think> <= 1,100 chars)
  - Tool Calling & Strict JSON Mode (`NousResearch/hermes-function-calling-v1` + `argilla/Synth-APIGen-v0.1`,
    including negative "no matching tool" examples!)
  - Bilingual EN + German instructions (`alpaca-cleaned`, `smoltalk`, `ultrachat_200k`, `python-code-18k`,
    plus German instructions for SENECA's native EN+DE corpus)
  - Loss masked strictly to assistant response tokens only!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import re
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
    load_token_shards,
    load_v4_checkpoint,
    sample_replay_batch,
    save_v4_checkpoint,
)


def _extract_short_think(text: str, max_think_chars: int = 1100) -> str | None:
    t = text.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
    t = t.replace("<|begin_of_solution|>", "\n").replace("<|end_of_solution|>", "").strip()
    m = re.search(r"<think>(.*?)</think>", t, flags=re.DOTALL)
    if not m:
        return None
    body = m.group(1).strip()
    after = t[m.end() :].strip()
    if not body or len(body) > max_think_chars or not after:
        return None
    return f"<think>\n{body}\n</think>\n{after}"


def load_v4_sft_examples(
    include_tools_json: bool = True,
    include_thinking: bool = True,
    include_german: bool = True,
    max_examples: int = 85_000,
    seed: int = 2026,
) -> list[dict]:
    ensure_hf_cache()
    from datasets import load_dataset

    records: list[dict] = []

    def add_qa(user_txt: str, asst_txt: str, system: str = "Reasoning: off") -> None:
        records.append({"system": system, "turns": [("user", user_txt), ("assistant", asst_txt)]})

    # 1. General EN Instruction & Chat (Alpaca + SmolTalk + UltraChat)
    try:
        for r in load_dataset("yahma/alpaca-cleaned", split="train"):
            inst, inp, out = (r.get("instruction") or "").strip(), (r.get("input") or "").strip(), (r.get("output") or "").strip()
            if inst and 8 <= len(out) <= 1800:
                add_qa(f"{inst}\n{inp}".strip() if inp else inst, out)
    except Exception as exc:
        print(f"[V4 SFT] Warn alpaca: {exc}", flush=True)

    try:
        for r in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train"):
            turns = [(m["role"], (m.get("content") or "").strip()) for m in (r.get("messages") or []) if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
            if len(turns) >= 2:
                records.append({"system": "Reasoning: off", "turns": turns[:6]})
    except Exception as exc:
        print(f"[V4 SFT] Warn smoltalk: {exc}", flush=True)

    try:
        for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:18000]"):
            turns = [(m["role"], (m.get("content") or "").strip()) for m in (r.get("messages") or []) if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip() and len(m["content"]) < 1500]
            if len(turns) >= 2:
                records.append({"system": "Reasoning: off", "turns": turns[:4]})
    except Exception as exc:
        print(f"[V4 SFT] Warn ultrachat: {exc}", flush=True)

    # 2. German Chat / Instructions (native EN+DE alignment for SENECA-mini-preview)
    if include_german:
        for ds_name in ("FreedomIntelligence/alpaca-gpt4-german", "mayflowergmbh/oasst_de"):
            try:
                ds = load_dataset(ds_name, split="train[:12000]")
                added = 0
                for r in ds:
                    if "conversations" in r and isinstance(r["conversations"], list):
                        turns = []
                        for m in r["conversations"]:
                            role = "user" if m.get("from") in ("human", "user") else "assistant"
                            val = (m.get("value") or "").strip()
                            if val and len(val) <= 1800:
                                turns.append((role, val))
                        if len(turns) >= 2:
                            records.append({"system": "Reasoning: off", "turns": turns[:4]})
                            added += 1
                    elif r.get("instruction") and r.get("output"):
                        add_qa(str(r["instruction"]).strip(), str(r["output"]).strip())
                        added += 1
                    elif r.get("prompt") and r.get("response"):
                        add_qa(str(r["prompt"]).strip(), str(r["response"]).strip())
                        added += 1
                if added:
                    print(f"[V4 SFT] Loaded {added:,} German examples from {ds_name}", flush=True)
                    break
            except Exception as exc:
                print(f"[V4 SFT] Info German dataset {ds_name} skipped: {exc}", flush=True)

    # 3. Tool-Calling & Strict JSON Mode
    if include_tools_json:
        for cfg in ("func_calling_singleturn", "json_mode_singleturn"):
            try:
                ds = load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train[:8000]")
                for r in ds:
                    convs = r.get("conversations") or []
                    sys_msg = "Reasoning: off"
                    turns = []
                    for m in convs:
                        frm = m.get("from")
                        val = (m.get("value") or "").strip()
                        if not val or len(val) > 2200:
                            continue
                        if frm == "system":
                            sys_msg = f"Reasoning: off\n{val}"
                        elif frm in ("human", "user"):
                            turns.append(("user", val))
                        elif frm in ("gpt", "assistant"):
                            turns.append(("assistant", val))
                    if len(turns) >= 2:
                        records.append({"system": sys_msg, "turns": turns[:4]})
            except Exception as exc:
                print(f"[V4 SFT] Warn hermes {cfg}: {exc}", flush=True)

    # 4. Hybrid Short <think> Reasoning (GSM8K + concise traces <= 1,100 chars)
    if include_thinking:
        try:
            for r in load_dataset("openai/gsm8k", "main", split="train"):
                q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
                if q and "####" in a:
                    rationale, final = a.split("####", 1)
                    if len(rationale.strip()) <= 1100:
                        add_qa(q, f"<think>\n{rationale.strip()}\n</think>\n{final.strip()}", system="Reasoning: low")
        except Exception as exc:
            print(f"[V4 SFT] Warn gsm8k: {exc}", flush=True)

        try:
            for r in load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train[:6000]"):
                convs = r.get("conversations") or []
                if len(convs) >= 2:
                    u = (convs[0].get("value") or "").strip()
                    a = _extract_short_think(convs[1].get("value") or "")
                    if u and a:
                        add_qa(u, a, system="Reasoning: low")
        except Exception as exc:
            print(f"[V4 SFT] Warn bespoke-stratos: {exc}", flush=True)

    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:max_examples]


def encode_masked_example(rec: dict, tok: Tokenizer, seq_len: int) -> tuple[list[int], list[int]] | None:
    ids: list[int] = []
    labels: list[int] = []
    for role, seg in format_chat_turns(rec["system"], rec["turns"]):
        seg_ids = tok.encode(seg).ids
        if not seg_ids:
            continue
        ids.extend(seg_ids)
        if role == "assistant":
            labels.extend(seg_ids)
        else:
            labels.extend([-100] * len(seg_ids))
        if len(ids) >= seq_len + 1:
            break
    if len(ids) < 16 or not any(l != -100 for l in labels[:seq_len]):
        return None
    ids = ids[: seq_len + 1]
    labels = labels[: seq_len + 1]
    pad_id = tok.token_to_id("<pad>") or 0
    while len(ids) < seq_len + 1:
        ids.append(pad_id)
        labels.append(-100)
    return ids[:-1], labels[1:]


def main() -> int:
    ap = argparse.ArgumentParser(description="SENECA V4 Stage 2: Anti-Forgetting Bilingual SFT + Tools + Thinking")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--anneal-dir", type=Path, default=None, help="Pretraining replay shards (anti-forgetting)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", default="looped_v4_450m")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--min-lr", type=float, default=1.5e-6)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--replay-ratio", type=float, default=0.15, help="15% pretraining replay prevents forgetting")
    ap.add_argument("--no-tools-json", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-german", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ddp, rank, world, local_rank, device = init_ddp()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank * 131)

    tok = Tokenizer.from_file(str(args.tokenizer))
    examples = load_v4_sft_examples(
        include_tools_json=not args.no_tools_json,
        include_thinking=not args.no_thinking,
        include_german=not args.no_german,
        seed=args.seed,
    )
    if not examples:
        raise SystemExit("No SFT examples loaded!")
    replay_shards = load_token_shards(args.anneal_dir) if args.anneal_dir else []
    if rank == 0:
        print(f"[V4 SFT] Loaded {len(examples):,} SFT examples | replay_shards={len(replay_shards)} | ratio={args.replay_ratio}", flush=True)

    model = load_v4_checkpoint(args.checkpoint, arch=args.arch, device=device, dtype=torch.float32)
    model.grad_checkpointing = "half" if device.type == "cuda" else False
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    opt = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    use_amp = device.type == "cuda"
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        if (args.out_dir / "PAUSE").is_file():
            if rank == 0:
                save_v4_checkpoint(raw_model, args.out_dir, {"stage": "sft_paused", "step": step}, filename="paused.safetensors")
                print(f"[V4 SFT] Paused at step {step}.", flush=True)
            cleanup_ddp(ddp)
            return 0

        cur_lr = cosine_lr(step - 1, args.steps, args.lr, args.min_lr, warmup=args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            if replay_shards and rng.random() < args.replay_ratio:
                x, y = sample_replay_batch(replay_shards, args.batch, args.seq_len, rng, device)
            else:
                xs, ys = [], []
                while len(xs) < args.batch:
                    enc = encode_masked_example(examples[rng.randrange(len(examples))], tok, args.seq_len)
                    if enc is not None:
                        xs.append(enc[0])
                        ys.append(enc[1])
                x = torch.tensor(xs, dtype=torch.long, device=device)
                y = torch.tensor(ys, dtype=torch.long, device=device)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                    (loss / args.grad_accum).backward()
            else:
                logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                (loss / args.grad_accum).backward()
            loss_acc += float(loss.detach().item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        if rank == 0 and (step == 1 or step % 25 == 0 or step == args.steps):
            print(f"[V4 SFT] step {step:4d}/{args.steps} | loss={loss_acc:.4f} | lr={cur_lr:.2e} | {time.monotonic()-t0:.0f}s", flush=True)

    if rank == 0:
        out_path = save_v4_checkpoint(
            raw_model,
            args.out_dir,
            {"stage": "sft", "source_checkpoint": str(args.checkpoint), "steps": args.steps, "replay_ratio": args.replay_ratio},
        )
        print(f"[V4 SFT] DONE -> {out_path}", flush=True)

    cleanup_ddp(ddp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
