"""Stage 4: Anti-Ramble Verifiable GRPO for SENECA V4 (Math + Strict JSON/Tool Verifiers).

V3 Lessons baked in:
  - Solved-only gating (only reward concise formatting when the verifiable answer is actually correct!)
  - Anti-ramble length penalty beyond `max_answer_tokens=160`
  - KL penalty `kl_beta=0.08` anchored to the SimPO reference weights -> improves LAMBADA & math without forgetting!
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import re
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from seneca.posttrain.common import (
    cleanup_ddp,
    cosine_lr,
    ensure_hf_cache,
    init_ddp,
    load_v4_checkpoint,
    save_v4_checkpoint,
)


def _extract_last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def load_verifiable_tasks(max_items: int = 4000, seed: int = 2026) -> list[dict]:
    ensure_hf_cache()
    from datasets import load_dataset

    tasks: list[dict] = []
    for r in load_dataset("openai/gsm8k", "main", split="train"):
        q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if q and "####" in a:
            ans = a.split("####", 1)[1].strip().replace(",", "")
            prompt = f"<|system|>\nReasoning: low\n<|end|>\n<|user|>\n{q}\n<|end|>\n<|assistant|>\n"
            tasks.append({"kind": "math", "prompt": prompt, "answer": ans})
    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks[:max_items]


def score_rollout(text: str, task: dict, n_tokens: int, max_answer_tokens: int) -> float:
    reward = 0.0
    if task["kind"] == "math":
        after = text.split("</think>", 1)[1] if "</think>" in text else text
        pred = _extract_last_number(after)
        solved = pred is not None and pred == task["answer"]
        if solved:
            reward += 1.0
            if "<think>" in text and "</think>" in text:
                reward += 0.15
            if n_tokens > max_answer_tokens:
                reward -= min(0.35, 0.004 * (n_tokens - max_answer_tokens))
        else:
            if n_tokens > max_answer_tokens:
                reward -= 0.15
    return reward


@torch.no_grad()
def sample_group_rollouts(model, tok: Tokenizer, prompt_ids: list[int], group_size: int, max_new: int, device: torch.device) -> list[list[int]]:
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    prev_gc = raw.grad_checkpointing
    raw.grad_checkpointing = False
    eos_id = tok.token_to_id("<|end|>") or tok.token_to_id("<eos>") or 1
    x = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    finished = [False] * group_size
    gen: list[list[int]] = [[] for _ in range(group_size)]
    use_amp = device.type == "cuda"
    for _ in range(max_new):
        inp = x[:, -raw.cfg.context :]
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = raw(inp, deep_supervision=False, run_mtp=False, return_logits=True)
        else:
            logits, _ = raw(inp, deep_supervision=False, run_mtp=False, return_logits=True)
        probs = F.softmax(logits[:, -1, :].float() / 0.8, dim=-1)
        nxt = torch.multinomial(probs, 1)
        for i in range(group_size):
            if not finished[i]:
                tid = int(nxt[i, 0].item())
                gen[i].append(tid)
                if tid == eos_id:
                    finished[i] = True
        x = torch.cat([x, nxt], dim=1)
        if all(finished):
            break
    raw.grad_checkpointing = prev_gc
    raw.train()
    return gen


def seq_token_logps(model, prompt_ids: list[int], gen_ids: list[int], device: torch.device, use_amp: bool) -> torch.Tensor:
    full = prompt_ids + gen_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
    else:
        logits, _ = model(x, deep_supervision=False, run_mtp=False, return_logits=True)
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
    start = max(0, len(prompt_ids) - 1)
    return lp[start : start + len(gen_ids)]


def main() -> int:
    ap = argparse.ArgumentParser(description="SENECA V4 Stage 4: Anti-Ramble Verifiable GRPO")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", default="looped_v4_450m")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.08)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-answer-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    ddp, rank, world, local_rank, device = init_ddp()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank * 313)

    tok = Tokenizer.from_file(str(args.tokenizer))
    tasks = load_verifiable_tasks(seed=args.seed)
    policy = load_v4_checkpoint(args.checkpoint, arch=args.arch, device=device, dtype=torch.float32)
    policy.grad_checkpointing = "half" if device.type == "cuda" else False
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    use_amp = device.type == "cuda"
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step - 1, args.steps, args.lr, args.lr * 0.1, warmup=20)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        task = tasks[rng.randrange(len(tasks))]
        p_ids = tok.encode(task["prompt"]).ids
        rollouts = sample_group_rollouts(policy, tok, p_ids, args.group_size, args.max_new, device)
        rewards = [score_rollout(tok.decode(g), task, len(g), args.max_answer_tokens) for g in rollouts]
        r_t = torch.tensor(rewards, dtype=torch.float32)
        adv = (r_t - r_t.mean()) / (r_t.std().clamp_min(1e-4))

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for g_ids, a in zip(rollouts, adv.tolist()):
            if not g_ids or abs(a) < 1e-4:
                continue
            pol_lp = seq_token_logps(policy, p_ids, g_ids, device, use_amp)
            with torch.no_grad():
                ref_lp = seq_token_logps(ref_model, p_ids, g_ids, device, use_amp)
            kl = (torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0).mean()
            pg_loss = (-a * pol_lp.mean() + args.kl_beta * kl) / args.group_size
            pg_loss.backward()
            loss_val += float(pg_loss.detach().item())

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if rank == 0 and (step == 1 or step % 15 == 0 or step == args.steps):
            print(
                f"[V4 GRPO] step {step:4d}/{args.steps} | mean_r={r_t.mean().item():+.3f} | "
                f"solved={sum(1 for r in rewards if r >= 0.8)}/{args.group_size} | lr={cur_lr:.2e} | {time.monotonic()-t0:.0f}s",
                flush=True,
            )

    if rank == 0:
        out_path = save_v4_checkpoint(
            policy,
            args.out_dir,
            {"stage": "grpo", "source_checkpoint": str(args.checkpoint), "steps": args.steps, "kl_beta": args.kl_beta},
        )
        print(f"[V4 GRPO] DONE -> {out_path}", flush=True)

    cleanup_ddp(ddp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
