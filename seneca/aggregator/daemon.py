"""Standalone SENECA Round Aggregator (works locally, on a GPU VM, or inside Modal Serverless L4)."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import torch

from seneca.aggregator.outer_opt import OuterNesterovOptimizer, evaluate_holdout_ppl
from seneca.aggregator.verify import CandidateDelta, verify_and_aggregate
from seneca.coordinator.storage import StorageBackend, build_storage_from_env
from seneca.shared.codec import decode_delta_bytes
from seneca.shared.manifest import RunManifest
from seneca.shared.models import build_model

log = logging.getLogger("seneca.aggregator")


DEFAULT_SAMPLE_PROMPTS: list[tuple[str, str]] = [
    ("EN", "The theory of gravity explains why"),
    ("DE", "Künstliche Intelligenz verändert die Welt, weil"),
    ("Code", 'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n'),
]


@torch.no_grad()
def generate_model_samples(
    model: torch.nn.Module,
    master_weights: dict[str, torch.Tensor],
    tokenizer_path: str | Path,
    device: str = "cpu",
    max_new_tokens: int = 36,
    temperature: float = 0.75,
    top_k: int = 40,
    rep_penalty: float = 1.15,
) -> list[dict[str, str]]:
    """Generates short deterministic EN/DE/Code samples from the latest checkpoint (runs post-finalize)."""
    p = Path(tokenizer_path)
    if not p.is_file():
        return []
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(p))

    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in master_weights.items()}, strict=True)
    model.eval()

    results: list[dict[str, str]] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)

    for lang, prompt in DEFAULT_SAMPLE_PROMPTS:
        enc = tok.encode(prompt)
        ids = list(enc.ids)
        if not ids:
            continue
        generated: list[int] = []
        for _ in range(max_new_tokens):
            ctx = ids[-256:]
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            logits, _ = model(x, targets=None, deep_supervision=False, run_mtp=False, return_logits=True)
            next_logits = logits[0, -1].detach().float().cpu()
            # Mild repetition penalty on recently generated tokens
            for seen in set(ids[-48:]):
                if 0 <= seen < next_logits.numel():
                    if next_logits[seen] > 0:
                        next_logits[seen] /= rep_penalty
                    else:
                        next_logits[seen] *= rep_penalty
            next_logits = next_logits / max(0.1, temperature)
            if top_k > 0 and top_k < next_logits.numel():
                top_vals, top_idx = torch.topk(next_logits, top_k)
                probs = torch.softmax(top_vals, dim=-1)
                pick = int(top_idx[int(torch.multinomial(probs, 1, generator=gen).item())].item())
            else:
                pick = int(torch.argmax(next_logits).item())
            ids.append(pick)
            generated.append(pick)
            # Stop cleanly on EOS token if present
            if pick in (0, 2):
                break
        out_text = tok.decode(generated, skip_special_tokens=True)
        results.append({"lang": lang, "prompt": prompt, "output": out_text})
    return results


def load_canary_batches(
    canary_path: str | Path,
    num_batches: int = 6,
    batch_size: int = 2,
    seq_len: int = 512,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Loads deterministic (x, y) holdout slices from a uint16 private canary .bin file."""
    p = Path(canary_path)
    if not p.is_file():
        return []
    raw = np.memmap(p, dtype=np.uint16, mode="r")
    stride = seq_len + 1
    needed = num_batches * batch_size * stride
    if len(raw) < stride * 2:
        return []
    # Spread deterministic slices evenly across the canary shard for broad domain coverage
    max_start = max(1, len(raw) - stride)
    total_seqs = num_batches * batch_size
    step = max(stride, max_start // max(1, total_seqs))
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    idx = 0
    for _ in range(num_batches):
        xs = []
        ys = []
        for _ in range(batch_size):
            off = (idx * step) % max_start
            seq = np.asarray(raw[off : off + stride], dtype=np.int64)
            if len(seq) < stride:
                continue
            xs.append(torch.from_numpy(seq[:-1]))
            ys.append(torch.from_numpy(seq[1:]))
            idx += 1
        if xs:
            batches.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0)))
    return batches


def run_single_aggregation_cycle(
    coordinator_url: str,
    internal_secret: str,
    storage: StorageBackend | None = None,
    run_id: str | None = None,
    holdout_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    device: str | None = None,
    baseline_cache: dict[str, float] | None = None,
    canary_monitor_only: bool = False,
) -> dict[str, Any]:
    """Polls Coordinator for pending deltas; if quorum is reached, verifies, updates & publishes checkpoint."""
    store = storage or build_storage_from_env()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    headers = {"X-Seneca-Internal-Secret": internal_secret}

    with httpx.Client(base_url=coordinator_url.rstrip("/"), timeout=120.0) as client:
        params = {"run_id": run_id} if run_id else {}
        resp = client.get("/v1/internal/pending-submissions", headers=headers, params=params)
        if resp.status_code == 404:
            return {"aggregated": False, "reason": "No active run (paused)"}
        resp.raise_for_status()
        payload = resp.json()

        if not payload["quorum_reached"]:
            return {
                "aggregated": False,
                "reason": f"Waiting for quorum ({len(payload['submissions'])}/{payload['quorum']})",
            }

        # Coalescing window: when a 4x/8x GPU pod finishes a round, GPUs submit within ~15-25s of
        # each other. Waiting briefly once when quorum==2 avoids splitting 4 same-round GPUs into
        # two back-to-back stale steps!
        coalesce_sec = float(os.getenv("SENECA_COALESCE_SECONDS", "0"))
        if coalesce_sec > 0 and len(payload["submissions"]) < max(4, int(payload["quorum"])):
            time.sleep(coalesce_sec)
            resp2 = client.get("/v1/internal/pending-submissions", headers=headers, params=params)
            resp2.raise_for_status()
            payload = resp2.json()

        manifest = RunManifest.model_validate(payload["manifest"])
        # Support per-run holdout canary override (e.g. SENECA-X 5-domain canary)
        run_canary_path = (manifest.canary_path or "").strip()
        if run_canary_path and Path(run_canary_path).is_file():
            run_batches = load_canary_batches(
                run_canary_path,
                num_batches=max(1, int(os.getenv("SENECA_CANARY_BATCHES", "12"))),
                batch_size=max(1, int(os.getenv("SENECA_CANARY_BATCH_SIZE", "1"))),
                seq_len=max(128, int(os.getenv("SENECA_CANARY_SEQ_LEN", "512"))),
            )
            if run_batches:
                holdout_batches = run_batches

        model = build_model(manifest.arch).to(dev)
        expected_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}

        ckpt_key = payload["latest_checkpoint_key"]
        if ckpt_key and store.exists(ckpt_key):
            master_state = OuterNesterovOptimizer.load_safetensors_bytes(store.read_bytes(ckpt_key))
            model.load_state_dict({k: v.to(dev) for k, v in master_state.items()}, strict=True)
        else:
            master_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

        outer_opt = OuterNesterovOptimizer(
            master_state,
            lr_outer=manifest.outer_lr,
            momentum=manifest.outer_momentum,
            delay_n=int(getattr(manifest, "delayed_nesterov_n", 1) or 1),
        )

        # Decode & Layer-1 verify all pending submissions
        candidates: list[CandidateDelta] = []
        pre_verdicts: list[dict[str, Any]] = []
        for s in payload["submissions"]:
            try:
                blob = store.read_bytes(s["delta_object_key"])
                delta = decode_delta_bytes(
                    blob,
                    expected_sha256=s["delta_sha256"],
                    expected_shapes=expected_shapes,
                )
                candidates.append(
                    CandidateDelta(
                        submission_id=s["submission_id"],
                        user_id=s["user_id"],
                        trust_score=float(s["trust_score"]),
                        staleness=int(s["staleness"]),
                        delta=delta,
                        tokens_processed=int(s.get("tokens_processed") or 0),
                        inner_loss=float(s["inner_loss"]) if s.get("inner_loss") is not None else None,
                    )
                )
            except Exception as exc:
                pre_verdicts.append(
                    {
                        "submission_id": s["submission_id"],
                        "status": "rejected_numerical",
                        "reason": f"Decode/SHA256 verification failed: {exc}",
                    }
                )

        # Load persistent outer Nesterov velocity + Delayed-Nesterov buffer BEFORE any preview_step()!
        vel_key = f"runs/{payload['run_id']}/checkpoints/outer_velocity.safetensors"
        buf_key = f"runs/{payload['run_id']}/checkpoints/outer_delay_buffer.safetensors"
        meta_key = f"runs/{payload['run_id']}/checkpoints/outer_delay_meta.json"
        if store.exists(vel_key):
            try:
                vel_sd = OuterNesterovOptimizer.load_safetensors_bytes(store.read_bytes(vel_key))
                if set(vel_sd.keys()) == set(outer_opt.velocity.keys()):
                    outer_opt.velocity = vel_sd
            except Exception as exc:
                log.warning("Could not load outer velocity buffer (starting fresh): %s", exc)
        if outer_opt.delay_n > 1:
            if store.exists(buf_key):
                try:
                    buf_sd = OuterNesterovOptimizer.load_safetensors_bytes(store.read_bytes(buf_key))
                    if set(buf_sd.keys()) == set(outer_opt.delta_buffer.keys()):
                        outer_opt.delta_buffer = buf_sd
                except Exception as exc:
                    log.warning("Could not load Delayed-Nesterov buffer: %s", exc)
            if store.exists(meta_key):
                try:
                    import json as _json
                    outer_opt.delay_step = int(_json.loads(store.read_bytes(meta_key).decode("utf-8")).get("delay_step", 0))
                except Exception:
                    pass

        has_vel = any(float(v.abs().max().item()) > 0.0 for v in outer_opt.velocity.values())
        cold_scale = 1.0 / (1.0 + outer_opt.momentum) if not has_vel else 1.0

        baseline_ppl: float | None = None
        holdout_fn = None
        if holdout_batches:
            if baseline_cache is not None and ckpt_key and ckpt_key in baseline_cache:
                baseline_ppl = baseline_cache[ckpt_key]
            else:
                baseline_ppl = evaluate_holdout_ppl(model, outer_opt.master_weights, holdout_batches, device=dev)
                if baseline_cache is not None and ckpt_key:
                    baseline_cache[ckpt_key] = baseline_ppl

            if not canary_monitor_only:
                def _eval_delta(agg_d: dict[str, torch.Tensor]) -> float:
                    cand_w = outer_opt.preview_step(agg_d, lr_scale=cold_scale)
                    return evaluate_holdout_ppl(model, cand_w, holdout_batches, device=dev)

                holdout_fn = _eval_delta

        report = verify_and_aggregate(
            candidates=candidates,
            expected_shapes=expected_shapes,
            cosine_min_sim=manifest.cosine_min_sim,
            trim_ratio=manifest.trim_ratio,
            max_norm_ratio=manifest.max_norm_ratio,
            max_staleness=manifest.max_staleness,
            holdout_eval_fn=holdout_fn,
            baseline_val_ppl=baseline_ppl,
            max_val_ppl_regression=manifest.max_val_ppl_regression,
        )

        # Staleness-aware outer LR damping: weighted_trimmed_mean normalizes weights to 1.0 even
        # when all submissions are stale, so we must damp lr_scale explicitly by mean staleness!
        accepted_ids = {v.submission_id for v in report.verdicts if v.status == "accepted"}
        accepted_cands = [c for c in candidates if c.submission_id in accepted_ids]
        mean_staleness = (
            sum(max(0, c.staleness) for c in accepted_cands) / len(accepted_cands)
            if accepted_cands
            else 0.0
        )
        # Gentle staleness scaling (0->1.0, 1->0.74, 2->0.59) paired with adaptive val_ppl line-search
        # below so staggered multi-GPU pods don't get choked to 10% LR while still preventing overshoots!
        lr_scale = (1.0 / (1.0 + 0.35 * mean_staleness)) * cold_scale

        new_round = int(payload["current_round"]) + 1
        new_ckpt_key = f"runs/{payload['run_id']}/checkpoints/round_{new_round:05d}.safetensors"
        val_ppl_after = report.val_ppl_after
        if report.aggregated_delta is not None:
            if holdout_batches and canary_monitor_only and baseline_ppl is not None:
                # Ratchet-proof line-search: always compare 1.0x AND 0.5x so we never blindly
                # ratchet uphill when 0.5x is better, and enforce a best-seen PPL ceiling +
                # velocity damping on uphill steps so outer momentum never snowballs.
                max_jump = float(os.getenv("SENECA_MAX_PPL_JUMP", "1.015"))
                best_cap_mult = float(os.getenv("SENECA_BEST_PPL_CAP", "1.02"))
                best_key = f"__best_seen_ppl__:{payload['run_id']}"
                if baseline_cache is not None:
                    prev_best = baseline_cache.get(best_key)
                    best_seen_ppl = min(float(prev_best), float(baseline_ppl)) if prev_best is not None else float(baseline_ppl)
                    baseline_cache[best_key] = best_seen_ppl
                else:
                    best_seen_ppl = float(baseline_ppl)

                trials: list[tuple[float, float, float]] = []  # (mult, trial_scale, trial_ppl)
                for mult in (1.0, 0.5):
                    trial_scale = lr_scale * mult
                    cand_w = outer_opt.preview_step(report.aggregated_delta, lr_scale=trial_scale)
                    trial_ppl = evaluate_holdout_ppl(model, cand_w, holdout_batches, device=dev)
                    log.info(
                        "Line-search mult=%.3f (lr_scale=%.3f): val_ppl %.2f -> %.2f",
                        mult, trial_scale, baseline_ppl, trial_ppl,
                    )
                    trials.append((mult, trial_scale, trial_ppl))

                # Only probe smaller steps (0.25x, 0.125x) if neither 1.0x nor 0.5x improved/held cleanly
                best_12 = min(trials, key=lambda x: x[2])
                if best_12[2] > baseline_ppl * 1.001 or best_12[2] > best_seen_ppl * best_cap_mult:
                    for mult in (0.25, 0.125):
                        trial_scale = lr_scale * mult
                        cand_w = outer_opt.preview_step(report.aggregated_delta, lr_scale=trial_scale)
                        trial_ppl = evaluate_holdout_ppl(model, cand_w, holdout_batches, device=dev)
                        log.info(
                            "Line-search mult=%.3f (lr_scale=%.3f): val_ppl %.2f -> %.2f",
                            mult, trial_scale, baseline_ppl, trial_ppl,
                        )
                        trials.append((mult, trial_scale, trial_ppl))
                        if trial_ppl <= baseline_ppl:
                            break

                # Pick the lowest-PPL candidate, preferring larger mult on near-ties (within 0.1%)
                min_ppl = min(t[2] for t in trials)
                near_best = [t for t in trials if t[2] <= min_ppl * 1.001]
                chosen_mult, chosen_scale, chosen_ppl = max(near_best, key=lambda x: x[0])

                # Guard against ratcheting above best_seen_ppl * best_cap_mult
                if chosen_ppl <= baseline_ppl * max_jump and (
                    chosen_ppl <= baseline_ppl or chosen_ppl <= best_seen_ppl * best_cap_mult
                ):
                    outer_opt.step(report.aggregated_delta, lr_scale=chosen_scale)
                    if chosen_ppl > baseline_ppl:
                        # Damp momentum on uphill steps so velocity never snowballs
                        for k in outer_opt.velocity:
                            outer_opt.velocity[k].mul_(0.75)
                    val_ppl_after = chosen_ppl
                    if baseline_cache is not None and chosen_ppl < best_seen_ppl:
                        baseline_cache[best_key] = float(chosen_ppl)
                    log.info(
                        "Committed outer step mult=%.3f lr_scale=%.3f (val_ppl %.2f -> %.2f, best=%.2f, staleness=%.1f)",
                        chosen_mult, chosen_scale, baseline_ppl, chosen_ppl, best_seen_ppl, mean_staleness,
                    )
                else:
                    # Dampen stale velocity so momentum doesn't keep pushing uphill
                    for k in outer_opt.velocity:
                        outer_opt.velocity[k].mul_(0.5)
                    log.warning(
                        "Skipped uphill outer step (best_trial=%.2f vs base=%.2f, best_seen=%.2f, staleness=%.1f); damped velocity.",
                        chosen_ppl, baseline_ppl, best_seen_ppl, mean_staleness,
                    )
                    val_ppl_after = baseline_ppl
            else:
                outer_opt.step(report.aggregated_delta, lr_scale=lr_scale)
                if holdout_batches:
                    # Always log & cache the exact Val-PPL of the committed post-step checkpoint weights!
                    val_ppl_after = evaluate_holdout_ppl(model, outer_opt.master_weights, holdout_batches, device=dev)

        ckpt_bytes, ckpt_sha = outer_opt.export_safetensors_bytes(dtype=torch.bfloat16)
        store.write_bytes(new_ckpt_key, ckpt_bytes)
        try:
            from safetensors.torch import save as st_save
            vel_bytes = st_save({k: v.to(torch.bfloat16).contiguous() for k, v in outer_opt.velocity.items()})
            store.write_bytes(vel_key, vel_bytes)
            if outer_opt.delay_n > 1:
                import json as _json
                buf_bytes = st_save({k: v.to(torch.bfloat16).contiguous() for k, v in outer_opt.delta_buffer.items()})
                store.write_bytes(buf_key, buf_bytes)
                store.write_bytes(meta_key, _json.dumps({"delay_step": outer_opt.delay_step}).encode("utf-8"))
        except Exception as exc:
            log.warning("Could not persist outer velocity buffer: %s", exc)

        verdicts = pre_verdicts + [
            {
                "submission_id": v.submission_id,
                "status": v.status,
                "cosine_sim": v.cosine_sim,
                "norm_ratio": v.norm_ratio,
                "reason": v.reason,
            }
            for v in report.verdicts
        ]
        fin = client.post(
            "/v1/internal/finalize-round",
            headers=headers,
            json={
                "run_id": payload["run_id"],
                "new_round": new_round,
                "checkpoint_key": new_ckpt_key,
                "checkpoint_sha256": ckpt_sha,
                "val_ppl_before": report.val_ppl_before,
                "val_ppl_after": val_ppl_after,
                "bisection_triggered": report.bisection_triggered,
                "verdicts": verdicts,
            },
        )
        fin.raise_for_status()
        if val_ppl_after is not None and baseline_cache is not None:
            baseline_cache[new_ckpt_key] = float(val_ppl_after)

        # Auto-prune old already-aggregated deltas & superseded checkpoints to prevent SSD fill-up
        try:
            root_dir = getattr(store, "root", None)
            if root_dir is not None:
                run_dir = Path(root_dir) / "runs" / payload["run_id"]
                ckpt_dir = run_dir / "checkpoints"
                keep_last = max(2, int(os.getenv("SENECA_KEEP_CHECKPOINTS", "3")))
                milestone_every = max(0, int(os.getenv("SENECA_MILESTONE_EVERY", "25")))
                if ckpt_dir.is_dir():
                    for f in ckpt_dir.glob("round_*.safetensors*"):
                        try:
                            r_idx = int(f.name.split("_")[1].split(".")[0])
                        except Exception:
                            continue
                        is_milestone = (milestone_every > 0 and r_idx % milestone_every == 0 and f.suffix == ".safetensors")
                        if r_idx <= new_round - keep_last and not is_milestone:
                            f.unlink(missing_ok=True)
                # Delete already-aggregated delta blobs from this cycle
                for s in payload["submissions"]:
                    try:
                        p_del = store._safe_path(s["delta_object_key"])
                        p_del.unlink(missing_ok=True)
                    except Exception:
                        pass
                # Also sweep any empty old delta round directories
                delta_root = run_dir / "deltas"
                if delta_root.is_dir():
                    for d in delta_root.iterdir():
                        if d.is_dir():
                            try:
                                d.rmdir()
                            except OSError:
                                pass
        except Exception as exc:
            log.warning("Storage auto-prune warning: %s", exc)

        res = fin.json()
        res["aggregated"] = True
        res["bisection_triggered"] = report.bisection_triggered
        res["val_ppl_after"] = val_ppl_after

        # Post-finalize Model Evolution sampling (runs AFTER round is published so GPUs never wait!)
        tok_path = os.getenv("SENECA_TOKENIZER_PATH", "").strip()
        sample_every = max(1, int(os.getenv("SENECA_SAMPLE_EVERY_ROUNDS", "5")))
        if tok_path and (new_round == 1 or new_round % sample_every == 0):
            try:
                t_s0 = time.perf_counter()
                samples = generate_model_samples(
                    model=model,
                    master_weights=outer_opt.master_weights,
                    tokenizer_path=tok_path,
                    device=dev,
                    max_new_tokens=int(os.getenv("SENECA_SAMPLE_TOKENS", "36")),
                )
                if samples:
                    client.post(
                        "/v1/internal/model-samples",
                        headers=headers,
                        json={
                            "run_id": payload["run_id"],
                            "round_number": new_round,
                            "global_tokens": int(res.get("global_tokens") or 0),
                            "val_ppl": val_ppl_after,
                            "samples": samples,
                        },
                    )
                    log.info("Published %d Model Evolution samples for Round #%d in %.1fs", len(samples), new_round, time.perf_counter() - t_s0)
            except Exception as exc:
                log.warning("Model Evolution sampling skipped: %s", exc)

        return res


def daemon_main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    url = os.getenv("SENECA_COORDINATOR_URL", "http://127.0.0.1:8000")
    secret = os.getenv("SENECA_INTERNAL_SECRET", "seneca-internal-dev-secret")
    poll_sec = float(os.getenv("SENECA_POLL_SECONDS", "30"))
    agg_dev = os.getenv("SENECA_AGGREGATOR_DEVICE", "").strip() or None
    canary_path = os.getenv("SENECA_CANARY_PATH", "").strip()
    canary_batches_n = max(1, int(os.getenv("SENECA_CANARY_BATCHES", "4")))
    canary_bs = max(1, int(os.getenv("SENECA_CANARY_BATCH_SIZE", "2")))
    canary_seq = max(128, int(os.getenv("SENECA_CANARY_SEQ_LEN", "512")))
    canary_monitor_only = os.getenv("SENECA_CANARY_MONITOR_ONLY", "0").strip().lower() in ("1", "true", "yes")

    holdout_batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if canary_path:
        holdout_batches = load_canary_batches(
            canary_path,
            num_batches=canary_batches_n,
            batch_size=canary_bs,
            seq_len=canary_seq,
        )
        if holdout_batches:
            tot_tok = sum(int(x.numel()) for x, _ in holdout_batches)
            mode_str = "MONITOR-ONLY (measures val_ppl without rejecting)" if canary_monitor_only else "ENFORCING Layer-4 Bisection"
            log.info(
                "Loaded Private Holdout Canary %s (%d batches, %d tokens) -> %s",
                canary_path, len(holdout_batches), tot_tok, mode_str,
            )
        else:
            log.warning("SENECA_CANARY_PATH=%s could not be loaded; val_ppl disabled.", canary_path)

    baseline_cache: dict[str, float] = {}
    log.info("SENECA Aggregator Daemon watching %s every %.0fs (device=%s)", url, poll_sec, agg_dev or "auto")
    while True:
        try:
            out = run_single_aggregation_cycle(
                url,
                secret,
                device=agg_dev,
                holdout_batches=holdout_batches,
                baseline_cache=baseline_cache,
                canary_monitor_only=canary_monitor_only,
            )
            if out.get("aggregated"):
                log.info("Round aggregated: %s", out)
        except Exception as exc:
            log.exception("Aggregation cycle error: %s", exc)
        time.sleep(poll_sec)


if __name__ == "__main__":
    daemon_main()
