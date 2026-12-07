# SENECA Architecture Guide

This guide explains **how SENECA trains strong open-weight LLMs over ordinary home internet** — combining **Looped Transformers**, **Semi-Async DiLoCo**, **Int8-Blockwise + Zstd Delta Compression**, and **Phase-2 Verifiable GRPO**.

---

## 1. Why Looped Transformers (`LoopedLM`)?

In a standard dense Transformer, every layer has its own separate weights. Going from 22 layers to 48 layers more than doubles parameter count, VRAM usage, and network transfer size.

A **SENECA LoopedLM** splits the network into three regions:
1. **Entry Stack** (`n_entry` layers) — projects raw token embeddings into a rich semantic representation and creates a residual **entry anchor**.
2. **Recursive Core** (`n_core` layers) — executed **`k ∈ 1..5` times in a loop** (adaptive Test-Time Compute Scaling). In **LoopedLM v4**, each pass uses **Per-Loop AdaRMSNorm (FiLM)** (`scale, shift` per layer & loop), **Value-Residuals (ResFormer)** anchored to `v0`, **Entry-Engram / mHC**, and **Document-Boundary FlexAttention (`4k → 16k` SWA)** so pass 0 parses syntax, pass 1 plans, and passes 2–4 verify without duplicating weights.
3. **Exit Stack** (`n_exit` layers) — refines the final state and projects back to vocabulary logits (weight-tied with input embeddings).

```mermaid
flowchart TB
    IN["Packed Docs (Document-Boundary FlexAttention · 4k→16k SWA)"] --> EMB["Token Embedding (49,152 vocab)"]
    EMB --> ENTRY["Entry Stack (4 Blocks) + Entry-Engram & v0 Anchor"]
    ENTRY --> LOOP_IN["Loop Pass k ∈ 1..5:<br/>Per-Loop AdaRMSNorm (FiLM)"]
    LOOP_IN --> CORE["Shared Recursive Core<br/>(14–18 Blocks · GQA · QK-Norm · Value-Residual · SwiGLU)"]
    CORE --> GATE["Gated Residual / mHC Stream<br/>1× = 22L (Fast) · 3× = 50L · 5× = 78L (Deep)"]
    GATE -- "Next Loop Pass (k < L)" --> LOOP_IN
    GATE -- "Exit" --> EXIT["Exit Stack (4–6 Blocks) + RMSNorm"]
    EXIT --> OUT["Tied LM Head → Next-Token Logits + z-loss"]
```

### Bandwidth Advantage for Community Training

Because the shared core weights are reused `k ∈ 1..5` times, a **450M-parameter LoopedLM v4** scales continuously from **22 effective layers (1× fast)** to **78 effective layers (5× deep)**, and **`seneca_1b` (~1.1B)** scales from **28 to 100 effective layers** while keeping downloads and uploads compact:

| Model Preset | Unique Params | Effective Layers (`k ∈ 1..5`) | Raw BF16 Checkpoint | Int8+Zstd Delta Upload | Upload Time @ 50 Mbps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `looped_v3_455m` | 452M | 36 fixed (`4+14×2+4`) | ~905 MB | **~320 MB** | ~51 sec |
| `looped_v4_450m` | ~450M | **22 – 78 adaptive** (`4+14×k+4`) | ~900 MB | **~320 MB** | ~51 sec |
| `seneca_1b` | ~1.1B | **28 – 100 adaptive** (`4+18×k+6`) | ~2.2 GB | **~720 MB** | ~115 sec |

---

## 2. Semi-Async DiLoCo (Low-Communication Distributed Training)

Standard Distributed Data Parallel (DDP) synchronizes gradients after **every single step** (requiring 100+ Gbps InfiniBand). SENECA uses **Semi-Async DiLoCo** (Distributed Low-Communication Training), which cuts communication frequency by **250×**:

```mermaid
sequenceDiagram
    participant GPU as Contributor GPU (8–32+ GB)
    participant API as Coordinator (FastAPI)
    participant R2 as Cloudflare R2 ($0 Egress)
    participant AGG as Aggregator (Modal L4)

    GPU->>API: POST /v1/lease (GPU VRAM + Backend)
    API-->>GPU: Lease + Presigned GET (Checkpoint & Shard) + Presigned PUT (Delta)
    GPU->>R2: Download Master Checkpoint θ_t & 64 MB Shard
    Note over GPU: Local Inner Loop: H = 250 AdamW steps<br/>(~15–30 min, heartbeats every 10 steps)
    Note over GPU: Compute Pseudo-Gradient Δ = θ_t − θ_local<br/>Compress with Int8-Blockwise (B=256) + Zstd
    GPU->>R2: PUT compressed Δ (~320 MB, hard byte cap)
    GPU->>API: POST /v1/submit (SHA-256, tokens, loss)
    Note over API,AGG: Once Pending Deltas ≥ Round Quorum (e.g., 8)
    AGG->>R2: Fetch all pending Δ blobs
    Note over AGG: 4-Layer Byzantine Verification +<br/>Outer-Nesterov-SGD on FP32 Master Weights
    AGG->>R2: Publish Checkpoint θ_{t+1} (safetensors)
    AGG->>API: POST /v1/internal/finalize-round (Verdicts + Val-PPL)
```

### Handling Heterogeneous Consumer GPUs Fairly
- **Identical Effective Batch Size:** `seneca/client/autocalib.py` inspects each GPU's VRAM and automatically sets `(micro_batch, grad_accum, grad_checkpointing, bf16/fp16)` so an **8 GB RTX 4060** and a **32 GB Radeon R9700 / RTX 5090** compute the exact same effective batch size (`65,536` tokens/step).
- **VRAM-Scaled Sub-Shards:** Smaller GPUs receive proportionally smaller sub-shards so every contributor finishes within a comfortable 15–30 minute window without timing out.
- **Semi-Async Staleness Decay:** If a slower GPU submits a delta computed from `s` rounds ago (`0 ≤ s ≤ 3`), it is **not** discarded! Instead, it is cleanly weighted by:
  $$w_i = \frac{w_{\text{trust}}(u_i)}{1 + s_i}$$

---

## 3. Int8-Blockwise + Zstd Delta Wire Format (`SENECA01`)

Implemented in [`seneca/shared/codec.py`](../seneca/shared/codec.py):
- Every parameter tensor in $\Delta = \theta_{\text{start}} - \theta_{\text{end}}$ is split into blocks of `256` elements.
- Each block stores a single `float16` scale $s_b = \max(|x_b|) / 127$ and symmetric `int8` quantized integers in `[-127, 127]`.
- The concatenated scales and quantized blocks are compressed with **Zstd (level 3)** and wrapped with a deterministic header (`MAGIC = b"SENECA01"`) and **SHA-256** digest.
- **Result:** **2.6×–3.0× compression** over raw BF16 with **< 0.25% relative L2 quantization error** — mathematically indistinguishable from uncompressed FP32 DiLoCo updates.

---

## 4. Phase-2 Ready: Verifiable Distributed GRPO (RLVR)

After pretraining & SFT, SENECA supports **community-powered Reasoning Post-Training** via **Group Relative Policy Optimization (GRPO)** with deterministic verifiable rewards (`seneca/aggregator/grpo_verifier.py`):
1. Contributors generate $G = 8\text{–}16$ reasoning completions (`<think>...</think>`) per prompt from open math & coding benchmarks (GSM8K, MATH, MBPP).
2. The Aggregator **never trusts self-reported scores**: it deterministically checks exact numeric/fractional math answers and executes generated Python solutions in an isolated, network-free subprocess with strict timeouts.
3. Group-relative advantages $A_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}$ drive policy updates without needing a giant Critic model in VRAM.
