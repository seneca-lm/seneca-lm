<p align="center">
  <img src="assets/logo.jpg" alt="SENECA Logo" width="160" style="border-radius: 20px;" />
</p>

<h1 align="center">SENECA</h1>
<p align="center">
  <strong>Resilient, Byzantine-Fault-Tolerant Decentralized Community LLM Training</strong><br/>
  <em>Train open Looped Transformers together over ordinary home internet — on Windows &amp; Linux, NVIDIA &amp; AMD GPUs.</em>
</p>

<p align="center">
  <a href="docs/ARCHITECTURE.md">Architecture</a> &bull;
  <a href="docs/SECURITY.md">4-Layer Security</a> &bull;
  <a href="docs/DATASETS.md">Open Datasets</a> &bull;
  <a href="docs/DEPLOYMENT.md">Deploy Guide</a> &bull;
  <a href="https://huggingface.co/seneca-lm">Hugging Face</a>
</p>

---

## Why SENECA Exists

Most community training projects fail for three predictable reasons:
1. **Fragile single servers** that crash under model download spikes or lock up when a single contributor disconnects.
2. **Dense Transformers** that force volunteers to upload/download gigabytes every few minutes.
3. **Weak defenses** where a single unstable overclock or malicious gradient ruins hours of collective compute.

**SENECA** solves all three from first principles:
- **LoopedLM Recursive Architecture:** By reusing a shared core block across recursive depth passes, our models deliver **2×–3× deeper effective reasoning per parameter** — cutting checkpoint downloads and Int8+Zstd pseudo-gradient uploads by **2×–3×** compared to standard dense Transformers.
- **Semi-Async DiLoCo + Zero-Egress R2:** GPUs train independently for 15–30 minutes (`H = 250` local steps), then upload a single ~310 MB Int8-Blockwise + Zstd delta directly to **Cloudflare R2** (`$0` egress) via short-lived presigned URLs. The stateless Coordinator never touches a single megabyte of model traffic.
- **4-Layer Byzantine Defense + Automatic Bisection:** Every update passes SHA-256 & L2-norm checks, a Median Cosine-Similarity Gate, a Trust-weighted Trimmed Mean, and a **Secret Holdout Canary (`val_ppl`)** with automatic **Binary-Search Bisection** to isolate and quarantine poisoned updates before they ever reach master weights.
- **Cross-Platform & Zero-Friction:** Works natively on **Windows 10/11 & Linux** (CUDA, ROCm, MPS). Try it in 60 seconds with **Anonymous Sandbox Mode (`--anon`)** or link **GitHub / Discord** to earn Trust Ranks and unlock multi-GPU contribution.

---

## System Overview

```mermaid
flowchart LR
    subgraph Contributors["Community GPUs (Windows & Linux · 8–32+ GB VRAM)"]
        W1["seneca-node (CUDA)"]
        W2["seneca-node (ROCm)"]
        W3["seneca-node (--anon / --idle-only)"]
    end

    subgraph Control["Stateless Control Plane (Hetzner VPS)"]
        API["FastAPI Coordinator<br/>Leases · Heartbeats · Trust Score"]
        PG[("PostgreSQL 16<br/>SKIP LOCKED")]
        API <--> PG
    end

    subgraph Data["Zero-Egress Object Plane (Cloudflare R2)"]
        R2[("Checkpoints · 64 MB Shards<br/>Int8+Zstd Deltas")]
    end

    subgraph Agg["Serverless GPU Aggregator (Modal L4)"]
        V["4-Layer Byzantine Verifier<br/>Norm → Cosine → Trimmed Mean → Holdout Bisection"]
        OPT["Outer-Nesterov-SGD<br/>FP32 Master Weights"]
        V --> OPT
    end

    Web["Public Live Portal<br/>(Cloudflare Pages)"]

    W1 & W2 & W3 -- "1. Lease & Heartbeat (tiny JSON)" --> API
    W1 & W2 & W3 <-- "2. Presigned Download / Upload ($0 egress)" --> R2
    API -. "3. Round Quorum Reached" .-> V
    R2 <-- "4. Fetch Deltas / Publish Safetensors" --> OPT
    OPT -- "5. Verdicts & Trust Updates" --> API
    API -- "Read-only JSON Metrics" --> Web
```

---

## Model Roadmap

| Campaign | Unique Params | Effective Depth | Context | Key Innovations | Purpose |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`looped_v3_455m`** | 452M | 36 layers (`4 + 14×2 + 4`) | 2k | Pure-weights recursive core, GQA, QK-Norm, WSD | Flagship proof-of-concept & public showcase |
| **`looped_v4_450m`** | ~450M | **22–78 layers** *(variable `1×–5×` loops)* | 4k → 16k SWA | Per-Loop AdaRMSNorm (FiLM), Value-Residuals (ResFormer), Entry-Engram, mHC, Muon + AdamW, FlexAttention, Verifiable C-GRPO | Adaptive Test-Time Compute & first community campaign |
| **`seneca_1b`** | ~1.1B | **28–100 layers** *(variable `1×–5×` loops)* | 4k → 16k SWA | ~3B–4B dense reasoning depth at 1.1B sync weight (~720 MB compressed delta) | Community flagship model |

*Deep dive with architecture diagrams:* **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

---

## 60-Second Quickstart (Windows, Linux & macOS)

The installers automatically detect **NVIDIA CUDA (`bf16`/`fp16`/`fp32`)**, **AMD ROCm (`bf16`)**, and **Apple Silicon MPS (`fp32`)**.

### Windows 10/11 (PowerShell)
```powershell
irm https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-windows.ps1 | iex
seneca-node benchmark
seneca-node join --anon --idle-only
```

### Linux & macOS (Bash / Zsh)
```bash
curl -fsSL https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-unix.sh | bash
seneca-node benchmark
seneca-node join --anon --idle-only
```

*(Need a specific dtype? Pass `--precision bf16|fp16|fp32` to `benchmark` or `join`.)*

### Upgrade from Anonymous to GitHub / Discord
Anonymous nodes start in a safe sandbox (**Trust 15, `Cadet`**, max 1 GPU per IP). Whenever you are ready, link GitHub or Discord — **your earned Trust Score and contributed tokens carry over automatically**:
```bash
seneca-node login --provider github --token <your-oauth-token>
```

---

## Security & Trust Score at a Glance

| Defense Layer | What It Blocks | How It Works |
| :--- | :--- | :--- |
| **1. Integrity & Caps** | Storage flooding, corrupted files | Single-use presigned URLs with hard `Content-Length` caps + SHA-256 + exact tensor schema check |
| **2. Numerical Gate** | NaN/Inf, unstable GPU overclocks, scaling attacks | Rejects non-finite values, zero-deltas, and L2 norm spikes (`> 3.0×` round median) |
| **3. Byzantine Geometry** | Sign-flip trolls, random noise, Sybil spam | Coordinate-wise Median Cosine-Similarity Gate (`cos < 0.05` rejected) + Trust-weighted Trimmed Mean |
| **4. Secret Holdout Bisection** | Subtle backdoors & stealth poisoning | Evaluates candidate outer-step on a private holdout set; if `val_ppl` regresses `> +3%`, binary-search bisection isolates and quarantines the exact culprit(s) |

| Rank | Trust Score | Aggregation Weight | Spot-Check Rate | Max Concurrent GPUs |
| :--- | :---: | :---: | :---: | :---: |
| **Cadet** (Anon default: `15`) | `0 – 29` | `0.25×` | `100%` | `1` (1/IP) |
| **Verified Node** (OAuth default: `35`) | `30 – 69` | `0.85×` | `20%` | `4` |
| **Trusted Core** | `70 – 89` | `1.00×` | `5%` | `8` |
| **Sentinel** | `90 – 100` | `1.00×` | `2%` | `16` (+ Phase-2 RL Verifier) |

*Full threat model & math:* **[docs/SECURITY.md](docs/SECURITY.md)**

---

## Open Training Data & Transparency

Every public training shard is built strictly from permissively licensed, audited open datasets (**Atlantic-CC v1.0**, **FineWeb-Edu**, **Cosmopedia v2**, **Multi-Language Code** — Python/TS/JS/C++/Rust/SQL, **Web & UI Design** — HTML/CSS/Tailwind/JSX/SVG, **FineMath-4+**, and **Wikimedia**), plus **GSM8K / MBPP / Hermes Function-Calling** for post-training & Verifiable GRPO. Shards are stored as flat, deterministic 64 MB `uint16` token files with published SHA-256 checksums, while the Holdout Canary set remains strictly private on the Aggregator to prevent benchmark overfitting or poisoning.

*Full corpus breakdown & shard spec:* **[docs/DATASETS.md](docs/DATASETS.md)**

---

## Repository Structure

```text
seneca-lm/
├── seneca/
│   ├── shared/        # LoopedLM registry, Int8+Zstd delta codec, RunManifest, Trust Score engine
│   ├── coordinator/   # Stateless FastAPI control plane, PostgreSQL/SQLite ORM, R2 presigned URLs
│   ├── aggregator/    # 4-layer Byzantine verifier, Outer-Nesterov-SGD, Verifiable GRPO sandbox, Modal L4 app
│   └── client/        # Cross-platform seneca-node CLI, VRAM auto-calibrator, Windows/Linux idle watcher
├── web/               # Public English Live Mission Control Portal (Cloudflare Pages ready)
├── docs/              # Architecture, Security, Datasets, and Package A Deployment guides
├── infra/             # Docker Compose (Hetzner + Postgres + Caddy), Dockerfiles, Windows installer
└── tests/             # Full pytest suite: Codec, 8-vs-2 Byzantine attacks, 50x concurrency, GRPO sandbox
```

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE). Every model weight checkpoint trained by the community is released openly on **[huggingface.co/seneca-lm](https://huggingface.co/seneca-lm)**.
