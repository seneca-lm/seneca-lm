# SENECA Open Training Datasets & Shard Format

Every SENECA community model is trained exclusively on **open, permissively licensed, auditable datasets** — so anyone can inspect the data mix, reproduce training, and legally deploy the resulting weights under Apache-2.0.

---

## 1. Corpus Mixture (`seneca-open-corpus-v1` — 85% EN/Code/UI/Math + 15% German)

| Source Family | Train Share | Anneal Share | License / Provenance | Why It Is Included |
| :--- | :---: | :---: | :--- | :--- |
| **Atlantic-CC v1.0 (2024–2026 Snapshots)** | `19%` | `8%` | Common Crawl ToU (Open) | Generative-curated web corpus; fresh up-to-2026 world knowledge & natural language |
| **FineWeb-Edu (High-Score Subset)** | `21%` | `24%` | ODC-By 1.0 | Dense educational prose (`score >= 3` train, `>= 4` anneal); highest MMLU efficiency per token |
| **Cosmopedia v2 & Synthetic Textbooks** | `13%` | `15%` | Apache-2.0 | Structured step-by-step explanations & pedagogical clarity |
| **Multi-Language Code (`OpenCoder` + `the-stack-smol-xl` + `CodeParrot`)** | `14%` | `15%` | Permissive (MIT / Apache / BSD) | Python, JS/TS, C++, Rust & SQL (plus OpenCoder algorithmic/synthetic code in anneal) |
| **FineMath-4+** | `8%` | `12%` | ODC-By 1.0 | Symbolic algebra, arithmetic chains & logical reasoning |
| **Web & UI Design (`the-stack-smol-xl` HTML / CSS / JS / TS)** | `6%` | `7%` | Permissive (MIT / Apache) | Clean semantic layouts & CSS without base64/minified bloat |
| **Wikimedia English (`20231101.en`)** | `4%` | `4%` | CC-BY-SA | Compact English encyclopedia grounding |
| **German FineWeb-2 (`deu_Latn` / Edu-4+)** | `11%` | `10%` | ODC-By 1.0 | High-quality cleaned & deduplicated German web & educational prose |
| **Wikimedia German (`20231101.de`)** | `4%` | `5%` | CC-BY-SA | Factual, grammatically crisp German encyclopedia grounding |

### Post-Training & Phase-2 Verifiable GRPO Datasets
- **SFT (Supervised Fine-Tuning):** Clean multi-turn instruction, coding, math, and **Hermes-style function-calling / tool-use** mixtures.
- **DPO (Preference Alignment):** Verified helpfulness & truthfulness preference pairs.
- **Verifiable GRPO (RLVR):** Deterministic math benchmarks (**GSM8K**, **MATH**) and unit-tested Python programming tasks (**MBPP**, **HumanEval-style**) verified automatically in isolated sandboxes.

---

## 2. Deterministic 64 MB `uint16` Shard Format

To keep downloads fast, resumable, and immune to runtime tokenization mismatches across Windows and Linux nodes, the entire corpus is **pre-tokenized once** using a frozen tokenizer (`tokenizer_sha256` pinned in every `RunManifest`):

```mermaid
flowchart LR
    RAW["Raw Audited Open Datasets"] --> DEDUP["Exact & MinHash<br/>Deduplication + PII Scrub"]
    DEDUP --> SPLIT{"Deterministic Split"}
    SPLIT -- "99.8% Train" --> TOK["Pre-Tokenize (49,152 vocab)<br/>Pack into 64 MB uint16 Shards"]
    SPLIT -- "0.2% Private Canary" --> HOLD["Secret Holdout Set<br/>(Aggregator-Only, Never Released)"]
    TOK --> R2["Upload to Cloudflare R2<br/>shard_00000.bin .. shard_NNNNN.bin<br/>+ SHA-256 Manifest"]
```

### Shard Specification
- **Binary layout:** Flat little-endian `uint16` token ID array (`2 bytes / token`).
- **Shard size:** `64 MiB` = **`33,554,432` tokens per shard** (~10 seconds to download on a 50 Mbps connection).
- **Sub-shard slicing:** The Coordinator assigns each worker a `(subshard_offset_tokens, subshard_tokens)` window scaled to its GPU VRAM tier (`8 GB` → `0.5×`, `16 GB` → `0.75×`, `24–32+ GB` → `1.0×`).
- **Lease-based assignment (`SKIP LOCKED`):** PostgreSQL guarantees no two GPUs waste compute training on the exact same shard window simultaneously. If a contributor disconnects mid-round, the Coordinator automatically reclaims the shard after heartbeat timeout (`15 min`) or lease TTL (`90 min`).

---

## 3. Why the Holdout Canary Stays Private

While 99.8% of training shards are completely public and verifiable, the **0.2% Secret Holdout Canary** used by **Layer 4 (Holdout Perplexity & Binary-Search Bisection)** is stored **exclusively on the Aggregator**:
- Prevents contributors (accidentally or maliciously) from overfitting their local updates to the validation metric.
- Ensures stealth data-poisoning attacks cannot craft updates that pass validation while corrupting real-world generalization.
- After a campaign finishes, the holdout split and full evaluation logs can be audited and published alongside the final model release on Hugging Face.
