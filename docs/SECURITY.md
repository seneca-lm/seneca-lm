# SENECA Security Model & Trust Score Engine

Open community training lives or dies by its resistance to **accidental corruption** (bad GPU overclocks, flaky RAM, NaN explosions) and **deliberate attacks** (sign-flip trolls, Sybil floods, stealth backdoor poisoning, storage billing abuse).

SENECA implements a **zero-trust 4-layer defense pipeline** — no contributor ever gets direct write access to master weights, database state, or public buckets.

---

## 1. The 4-Layer Byzantine Defense Pipeline

```mermaid
flowchart TD
    SUB["Incoming Delta Submission (R2 Object)"] --> L1
    L1["Layer 1: Integrity & Schema Gate<br/>• Hard Presigned Content-Length Cap<br/>• SHA-256 Digest & Magic Header Check<br/>• Exact Parameter Names & Shapes"]
    L1 -- "Fail" --> R1["Reject (Numerical/Corrupt)<br/>-25 Trust"]
    L1 -- "Pass" --> L2["Layer 2: Numerical Sanity & L2 Norm Gate<br/>• Reject NaN / Inf / Zero-Delta<br/>• Reject L2 Norm > 3.0× Round Median"]
    L2 -- "Fail" --> R2["Reject (Spike/Unstable OC)<br/>-25 Trust"]
    L2 -- "Pass" --> L3["Layer 3: Byzantine Geometry Gate<br/>• Unit-Normalized Coordinate Median Direction<br/>• Reject Cosine Similarity < 0.05<br/>• Trust & Staleness-Weighted Trimmed Mean (15%)"]
    L3 -- "Cosine Fail" --> R3["Quarantine (Adversarial Direction)<br/>-50 Trust · Account Flagged"]
    L3 -- "Pass" --> L4["Layer 4: Secret Holdout Canary (val_ppl)<br/>• Preview Outer-Nesterov Step on Private Holdout<br/>• Check Δ val_ppl ≤ +3.0%"]
    L4 -- "Clean" --> OK["Commit Master Weights + Publish Safetensors<br/>Accepted Nodes Gain Trust Score!"]
    L4 -- "Regression > +3%" --> BISECT["Automatic Binary-Search Bisection<br/>Recursively splits survivors to isolate<br/>exact poisoning submission(s)"]
    BISECT --> R4["Quarantine Culprit(s) (-50 Trust)<br/>Re-aggregate Clean Pool & Commit"]
```

### Why All 4 Layers Are Necessary
- **Layer 1 & 2** stop cheap storage-exhaustion attacks, truncated uploads, and hardware NaN spikes before any GPU compute is spent.
- **Layer 3 (Median Cosine Gate + Trimmed Mean)** neutralizes classic Byzantine attacks:
  - *Sign-flip attacks* ($\Delta_{\text{evil}} = -\Delta_{\text{honest}}$) have cosine similarity $\approx -1.0$ and are instantly dropped.
  - *Random Gaussian noise* has cosine similarity $\approx 0.0$ in high dimensions and fails the `0.05` gate.
  - *Targeted coordinate spikes* are shaved off by coordinate-wise `15%` trimming on both tails.
- **Layer 4 (Secret Holdout Canary + Binary-Search Bisection)** stops **stealth poisoning**: even if an attacker crafts a delta with positive cosine similarity that embeds subtle garbage or backdoors, the private holdout perplexity catches the degradation, and `O(log N)` binary-search bisection pinpoints and quarantines the exact bad submission(s) without throwing away honest contributors' work.

---

## 2. Zero-Trust Storage & Network Isolation

1. **No Direct Bucket Credentials:** Workers never hold Cloudflare R2 keys. The Coordinator issues single-object **Presigned PUT URLs** valid only for that worker's `lease_id` path (`runs/<run>/deltas/r00001/<lease>.snk`) with a strict byte ceiling (`max_upload_bytes`).
2. **Immutable Checkpoints & Shards:** Workers receive read-only Presigned GET URLs; only the Aggregator (authenticated via `SENECA_INTERNAL_SECRET`) can publish new master checkpoints.
3. **Stateless Control Plane:** Because zero model bytes pass through the Coordinator VPS, a modest 4–6 EUR/mo server can coordinate hundreds of concurrent GPUs without OOM crashes or bandwidth saturation.

---

## 3. Anonymous Sandbox vs. GitHub/Discord OAuth

We want anyone to be able to test SENECA in 60 seconds without creating an account — while preventing anonymous Sybil floods:

| Feature | Anonymous Guest (`--anon`) | GitHub / Discord OAuth |
| :--- | :--- | :--- |
| **Identity** | Local Ed25519 keypair (signed challenge) | Verified GitHub or Discord OAuth account |
| **Starting Trust Score** | `15` (`Cadet`) | `35` (`Verified Node`) |
| **Aggregation Weight** | `0.25×` | `0.85×` → `1.00×` |
| **Spot-Check Rate** | `100%` | `20%` → `2%` |
| **Concurrency Cap** | Max **1 GPU per IP hash** | Up to **4–16 GPUs** (scales with rank) |
| **Seamless Upgrade** | Run `POST /v1/auth/migrate` anytime — keeps earned Trust & tokens! | Already linked |

---

## 4. Trust Score (0–100) & Rank Mechanics

Implemented in [`seneca/shared/trust.py`](../seneca/shared/trust.py):

| Event | Trust Delta | Effect |
| :--- | :---: | :--- |
| Clean round accepted | `+3.0` (diminishes to `+1.5` above 70, `+0.5` above 90; `+1.0` bonus every 5-round streak) | Builds steadily through consistent reliability |
| Randomized spot-check passed | `+4.0` | Rewards provably honest execution |
| Lease abandoned / expired | `-5.0` (resets streak) | Discourages shard hoarding without punishing rare home-PC disconnects harshly |
| Numerical error (NaN / L2 norm spike) | `-25.0` | Flags unstable GPU overclocks quickly |
| Poisoning detected (Cosine Gate or Holdout Bisection) | `-50.0` + **Immediate Quarantine** | Blocks further leases until manual review |
