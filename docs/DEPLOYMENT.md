# SENECA Deployment Guide — Package A (~25–45 EUR/mo)

**Package A** is designed so your own local AI workstation stays **100% free for training or personal work**, while the public SENECA platform runs 24/7 with zero egress bills and automatic HTTPS.

---

## Architecture & Monthly Cost Breakdown

| Component | Recommended Provider | Role | Est. Monthly Cost |
| :--- | :--- | :--- | :---: |
| **Stateless Coordinator + DB** | Hetzner Cloud **CPX21** (3 vCPU, 4 GB RAM, 80 GB NVMe) | FastAPI Control Plane + PostgreSQL 16 + Caddy HTTPS | **~6 – 8 EUR** |
| **Object Storage ($0 Egress)** | **Cloudflare R2** | Checkpoints (`safetensors`), 64 MB Shards, Int8+Zstd Deltas | **~5 – 15 EUR** |
| **Serverless GPU Aggregator** | **Modal.com (L4 24 GB)** | Wakes ~45s/round for 4-Layer Verification + Outer-Nesterov-SGD | **$0 – $15** *(includes $30/mo free starter credit!)* |
| **Public Live Website** | **Cloudflare Pages** | Static `web/` Mission Control Dashboard + Docs | **$0 (Free)** |
| **Domain (`seneca-lm.net`)** | Cloudflare Registrar / Porkbun | `seneca-lm.net` + `api.seneca-lm.net` | **~1 EUR** |

---

## Step 1 — Create Cloudflare R2 Bucket (`$0` Egress)

1. In the Cloudflare Dashboard, open **R2 Object Storage** → **Create bucket** named `seneca-lm`.
2. Create an **R2 API Token** with *Object Read & Write* permissions scoped only to the `seneca-lm` bucket.
3. Note your **S3 Endpoint** (`https://<account-id>.r2.cloudflarestorage.com`), **Access Key ID**, and **Secret Access Key**.
4. Configure an R2 **Lifecycle Rule** to automatically delete raw uploaded deltas under `runs/*/deltas/` after **7 days** so storage costs stay tiny!

---

## Step 2 — Deploy the Coordinator on Hetzner CPX21

```bash
# SSH into your Ubuntu 24.04 Hetzner VPS
git clone https://github.com/seneca-lm/seneca-lm.git
cd seneca-lm/infra

# Configure secrets (never commit .env!)
cp .env.example .env
nano .env

# Point DNS A-record `api.seneca-lm.net` -> your Hetzner VPS IP
# Launch PostgreSQL 16 + FastAPI Coordinator + Caddy Auto-HTTPS
docker compose up -d --build

# Verify health
curl https://api.seneca-lm.net/v1/health
```

---

## Step 3 — Deploy the Serverless L4 Aggregator on Modal.com

```bash
pip install modal
modal setup

modal secret create seneca-aggregator \
  SENECA_COORDINATOR_URL=https://api.seneca-lm.net \
  SENECA_INTERNAL_SECRET="<same-secret-as-coordinator>" \
  SENECA_R2_ENDPOINT="https://<account-id>.r2.cloudflarestorage.com" \
  SENECA_R2_BUCKET="seneca-lm" \
  SENECA_R2_ACCESS_KEY_ID="<r2-key>" \
  SENECA_R2_SECRET_ACCESS_KEY="<r2-secret>"

modal deploy seneca/aggregator/modal_app.py
```

Modal will automatically poll every 5 minutes (costing ~$0 when no round is ready) and immediately spin up an NVIDIA L4 GPU whenever `round_quorum` is reached.

---

## Step 4 — Publish the Live Website on Cloudflare Pages

1. In Cloudflare Pages, connect the `seneca-lm/seneca-lm` GitHub repository.
2. Set **Build output directory** to `web` (zero build step needed — pure fast HTML/CSS/JS).
3. Copy `assets/logo.jpg` into `web/logo.jpg` (or serve from `/assets/logo.jpg`) and set `API_BASE` in `web/app.js` to `https://api.seneca-lm.net`.
4. Bind your custom domain `seneca-lm.net`.

---

## Running Everything Locally (`$0` Dev & Smoke Test)

You can run the entire stack on your Windows or Linux machine in 10 seconds with zero cloud accounts:

```bash
uvicorn seneca.coordinator.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser to see the Live Portal!
# In a second terminal, join as a local test node:
seneca-node --coordinator http://127.0.0.1:8000 join --anon --max-rounds 1 --inner-steps-override 5 --cpu
```
