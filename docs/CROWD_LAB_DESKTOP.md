# SENECA desktop study and optional model pilot

## Running a review build

1. Use a checkout of CrowdGPT that contains commits `9cea61090176e93e5b2a607641066f00fa8f1bdc` and `766af407fb2bf58d8ceaea8960bd919c252386a7`. The builder reads Git objects at these revisions and ignores local changes in that checkout.
2. Run `python scripts/crowd_lab/build_release.py ../CrowdGPT SENECA-Lab.zip` in the SENECA repository. Extract to a clean directory and run `python -I -B SENECA-Lab/start.py --check`. The check needs neither a GPU nor an account.
3. Review the entire ZIP and compare its SHA-256 with the pin in the companion CrowdGPT desktop change. Publish the reviewed bytes as `SENECA-Lab.zip` under `lab-v1.0.0-beta.4.14` after approval. Verify the public download against the client pin before releasing CrowdGPT. Keep earlier standalone releases available.
4. For a local desktop check before publication, copy the verified ZIP to `~/.cache/crowdgpt-lab/<sha256>.zip` with the exact lower-case digest as the filename. The desktop rechecks it on every launch. Never bypass verification.

The desktop offers two tests. **Speed** benchmarks locally without enrollment. **Async** requires consent to share compressed model updates and the selected BF16 profile. Each test checks the runtime before offering an isolated installation. Each prompt accepts one answer bound to that request. Closing the input pipe requests cancellation. Only numeric progress and allowlisted events from lines starting with `LAB ` belong in the dashboard. The benchmark subprocess runs with the desktop user's OS permissions and receives no SENECA ticket.

### Beta 4.14 peer checks

Deploy the extended verifier and coordinator from the same revision, with the flag off first. Keep a stable private `SENECA_LAB_SALT` across restarts. Confirm the trusted proxy supplies the real client address for the existing admission network bucket. The schema adds a metadata table and preserves all existing packets and receipts. Check the 4.49, 4.55 and 4.60 assignments and private evaluator before publishing a package. Keep production credentials and private evaluator files out of the ZIP.

For a supervised test set `SENECA_LAB_PEER_CHECKS=1` on the coordinator. Confirm that `GET /v1/lab/full-long/study` returns `peers=blind-v1`. The 4.14 launcher requires explicit peer consent. The matching client UI uses `pilot_peer`. Existing modes and the short study keep their old behavior. Start with two public Async enrollments from independent networks. Both must opt in and use the exact 4.60 release. A participant cannot request a particular block, submit a verdict or fetch a pending packet.

The coordinator offers a new upload to peers for 180 seconds. It prefers a different backend, then a different DeltaNet kernel. A different placement profile or VRAM tier also qualifies. The reviewer gets only the producer's assigned verified prefix and deterministic block index. Reviews hold a four-minute lease with 45-second heartbeats and a one-hour cap. A dropout permits a second independent reviewer. A disagreement, two dropouts or a missed window transfers the decision to the dedicated verifier. Review rows have negative IDs. Their packets are discarded after comparison or expiry. They never hold model versions. An accepted producer advances the head once. Checks use the same five gates as trusted recomputation before staleness weighting.

To disable new matches, unset the flag and restart only the coordinator between transfers. Keep the updated worker running to finish queued and expired work. Do not downgrade the worker while peer leases exist. Run one producer alone and confirm the worker can claim it after the grace period. Test a CUDA/ROCm pair on independent devices before opening the pilot broadly. Profile labels are self-reported. Separate enrollment networks cannot rule out collusion. Keep this experiment isolated from production weights and rewards.

### Attention and worker windows

The parent forwards an explicit cuDNN request as `SENECA_LAB_ATTN=cudnn`. Installation, package preflight and the historical controls do not depend on that setting. The isolated 4.60 trainer probes cuDNN locally for compatible CUDA BF16 work, preserves the CPU reference and checks forward and backward operators during the eighth warm-up microstep. It restarts once on Auto if it cannot confirm the requested backend. No partial update is reused. The legacy 4.49 controls are unchanged.

The optional local fields `attention` and `fallback` on progress and result events describe the SDPA backend. The existing study payload continues to report the trainer policy (such as SDPA). The local trace, backend observation and fallback flag are excluded from the uploaded files. The Windows worker, interpreter probes, sample generator and setup tools use hidden children.

### Beta 4.12 Async transfers

The kit checks each whole file against the SHA-256 in the assignment before it is used. It writes up to four concurrent ranges in order and resumes only at a complete range boundary. Its own transfer events report committed bytes. Existing sessions can continue on the previous kit. The desktop v1 bridge can receive 4.12 via a signed Lab manifest or a new client pin.

The optional publisher runs separately from the web process. Set `SENECA_LAB_INBOX` to the same absolute inbox path as the coordinator and `SENECA_LAB_DATASET` to an existing, dedicated private dataset. Use an account with access to that dataset and install `huggingface_hub` and `requests` for the worker. Run `python -m seneca.coordinator.lab_mirror` on a timer without overlap, for example two minutes after each completion. Retain the private dataset setting. Protect the inbox and its `async-cdn` directory as secrets and exclude them from web roots, diagnostics and public backups.

Only accepted packets and committed snapshots are eligible. The publisher checks the local digest before upload and the remote digest and length before storing a short-lived URL. A participant can request a link only within an assigned version range. Treat the signed URL as a temporary bearer capability until it expires. The client sends its participation token only to the coordinator. Older clients continue to request direct ranges. To stop issuing new links, stop the timer and move the private `async-cdn` directory outside the inbox. Already issued links can remain usable until expiry.

### Beta 4.11 Async encoding

Only the isolated 40-step worker normalises unused entries of constant SPK2 rows inside SPK3. The server and local decoder retain their numeric checks. A finite centroid outlier triggers a single local replay with the same model and windows, using the trainer’s FP32 AdamW offload when sufficient RAM is available. The stage uses `host_adam`. Non-finite levels never trigger this retry. After a failed encoding the desktop receives `encode_failed`, keeps the GPU profile and offers a log-based diagnosis. No packet from that block is uploaded.

### Trainer compatibility

Lab uses the pinned 4.60 trainer for speed, extended Async and reference runs. The 8-step protocol and the comparison control still use 4.49. The desktop can also offer the 24 + 600 microstep benchmark. A desktop app update is separate from the Lab release.

The private reference evaluator must recognize all three trainer revisions and reject archives that mix stages from different trainers. Requests for the study use the `X-Seneca-Trainer` header. Missing headers select the original assignment for older clients.

### Beta 4.10 admission

Deploy the coordinator before distributing the new launcher. The launcher identifies Async and benchmark joins with `X-Seneca-Mode`. Per public IP the rolling 24-hour allowances are 20 Async sessions and two benchmark submissions. Local speed checks never register. Legacy joins provisionally reserve a benchmark place until their first Async assignment. Old clients can still show the generic refusal message. The global intake cap, study lifetime and assignment budget still apply.

On the next successful join the coordinator reclaims empty unassigned Async reservations after one hour. It allows four hours for the first upload during setup, benchmark calibration or an assigned Async block. An uploaded profile, archive part or Async packet part protects the original receipt until normal expiry. Startup recovers earlier uploads from the study journals. A limited join returns HTTP 429 with `X-Seneca-Limit` and `Retry-After` in seconds. Availability can change before then. The launcher stops and leaves the decision to retry with the user.

### Beta 4.9 sessions

One explicit launch covers one session by default. Only the four pilot modes accept `repeat-v1` in place of `consent-v1`. Repetition stays inside the foreground process and the original budget. Each new ticket requires free capacity and is subject to the existing enrollment limit. A denied join preserves the previous receipt. A completed ticket is archived only after a new one is issued.

The parent sends `s` over the open input pipe for a graceful stop. The current block can finish and upload. The next launch can resume unfinished tickets. EOF still cancels immediately. Only the startup mode is remembered. The GPU profile and smoothed block time stay local. The launcher polls pending receipts during work and emits only validated counts and block states (`A` accepted, `P` pending, `R` rejected, `F` incomplete). It never waits for a decision before starting the next block.

### Beta 4.8 startup

The default desktop mode `pilot` reuses a successful device and runtime specific BF16 profile or runs one 16-microstep compatibility check. `pilot_direct` skips all benchmarks, including on first use. `pilot_optimize` compares profiles and eligible memory plans. All three send the same three 40-microstep updates under the same consent. A pending transfer always resumes from its saved packet. The selection applies only to blocks that still need computation.

The Beta 4 trials schema requires a production slot. When BF16 succeeds, a new report marks the unused FP32 slot as `unavailable` at startup with zero steps and no measurements. Existing FP32 measurements remain available on resume. This has no effect on SPK3 control precision.

## Enabling Async in an isolated lab

Run the coordinator and verifier on one Linux host. Set `SENECA_LAB_INBOX` to the private study directory and enable **both** `SENECA_LAB_FULL_PILOT=1` and `SENECA_LAB_REPLAY=1` on both processes. Start the coordinator first. Otherwise the desktop fails before enrollment on a missing or incompatible pilot. The verifier must run separately. Only the dedicated verifier may claim trusted jobs. Volunteers can receive blind review assignments when explicitly enabled.

The desktop uses existing enrollment to obtain a separate study ticket. Any valid inbox ticket can join, so restrict enrollment for supervised tests. Serve HTTPS with support for 4 MiB requests and retain the normal study rate limits. Reserve at least 4 GiB on local disk. The legacy short study caps assignments at 24, accepted versions at six and blocks per ticket at three. Access closes 24 hours after the first assignment. The new `full-v2.sqlite3` journal ignores earlier unverified state. It contains partial, rejected and accepted packets. After the study stop both services, retain only authorised results and remove this journal offline. Ticket expiry alone does not erase the journal.

Use the reviewed, extracted kit and an isolated ROCm Python environment with the benchmark dependencies, FastAPI and compatible FLA. Stage the fixed model files and a verified `windows.bin` under the cache directory for this experiment. Keep code, models and cache separate from the inbox. Set `SENECA_LAB_INBOX` to the existing inbox. The example uses only physical GPU 1.

```sh
python -m seneca.coordinator.lab_replay_worker --full --kit /path/to/SENECA-Lab \
  --cache /path/to/cache --model /path/to/frozen-weights --locks /path/to/gpu-locks \
  --devices 1 --minutes 60 --attempts 3
```

The service allows one replay at a time and requires unmasked HIP indices, readable Linux PCI counters and AMD GPUs with at least 30 GiB. It checks twice for less than 512 MiB in use and at most 5% activity. Other local schedulers should honour the same `gpuN.lock` files. An idle sample alone cannot reserve a GPU against unrelated programs. A `STOP` file in the lock directory or inbox cooperatively stops the worker. The time and attempt limits bound each invocation. Pending checks remain until another invocation or ticket expiry.

### Extended 40-microstep verifier

For the extended queue (`SENECA_LAB_ASYNC_46=1`), build a separate local verifier kit from the same commit as the coordinator and point `--kit` at its extracted `SENECA-Lab` directory. The published 4.7.1 client ZIP and its pinned digest stay unchanged. Its original verifier kit lacks the higher-precision retry.

The worker locks an idle GPU before claiming an upload. Contention consumes no attempts. On a 40-step `fla-tuned` replay the first attempt uses a 16 GiB budget and the normal control protection. If local recomputation fails, the second attempt keeps the dense AdamW moments in FP32 under the same budget. The last attempt allows 24 GiB. The input checkpoint, training windows, BF16 computation, optimizer settings, SPK3/Q4 bounds and five acceptance tests stay fixed. A completed mismatch is final. Only the original submitted packet can enter the journal.

## What gets verified

1. The desktop checks `GET /v1/lab/full/study` for protocol 2. A ticket-authenticated `POST /v1/lab/full/turn/{turn}` fixes a data block and the current verified model version. Clients reconstruct that version from a pinned initial checkpoint and the ordered, hashed updates available through `GET /v1/lab/full/packet/{version}/{pos}`.
2. Each block runs eight BF16 microsteps. The compressed difference from that exact base is uploaded in resumable parts to `PUT /v1/lab/full/turn/{turn}/{pos}` with epoch, SHA-256, size and profile. A complete valid upload enters the queue. The client can immediately request the next block. Unverified packets never enter model history.
3. The verifier independently repeats the block using the original version, data and kernel profile. Device-specific memory settings can differ. The GPU gets the verified history only. The coordinator compares the submitted and recomputed updates locally. It renews a 120-second lease during work. On failure it tries another available GPU, with at most three claims per update. If the verifier process dies it must be restarted. An expired claim cannot publish a result.
4. The comparison covers all decoded values. Sparse indices and Q4 row IDs are aligned, with absent entries treated as zero. Five groups must pass independently. They are the 151,441 controls together, sparse weights, Q4 Engram rows, combined SPK3 and the whole update. Each needs nonzero finite norms, cosine at least 0.5 and a larger-to-smaller norm ratio of at most 4. These are lab thresholds. Component checks prevent the large tensors from hiding a failed component. This checks agreement, not the honesty of individual participants or model convergence.
5. A passing job advances the journal exactly once in a transaction. The lag is the verified version just before acceptance minus the assigned version. Apply the raw update in version order at weight `32 / (32 + lag)` when reconstructing the model. The replay itself never adds a second update. A mismatch is rejected. An exhausted verifier is reported separately. `GET /v1/lab/full/receipt` shows only the ticket's own checks. The desktop reports counts and the lowest cosine and highest ratio across completed checks.

This bounded pilot uses additive updates and a trusted local verifier. The standalone controls study, frozen reference comparisons, CrowdGPT model, production optimizer and rewards are independent. To stop the pilot, stop the worker and disable the full pilot flag before restarting SENECA.
