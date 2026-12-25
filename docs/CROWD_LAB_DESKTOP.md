# SENECA desktop study and optional model pilot

## Running a review build

1. Use a checkout of CrowdGPT that contains commit `9cea61090176e93e5b2a607641066f00fa8f1bdc`. The builder reads Git objects at this revision and ignores local changes in that checkout.
2. Run `python scripts/crowd_lab/build_release.py ../CrowdGPT SENECA-Lab.zip` in the SENECA repository. Extract to a clean directory and run `python -I -B SENECA-Lab/start.py --check`. The check needs neither a GPU nor an account.
3. Review the entire ZIP and compare its SHA-256 with the pin in the companion CrowdGPT desktop change. The public Beta 4.2 ZIP is standalone only and lacks the desktop entry point. Keep it unchanged. Publish the exact reviewed bytes as `SENECA-Lab.zip` under `lab-v1.0.0-beta.4.3` after approval. Verify the public download against the client pin before releasing CrowdGPT. If the hash changes, review the new artifact and update the pin before signing CrowdGPT. Keep the existing standalone release available.
4. For a local desktop check before publication, copy the verified ZIP to `~/.cache/crowdgpt-lab/<sha256>.zip` with the exact lower-case digest as the filename. The desktop rechecks it on every launch. Never bypass verification.

A normal desktop submission uses the existing Beta 4 endpoints at `https://seneca-lm.net/v1/lab`. **Speed** stays local. **Async** needs explicit sharing consent. During setup the launcher probes the available runtimes before offering an isolated installation. Each prompt accepts one answer bound to that request. End-of-file on the input pipe requests cancellation even after an answer. Only numeric progress and known event fields from lines starting with `LAB ` belong in the dashboard. The GPU worker has no SENECA ticket. The runtime can reuse installed libraries and the SENECA cache. The separate process runs with the same operating system permissions as the desktop user.

The main compatibility check starts from the fixed weights for both 24 and 600 microsteps. Receiving a submission means it can be checked later. The controls experiment and the pilot never modify those weights.

## Optional Async replay on the lab host

The standard Async test already works on the original endpoints. It applies three control vectors of 151,441 entries to the test state with weight `32/(32+lag)`. A single tester can send all three. Lag needs another participant to update the shared state during an exchange.

For private auditing, run the reviewed coordinator and its local verifier on the same host and inbox. Set `SENECA_LAB_REPLAY=1` in both services. Leave it unset by default. Only a new accepted delta with the desktop replay header creates a check. Legacy clients do not trigger GPU work. Existing enrollment, capacity and expiry limits apply. The authenticated receipt reports only the ticket's own checks. No external API can claim work or submit a verdict.

Use the reviewed, extracted kit and an isolated ROCm Python environment with the benchmark dependencies, FastAPI and compatible FLA. Stage the fixed model files and a verified `windows.bin` under the cache directory for this experiment. Keep code, models and cache separate from the inbox. Set `SENECA_LAB_INBOX` to the existing inbox. A supervised example with two allowed HIP indices follows.

```sh
python -m seneca.coordinator.lab_replay_worker --kit /path/to/SENECA-Lab \
  --cache /path/to/cache --model /path/to/frozen-weights --locks /path/to/gpu-locks \
  --devices 0 1 --minutes 60 --attempts 3
```

The service allows one replay at a time and requires unmasked HIP indices, readable Linux PCI counters and AMD GPUs with at least 30 GiB. It checks twice for less than 512 MiB in use and at most 5% activity. Other local schedulers should honour the same `gpuN.lock` files. An idle sample alone cannot reserve a GPU against unrelated programs. A `STOP` file in the lock directory or inbox cooperatively stops the worker. The time and attempt limits bound each invocation. Pending checks remain until another invocation or ticket expiry.

The verifier repeats eight BF16 microsteps on the assigned base and block with the selected kernel family. Device-dependent memory plans can differ. The local queue renews a 120-second lease during processing and retries up to three attempts per update, preferring the next available GPU after a failure. A crashed process needs a running replacement. Late results lose the lease. A recorded comparison includes cosine similarity and the replay-to-original norm ratio. The raw delta is cleared on completion, final failure or inbox expiry. Replays never advance the model. This audit cannot prevent or undo the initial update, create concurrent training lag or certify a full SPK3 packet.

To disable new audits, remove the coordinator flag and restart the lab service. Stop the verifier separately. Leave the existing inbox cleanup job running. No production CrowdGPT changes are required.

## Full-model pilot (outside the two desktop tests)

Leave `SENECA_LAB_FULL_PILOT` unset for all standard tests. The full routes require both the existing `SENECA_LAB_INBOX` and an explicit `SENECA_LAB_FULL_PILOT=1` on a SENECA instance. There is no change to the live CrowdGPT coordinator. A disabled pilot returns 404 before the desktop enrolls.

For a supervised test, use an isolated SENECA inbox and restrict access to the intended testers. The desktop requests its own temporary study ticket via open enrollment. Every valid inbox ticket can participate. An invite-only configuration requires a pre-issued study ticket. Do not copy production credentials. Keep a single coordinator host with a local disk, at least 4 GiB free, HTTPS and a request limit large enough for 4 MiB parts. Keep the normal Beta 4 rate limits. The pilot allows at most 24 assigned blocks and six accepted versions across all participants, three turns per ticket. Access expires 24 hours after the first assignment. Accepted and partial packets remain on disk in `full-v1.sqlite3`. Stop the pilot, retain only authorised measurements and remove its journal offline after review. Deleting the journal while running is unsupported.

* `GET /v1/lab/full/study` reports protocol and capacity. The remaining requests require the SENECA bearer ticket.
* `POST /v1/lab/full/turn/{turn}` assigns a fixed checkpoint version, a distinct sample block and an immutable history. Retrying returns the same assignment and the saved byte offset.
* `GET /v1/lab/full/packet/{version}/{pos}` returns a part from the assigned history. The client checks the digest, layout, finite values and numerical bounds, then replays updates on private CPU copies of the original BF16 tensors.
* Each participant runs eight microsteps at context 4,096 and batch two, then one optimiser step at 0.0001. The client encodes the difference from its assigned weights using the pinned SPK3 and Q4 codecs. Only numeric packets are shared. Enrolled peers can download them.
* `PUT /v1/lab/full/turn/{turn}/{pos}` appends one part with the pilot epoch, packet size and SHA-256 in the headers. Resume by requesting the assignment again. At finalisation, validate the entire packet and assign a version in one transaction. Duplicate packet hashes cannot advance the journal twice.
* Lag is the version immediately before acceptance minus the assigned version. Apply each accepted update in version order at weight `32 / (32 + lag)`. A single client can test transfers but cannot create concurrent staleness on its own.

This is a bounded experiment with additive updates. It has no production outer optimiser, peer verification, rewards or promotion to the public model. Numeric validation alone cannot establish that a participant trained honestly. Before wider testing, compare two GPU clients, including an interrupted transfer, memory use, loss, convergence and results on the same assigned version. Local transport tests and synthetic CPU replay do not establish training quality.
