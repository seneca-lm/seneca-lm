# SENECA desktop study and optional model pilot

## Running a review build

1. Use a checkout of CrowdGPT that contains commit `9cea61090176e93e5b2a607641066f00fa8f1bdc`. The builder reads Git objects at this revision and ignores local changes in that checkout.
2. Run `python scripts/crowd_lab/build_release.py ../CrowdGPT SENECA-Lab.zip` in the SENECA repository. Extract to a clean directory and run `python -I -B SENECA-Lab/start.py --check`. The check needs neither a GPU nor an account.
3. Review the entire ZIP and compare its SHA-256 with the pin in the companion CrowdGPT desktop change. The public Beta 4.2 ZIP is standalone only and lacks the desktop entry point. Keep it unchanged. Publish the exact reviewed bytes as `SENECA-Lab.zip` under `lab-v1.0.0-beta.4.3` after approval. Verify the public download against the client pin before releasing CrowdGPT. If the hash changes, review the new artifact and update the pin before signing CrowdGPT. Keep the existing standalone release available.
4. For a local desktop check before publication, copy the verified ZIP to `~/.cache/crowdgpt-lab/<sha256>.zip` with the exact lower-case digest as the filename. The desktop rechecks it on every launch. Never bypass verification.

A normal desktop submission uses the existing Beta 4 endpoints at `https://seneca-lm.net/v1/lab`. The local speed test skips the study entirely. The desktop sends a mode, an installation choice and explicit consent. End-of-file on the input pipe requests cancellation. Only numeric progress and known event fields from lines starting with `LAB ` belong in the dashboard. The GPU worker has no SENECA ticket. The runtime can reuse installed libraries and the SENECA cache. The separate process runs with the same operating system permissions as the desktop user.

The main compatibility check starts from the fixed weights for both 24 and 600 microsteps. Receiving a submission means it can be checked later. The controls experiment and the pilot never modify those weights.

## Full-model pilot

Leave `SENECA_LAB_FULL_PILOT` unset for all standard tests. The full routes require both the existing `SENECA_LAB_INBOX` and an explicit `SENECA_LAB_FULL_PILOT=1` on a SENECA instance. There is no change to the live CrowdGPT coordinator. A disabled pilot returns 404 before the desktop enrolls.

For a supervised test, use an isolated SENECA inbox and restrict access to the intended testers. The desktop requests its own temporary study ticket via open enrollment. Every valid inbox ticket can participate. An invite-only configuration requires a pre-issued study ticket. Do not copy production credentials. Keep a single coordinator host with a local disk, at least 4 GiB free, HTTPS and a request limit large enough for 4 MiB parts. Keep the normal Beta 4 rate limits. The pilot allows at most 24 assigned blocks and six accepted versions across all participants, three turns per ticket. Access expires 24 hours after the first assignment. Accepted and partial packets remain on disk in `full-v1.sqlite3`. Stop the pilot, retain only authorised measurements and remove its journal offline after review. Deleting the journal while running is unsupported.

* `GET /v1/lab/full/study` reports protocol and capacity. The remaining requests require the SENECA bearer ticket.
* `POST /v1/lab/full/turn/{turn}` assigns a fixed checkpoint version, a distinct sample block and an immutable history. Retrying returns the same assignment and the saved byte offset.
* `GET /v1/lab/full/packet/{version}/{pos}` returns a part from the assigned history. The client checks the digest, layout, finite values and numerical bounds, then replays updates on private CPU copies of the original BF16 tensors.
* Each participant runs eight microsteps at context 4,096 and batch two, then one optimiser step at 0.0001. The client encodes the difference from its assigned weights using the pinned SPK3 and Q4 codecs. Only numeric packets are shared. Enrolled peers can download them.
* `PUT /v1/lab/full/turn/{turn}/{pos}` appends one part with the pilot epoch, packet size and SHA-256 in the headers. Resume by requesting the assignment again. At finalisation, validate the entire packet and assign a version in one transaction. Duplicate packet hashes cannot advance the journal twice.
* Lag is the version immediately before acceptance minus the assigned version. Apply each accepted update in version order at weight `32 / (32 + lag)`. A single client can test transfers but cannot create concurrent staleness on its own.

This is a bounded experiment with additive updates. It has no production outer optimiser, peer verification, rewards or promotion to the public model. Numeric validation alone cannot establish that a participant trained honestly. Before wider testing, compare two GPU clients, including an interrupted transfer, memory use, loss, convergence and results on the same assigned version. Local transport tests and synthetic CPU replay do not establish training quality.
