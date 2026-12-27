# SENECA Lab beta 4.19

Compare Crowd-v1.7 GPU settings, train a test model or check another participant's work. The Lab is separate from community training.

## Apple Silicon in Async

On a Mac, choose MPS in CrowdGPT or run `bash start.sh --async-peer` with MPS-enabled PyTorch. The Lab now uses the live FP32 cohort planner for each 40-microstep block. It can train both rows together, keep the output weights on Metal, choose how many layers to recompute, and compile resident blocks. The actual plan depends on available memory and the client limit. The bundled 4.60 trainer and CrowdGPT 4.63 have the same model, device and training code.

When supported, Metal uses 8-bit AdamW state for large tensors. SPK3 control tensors retain FP32 state. Training and verification stay FP32 on the Mac. To disable the 8-bit optimizer, set `CROWDGPT_MPS_ADAMW8BIT=0` before launch.

If the live plan runs out of memory, encounters a computation error or exceeds the local encoding limit, the Lab can restart the same block once in a fresh worker with the previous serial FP32 plan. It keeps this plan until the next Lab start. The earlier attempt is logged locally in `first-attempt.log`. No partial update is submitted. The same cross-check thresholds apply to both plans.

## Windows BF16 startup

On NVIDIA and AMD GPUs the BF16 check starts the Triton driver before downloading a model or reserving a block. On Windows the check and each training attempt use separate folders under the system temp directory. The sample and persistent compiler caches stay under `%LOCALAPPDATA%\SenecaF17`. If Triton fails to start, check free space and write access in your temp folder. You can also select GPU FP32 for Async. Changing the attention kernel does not repair a DeltaNet compiler error.

If a client run stops during the driver check or with a known training error, check `last-failure.json` in the Lab folder (`%LOCALAPPDATA%\SenecaF17` on Windows or `~/.cache/seneca-falcon-v1` on Linux). It contains a local reason code. Raw logs remain private.

## Volunteer for peer checks

Use **ASYNC-PEER.cmd** on Windows or `bash start.sh --async-peer` on Linux and WSL. In a client with the companion update, choose **SENECA Lab → Async → Peer cross-checks**. The desktop skips benchmarks in this mode. This choice applies to one launch.

### Choose a device for Async

* **GPU Auto** uses native BF16 on CUDA or ROCm when available. GPUs without native BF16 use Torch FP32. On macOS, Auto checks the Apple Metal backend (MPS) for FP32. CPU work always requires an explicit choice.
* **Force FP32 on GPU** with `ASYNC-PEER-FP32.cmd` or `bash start.sh --async-peer-fp32` on CUDA or ROCm. This needs a working GPU PyTorch environment with bitsandbytes. On macOS, use `bash start.sh --async-peer` for Metal.
* **CPU only** with `ASYNC-PEER-CPU.cmd` or `bash start.sh --async-peer-cpu`. The process hides CUDA and ROCm devices. CPU and MPS need at least 20 GiB of free system memory at startup and a compatible PyTorch environment. Both use Torch FP32. CPU always uses FP32 Adam states. If needed, activate a fresh Python 3.11 or 3.12 virtual environment and install `torch numpy requests psutil safetensors rich einops transformers huggingface-hub` with pip. For regular Async with dedicated verification, use `--async-cpu` or `--async-fp32` instead.
* FP32 is experimental and can be much slower. Block timeouts adapt to measured progress up to one hour for BF16 and three hours for FP32. Plan for extra transfer time. FP32 uses a single profile and skips local comparisons. Speed and the fixed 600-step test still require a BF16 GPU.
* In CrowdGPT, **Peer cross-checks** skips the benchmark and volunteers for verification. The FP32 and CPU options above require the standalone package while the integrated client offers BF16 only.

Each session has three blocks of 40 microsteps. Your device either trains a new block or recomputes an assigned block from the same weights and sample. The server sees your precision and profile, backend, memory tier and the compressed result. Device identifiers stay local. The reviewer never receives the original pending update. Only the producer's verified update can enter the test model.

### When a check starts

On a coordinator with `SENECA_LAB_SPEED_MATCHING=1`, a free volunteer asking for work gets a compatible check first. They can start with the same verified weights and sample while the producer is still working. Whoever finishes first can move on. Both packets must be complete before they are compared. A disagreement goes to the dedicated verifier.

In standalone peer mode the launcher shares step counts and rounded tokens per second for scheduling. The integrated client can use the same queue without sending these extra fields. In that case the server estimates throughput from completed blocks, including setup time before upload. This can underestimate speed on a cold start. Estimates never change the numerical checks or award a second update.

When speeds are available the coordinator looks for equally fast or faster devices. After 45 seconds it can accept a reviewer at 80% of the producer's speed or faster. Two new volunteers with unknown speeds can start together within a comparable device class. Unknown CPU and GPU speeds are never treated as equivalent. A disconnected reviewer loses its lease after four minutes. A much slower reviewer can be replaced when a compatible volunteer is ready and the estimated time saved justifies starting again. After two failed attempts, or after three minutes without a volunteer after upload, the dedicated verifier can take over.

**Peer matched** means the two results passed all five checks. **Sent to Lab for review** means the independent verifier will decide. If a volunteer drops out, the server can reassign the check. A solo run also works. Regular Async keeps the dedicated verifier.

To resume a paused block, select the same mode and GPU profile again. Peer checks and regular Async keep separate sessions. **ASYNC-RESULTS.cmd** or `bash start.sh --async-results` shows the last session you started or resumed. When peer checks are unavailable, you can still start regular Async.

### Verifier settings for operators

`SENECA_LAB_PEER_CHECKS=1` enables voluntary reviews on the long pilot. With `SENECA_LAB_MIXED_PRECISION=1` reviewers may use another precision. The default keeps pairs within the same precision. In either mode, reviewers must be independent and differ in backend, profile or memory tier. A disagreement leaves the producer's packet pending for the dedicated verifier. FP32 work is replayed with ROCm Torch FP32. All five acceptance tests use the same thresholds as before.

The private SQLite view `lab_peer_rates` in the long pilot database reports results for each pair of backends, profiles, memory tiers and precisions. Run `SELECT * FROM lab_peer_rates` on a read-only connection. The match rate covers completed comparisons only. Incomplete and pending reviews have separate counts. The view reports initial peer agreement, even when a trusted replay later accepts an update.

## Attention on NVIDIA GPUs

Auto remains the default. For experimental cuDNN attention on NVIDIA BF16, use **CUDNN.cmd** for the full benchmark or **ASYNC-CUDNN.cmd** for Async. On Linux and WSL use `SENECA_LAB_ATTN=cudnn bash start.sh` or append `--async`. These choices apply to this launch only. Normal entry points also recognize `CROWDGPT_ATTN=cudnn`.

In a CrowdGPT client with the 4.13 integration, select **Settings → Training → Attention kernel → cuDNN** before starting the Lab. The live display and the test details show the backend after warm-up. FLA is the separate DeltaNet kernel. A cuDNN request can fall back to Auto if the training step cannot confirm it. The Lab retries a failed forced attention run once from the original inputs. The eight-step legacy controls keep their original settings.

cuDNN can change speed and rounding. The reference checks and upload rules stay the same. Auto and cuDNN use separate benchmark folders and cached profile choices. They share the Async session and verified files. Additional Python windows stay hidden on Windows.

## Resuming an Async upload

Leave the launcher open during a brief outage. Both regular Async and peer checks save each computed update locally. If a transfer times out or the server is temporarily unavailable, the launcher makes up to five recovery attempts per block. It checks which parts arrived before sending more. A lost confirmation for the final part does not trigger a second submission.

If the connection stays down, reopen the same Async mode on the same machine when you are back online. Keep the saved session directory. The launcher can resume a matching assignment without repeating training. An expired or reassigned peer check cannot be resumed.

## Faster Async downloads

Extract 4.19 into a new folder. Run `ASYNC.cmd` on Windows or `bash start.sh --async` on Linux or WSL. Verified snapshots and model updates can come from a private Hugging Face mirror. The launcher uses a temporary link for each file. You do not need a Hugging Face account. Your participation code stays with SENECA. If a link is missing, expired or returns bad data, the launcher retries through SENECA.

Up to four 4 MiB ranges download at once. The launcher checks the whole file against the coordinator's SHA-256 before training. It rechecks cached files before reuse across sessions. The cache keeps up to 4 GiB under `async-cache-v3` beside the Async session directory. You can delete this cache with the Lab closed. Existing receipts and benchmark results are separate.

## Async update fix in 4.11

Extract Beta 4.19 into a fresh folder and start Async again. Verified downloads and saved receipts are reused. For constant data the 40-step encoder now clears unused quantisation entries that could make a valid update fail the local packet check. Every value used by the decoder and all validation limits stay the same. If an actual finite centroid exceeds the limit, the Lab discards the packet. It retries the same 40 steps once with FP32 Adam state in system RAM when about 12 GiB of RAM is free. This can add a few minutes. The retry must pass the same checks before upload. After a successful retry and upload, the Lab saves the optimizer choice locally for the same device, runtime and profile. Matching Async blocks start with FP32 Adam in RAM and keep their original training precision. If RAM is low, the Lab clears that choice and tries the original plan before the first microstep. To reset it manually, close the Lab and remove the matching `*.adam.json` in the Lab's `async-profiles` folder. If encoding still fails, keep the block’s run.log for diagnosis. Your saved GPU profile is preserved.

## Trainer and private update check

Beta 4.19 uses the CrowdGPT 4.60 trainer. Tuned BF16 profiles let the trainer choose where layers run, which activations to checkpoint and how many tokens to process at once for loss. The matched comparison and low-memory fallback keep their own settings. The original eight-step control exchange still runs on 4.49. The 40-step Async pilot uses 4.60.

The launcher reuses verified weights and data. A fresh benchmark has its own results folder, so a saved 4.49 measurement cannot stand in for a 4.60 measurement. Existing Async receipts remain available.

For a private cross-GPU check, extract to a writable folder and run `SPK3-CHECK.cmd` or `bash start.sh --spk3-check`. This runs 24 microsteps with BF16 and FLA 0.6.2 only. It saves `SENECA-455-SPK3.zip` beside the launcher in a new subfolder. The ZIP contains GPU measurements and the compressed update. The test can download missing inputs. It does not enroll or send results. A second GPU's update from the same workload is needed to evaluate agreement.

## Memory tuning and client comparison

Extract the ZIP to a new folder. Close other GPU applications. These two local tests work even if you have already submitted the full study. They use the first visible GPU. They never join CrowdGPT, submit reports or change your installed client.

| Test | Windows | Linux or WSL2 |
|---|---|---|
| Compare memory settings | `TUNE.cmd` | `bash start.sh --tune` |
| Compare client implementations | `LIVE-COMPARE.cmd` | `bash start.sh --live-compare` |

Each test runs up to three 32-microstep passes. The first 8 warm up the GPU. The final 24 measure training including optimizer steps. Allow up to 30 minutes per pass plus setup. All passes use the same verified checkpoint, fixed data, BF16, batch of two, 4096 tokens per sequence and eight-way accumulation. The kernel stays fixed across a comparison. The launcher checks the device locally using a per-run random key. Speed differences are estimates from short samples.

**Memory.** Start with the 4.60 plan. For partly resident models the planner gives preference to the eight shared blocks used twice per forward pass. It accounts for serial execution, the actual loss tile, head placement, weights, gradients and optimizer state. It combines those estimates with the previous peak reservation and leaves at least 512 MiB inside the training budget. It tests at most two alternatives, each in a fresh process. Fully resident cards can compare loss tile sizes. When no safe alternative fits, only the baseline runs.

Selection requires at least 3% faster throughput, a faster median window, comparable execution settings and next-token loss within 0.02 in each timed window. These checks filter candidates before the reference test. Only the server verifies submitted updates. Fresh standalone studies run the comparison automatically after the controls. A placement failure retries the affected stage from the original weights on the original profile. Existing completed stages stay intact. A resumed 600-step stage uses the original profile if the temporary GPU match has expired. The separate Triton comparison and the integrated reference test use their own profiles.

**Versions.** Test the reference client (4.49), 4.60 with the previous lab settings, then 4.60 using its own placement and loss tile defaults. This is a local reproduction of training code. It does not model matchmaking, live task settings, uploads or other users. A changed execution plan is not a controlled comparison of the loss implementation alone.

**Diagnostics.** Run `START.cmd --results` or `bash start.sh --results` to see local reports again. Transfer measurements use pinned host memory after the timed windows. Sampled GPU activity, clocks, power, limits, temperature and PCIe counters depend on driver support. Missing counters are omitted. The diagnostic report stays local even when a standard study is shared. Only its normal measurements and compressed updates go to SENECA under the existing consent choices.

## Extended Async run

Enter **Y** for one session or **REPEAT** to request another session after each set of three uploads. Press Enter to cancel. Transfer allowances apply per session. Repeat stops at a limit, on error or when you stop it.

Each public IP shares up to 20 Async sessions and two separate full benchmark registrations in a rolling 24 hours. A local speed test takes no slot. Resuming a valid session uses the same slot. If a limit is reached, the launcher shows when to try again if the server provides an estimate. It never restarts by itself.

During Async, type **S** and press Enter to finish uploading the current block and stop before the next one. Ctrl+C cancels immediately and can discard work. In CrowdGPT, use **Stop after this block** or **Cancel now**. The app's monthly time limit still applies.

Check results update during the run. Pending means the verifier has yet to decide. Use the receipt option later for the latest session. Once a block has completed on this GPU and profile, the next block shows an approximate remaining compute time for this session. Downloads, uploads and verification are extra.

Enter selects the last startup mode you chose on this installation, initially Quick. Each run asks again for upload and repeat permission.

* **Quick (Q)** reuses a saved BF16 profile. If none matches, the standalone launcher measures 16 microsteps per compatible BF16 kernel and selects a successful profile.
* **Direct (D)** skips every benchmark, even on the first run. It uses a matching saved profile or a BF16 default based on available acceleration and GPU memory. The first 40-microstep block is real work. If it fails, try Optimize.
* **Optimize (O)** compares BF16 profiles and, if another plan fits, runs up to three extra local tests of 32 microsteps each (up to 30 minutes per test). These local probes count towards the app's time allowance and never produce uploads.

All three modes check dependencies and verify the input files. On a matching setup, Quick and Direct can reuse a successful local profile from Speed, a fresh study calibration or Async. A new GPU, runtime, package version or VRAM cap can require a new check. The local cache contains a hash and an allowed BF16 profile name. The raw device ID, model updates and temporary memory plans stay out of it. If the device cannot be identified, reuse is disabled.

With Optimize the blocks share the winning settings until the launcher exits. A placement failure starts that block over in a fresh process with the original profile, identical starting weights and input order. Later blocks keep that profile. Resuming an interrupted assignment keeps saved packets and drops the device-specific optimization. Stopping or reaching the time limit does not trigger a retry.

A volunteer or the dedicated verifier repeats each 40-microstep block independently with its own memory plan. The server still checks the full SPK3 and Q4 update. The request format and acceptance thresholds are unchanged. Only the original profile and update go to SENECA. Device matching keys and probe diagnostics stay local.

During 40-microstep blocks the worker keeps Adam moments for all SPK3 control tensors in FP32. On the R9700 with ROCm, tuned FLA and at least 28.8 GiB of usable training memory, it also uses FP32 moments for the larger base model tensors to prevent unstable updates. This R9700 optimization keeps training in BF16. The same SPK3 limits apply to all participants. This policy only affects the 40-step pilot.

Extract the ZIP and use **ASYNC.cmd** on Windows or `bash start.sh --async` on Linux or WSL2. Confirm sharing to join. Use **ASYNC-RESULTS.cmd** or `bash start.sh --async-results` to check the latest receipt. Reopen Async to resume an interrupted block. After three uploads, starting again requests a new ticket subject to the daily limit.

One ticket runs three blocks of 40 microsteps (five optimizer steps each). The group targets 102 verified updates over at most 28 days, with up to 204 assignments. The fixed 600-microstep benchmark corpus is reused in a deterministic order after the first 16 calibration microsteps. The test measures asynchronous verification on repeated data. Each accepted update is weighted by 32 / (32 + lag). The verifier checks the original SPK3 and Q4 values before weighting.

Allow 14 GiB free after dependency setup. Up to 2.1 GB for model and data, 340 MB uploaded and up to 11.3 GB of history downloaded across three blocks, excluding retries. Enrolled participants can retrieve verified updates and derived BF16 snapshots. The selected BF16 or FP32 profile goes to SENECA. No public GPU listing. The older eight-microstep batches stay separate. START still runs the original study.

## Compare Triton and FLA on one GPU

Close other GPU apps, extract **SENECA-Lab.zip**, then double-click **COMPARE.cmd** on Windows or run `bash start.sh --compare` on Linux or WSL2. Use this **before** running setup. It also works if you finished the long study. Allow up to 15 minutes per run plus setup. You can decline package downloads.

1. Measure the current BF16 Torch path, preferring the CrowdGPT installation.
2. Measure Torch again in the accelerated environment, then measure FLA there. If FLA already works in the first environment, the launcher runs a two-way kernel comparison without reinstalling anything.
3. Check tokens/s, peak reserved VRAM, next-token loss, compilation time, warm-up and the percentage change. The full setup change can include a different PyTorch version, Triton, compilation or a different memory plan. The second Torch run helps separate those effects from FLA. If the memory plan changes, compare complete configurations only.

With no usable installation, an isolated setup first installs a Torch baseline. Linux PyTorch requires Triton. The Windows baseline omits the optional triton-windows package. Only after the first measurement does the launcher add the missing acceleration packages. A previously prepared Lab runtime can be reused. No packages are removed from CrowdGPT.

Each process checks the same physical GPU locally and uses the same fixed Crowd-v1.7 checkpoint, seed, 4,096-token sequences, batch of two, AdamW8bit and accumulation of eight. Each run drops eight warm-up microsteps, then times three windows of eight microsteps (196,608 tokens). The measured rate includes optimizer steps. Compilation can also occur during warm-up. The comparison never submits model updates or changes the saved study. An incomplete run, GPU mismatch or kernel fallback yields no speedup.

The report stays local by default. After reading it, type **SEND** to contribute a private timing summary to SENECA. Enter keeps it local. Shared fields are GPU family, backend, OS family, library versions, compiler and memory settings, timings, peak VRAM, loss and fixed workload identifiers. No hardware identifiers, paths, logs or weights are sent. The server uses a keyed network hash for rate limiting. On a subsequent submission it clears rate keys older than a day and removes reports older than 30 days. These client-reported results stay separate from verified community scores. Use `--results` to read the latest report or `--send-comparison` to review and optionally retry it.

## Run the full study

To repeat a completed study on the same PC, open the extracted folder in a terminal and use `.\START.cmd --repeat` on Windows or `bash start.sh --repeat` on Linux or WSL2. This keeps the original receipt and model cache, recalibrates the GPU, and asks for fresh participation and publication consent. An interrupted repeat resumes with the same command. If the original is unfinished, it resumes first. Enrollment limits still apply.

1. Close CrowdGPT and games. Download **SENECA-Lab.zip** from the [release](https://github.com/seneca-lm/seneca-lm/releases/tag/lab-v1.0.0-beta.4.19) and extract it to a new folder. [Terminal instructions](https://seneca-lm.net/#install) are also available.
2. On Windows, double-click **START.cmd**. On Linux or WSL2, run `bash start.sh` from the extracted folder.
3. Read the notice and press **Y** to participate. In the separate publication prompt, press Enter to keep results private or type **PUBLIC** to list your summary after both reference checks pass. The launcher checks FLA and Triton automatically before GPU work. If it offers a separate install, press **Y** to install or **Enter** to keep using Torch. Without a usable Torch environment, Enter exits before registration. Leave the console open until the receipt appears.

For the reference benchmark you need a native BF16 GPU and a compatible driver. Allow 6 GiB free for the test with an existing GPU PyTorch environment such as CrowdGPT Full. SENECA checks for bitsandbytes AdamW8bit, fla-core 0.6.2 and Triton 3.3.0 or later (3.7.1 on Blackwell). It checks the Gated DeltaNet import and prefers a compatible installation even when it finds Torch alone first. If setup is unavailable or fails, a working Torch environment can still run the study. The short benchmarks measure which kernel works best.

Beta 4.19 reuses verified model files. Finish older benchmarks with their original launcher to keep both stages on the same trainer. Existing Async receipts remain available. Press Ctrl+C to stop. Use `START.cmd --results` or `bash start.sh --results` to see saved results offline. The `--check` option verifies packaged files without network or GPU work.

## Optional CrowdGPT desktop entry

Open **SENECA Lab** in the desktop app. The client checks your GPU, Triton and FLA at the start of either test. When a compatible setup is missing, you can approve a separate installation on supported systems. Choose **Use Torch only** if available or cancel. Open **Options** to schedule a test or limit monthly usage. The desktop uses the first visible GPU and your selected memory budget.

* **Speed** compares GPU settings and recommends a BF16 profile with its measured speed, peak reserved memory and next-token loss. Files may download on first use. Your results stay on this computer.
* **Async** in older clients trains three short blocks. Clients displaying 40 microsteps use the extended run and limits above instead. Each sends your BF16 profile and the full compressed SPK3 and Q4 update to SENECA for independent GPU verification. The next block can start as soon as the upload finishes. Other enrolled testers can download verified updates. The older eight-step test allows 340 MB up and 570 MB down in addition to setup.
* **Check last Async result** retrieves your receipt without running a GPU job. Pending means the verifier has not finished. Only verified updates count toward the shared test model. A delayed update passed after another update was accepted.

Stopping ends local work. It cannot retract uploads. The pilot has a separate ticket and a three-block limit per ticket. Resume interrupted uploads with the same ticket. The standalone study below retains the original controls experiment and the 24 and 600 step comparisons. Only the desktop enforces the monthly time limit.

## Optional dependency setup

Run `START.cmd --setup` or `bash start.sh --setup` to check for a complete environment including FLA, without enrolling, training or uploading. If needed, approve the separate download with **Y**. The installer uses a private virtual environment under `%LOCALAPPDATA%\SenecaF17` or `~/.cache/seneca-falcon-v1`. It downloads several GB of binary packages from PyTorch and PyPI, checks dependencies and probes the GPU. It leaves existing Python environments, system packages and drivers unchanged.

- Use standard 64-bit x86 CPython 3.11–3.14 with venv. On Linux and WSL2, use glibc 2.28 or newer, a C compiler and Python headers. On Ubuntu the packages are typically `build-essential`, `python3-dev` and `python3-venv` for the default system Python.
- NVIDIA on Windows, Linux or WSL2 requires a working `nvidia-smi`. The launcher selects CUDA 13.0 with driver branch 580 or newer, or CUDA 12.6 for supported pre-Blackwell GPUs on branches 560–579. Allow 22 GiB free including temporary files and the test.
- AMD automatic setup targets supported Linux GPUs with ROCm 7.2 installed under `/opt/rocm` and access to `/dev/kfd`. Allow 32 GiB free. For AMD Windows and other configurations, use an existing compatible environment.

The package check verifies the launcher files. The setup check verifies the GPU runtime and imports. Actual speed and memory use are measured only when you join the study.

## What happens

**1. GPU comparison and tuning.** Short runs start from the same original model, with the same first 16 microsteps. Speed and mean next-token loss cover steps 9 through 16. The first eight include warm-up. FLA and Torch use BF16, full activation checkpointing, identical loss tile limits and eager execution for the matched comparison. The launcher flags different effective plans. A successful BF16 run skips the FP32 comparison. If all BF16 profiles fail, the diagnostic FP32 simulation uses the pinned CrowdGPT 4.60 Torch path with autocast and TF32 off, the client placement planner and its compiler policy. It tests a fixed production-style task, independent of live server assignments.

The tuner measures a second BF16 configuration per available kernel. The planner can process both rows in sequence on smaller cards. Under memory pressure it tries a more conservative plan with additional CPU placement and small loss tiles. It prefers the fastest successful BF16 run with at least 128 MiB of estimated headroom. Otherwise it chooses the largest remaining margin. These short probes can miss later memory peaks. A memory error in the fixed comparison triggers one fresh attempt on the conservative plan unless that plan is already in use.

**2. Shared training.** Three independent windows of eight microsteps each start at the current experimental version. Each window trains the real model locally for one AdamW8bit update at 0.0001. The server shares only the 151,441 FP32 controls in the pinned SPK3 layout, including gates and normalization weights. Larger weights and optimizer state reset between windows. The server assigns 72 distinct blocks before cycling. Each accepted update advances the shared version immediately. Lag counts intervening updates. Weight is `32 / (32 + lag)`. A participant running alone may see only fresh updates.

Each client evaluates the base, its immediate update, the state just before arrival, the undamped alternative and the applied state on the same 4,096-token row excluded from the asynchronous blocks. This measures a local change in next-token loss for the shared controls. The row also appears in the separate 600-step test. These measurements do not establish full-model convergence or the best damping schedule.

**3. Fixed reference.** Both 24 and 600 microsteps start from the original weights. This comparison uses full SPK3 packets and excludes the shared updates. Settings are 4,096 tokens, batch two, accumulation eight, AdamW8bit, a ten-update warm-up to 0.0001 and 6.25% sparse density. CPU-resident parameters use the pinned client's CPU optimizer. The two-peer rule checks the base against a stored R9700 packet. Q4 tails are validated separately. A short-stage result can be checked even if the long stage fails.

## Time and data

Allow extra time for setup, compilation and transfers. Each short probe and each shared window has a 15-minute compute limit. The two reference stages have 30-minute and three-hour limits per attempt. ETA covers the current probe or the remaining reference training. VRAM is the memory reserved by PyTorch. The displayed loss is next-token cross-entropy.

With your consent the launcher downloads up to 2.1 GB of public model and data files. It sends numeric performance records, loss, VRAM and execution settings, GPU and OS families, library versions, experimental control updates, checksums and the two reference packets (about 170 MB combined) to seneca-lm.net over HTTPS. On failure it can return a limited diagnostic with the error category, stage and step count. The server records timing and a network-derived rate-limit key. Keep your session file private. No personal files, logs, host names or device IDs are included.

Other enrolled testers receive the shared control weights. This state persists between tests. Your individual report stays private. An empty Async registration can expire after one hour without a block assignment. A benchmark registration or an assigned Async session has four hours to start uploading. Once data arrives, the ticket and any reference packets retain the original seven-day expiry from enrollment. Interrupting a run cannot undo an already applied shared update.

## Source

The ZIP contains readable Python source and the pinned CrowdGPT client code under its original GPLv3 license, including its notices. The SENECA test harness in this directory is distributed under GPLv3. See LICENSE in the ZIP and the [pinned upstream source](https://github.com/Vxtzq/CrowdGPT/tree/9cea61090176e93e5b2a607641066f00fa8f1bdc). From the SENECA source checkout, build with `python scripts/crowd_lab/build_release.py /path/to/CrowdGPT /path/to/SENECA-Lab.zip` using Python 3.11+ and a checkout containing that commit.

## Optional public results

The standalone launcher asks separately whether to list your benchmark on [SENECA](https://seneca-lm.net/#results). The default is private. This choice applies to the final upload of this run. If you resume, the choice on the launch that finishes the upload applies. Already submitted results are unchanged.

If you opt in, both the 24- and 600-microstep updates must pass the server checks against the R9700. The public summary includes GPU model, OS family, backend, kernel, compilation and memory settings, throughput, reserved VRAM, next-token loss, cosine similarity and norm ratio. These measurements are downloadable and can be copied or kept by others. Timing and hardware details are client-reported. The checks compare training updates.

Study tickets, upload IDs, detailed reports, raw updates, diagnostics, logs and network data stay out of public results. Private results and the desktop Speed and Async tests do not enter this chart.
