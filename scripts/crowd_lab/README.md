# SENECA Lab beta 4.3

Compare Crowd-v1.7 GPU settings, contribute three short asynchronous updates and run a fixed cross-check against a Radeon AI PRO R9700. The whole session runs separately from community training.

## Start

1. Close CrowdGPT and games. Download **SENECA-Lab.zip** from the [release](https://github.com/seneca-lm/seneca-lm/releases/tag/lab-v1.0.0-beta.4.3) and extract it to a new folder. [Terminal instructions](https://seneca-lm.net/#install) are also available.
2. On Windows, double-click **START.cmd**. On Linux or WSL2, run `bash start.sh` from the extracted folder.
3. Read the notice and press **Y** to participate. The launcher checks FLA and Triton automatically before GPU work. If it offers a separate install, press **Y** to install or **Enter** to keep using Torch. Without a usable Torch environment, Enter exits before registration. Leave the console open until the receipt appears.

You need a native BF16 GPU and a compatible driver. Allow 6 GiB free for the test with an existing GPU PyTorch environment such as CrowdGPT Full. SENECA checks for bitsandbytes AdamW8bit, fla-core 0.6.2 and Triton 3.3.0 or later (3.7.1 on Blackwell). It checks the Gated DeltaNet import and prefers a compatible installation even when it finds Torch alone first. If setup is unavailable or fails, a working Torch environment can still run the study. The short benchmarks measure which kernel works best.

Beta 4.3 resumes the same Beta 4 study, including verified model files, saved stages and upload receipts. A saved benchmark profile stays fixed for that run. If you already finished, no new run is needed. Press Ctrl+C to stop. Use `START.cmd --results` or `bash start.sh --results` to see saved results offline. The `--check` option verifies packaged files without network or GPU work.

## Optional CrowdGPT desktop entry

Choose **SENECA Lab** in a compatible desktop client. **Run local test** compares speed and memory on your GPU. It downloads missing model and sample files. Results stay on your computer. Each online test requires a separate sharing confirmation. Open **Options** to set a time limit, schedule the test or allow a separate installation of missing packages. The desktop uses the first visible GPU with your selected memory budget.

* **Delayed updates** submits calibration results and exchanges three small updates. Other participants can receive the updated control weights.
* **Compare with the R9700** submits calibration and the two private reference packets, skipping shared controls. A receipt confirms the upload. The cross-check follows separately.
* **Full SENECA study** includes both. Run this first if you want both checks on one enrollment. Desktop and standalone share saved stages and the reference receipt.
* **Full model pilot** requires a separate, explicitly enabled SENECA study. Participants receive model updates from earlier turns. The pilot has no peer verification, production tasks or leaderboard credit. It sends up to three compressed numeric updates (340 MB total) and can fetch up to 570 MB of previous updates. Allow 8 GiB free before setup.

Stopping ends local work. It cannot retract uploads. A partially sent transfer resumes from its saved offset on a later launch. Only the desktop enforces the monthly time limit.

## Optional dependency setup

Run `START.cmd --setup` or `bash start.sh --setup` to check for a complete environment including FLA, without enrolling, training or uploading. If needed, approve the separate download with **Y**. The installer uses a private virtual environment under `%LOCALAPPDATA%\SenecaF17` or `~/.cache/seneca-falcon-v1`. It downloads several GB of binary packages from PyTorch and PyPI, checks dependencies and probes the GPU. It leaves existing Python environments, system packages and drivers unchanged.

- Use standard 64-bit x86 CPython 3.11–3.14 with venv. On Linux and WSL2, use glibc 2.28 or newer, a C compiler and Python headers. On Ubuntu the packages are typically `build-essential`, `python3-dev` and `python3-venv` for the default system Python.
- NVIDIA on Windows, Linux or WSL2 requires a working `nvidia-smi`. The launcher selects CUDA 13.0 with driver branch 580 or newer, or CUDA 12.6 for supported pre-Blackwell GPUs on branches 560–579. Allow 22 GiB free including temporary files and the test.
- AMD automatic setup targets supported Linux GPUs with ROCm 7.2 installed under `/opt/rocm` and access to `/dev/kfd`. Allow 32 GiB free. For AMD Windows and other configurations, use an existing compatible environment.

The package check verifies the launcher files. The setup check verifies the GPU runtime and imports. Actual speed and memory use are measured only when you join the study.

## What happens

**1. GPU comparison and tuning.** Short runs start from the same original model, with the same first 16 microsteps. Speed and mean next-token loss cover steps 9 through 16. The first eight include warm-up. FLA and Torch use BF16, full activation checkpointing, identical loss tile limits and eager execution for the matched comparison. The launcher flags different effective plans. The FP32 simulation uses the pinned CrowdGPT 4.49 Torch path with autocast and TF32 off, the client placement planner and its compiler policy. It tests a fixed production-style task, independent of live server assignments.

The tuner measures a second BF16 configuration per available kernel. Smaller cards process both rows in sequence. Under memory pressure it tries a more conservative plan with additional CPU placement and small loss tiles. It prefers the fastest successful BF16 run with at least 128 MiB of estimated headroom. Otherwise it chooses the largest remaining margin. These short probes can miss later memory peaks. A memory error in the fixed comparison triggers one fresh attempt on the conservative plan unless that plan is already in use.

**2. Shared training.** Three independent windows of eight microsteps each start at the current experimental version. Each window trains the real model locally for one AdamW8bit update at 0.0001. The server shares only the 151,441 FP32 controls in the pinned SPK3 layout, including gates and normalization weights. Larger weights and optimizer state reset between windows. The server assigns 72 distinct blocks before cycling. Each accepted update advances the shared version immediately. Lag counts intervening updates. Weight is `32 / (32 + lag)`. A participant running alone may see only fresh updates.

Each client evaluates the base, its immediate update, the state just before arrival, the undamped alternative and the applied state on the same 4,096-token row excluded from the asynchronous blocks. This measures a local change in next-token loss for the shared controls. The row also appears in the separate 600-step test. These measurements do not establish full-model convergence or the best damping schedule.

**3. Fixed reference.** Both 24 and 600 microsteps start from the original weights. This comparison uses full SPK3 packets and excludes the shared updates. Settings are 4,096 tokens, batch two, accumulation eight, AdamW8bit, a ten-update warm-up to 0.0001 and 6.25% sparse density. CPU-resident parameters use the pinned client's CPU optimizer. The two-peer rule checks the base against a stored R9700 packet. Q4 tails are validated separately. A short-stage result can be checked even if the long stage fails.

## Time and data

Allow extra time for setup, compilation and transfers. Each short probe and each shared window has a 15-minute compute limit. The two reference stages have 30-minute and three-hour limits per attempt. ETA covers the current probe or the remaining reference training. VRAM is the memory reserved by PyTorch. The displayed loss is next-token cross-entropy.

With your consent the launcher downloads up to 2.1 GB of public model and data files. It sends numeric performance records, loss, VRAM and execution settings, GPU and OS families, library versions, experimental control updates, checksums and the two reference packets (about 170 MB combined) to seneca-lm.net over HTTPS. On failure it can return a limited diagnostic with the error category, stage and step count. The server records timing and a network-derived rate-limit key. Keep your session file private. No personal files, logs, host names or device IDs are included.

Other enrolled testers receive the shared control weights. This state persists between tests. Your individual report stays private pending approval. Temporary registration and uploaded reference packets expire seven days after enrollment. Interrupting a run cannot undo an already applied shared update.

## Source

The ZIP contains readable Python source and the pinned CrowdGPT client code under its original GPLv3 license, including its notices. The SENECA test harness in this directory is distributed under GPLv3. See LICENSE in the ZIP and the [pinned upstream source](https://github.com/Vxtzq/CrowdGPT/tree/9cea61090176e93e5b2a607641066f00fa8f1bdc). From the SENECA source checkout, build with `python scripts/crowd_lab/build_release.py /path/to/CrowdGPT /path/to/SENECA-Lab.zip` using Python 3.11+ and a checkout containing that commit.
