# SENECA Lab beta 4

Compare Crowd-v1.7 GPU settings, contribute three short asynchronous updates and run a fixed cross-check against a Radeon AI PRO R9700. The whole session runs separately from community training.

## Start

1. Close CrowdGPT and games. Download **SENECA-Lab.zip** from the [release](https://github.com/seneca-lm/seneca-lm/releases/tag/lab-v1.0.0-beta.4) and extract it to a writable folder.
2. On Windows, double-click **START.cmd**. On Linux or WSL2, run `bash start.sh` from the extracted folder.
3. Read the notice and press **Y** to participate. Keep the console open until the upload receipt appears.

You need CrowdGPT Full or a compatible environment with CUDA or ROCm PyTorch, native BF16, bitsandbytes AdamW8bit and at least 6 GiB free disk space. FLA needs fla-core 0.6.2 and compatible Triton. Blackwell needs Triton 3.7.1 or later. The launcher leaves packages unchanged. Without compatible FLA, it records the missing comparison and continues with Torch.

Beta 4 reuses verified model data and starts a fresh test. The launcher reuses completed beta 4 stages on restart. Press Ctrl+C to stop. Use `START.cmd --results` or `bash start.sh --results` to see saved local results offline. The `--check` option verifies extracted files without network or GPU work. The server checks the two reference packets separately after upload.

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

The ZIP contains readable Python source and the pinned CrowdGPT client code under its original GPLv3 license, including its notices. The SENECA test harness in this directory is distributed under GPLv3. See LICENSE in the ZIP and the [pinned upstream source](https://github.com/Vxtzq/CrowdGPT/tree/9cea61090176e93e5b2a607641066f00fa8f1bdc). Build with `python build_release.py /path/to/CrowdGPT /path/to/SENECA-Lab.zip` using Python 3.11+ and a checkout containing that commit.
