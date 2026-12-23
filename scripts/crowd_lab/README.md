# SENECA GPU benchmark

All devices receive one fixed Crowd-v1.7 assignment with two measurements. SENECA verifies each completed update against a stored R9700 update using the pinned CrowdGPT two-peer rule. You can start at any time. Nothing is applied to community training.

## Start

1. Close CrowdGPT and games. Extract the **SENECA-Lab.zip** release asset into a short, writable folder. Keep your previous test folder alongside it to reuse the model.
2. On Windows, double-click **START.cmd**. On Linux or WSL2, run `bash start.sh` from the extracted folder.
3. Read the data notice and press **Y** to participate. When the receipt appears, you are done. If a transfer stops, reopen the launcher. Each completed run is reused.

Use an existing CrowdGPT Full installation or a compatible Python environment with CUDA or ROCm PyTorch, native BF16 and bitsandbytes AdamW8bit. Leave at least 6 GiB free on disk. The launcher uses FLA 0.6.2 with compatible Triton when available and Torch BF16 otherwise. These paths are labeled separately. On Blackwell the FLA path needs Triton 3.7.1 or later. The launcher installs no packages. Check extracted files without enrolling using `START.cmd --check` or `bash start.sh --check`.

There is no 16 GB entry requirement. Cards with less available VRAM try the same two sequences one at a time, keeping the full context and accumulation schedule. The client can place weights and optimizer state in system RAM. Smaller cards may run slowly, run out of memory or exceed the time limit. Such reports help identify which settings need work. The memory plan is recorded for each successful run.

Allow extra time for the first compilation. Slower cards may need hours. The time limits for the short and long stages are 30 minutes and 3 hours respectively. Ctrl+C interrupts the run. No background trainer or automatic code update is installed. Beta 3 reuses beta 2 downloads, saved stages and receipts. You can reopen a submitted test to see your results without submitting twice.

## Live display

The console shows the current step, recent tokens per second, VRAM reserved by PyTorch in GiB and next-token cross-entropy for the latest microstep. Speed covers up to four completed optimizer windows and any new steps. The first eight steps are warm-up. Once more steps finish, the ETA estimates remaining training across both stages. Setup, compilation, encoding and transfers can take additional time. Times use minutes and seconds, with hours added when necessary.

The summary lists each finished stage separately. Mean speed and loss exclude the first eight steps, matching the SENECA charts. Peak reserved VRAM and total training time include warm-up. A partial return lists the stopped stage without counting it as a pass. These are local measurements. The private server checks submitted updates separately.

To read saved results offline, run `START.cmd --results` or `bash start.sh --results`. The console view adds no fields to the upload.

## Data

After confirmation, the launcher downloads up to 2.1 GB of public inputs from Hugging Face. It checks the server assignment against the pinned model revision, sample order and training settings. It sends completed updates (about 170 MB combined), GPU and OS families, library versions, timing, memory plan, kernel, checksums and training metrics to seneca-lm.net over HTTPS. On a compute error, it sends a limited diagnostic with the failure category, stage, GPU family, VRAM and step count when available. It includes a completed 24-step update if the 600-step stage failed. Diagnostic data never counts as a successful cross-check.

The server records enrollment and transfer times and uses a network-derived rate-limit key. Keep your local session file private. No client logs, accounts, host names, device IDs or private checkpoints are included. Uploaded packets expire seven days after enrollment. Measurement summaries stay private pending approval.

## Experiment

Both stages start from the same checkpoint and use 24 and 600 microsteps, 4,096 tokens, batch 2 and accumulation 8. The first 24 microsteps are a prefix of the longer sequence. The requested optimizer is AdamW8bit with a 10-update warmup to 0.0001. Parameters placed in system RAM use the pinned client's CPU optimizer. The server checks the SPK3 base and validates Q4 tails separately. Different execution plans can pass the same numerical gate. Record the kernel and memory plan when comparing performance. Independent arrival times help model asynchronous workloads. The checkpoint remains fixed throughout this study.

The ZIP contains readable Python source and the pinned CrowdGPT client code under its original GPLv3 license, including its notices. The SENECA test harness in this directory is distributed under GPLv3. See LICENSE in the ZIP and the [pinned upstream source](https://github.com/Vxtzq/CrowdGPT/tree/9cea61090176e93e5b2a607641066f00fa8f1bdc). Build with `python build_release.py /path/to/CrowdGPT /path/to/SENECA-Lab.zip` using Python 3.11+ and a checkout containing that commit.
