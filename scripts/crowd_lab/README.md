# SENECA GPU benchmark

Test Crowd-v1.7 with BF16 and FLA in two finite runs. This volunteer test sends no work to the community coordinator and ends after the submission.

## Start

1. Close CrowdGPT and games. Extract the **SENECA-Lab.zip** release asset into a short, writable folder. Keep your previous test folder alongside it to reuse the model.
2. On Windows, double-click **START.cmd**. On Linux or WSL2, run `bash start.sh` from the extracted folder.
3. Read the data notice and press **Y** to participate. When the receipt appears, you are done. If a transfer stops, reopen the launcher. Each completed run is reused.

The launcher needs a working CrowdGPT Full Python environment or an active Python 3.10+ environment with CUDA or ROCm PyTorch, native BF16, bitsandbytes AdamW8bit, Triton and fla-core 0.6.2. Use a 16 GB class GPU or larger and at least 6 GiB free disk space. Blackwell needs Triton 3.7.1 or later. Support depends on the actual device and driver. No packages are installed or changed. The launcher checks compatibility before enrollment. Test the extracted files without enrolling with `START.cmd --check` or `bash start.sh --check`.

Allow roughly 15–25 minutes on RTX 5080 including compilation. Other devices can take longer. The time limits for the short and long jobs are 30 and 90 minutes respectively. Ctrl+C interrupts the run. There is no background trainer, start-at-login service or automatic code update.

## Data

Up to 2.1 GB of public input data comes from Hugging Face. The model revision, data order and digests are fixed in the kit. The launcher sends two full updates on this public sample, approximately 170 MB combined, to seneca-lm.net over HTTPS. The return also contains GPU family, OS family, library versions, timing, memory, checksums and training metrics. No client logs, accounts, host names, device IDs or private checkpoints are included. Keep the local session file private. The service uses a network-derived rate-limit key. Uploaded packets expire seven days after enrollment. Measurement summaries remain private for review. No automatic publication.

## Experiment

Both tests start from the same checkpoint and use 24 and 600 microsteps, 4,096 tokens, batch 2 and accumulation 8. The 24-step sample is the start of the longer sequence. AdamW8bit warms up for 10 optimizer updates to 0.0001. The server compares complete SPK3 updates with its AMD reference and validates Q4 tails separately. This tests numerical agreement. It cannot certify production matchmaking or convergence.

The ZIP contains readable Python source and the pinned CrowdGPT client code under its original GPLv3 license, including its notices. The SENECA test harness in this directory is distributed under GPLv3. See LICENSE in the ZIP and the [pinned upstream source](https://github.com/Vxtzq/CrowdGPT/tree/9cea61090176e93e5b2a607641066f00fa8f1bdc). Build with `python build_release.py /path/to/CrowdGPT /path/to/SENECA-Lab.zip` using Python 3.11+ and a checkout containing that commit.
