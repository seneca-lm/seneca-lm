# Standalone public results

The coordinator and CPU lab worker must share the same private inbox. Update both services before distributing the standalone launcher. The optional exporter uses only the fixed BF16 study. Desktop and full Async tests have no automatic publication path.

1. Keep the existing approved community JSON in the static site directory. It must contain a results array, model Crowd-v1.7, precision BF16 and reference Radeon AI PRO R9700. Keep it outside the inbox. Back it up before maintenance. Never overwrite this live file during an ordinary website deployment.
2. On the CPU lab worker only, set `SENECA_LAB_PUBLIC_RESULTS` to the absolute path of this community JSON. The service must be able to replace that file in its directory. Leave the variable unset to disable publication.
3. Restart the coordinator and CPU worker when transfers are idle. This feature requires no new user accounts or tokens. The existing final upload authenticates the choice and binds it to the submitted archive. Clients without the optional header remain private.
4. The worker considers complete jobs with the summary-v1 choice. It checks both the 24- and 600-microstep verdicts and extracts a fixed set of fields. Failed checks, partial reports and diagnostics stay private. Results are client measurements. Cross-checks validate the submitted updates, not the hardware claims.
5. The public file is replaced atomically. Exact duplicates are skipped. A failed write is retried while the registration is retained. The receipt confirms the choice, not publication. Logs distinguish published, withheld and deferred results. Keep receipt data and internal identifiers private.

To remove a published row, stop the CPU worker, back up the file, remove the row and restart the worker. Completed decisions are not replayed. Public downloads may still exist. The summaries have no automatic expiry. The server removes the upload and temporary choice after the registration expires.

## Private installation comparisons

The 4.5 comparison uses a separate POST at `/v1/lab/compare`. It only accepts a complete report in open-access mode with explicit `private-compare-v1` consent. It never writes study tickets, updates, public summaries or replay jobs. There is no download route. Deploy the coordinator before distributing the launcher. No changes to the CPU worker, GPU verifier or CrowdGPT are required.

To see median ratios on the coordinator, run `python3 scripts/crowd_lab/compare_summary.py "$SENECA_LAB_INBOX/comparisons.sqlite3"` after the first submission. The report groups the last 30 days by model of GPU, OS, comparison type and prior Triton availability. The database is capped at 4,096 reports. A new accepted request prunes entries over 30 days old and rate keys over one day old. Exact duplicates count once. Repeat measurements can come from the same GPU. No physical identifiers are collected.

Speed is client-reported. Compare the full installation ratio separately from the same-runtime kernel ratio. Exclude changed plans from estimates of the kernel effect. Never extrapolate a single card's ratio to the whole network. Weight gains by baseline work for the applicable configuration, then account for paired work, idle time and verification overhead.
