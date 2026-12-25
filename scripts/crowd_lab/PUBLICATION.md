# Standalone public results

The coordinator and CPU lab worker must share the same private inbox. Update both services before distributing the standalone launcher. The optional exporter uses only the fixed BF16 study. Desktop and full Async tests have no automatic publication path.

1. Keep the existing approved community JSON in the static site directory. It must contain a results array, model Crowd-v1.7, precision BF16 and reference Radeon AI PRO R9700. Keep it outside the inbox. Back it up before maintenance. Never overwrite this live file during an ordinary website deployment.
2. On the CPU lab worker only, set `SENECA_LAB_PUBLIC_RESULTS` to the absolute path of this community JSON. The service must be able to replace that file in its directory. Leave the variable unset to disable publication.
3. Restart the coordinator and CPU worker when transfers are idle. This feature requires no new user accounts or tokens. The existing final upload authenticates the choice and binds it to the submitted archive. Clients without the optional header remain private.
4. The worker considers complete jobs with the summary-v1 choice. It checks both the 24- and 600-microstep verdicts and extracts a fixed set of fields. Failed checks, partial reports and diagnostics stay private. Results are client measurements. Cross-checks validate the submitted updates, not the hardware claims.
5. The public file is replaced atomically. Exact duplicates are skipped. A failed write is retried while the registration is retained. The receipt confirms the choice, not publication. Logs distinguish published, withheld and deferred results. Keep receipt data and internal identifiers private.

To remove a published row, stop the CPU worker, back up the file, remove the row and restart the worker. Completed decisions are not replayed. Public downloads may still exist. The summaries have no automatic expiry. The server removes the upload and temporary choice after the registration expires.
