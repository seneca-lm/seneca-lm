#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi
echo "Starting SENECA Node Web UI ($PY) ..."
exec "$PY" -m seneca.client.cli ui "$@"
