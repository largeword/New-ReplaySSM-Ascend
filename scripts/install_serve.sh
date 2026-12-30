#!/usr/bin/env bash
set -euo pipefail
cd -- "${BASH_SOURCE[0]%/*}/.."
export PYTHONUNBUFFERED=1
if [[ -n "${REPLAYSSM_PYTHON:-}" ]]; then
    exec uv run --no-sync -- "$REPLAYSSM_PYTHON" -m replayssm_ascend.serve "$@"
fi
exec uv run --no-sync python -m replayssm_ascend.serve "$@"
