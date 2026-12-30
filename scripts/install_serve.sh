#!/usr/bin/env bash
set -euo pipefail
if [[ ${BASH_SOURCE[0]} == */* ]]; then
    cd -- "${BASH_SOURCE[0]%/*}"
fi
cd ..
# Run from the checkout with the active Ascend interpreter. No install step.
python_bin=${REPLAYSSM_PYTHON:-}
if [[ -z "$python_bin" ]]; then
    python_bin=$(command -v python3 || command -v python) || {
        echo "No Python found. Set REPLAYSSM_PYTHON to the Ascend Python interpreter." >&2
        exit 127
    }
fi
exec "$python_bin" -u -m replayssm_ascend.serve --log-dir artifacts/logs "$@"
