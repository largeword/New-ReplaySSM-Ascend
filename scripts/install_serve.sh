#!/usr/bin/env bash
set -euo pipefail
if [[ ${BASH_SOURCE[0]} == */* ]]; then
    cd -- "${BASH_SOURCE[0]%/*}"
fi
cd ..
# Use the interpreter from the active Ascend runtime, including its worker plugins.
python_bin=${REPLAYSSM_PYTHON:-}
if [[ -z "$python_bin" ]]; then
    python_bin=$(command -v python3 || command -v python) || {
        echo "No Python found. Set REPLAYSSM_PYTHON to the Ascend Python interpreter." >&2
        exit 127
    }
fi
exec "$python_bin" -u -m replayssm_ascend.serve "$@"
