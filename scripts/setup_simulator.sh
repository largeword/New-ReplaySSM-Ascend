#!/usr/bin/env bash
# Use a separate Python 3.12 interpreter with development headers for Triton.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-sim"
if [[ ! -x .venv-sim/bin/python ]]; then
    if [[ -n "${SIM_PYTHON:-}" ]]; then
        uv venv --python "$SIM_PYTHON" .venv-sim
    else
        uv venv --managed-python --python 3.12 .venv-sim
    fi
fi
headers=$(uv run --project "$PWD" --no-sync python -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ -n "${SIM_PYTHON_INCLUDE:-}" ]]; then
    test -r "$SIM_PYTHON_INCLUDE/Python.h" || { echo "Missing Python.h in $SIM_PYTHON_INCLUDE" >&2; exit 2; }
    ln -sfn "$(realpath "$SIM_PYTHON_INCLUDE")" .venv-sim/include-cpython
fi
if [[ ! -r "$headers/Python.h" && ! -r .venv-sim/include-cpython/Python.h ]]; then
    echo "Missing $headers/Python.h. Set SIM_PYTHON_INCLUDE to a CPython 3.12 include directory." >&2
    exit 2
fi
uv pip install --python .venv-sim/bin/python --torch-backend cpu -r requirements-simulator.txt
uv pip check --python .venv-sim/bin/python
