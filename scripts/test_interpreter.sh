#!/usr/bin/env bash
# Triton selects its interpreter when the kernel module is imported. Start fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
export TRITON_INTERPRET=1
export OMP_NUM_THREADS=1
exec uv run --locked python -m pytest -o junit_family=legacy -q tests/interpreter "$@"
