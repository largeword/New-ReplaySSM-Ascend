#!/usr/bin/env bash
# Run both suites in separate interpreters. Triton picks its execution mode at import.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts
cores=$(nproc)
# Every pytest worker imports PyTorch. Leave room for the compiler and simulator.
memory_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if [[ -r /sys/fs/cgroup/memory.max && -r /sys/fs/cgroup/memory.current ]]; then
    read -r limit < /sys/fs/cgroup/memory.max
    read -r used < /sys/fs/cgroup/memory.current
    if [[ $limit =~ ^[0-9]+$ ]] && ((limit - used < memory_kib * 1024)); then
        memory_kib=$(((limit - used) / 1024))
    fi
fi
jobs=$((memory_kib / 1048576))
if ((jobs > cores)); then jobs=$cores; fi
if ((jobs < 1)); then jobs=1; fi
jobs=${TEST_JOBS:-$jobs}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "TEST_JOBS must be a positive integer" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAX_JOBS=${MAX_JOBS:-$cores} CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$cores}
uv run --locked python .harness/check_replay.py
if ((jobs == 1)); then
    bash scripts/test_unit.sh --junitxml=artifacts/unit.xml
    exec bash scripts/test_interpreter.sh --junitxml=artifacts/interpreter.xml
fi
interp=$((jobs / 2))
# Do not start more workers than independent test cases.
if ((interp > 50)); then interp=50; fi
unit=$((jobs - interp))
if ((unit > 84)); then unit=84; fi
echo "CPU workers: $unit unit, $interp interpreter"
bash scripts/test_unit.sh -n "$unit" --junitxml=artifacts/unit.xml >artifacts/unit.log 2>&1 &
unit_pid=$!
bash scripts/test_interpreter.sh -n "$interp" --junitxml=artifacts/interpreter.xml >artifacts/interpreter.log 2>&1 &
interp_pid=$!
status=0
wait "$unit_pid" || status=1
wait "$interp_pid" || status=1
cat artifacts/unit.log artifacts/interpreter.log
exit "$status"
