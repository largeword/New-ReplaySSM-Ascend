#!/usr/bin/env bash
# Distribute the longer rank-local checks first. Each child uses its own CANN cache.
set -euo pipefail
cd "$(dirname "$0")/.."
cases=(dense7-tp2 dense3-tp2 dense7 moe7 dense3 moe3 smoke)
cpus=$(nproc)
jobs=$((cpus / 16))
if ((jobs < 1)); then jobs=1; fi
if ((jobs > ${#cases[@]})); then jobs=${#cases[@]}; fi
jobs=${SIM_JOBS:-$jobs}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ || "$jobs" -gt ${#cases[@]} || $# -ne 0 ]]; then
    echo "Usage: SIM_JOBS=1..${#cases[@]} scripts/test_simulator_matrix.sh" >&2
    exit 2
fi

# Bound nested builds per case while keeping all available CPUs eligible.
parallel=$(((cpus + jobs - 1) / jobs))
export MAX_JOBS=${MAX_JOBS:-$parallel} CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$parallel}
mkdir -p artifacts/simulator
matrix=$(mktemp -d "$PWD/artifacts/simulator/matrix.XXXXXXXX")
printf 'CANN matrix (%s CPUs, %s workers): %s\n' "$cpus" "$jobs" "$matrix"
pids=()
for ((worker=0; worker<jobs; worker++)); do
    (
        failed=0
        for ((i=worker; i<${#cases[@]}; i+=jobs)); do
            name=${cases[i]}
            rc=0
            bash scripts/test_simulator.sh --soc Ascend910_9391 --case "$name" >"$matrix/$name.log" 2>&1 || rc=$?
            printf '%s\n' "$rc" >"$matrix/$name.status"
            if ((rc != 0)); then failed=1; fi
            printf '%s exit %s (%s/%s.log)\n' "$name" "$rc" "$matrix" "$name"
        done
        exit "$failed"
    ) &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}"; do
    wait "$pid" || result=1
done
exit "$result"
