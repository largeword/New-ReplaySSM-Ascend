#!/usr/bin/env bash
# Each invocation gets a clean code cache and CANN dump directory.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export UV_PROJECT_ENVIRONMENT="$root/.venv-sim"
python="$root/.venv-sim/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing .venv-sim. Run scripts/setup_simulator.sh first." >&2
    exit 2
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for path in "$HOME/Ascend/cann" /usr/local/Ascend/cann; do
        if [[ -r "$path/set_env.sh" ]]; then
            set +u
            source "$path/set_env.sh"
            set -u
            break
        fi
    done
fi
export SOC_VERSION=Ascend910_9391
sim="${ASCEND_HOME_PATH:?Source CANN set_env.sh first}/x86_64-linux/simulator/$SOC_VERSION/lib"
runtime="$sim/libruntime_cmodel.so"
if [[ ! -r "$runtime" || ! -r "$sim/config_stars.json" ]]; then
    echo "Missing CANN functional simulator in $sim" >&2
    exit 2
fi
if [[ -n "${LD_PRELOAD:-}" || "${TRITON_INTERPRET:-0}" != 0 ]]; then
    echo "Run without LD_PRELOAD or TRITON_INTERPRET" >&2
    exit 2
fi
mkdir -p "$root/artifacts/simulator"
work=$(mktemp -d "$root/artifacts/simulator/run.XXXXXXXX")
echo "CANN simulator artifacts: $work"
export ASCEND_RT_VISIBLE_DEVICES=0 CAMODEL_CONFIG_PATH="$sim" OMP_NUM_THREADS=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" LD_LIBRARY_PATH="$sim:${LD_LIBRARY_PATH:-}"
export TRITON_CACHE_DIR="$work/cache" CC="${SIM_CXX:-g++}"
export CPATH="$root/.venv-sim/include-cpython${CPATH:+:$CPATH}"
cd "$work"
ulimit -c 0
# Keep the simulator preload confined to this single process tree.
timeout -k 10s "${SIM_TIMEOUT:-900}" uv run --project "$root" --no-sync \
    env LD_PRELOAD="$runtime" python -u -m tools.simulator "$@" 2>&1 | tee run.log
test -s result.json
