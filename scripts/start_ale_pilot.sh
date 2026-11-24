#!/usr/bin/env bash
# Queue one small pool in a detached session on this node.
set -eu
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 ALE_RUN DMC_RUN PUBLIC_DQN [GPU ...]" >&2
    exit 2
fi
mkdir -p "$1"
root=$(cd "$1" && pwd)
dmc=$(cd "$2" && pwd)
weights=$(realpath "$3")
shift 3
code=$(cd "$(dirname "$0")/.." && pwd)
python_bin=${PL_PYTHON:-/share/songyf/RL_Learnware/.kmepoa_envs/e01_matrix_py312/bin/python}
deps=$(dirname "$weights")/deps
session=pl-ale-smallpool
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "$session already running"
    exit 0
fi
args=(--root "$root" --dmc "$dmc" --reference "$weights")
if [ "$#" -gt 0 ]; then args+=(--gpus "$@"); fi
printf -v cmd '%q ' env PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$code/src:$deps" \
    "$python_bin" -u "$code/scripts/ale_campaign.py" "${args[@]}"
printf -v log '%q' "$root/campaign.log"
tmux new-session -d -s "$session" -c "$root" "exec $cmd >> $log 2>&1"
echo "$session $root"
