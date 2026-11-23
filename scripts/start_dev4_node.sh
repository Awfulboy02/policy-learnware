#!/usr/bin/env bash
# Launch one slot. Ranks use the same CPU settings; only the judge uses a GPU.
set -eu
root=$(cd "$1" && pwd)
role=$2
slot=$3
cores=$4
gpu=${5:-}
host=$(hostname -s)
session="pldev4-$role-$slot"
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "$host $session already active"
    exit 0
fi
py=${PL_PYTHON:-/share/songyf/RL_Learnware/.kmepoa_envs/e01_matrix_py312/bin/python}
script="$root/code/scripts/dev4_pilot.py"
command=(worker "$role")
platform=cpu
case "$role" in
    judge)
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if [ "$used" -gt 128 ]; then
            echo "$host GPU $gpu already uses $used MiB, skipped"
            exit 1
        fi
        platform=cuda
        ;;
    rank) ;;
    finalize) command=(finalize) ;;
    *) echo "unknown role: $role" >&2; exit 2 ;;
esac
mkdir -p "$root/launch"
log="$root/launch/$host-$role-$slot.log"
printf -v run '%q ' nice -n 5 taskset -c "$cores" env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$platform" CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONPATH="$root/code/src" "$py" -u "$script" --root "$root" "${command[@]}"
printf -v dest '%q' "$log"
tmux new-session -d -s "$session" -c "$root" "exec $run >> $dest 2>&1"
echo "$host $session cores=$cores gpu=${gpu:-none} $log"
