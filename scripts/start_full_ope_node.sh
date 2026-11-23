#!/usr/bin/env bash
# One process per supplied CPU set, for example: start_full_ope_node.sh RUN 4,5 6,7
set -eu
root=$(cd "$1" && pwd)
shift
if [ "$#" -eq 0 ]; then
    echo "supply CPU sets for the workers" >&2
    exit 2
fi
py=${PL_PYTHON:-/share/songyf/RL_Learnware/.kmepoa_envs/e01_matrix_py312/bin/python}
host=$(hostname -s)
mkdir -p "$root/launch"
for cores in "$@"; do
    slot="$host-${cores//,/-}"
    session="fullope-$(basename "$root")-$slot"
    if tmux has-session -t "=$session" 2>/dev/null; then
        continue
    fi
    command=(nice -n 10 taskset -c "$cores" env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
             OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
             PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
             JAX_COMPILATION_CACHE_DIR="/tmp/songyf-full-ope-jax-cache"
             PYTHONPATH="$root/code/src" "$py" -u "$root/code/scripts/full_ope_campaign.py"
             --root "$root" worker --slot "$slot")
    printf -v cmd '%q ' "${command[@]}"
    printf -v log '%q' "$root/launch/$slot.log"
    tmux new-session -d -s "$session" -c "$root" "exec $cmd >>$log 2>&1"
    echo "$session cores=$cores"
done
