#!/usr/bin/env bash
# One tmux worker per requested physical GPU; each waits if its GPU is occupied.
set -eu
if [ "$#" -lt 2 ]; then echo "Usage: $0 RUN_ROOT GPU [GPU ...]" >&2; exit 2; fi
root=$(cd "$1" && pwd)
shift
code=$(cd "$(dirname "$0")/.." && pwd)
python_bin=${PL_PYTHON:-/share/songyf/RL_Learnware/.kmepoa_envs/e01_matrix_py312/bin/python}
host=$(hostname -s)
mkdir -p "$root/launch"
for gpu in "$@"; do
    case "$gpu" in [0-7]) ;; *) echo "Invalid physical GPU: $gpu" >&2; exit 2 ;; esac
    session="pldmc-$gpu"
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "$host $session already running"
        continue
    fi
    log="$root/launch/$host-$gpu.log"
    printf -v cmd '%q ' nice -n 5 env PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
        PYTHONPATH="$code/src" "$python_bin" -u "$code/scripts/dmc_campaign.py" --root "$root" worker --gpu "$gpu"
    printf -v dest '%q' "$log"
    tmux new-session -d -s "$session" -c "$root" "exec $cmd >> $dest 2>&1"
    echo "$host $session $log"
done
