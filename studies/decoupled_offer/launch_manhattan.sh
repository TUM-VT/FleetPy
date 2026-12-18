#!/usr/bin/env bash
# Run from any directory on the Ubuntu host. Reattach instead of starting duplicates.
set -euo pipefail

study=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$study/../.." && pwd)
python=${FLEETPY_PYTHON:-/home/dch/miniconda3/envs/fleetpy/bin/python}
ml=${ML_ROOT:-"$root/../dev_chenhao_ml"}
workers=${WORKERS:-12}
session=stage255
mode=full
case "${1:-}" in
    --smoke) mode=smoke; session=stage255-smoke ;;
    --stress) mode=stress; session=stage255-stress ;;
    --check) mode=check; session=stage255-check ;;
    "") ;;
    *) echo "Usage: bash launch_manhattan.sh [--check | --smoke | --stress]" >&2; exit 64 ;;
esac
[[ $# -le 1 && "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid arguments or WORKERS" >&2; exit 64; }
command -v tmux >/dev/null || { echo "Ubuntu 需要安装 tmux。" >&2; exit 1; }
[[ -x "$python" && -d "$ml/data" ]] || { echo "请核对 FLEETPY_PYTHON 和 ML_ROOT 路径。" >&2; exit 1; }

attach() {
    if [[ -n "${TMUX:-}" ]]; then
        tmux switch-client -t "=$session"
    elif [[ -t 0 && -t 1 ]]; then
        exec tmux -u attach-session -t "=$session"
    else
        printf 'tmux attach -t %s\n' "$session"
    fi
}
if tmux has-session -t "=$session" 2>/dev/null; then
    if [[ $(tmux display-message -p -t "=$session:" '#{pane_dead}') == 0 ]]; then
        attach
        exit 0
    fi
    # Keep a finished dashboard accessible without overwriting its run.
    tmux rename-session -t "=$session" "${session}-done-$(date +%Y%m%d-%H%M%S)-$$"
fi

runs="$study/results/stage255"
mkdir -p "$runs"
run="$runs/$(date +%Y%m%d-%H%M%S)-${mode}-$$"
if [[ -n "${REUSE_FROM:-}" ]]; then
    [[ -f "$REUSE_FROM/inputs.json" && -f "$REUSE_FROM/manifest.json" ]] || { echo "Invalid REUSE_FROM" >&2; exit 64; }
    set -- "$@" --reuse-from "$(cd "$REUSE_FROM" && pwd)"
fi
printf -v cmd '%q ' "$python" -B -u "$study/run_manhattan.py" --ml-root "$ml" --workers "$workers" --output "$run" "$@"
# Set pane persistence from inside the new session, before Python can finish.
cmd='tmux set-window-option -t "$TMUX_PANE" remain-on-exit on; export LANG=C.UTF-8 LC_ALL=C.UTF-8; exec '"$cmd"
tmux -u new-session -d -s "$session" -c "$root" "$cmd"
printf '%s\n' "$run" > "$runs/${mode}-latest.txt"
printf '本次结果保存在 %s\n' "$run"
attach
