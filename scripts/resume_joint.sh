#!/bin/bash
# Run from project root. Only one supervisor may manage the continuation.
set -euo pipefail
export R=/workspace/hitskt-recovery W=/workspace/hitskt-recovery/cla-joint-resumed B=/workspace/hitskt-recovery/joint-before-resume-20261223
export PATH="$R/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True

exec 8>>"$W/supervisor.lock"
flock -n 8
exec >>"$W/supervisor.log" 2>&1
echo "$(date -u +%FT%TZ) supervisor started"
refresh_reports() {
    local previous='' current
    while [[ ! -e "$W/assist2012/locked.json" ]]; do
        current=$(stat -c '%y' "$W"/*/study.db "$W"/*/[0-9]*/result.json | sort | tail -1)
        if [[ $previous != "$current" ]]; then
            if python -B -m scripts.finish_joint; then previous="$current"; fi
        fi
        sleep 60
    done
}
refresh_reports & reporter=$!
monitor=''
cleanup() {
    kill "$reporter" 2>/dev/null || true
    if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
    echo "$(date -u +%FT%TZ) supervisor exited"
}
trap cleanup EXIT
# The initial training queue may already be running.
flock "$W/queue.lock" true
bash "$W/continue.sh" >>"$W/queue.log" 2>&1
bash "$R/cla-stage/monitor.sh" >>"$W/resources.log" & monitor=$!
python -u -m scripts.finish_joint --finish
