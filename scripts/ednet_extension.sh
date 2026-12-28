#!/bin/bash
# Run from the project root. Only the original EdNet study is extended.
set -euo pipefail
export R=/workspace/hitskt-recovery W=/workspace/hitskt-recovery/cla-joint-resumed
export E=$W/ednet-extension D=$W/ednet_kt1
export PATH="$R/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True

export HITSKT_PAUSE_FILE="$E/PAUSE"
case "${1:-status}" in
    status)
        python -B -m scripts.ednet_report
        tail -5 "$E/queue.log"
        tail -1 "$E/resources.log"
        head -17 status.txt
        exit ;;
    stop)
        touch "$HITSKT_PAUSE_FILE"
        echo 'Pause requested. Wait for PAUSED in the queue log before resuming.'
        exit ;;
    watch)
        last=""
        while ! flock -n "$W/queue.lock" true; do
            current=$(stat -c '%y' "$D/study.db")
            if [[ $last != "$current" ]]; then
                python -B -m scripts.ednet_report && last="$current"
            fi
            sleep 60
        done
        exit ;;
    resume)
        if [[ -e reports/linear-joint/ednet-extension/importance.json ]]; then
            echo "Extension finished. No further training needed."
            exit 0
        fi
        nohup setsid bash scripts/ednet_extension.sh worker </dev/null >>"$E/queue.log" 2>&1 &
        echo "Start requested, see $E/queue.log"
        exit ;;
    worker) ;;
    *) echo "Usage: bash $0 {status|stop|resume}" >&2; exit 2 ;;
esac
exec 9>>"$W/queue.lock"
flock -n 9 || { echo 'Queue already locked'; exit 1; }
rm -f "$HITSKT_PAUSE_FILE"
bash "$R/cla-stage/monitor.sh" >>"$E/resources.log" & monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
echo "$(date -u +%FT%TZ) extension worker $$"
bash scripts/ednet_extension.sh watch 9>&- >>"$E/progress.log" 2>&1 &
while true; do
    n=$(python -B - <<'PY'
import json,os,pathlib
runs=[json.loads(p.read_text()) for p in pathlib.Path(os.environ['D']).glob('*/result.json') if int(p.parent.name)>=14]
print(sum(x['status'] in ('COMPLETE','PRUNED','OOM') for x in runs))
PY
)
    if (( n >= 10 )); then
        python -B -m scripts.ednet_report --final
        echo "$(date -u +%FT%TZ) FINISHED"
        break
    fi
    if [[ -e $HITSKT_PAUSE_FILE ]]; then
        python -B -m scripts.ednet_report
        echo "$(date -u +%FT%TZ) PAUSED"
        break
    fi
    if (( $(df -B1 /workspace | awk 'END{print $4}') < 13958643712 )); then
        echo "Low storage. Resume when 13 GiB free."
        exit 1
    fi
    echo "$(date -u +%FT%TZ) EdNet attempt $((11+n))/20"
    rc=0
    python -u -m scripts.tune_linear ednet_kt1 "$D" --root "$W/data" --study-plan reports/linear-joint/plans/ednet_kt1.json --trials 1 >>"$E/train.log" 2>&1 || rc=$?
    python -B -m scripts.ednet_report
    if [[ -e $HITSKT_PAUSE_FILE ]]; then
        echo "$(date -u +%FT%TZ) PAUSED"
        break
    fi
    if ((rc)); then echo "Training exited $rc, inspect train.log"; exit "$rc"; fi
done
