#!/bin/bash
set -euo pipefail
export R=/workspace/hitskt-recovery W=/workspace/hitskt-recovery/cla-joint-resumed B=/workspace/hitskt-recovery/joint-before-resume-20261223
export PATH="$R/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True

exec 9>>"$W/queue.lock"
flock -n 9
bash "$R/cla-stage/monitor.sh" >>"$W/resources.log" & monitor=$!
trap 'kill "$monitor" || true' EXIT
dir="$W/ednet_kt1"
while true; do
 cmp "$R/cla-joint/ednet_kt1/study.db" "$B/ednet_kt1/study.db"
 cmp "$R/cla-joint/ednet_kt1/5/last.pt" "$B/ednet_kt1/5/last.pt"
 n=$(python - "$dir" <<'PY'
import json,sys,pathlib
runs=[json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('*/result.json')]
print(sum(r['status'] in ('COMPLETE','PRUNED','OOM','FAILED') for r in runs))
PY
)
 if ((n >= 10)); then break; fi
 [[ ! -f "$dir/locked.json" ]]
 (( $(df -B1 /workspace | awk 'END{print $4}') >= 13958643712 ))
 echo "$(date -u +%FT%TZ) ednet_kt1 attempt $((n+1))"
 python -u -m scripts.tune_linear ednet_kt1 "$dir" --root "$W/data" --study-plan reports/linear-joint/plans/ednet_kt1.json --trials 1 >> "$dir/queue.log" 2>&1
done
echo "$(date -u +%FT%TZ) initial target reached"
