#!/bin/bash
set -euo pipefail
export R=/workspace/hitskt-recovery PYTHONPATH=$PWD PYTHONHASHSEED=42 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH=$R/env/bin:$PATH W=$R/cla-width
exec 9>>"$W/queue.lock"
flock -n 9
bash "$R/cla-stage/monitor.sh" >> "$W/resources.log" & pid=$!
trap 'kill "$pid"' EXIT
for rate in "$@"; do
 out=$W/assist2012-lr-$rate
 extra=()
 if [[ -e $out/result.json ]]; then
   if grep -qE '"status": "(COMPLETE|OOM)"' "$out/result.json"; then continue; fi
   extra+=(--resume)
 fi
 if (( $(date +%s) - $(cat "$W/start") >= 108000 - 6800 )); then echo "Insufficient time for another baseline-length trial"; break; fi
 if (( $(df -B1 /workspace | awk 'END{print $4}') < 13958643712 )); then echo "Storage reserve"; break; fi
 echo "$(date -u +%FT%TZ) $rate"
 python -u -m scripts.tune_linear assist2012 "$out" --learning-rate "$rate" "${extra[@]}" >>"$out.log" 2>&1
done
