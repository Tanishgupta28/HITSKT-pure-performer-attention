#!/bin/bash
set -euo pipefail
export R=/workspace/hitskt-recovery PYTHONPATH=$PWD PYTHONHASHSEED=42 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH=$R/env/bin:$PATH W=$R/cla-width
exec 9>>"$W/queue.lock"
flock -n 9
bash "$R/cla-stage/monitor.sh" >> "$W/resources.log" & pid=$!
trap 'kill "$pid"' EXIT
for w in ${2:-32 64 256}; do
 d=$1
 out=$W/$d-width-$w
 probe=$W/probe-$d-$w.json
 if ! grep -q '"status": "PASS"' "$probe"; then echo "$d $w preflight excluded"; continue; fi
 extra=()
 if [[ -e $out/result.json ]]; then
   if grep -qE '"status": "(COMPLETE|OOM)"' "$out/result.json"; then continue; fi
   extra+=(--resume)
 fi
 if (( $(date +%s) - $(cat "$W/start") >= 108000 )); then echo "Budget reached"; break; fi
 if (( $(df -B1 /workspace | awk 'END{print $4}') < 12884901888 )); then echo "Storage reserve"; break; fi
 echo "$(date -u +%FT%TZ) $d $w"
 if ! python -u -m scripts.tune_linear "$d" "$out" --width "$w" "${extra[@]}" >>"$out.log" 2>&1; then
    tail -5 "$out.log"
    grep -q '"status": "OOM"' "$out/result.json" || exit 1
 fi
done
