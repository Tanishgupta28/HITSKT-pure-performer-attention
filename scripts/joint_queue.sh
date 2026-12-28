#!/bin/bash
# HiTSKT with Causal Linear Attention. Run from repository root.
set -euo pipefail
export R=/workspace/hitskt-recovery PYTHONPATH=$PWD PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH=$R/env/bin:$PATH W=$R/cla-joint D=reports/linear-joint
exec 9>>"$W/queue.lock"
flock -n 9
bash "$R/cla-stage/monitor.sh" >> "$W/resources.log" & monitor=$!
trap 'kill "$monitor"' EXIT
for dataset in assist2012 junyi ednet_kt1; do
  dir="$W/$dataset"
  [[ ! -e "$dir/locked.json" ]] || continue
  mkdir -p "$dir"
  while true; do
    n=$(python - "$dir" <<'PY'
import sys,json
from pathlib import Path
runs=[json.loads(p.read_text()) for p in Path(sys.argv[1]).glob('*/result.json')]
print(sum(r['status'] in ('COMPLETE','PRUNED','OOM','FAILED') for r in runs))
PY
)
    if ((n >= $1)); then break; fi
    if (( $(df -B1 /workspace | awk 'END{print $4}') < 13958643712 )); then echo 'Low free storage'; exit 1; fi
    echo "$(date -u +%FT%TZ) $dataset attempt $((n+1))"
    python -u -m scripts.tune_linear "$dataset" "$dir" --study-plan "$D/plans/$dataset.json" --trials 1 >>"$dir/queue.log" 2>&1
  done
done
