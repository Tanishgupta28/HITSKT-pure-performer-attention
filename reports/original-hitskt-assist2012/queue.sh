#!/bin/bash
set -euo pipefail
cd /workspace/Hitskt/HITSKT-pure-performer-attention
export R=/workspace/hitskt-recovery W=/workspace/hitskt-recovery/cla-joint-resumed
export O=$R/original-hitskt A=$R/original-assist2012 P=$PWD
export PATH="$R/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True

exec 8>>"$A/worker.lock"
flock -n 8 || exit 1
H=reports/original-hitskt-assist2012
echo "$(date -u +%FT%TZ) waiting for EdNet extension FINISHED and queue + linear locks"
while ! grep -q ' FINISHED$' "$W/ednet-extension/queue.log"; do sleep 30; done
exec 9>>"$W/queue.lock"
flock 9
exec 7>>"$W/data/linear.lock"
flock 7
python -B - <<'PY'
import json,pathlib
r=json.loads(pathlib.Path('reports/linear-joint/ednet-extension/additional.json').read_text())
assert not any(x['status'] in ('RUNNING','WAITING') for x in r)
assert sum(x['status'] in ('COMPLETE','PRUNED','OOM') for x in r)==10
PY
[[ ! -e "$H/final_results.json" ]]
(( $(df -B1 /workspace | awk 'END{print $4}') >= 12884901888 ))
cp status.txt "$A/after-ednet-status.txt"
echo "$(date -u +%FT%TZ) EdNet finished, launching original ASSIST2012"
bash "$A/launch.sh" >> "$A/train.log" 2>&1
echo "$(date -u +%FT%TZ) original HiTSKT evaluation complete"
