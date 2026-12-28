set -euo pipefail
export R=/workspace/hitskt-recovery PYTHONPATH=$PWD
export PATH=$R/env/bin:$PATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=42
run="$R/assist2012-reproduction"
store="$R/assist2012/session_store"
test ! -e "$run"
grep -qx PASS "$R/assist2012.smoke.log"
grep -qx PASS "$R/assist2012.verify.log"
python - <<'PY'
import torch,shutil,os
assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>35*2**30
assert shutil.disk_usage(os.environ['R']).free>15*2**30
PY
monitor_resources() {
  while true; do
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$(df -B1 /workspace | tail -1 |awk '{print $4}')" "$(nvidia-smi |grep -m1 'MiB /'|awk '{print $7}')"
    sleep 20
  done
}
monitor_resources >"$R/usage.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -u -m scripts.train_hitskt assist2012 "$store" "$run" --workers 2 >"$R/train.log" 2>&1
python -m scripts.evaluate_checkpoint "$run" "$store" --workers 2 --output "$run/independent_evaluation.json" >"$R/replay.log" 2>&1
sha256sum -c "$R/checkpoints.sha256"
sha256sum "$run/best_model.pt"
