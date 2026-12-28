# Execution record for HiTSKT with Causal Linear Attention

From the repository root at a08f959 plus local changes. The bundle includes the full modified files. Python 3.12.3, existing recovery environment, NVIDIA H100 MIG 3g.40gb. Commands below document completed work. Do not relaunch completed runs. Use new output paths for deliberate replication.

```bash
export R=/workspace/hitskt-recovery PYTHONPATH=$PWD PYTHONHASHSEED=42
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH=$R/env/bin:$PATH W=$R/cla-width D=reports/linear-width
python "$W/storage.py"
python "$W/check_metrics.py"
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_linear_tuning.py
for d in junyi ednet_kt1; do
  for w in 256 64 32; do
    python -m scripts.width_probe "$d" "$w" "$R" "$W/probe-$d-$w.json"
  done
done
bash "$W/run.sh" junyi
bash "$W/run.sh" ednet_kt1 32
bash "$W/rates.sh" 0.0001 0.0005
bash "$W/rates.sh" 0.001 0.005
python -m scripts.width_results "$W" "$D/results"
CUDA_VISIBLE_DEVICES='' python "$W/verify.py"
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

The queue recorded its Unix start timestamp in $W/start before feasibility probes. The scripts in evidence/ assume the original recovery directory and working directory. The width script gained an optional width argument before the EdNet invocation. Training run directories contain the exact Python commands, configurations and epoch logs. The scripts record the 30-hour stage deadline, use file locks and monitor every 20 seconds. The monitor also ran during preflight. No numerical recovery by batch reduction occurred. Only the latest state is needed for resume. Existing COMPLETE directories reject direct training. For interrupted work use the original command and append --resume with the same output and parameters. First agree on any new time budget, without resetting the historical clock.

## Exact training invocations

```bash
python -u -m scripts.tune_linear assist2012 /workspace/hitskt-recovery/cla-width/assist2012-lr-0.0001 --learning-rate 0.0001
python -u -m scripts.tune_linear assist2012 /workspace/hitskt-recovery/cla-width/assist2012-lr-0.0005 --learning-rate 0.0005
python -u -m scripts.tune_linear assist2012 /workspace/hitskt-recovery/cla-width/assist2012-lr-0.001 --learning-rate 0.001
python -u -m scripts.tune_linear assist2012 /workspace/hitskt-recovery/cla-width/assist2012-lr-0.005 --learning-rate 0.005
python -u -m scripts.tune_linear ednet_kt1 /workspace/hitskt-recovery/cla-width/ednet_kt1-width-32 --width 32
python -u -m scripts.tune_linear junyi /workspace/hitskt-recovery/cla-width/junyi-width-256 --width 256
python -u -m scripts.tune_linear junyi /workspace/hitskt-recovery/cla-width/junyi-width-32 --width 32
python -u -m scripts.tune_linear junyi /workspace/hitskt-recovery/cla-width/junyi-width-64 --width 64
```

For future approved joint studies, use scripts.tune_linear with the dataset name, a new dataset-specific output directory, --study-plan reports/linear-width/optuna/DATASET.json and --trials N. This activates reference import automatically. The number of trials is additional attempts per invocation. Existing pilot databases are a different protocol. No full-study command was executed. The in-memory import check lives in evidence/verify.py.

Read-only verification of saved weights is available via `sha256sum -c reports/linear-width/weights.sha256` in the shared workspace. Rebuilding figures requires the previous linear-stage report and private metrics files. Select a new output directory for the generator. Storage and forecast CSVs are derived from the inventory and calculations documented in storage.md and report.md.
