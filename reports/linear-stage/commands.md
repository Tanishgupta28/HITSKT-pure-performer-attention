# HiTSKT with Causal Linear Attention — execution record

19 December 2026. Base a08f959b6dfbf53bac7a17c262e89f82c2c3cbb4 plus the supplied scripts and epoch-loop patch. All commands run from the repository root in Bash. These commands identify existing runs. Choose a fresh W for an intentional replication. Running the Optuna command again adds a trial. Never point training at a historical directory.

## Environment and replay

```bash
export R=/workspace/hitskt-recovery PYTHONPATH="$PWD" PYTHONHASHSEED=42
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PATH=$R/env/bin:$PATH W=$R/cla-stage
mkdir "$W"
python -m scripts.replay_linear junyi "$R" "$W/replay-junyi"
PYTORCH_ALLOC_CONF=expandable_segments:True python -m scripts.replay_linear ednet_kt1 "$R" "$W/replay-ednet_kt1"
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m scripts.replay_linear junyi "$R" "$W/junyi-diagnostic" --historical-loader
```

Both Junyi commands preserve the measured result before exiting nonzero for the all-metric discrepancy. Inspect the JSON and split checks separately. The primary replays use no workers and add target IDs for coverage checks. The diagnostic uses the historical loader, eight workers and a hook counting probabilities close to 0.5. The helper at $R/verify_store.py checks all splits before replay. The commands above show the numerical invocations without shell log redirections. During each GPU command group, bash "$W/monitor.sh" appended UTC time, free workspace bytes and device usage in MiB to resources.log every 20 seconds. The monitor stopped at group exit. No GPU commands ran concurrently.

## Training, pilots and study

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
CUDA_VISIBLE_DEVICES='' python -m scripts.pilot_linear "$R/assist2012/session_store" "$W/batches.json"
python -m scripts.pilot_linear "$R/assist2012/session_store" "$W/batches.json" --execute > "$W/smoke.jsonl"
for w in 32 64 128; do
  python -u -m scripts.tune_linear assist2012 "$W/assist2012-width-$w" --width "$w" --pilot-epochs 1 > "$W/pilot-$w.log" 2>&1
  cp "$W/assist2012-width-$w/result.json" "$W/pilot-$w.json"
done
```

After reviewing all three pilot logs and checking both links to each checkpoint, continue the identical model, optimizer, RNGs, next epoch and patience.

```bash
for w in 32 64 128; do
  python -u -m scripts.tune_linear assist2012 "$W/assist2012-width-$w" --width "$w" --resume > "$W/full-$w.log" 2>&1
done
for i in 1 2 3; do
  python -u -m scripts.tune_linear assist2012 "$W/optuna-assist2012" --pilot-epochs 2 --trials 1 --reference > "$W/optuna-$i.log" 2>&1
done
python -m scripts.summarize_linear "$W" reports/linear-stage/results
```

## Interface and recovery

The positional dataset is assist2012, junyi or ednet_kt1. Each experiment uses a fresh output directory. For individual trials use --width, --learning-rate, --dropout, --maximum-batch-size, --workers and --seed. Unspecified settings use the historical configuration. An explicit --pilot-epochs limits the run. Without that argument, the original dataset ceiling and stopping rule apply. Use --resume with identical settings to restart an interrupted individual trial at its last saved epoch. Preserve the pilot limit when restarting a pilot. Omitting it promotes a pilot to a full run. Terminal runs reject changes.

For Optuna, --trials N adds N attempts to the SQLite study in the specified directory. Keep datasets, pilots and full studies in separate directories. The study name is the dataset. The saved study contract checks data metadata, configuration, grid and budget. The --reference option imports both validation histories at matching horizons into a new study. Search trials share seed 42 by default. The proposal RNG uses the seed plus the prior trial count at process start. Reproduce the same invocation boundaries for the same suggestion sequence. The sequential TPE sampler starts with three observations and four candidate draws. Median pruning starts after one complete observation at epoch one. Duplicate completed configurations are pruned without training. A stale RUNNING trial is marked failed and requeued with its recorded configuration and checkpoint when its parameters were fully recorded. Failed configurations and exceptions remain visible. Resume an OOM only after investigating resources. The framework never reduces the batch or width automatically.
