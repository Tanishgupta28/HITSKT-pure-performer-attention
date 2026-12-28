# HiTSKT research release

The [current status](../../status.txt) and [trial ledger](../../optuna_trials.txt) include a dated archive. For progress use the first section of each file. Earlier plans and interim reports preserve the decisions and resource limits at the time.

## Evidence map

| Question | Source |
|---|---|
| How were the splits recovered? | [Recovery log](../HITSKT_RECOVERY_2026-12-16.md), [preprocessing commands](../HITSKT_OPTIMIZATION_PLAN_2026-12-16.md), [store verification](recovery/verify_store.py) |
| Which model ran? | [CLA implementation](../../ktbench/models/hitskt.py), [training loop](../../scripts/train_hitskt.py), [official softmax model and compatibility patch](../original-hitskt-assist2012/README.md) |
| What did the initial trials establish? | [ASSIST2012 reproduction](assist2012-reproduction), [pilot, replay and widths](../linear-stage/report.md), [controlled experiments](../linear-width/report.md), [tracker](../linear-width/tracker.csv) |
| Which trials count? | [Search plans](../linear-joint/plans), [study contracts](contracts), [trial and epoch histories](../linear-joint/final), [EdNet continuation](../linear-joint/ednet-extension) |
| What was tested? | [Locks and held-out records](../linear-joint/final), [comparison workbook](../../model_comparison.xlsx), [comparison notes](../../model_comparison.txt), [hyperparameters](../../hyperparameter_tables) |
| Where are the graphs? | [Initial studies](../linear-stage/results), [width and learning rate](../linear-width/results), [search and importance](../linear-joint/final), [historical benchmarks](../../report_graphs) |
| How are interruptions handled? | [Runner](../../scripts/tune_linear.py), [checkpoint manifest](checkpoints.csv), [recovery scripts](recovery), [official queue](../original-hitskt-assist2012/queue.sh) |

## Interpretation

The 26 December test lock covers 50 new attempts across three datasets, with 17 separate imports. The 20/20/10 attempts produced 18/12/4 completed fits and 2/8/6 prunes. The imported winners were ASSIST2012 LR 0.001, Junyi width 256 and the unchanged EdNet default. All use seed 42. Test ROC-AUC increased by 0.004577 and 0.000362 on ASSIST2012 and Junyi. EdNet reproduced the same checkpoint within tolerance. This comparison measures selection over earlier experiments. The controlled studies left EdNet width 64 and ASSIST2012 LR 0.00001 untested in isolation. EdNet width 256 exceeded GPU memory.

The extension adds ten validation-only EdNet attempts. At the 28 December snapshot #14 completed with ROC-AUC 0.7674172, #15 was pruned and #16 was running. This brings the EdNet counts to five complete, seven pruned and eight pending including the active trial. Neither #14 nor the initial new leader #12 (0.7677086) surpassed locked #0 (0.7681770). The [original ASSIST2012 baseline](../original-hitskt-assist2012) passed preflight and waits in a separate queue for EdNet to finish. There is no test score yet.

Initial full-fit fANOVA used completed new trials only. Dropout (45.6%) and learning rate (43.8%) led ASSIST2012. Learning rate led Junyi (61.6%). Four EdNet fits fell below the ten-fit threshold. Epoch-six importance includes later prunes and measures early performance. All importance estimates are exploratory. The [Junyi replay discrepancy](../linear-width/junyi-discrepancy.md) remains unresolved for threshold metrics.

## Rebuild reports without training

Run from the repository root. The original environment uses Python 3.12, Matplotlib and XlsxWriter. In another installation provide those packages directly. The original workbook writer was an isolated checkout pinned in the official run notes.

```bash
export R=/workspace/hitskt-recovery PYTHONPATH="$PWD" PYTHONHASHSEED=42
export W="$R/cla-joint-resumed" PATH="$R/env/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -B scripts/research_tables.py
python -B reports/original-hitskt-assist2012/comparison.py
```

The second command builds the pre-evaluation workbook. After the official test use the final publisher below. On the recovery host use `python -B scripts/research_tables.py --verify-live "$W"` in place of the offline renderer to check all three SQLite studies in read-only transactions. It checks integrity, direction, plans, trial states, parameters and completed objective values against the exports. If a trial transitions during verification, allow the reporter to update the exports before refreshing the snapshot.

## Reproduce in a separate research workspace

These commands describe historical runs. Use fresh private output directories and authorised inputs. Training commands consume GPU time. Keep them separate from any active queue. The [original environment record](../HITSKT_RECOVERY_2026-12-16.md) includes the CUDA, PyTorch and Optuna versions.

```bash
# R must point to the separate location containing the private source files.
python scripts/preprocess_assist2012.py "$R/assist.zip" "$R/assist2012"
python -m ktbench.data.flat junyi "$R/Junyi.csv" "$R/junyi"
python -m ktbench.data.ednet --kt1-zip "$R/EdNet-KT1.zip" --contents-zip "$R/EdNet-Contents.zip" --output-dir "$R/ednet_kt1"
for d in junyi ednet_kt1; do
  python scripts/build_session_store.py "$R/$d" "$R/$d/session_store"
done
for d in assist2012 junyi ednet_kt1; do
  python reports/research-release/recovery/verify_store.py "$d" || exit 1
done
python -u -m scripts.train_hitskt assist2012 "$R/assist2012/session_store" "$R/assist2012-reproduction" --workers 2
```

Follow the [width pilot](../linear-stage/commands.md) and [controlled experiment](../linear-width/commands.md) recipes before importing any reference. The plans contain absolute paths. Reconstruct the same layout or adjust paths in private copies. Use the final joint plans, since the earlier pilot used a separate sampler and horizon. The following is one invocation for an independent study after the reference files exist.

```bash
d=assist2012
python -u -m scripts.tune_linear "$d" "$R/replication/$d" --root "$R" --study-plan "reports/linear-joint/plans/$d.json" --trials 1
```

The proposals depend on process boundaries. Each invocation uses seed 42 plus the prior record count. Use one invocation per attempt and retain imported histories. The joint runner uses training and validation exclusively. Historical snapshots under `interim/` and `resumed/` predate the final lock. Keep the EdNet extension separate from held-out selection. The official adapter uses the pinned upstream commit and [documented launch settings](../original-hitskt-assist2012/launch.sh). Apply its main.patch and copy assist2012_adapter.py into a separate checkout before using that entry point.

## Recovery and publication

The active databases live under `$W/<dataset>/study.db`. The earlier `cla-joint` tree retains a stale RUNNING record after a filesystem lock incident. The recovery used an isolated copy and restored EdNet #5 under #6 with the same resume ID. This fit completed at epoch six. A saved last.pt includes Adam, random states, history and stopping state. Preserve the database, run directory, original parameters and invocation boundaries together. Never point two workers at one study. The scripts in recovery/ record the original paths. The initial supervisor and continuation have finished.

Read logs with `tail -F "$W/ednet-extension/queue.log" "$W/ednet-extension/train.log" "$R/original-assist2012/queue.log"`. For a deliberately paused extension, confirm PAUSED and the absence of a worker before using `bash scripts/ednet_extension.sh resume`. After FINISHED the official queue checks terminal counts and obtains both locks itself. Leave the worker and the official queue in place.

After the official job produces final_results.json, its publisher verifies the checkpoint digest, best epoch, targets and ordered test coverage before writing the new comparison, learning curves and status.

```bash
python -B reports/original-hitskt-assist2012/publish.py
python -B scripts/research_tables.py --verify-live "$W"
nice -n 15 python -B scripts/checkpoint_manifest.py
```

Review the final reports and update the dated summaries before the follow-up commit on `research/optuna-optimization`. Exclude private sources, per-student records, stores, environment files, temporary listings, SQLite databases and weights. The manifest lists the stable regular checkpoint files in the recovery root at export time with paths, byte sizes and SHA-256. It omits symlink aliases and active writes. Tracked historical weights remain in the base commit. The lock files carry the selected checkpoint hashes, including the tracked EdNet default.

## Local follow-up

The one-time [publication script](../../scripts/research_followup.py) watches the two existing queue completion markers on the recovery host. It runs no training commands. It checks the branch, expected commit, origin, staging area, counts, checkpoint lock and test coverage before publishing only the listed reports. It makes one ordinary Git push attempt to the research branch. The local commit is retained if authentication fails. Check `/workspace/hitskt-recovery/original-assist2012/publication.log` before any manual follow-up. This local process requires the workspace to remain available and the branch to stay at the reviewed commit. It does not survive a host restart.

To check the markers without changing anything, run `python -B scripts/research_followup.py`. The steps above document manual recovery if the watcher stops. A changed branch, unexpected edits or a failed verification require review. Do not start a second watcher while one is running.
