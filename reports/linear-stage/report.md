# HiTSKT with Causal Linear Attention
## Results and progress, 19 December 2026

**Keep width 256 as the ASSIST2012 validation reference.** Among the three smaller widths, 128 was closest, losing 0.001726 ROC-AUC (0.173 percentage points) while using 49.7% of the reference parameters. Width 128 is a candidate for resource-constrained comparisons. This is a single-seed result. No new test evaluation was performed on any tuned model.

### ASSIST2012 controlled width experiment

| Width | Parameters | Best / stopped | Best validation ROC-AUC | BCE at best AUC | Peak allocated GiB | Hours |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 10,394,241 | 80 / 85 | 0.751652 | 0.539602 | 1.45 | 2.22 |
| 64 | 20,813,057 | 52 / 57 | 0.753047 | 0.537693 | 1.82 | 1.55 |
| 128 | 41,748,993 | 38 / 43 | 0.754481 | 0.537368 | 2.99 | 1.50 |
| 256, reused reproduction | 84,014,081 | 23 / 28 | 0.756207 | 0.533101 | 9.37 | 1.90 |

The original architecture shares embedding width with hidden width. Holding four heads fixed changes the per-head dimension from 8 to 64. FF width stayed at 2,048. This experiment measures the joint effect of that existing width parameter. Other fixed settings include seed 42, two workers, one layer per stage, Adam 0.00005, no weight decay, dropout 0.10, training cap 64, token budget 32,768, buckets of 512, history of 15 sessions, FP32, masked BCE and the original strict timestamp view. Each new epoch scored 3,353,476 training and 918,746 validation targets. All three trials stopped at five consecutive non-improvements with strict validation AUC improvement and ceiling 100. The best and last checkpoints were loaded and checked against their CSV epochs and AUCs.

New times include training, validation and state checks, excluding checkpoint serialization. The older baseline total includes final evaluation and I/O. PyTorch peak allocated measures active GPU tensors. Peak reserved also includes cached space. The new runs used expandable allocator segments after the first replay showed allocation retries. Baseline reserved memory used the prior allocator configuration. Avoid attributing differences in reserved memory entirely to width. The smallest model needed 85 epochs and took longest even with faster epochs.

### Independent baseline CUDA replay

| Dataset | Verified targets | Historical ROC-AUC | CUDA ROC-AUC | Absolute AUC error | All metrics within 1e-6 |
|---|---:|---:|---:|---:|---|
| Junyi | 2,456,402 | 0.7978262055 | 0.7978262103 | 4.74e-9 | **Fail** |
| EdNet-KT1 | 13,429,870 | 0.7693648364 | 0.7693648544 | 1.80e-8 | **Pass** |

Both replay processes verified the original SHA-256 before and after, all eleven files per session store and ordered train, validation and test IDs. The instrumented loader checked exact ID coverage and labels after length bucketing. It compared sorted predictions' IDs with split membership, allowing the original sampler's order. EdNet's largest absolute metric error was 5.44e-7 (recall). The all-metric tolerance remains 1e-6. ASSIST2012 recovery and test replay were left untouched.

Junyi's accuracy, precision, recall and F1 increased by 4.4781e-6, 1.8703e-6, 5.3933e-6 and 3.4400e-6 respectively. BCE and MSE changed by less than 2e-9. The inferred historical TP/FP/TN/FN counts from the previous root-cause report were 1,471,061 / 402,794 / 384,875 / 197,672. CUDA yielded 1,471,070 / 402,792 / 384,877 / 197,663. That gives a net 11 additional correct predictions, without identifying individual flips. A second run with the original eight-worker loader, no event-ID instrumentation and expandable segments reproduced every new metric exactly. There were 2, 41 and 446 current scores within 1e-6, 1e-5 and 1e-4 of 0.5 respectively. This is consistent with threshold sensitivity. The original event-level score vector was unavailable, so the mechanism remains unresolved. If it becomes available, align by event ID and compare near-threshold logits and numerical backend settings before any exact-reproduction claim. Preserve both results.

### Pilot measurements and experimental controls

The pilot sampled a maximum-count batch and a highest padded-token-cost batch from the actual first epoch for each cap. All seven forward/backward and Adam checks passed. The planning sampler gave 14,058 / 7,112 / 3,914 / 2,824 batches for caps 16 / 32 / 64 / 128 respectively, averaging 16.0 / 31.6 / 57.3 / 79.5 examples. These are feasibility checks only. The grid retains the four proposed widths, all proposed dropout, LR and cap settings, plus 0.00008 for EdNet. All widths divide evenly among the original heads. Future EdNet width 256 still requires its own worst-case test because the attention prefix scales quadratically with head width.

| Width | First epoch seconds | Projected hours at 28 epochs | Actual mean seconds per epoch |
|---:|---:|---:|---:|
| 32 | 90.8 | 0.71 | 93.9 |
| 64 | 97.3 | 0.76 | 97.9 |
| 128 | 122.8 | 0.96 | 125.7 |

These are timing pilots only. Epoch one was continued from the exact checkpoint for each full run. No pilot metric was used as a final result. The earlier 28-epoch assumption underestimated convergence time for every smaller width.

The validation-only runner uses the production epoch loop, sampler, optimizer, masked loss, dataset classes, model and early stopping. Only optional seed and training-cap arguments were added to the common loop. The tuning process constructs train and validation views exclusively. Its validation cap stays at 64. The separate historical replay uses test data solely for verification. The new runner saves resumable training state atomically and hard-links best and last when identical. It records GPU peaks, duration, configuration, command, per-epoch metrics, error details and status. Interrupted trials restore the RNGs, optimizer and patience from epoch history. Output directories reject accidental reuse. GPU jobs ran sequentially. A recovered allocator warning during the first Junyi evaluation required no changes to hyperparameters.

### Optuna pilot and test results

A separate persistent ASSIST2012 SQLite study imported the first two validation epochs for the existing default and zero-dropout controls. Three sequential CLI invocations created, reopened and continued the study. No test set was scored. Both new trials used width 64, LR 0.0005 and training cap 32.

| Trial | Dropout | Epoch 1 validation AUC | Epoch 2 validation AUC | Outcome |
|---:|---:|---:|---:|---|
| 0 | 0.10 | 0.708903 | 0.716099 | Imported reference at width 256, LR 0.00005 and cap 64 |
| 1 | 0.00 | 0.709953 | 0.717288 | Imported control at the same reference settings |
| 2 | 0.10 | 0.720430 | 0.736259 | Pilot complete |
| 3 | 0.10 | — | — | Duplicate of trial 2, skipped before training |
| 4 | 0.20 | 0.719742 | 0.735631 | Pilot complete |

The sampler used TPE after three startup observations. Both distinct proposals cleared the median checks. Duplicate suppression produced the only PRUNED state on GPU. An automated test exercised median-based pruning separately. A two-epoch lead does not establish a winner at convergence. The original LR and batch cap must stay fixed for other one-factor comparisons. The measured cap-32 pilot averaged about 145 seconds per epoch at width 64 versus 98 seconds at cap 64 in the full experiment. LR also differed, so this is a scheduling observation. Before any larger study, review a longer pruning warmup given the slow convergence observed at width 32.

The final CPU suite passed 154 tests. One unrelated ASSIST2009 CUDA-only case was skipped. There were 24 existing multiprocessing fork warnings. New tests covered holdout exclusion, resume equivalence, configuration guards, stopping, OOM status, reference import for all three datasets, pruning, SQLite restart and interrupted-trial continuation. GPU feasibility runs, actual epoch restarts, replay and checkpoint loading passed their operational checks. The Junyi numerical gate remains failed as detailed above.

### Budget revision and remaining work

The following are scenarios, not an allocation or a launch. The three new full runs consumed 5.27 GPU-hours of measured epoch time including their pilots. The two primary replays and Junyi diagnostic together used another 0.21 hours of measured inference time. Accounting excludes environment startup, most persistence costs and idle intervals.

- **Original scope recalculated.** Equal-weight mean ASSIST2012 seconds per epoch across widths is 141, including the baseline's historical total divided by epochs. Junyi and EdNet historical rates are 381 and 2,383 seconds. Mean completed durations are 1.79, 3.91 and 23.17 hours respectively. The initial scenario of eight five-epoch screens, twelve five-epoch joint trials and two continuations per dataset now estimates 130.4 GPU-hours, compared with 135 before. This is a like-for-like scenario from scratch, not a remaining balance.
- **Remaining expanded grid.** After using the width results, existing controls and unique non-default settings, 12, 15 and 16 one-factor candidates remain for ASSIST2012, Junyi and EdNet. At five epochs and baseline rates this is about 65 GPU-hours for screening alone. Allowing twelve new five-epoch joint candidates per dataset and two continuations gives approximately 163 additional GPU-hours. Formula per dataset is (5 × remaining one-factor count × reference epoch hours) + (50 × mean epoch hours) + (2 × mean completed duration). The 50 represents 60 joint epochs less ten already spent on the promoted pair. The actual duration can change substantially with batch cap, convergence, pruning and infeasibility. EdNet accounts for about 132 hours. Recheck after a small batch-cap timing comparison. Full individual curves to convergence for every setting would require a separate budget.
- **Stability.** Four more reference seeds alone cost approximately 116 GPU-hours at prior durations. Training four more selected seeds on all three could roughly double that if each winner differs. Collapse duplicate settings. Retention, evaluation and recovery time are additional. Neither study was started.
- **Storage.** The stage started with about 19 GiB available. Its files occupy 2.2 GiB and about 19 GiB remained at the final check as other workspace usage changed. Width 32, 64 and 128 best-plus-last checkpoint pairs occupy about 0.23, 0.47 and 0.93 GiB respectively. A reference-size ASSIST2012 pair needs roughly 1.88 GiB with another 0.94 GiB transiently during saving. Twelve additional full reference-size pairs could exceed 22 GiB before joint trials or other datasets. Do not schedule this grid without additional space or private archival. Free space and CUDA usage were sampled every 20 seconds. Monitor data cannot bound instantaneous peaks. Historical files and other workspace users' data were left in place.

### How to read the outputs

The full-run tables contain three new widths, three reused references and three comparable zero-dropout runs. Missing historical GPU measurements and unavailable historical ablation weight paths remain blank. The widths, dropout, learning-rate and batch-cap plots show only like-for-like completed runs. Learning-rate and batch plots have one point per dataset because those sweeps have not been run. The full curves include training and validation only. The two-epoch Optuna results and first-epoch timing pilots are separate from all full comparisons.

See [execution commands](commands.md), [retention and stability methods](methodology.md), [full results](results/full.csv) and [replay comparisons](results/replays.csv). The shared workspace stores the raw logs, SQLite study and private checkpoints under /workspace/hitskt-recovery/cla-stage. Do not publish the checkpoint directory or input data.
