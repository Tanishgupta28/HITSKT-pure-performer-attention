# HiTSKT with Causal Linear Attention
## Controlled experiments, 20–21 December 2026

**Eight new full trials finished in 28.45 measured training and validation hours.** The conservative elapsed interval from the first GPU probe through the final training job was 28.54 hours against the provisional 30-hour budget. No new test evaluation, Optuna optimisation, recovery or baseline reproduction ran. The remaining 1.46 hours could not reasonably cover another full trial.

### Embedding width and validation ROC-AUC

| Dataset | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| ASSIST2012, reused | 0.751652 | 0.753047 | 0.754481 | **0.756207** |
| Junyi | 0.799992 | 0.800780 | 0.800851 reference | **0.801096** |
| EdNet-KT1 | 0.765792 | Pending | **0.768177 reference** | GPU OOM |

[Combined comparison](results/width.png) · [Data](results/width.csv) · [ASSIST2012](results/assist2012-width.csv) · [Junyi](results/junyi-width.csv) · [EdNet-KT1](results/ednet_kt1-width.csv)

Width 256 leads Junyi by 0.000245 over width 128. Width 64 is 0.000071 below width 128 with approximately half its parameters. Width 256 required 7.05 hours versus 2.95 at width 64. Neither small difference establishes a reliable improvement across seeds. For EdNet the reference still leads among evaluated widths. Width 64 remains unranked.

All new trials used seed 42 and the production validation-only loop. Junyi and EdNet held two heads, FF width 1024, dropout 0.10, cap 64, eight workers and learning rates 0.00005 and 0.00008 respectively. Only the embedding and shared model width varied. This also changes per-head width. The original 15-session history, masks, causal attention, Adam, loss, chronological splits, 32,768-token budget and epoch limits were preserved. Original validation references were reused. Junyi's historical threshold-based test discrepancy remains unresolved, as detailed in [the diagnostic](junyi-discrepancy.md). It does not establish a problem with validation target alignment.

| New width trial | Best / completed epochs | BCE at best AUC | Peak allocated GiB | Time in hours |
|---|---:|---:|---:|---:|
| Junyi 32 | 48 / 50 | 0.489805 | 0.92 | 2.58 |
| Junyi 64 | 48 / 50 | 0.489231 | 1.64 | 2.95 |
| Junyi 256 | 19 / 24 | 0.488832 | 16.50 | 7.05 |
| EdNet-KT1 32 | 38 / 40 | 0.521192 | 1.42 | 11.70 |

**Feasibility.** The preflight sampled the largest padded single history and longest target in training and validation. For EdNet width 256, a compulsory training example alone occupied 82,410 history slots. A single key/value outer product needs 10,801,643,520 bytes. Backpropagation requested another 10.06 GiB with only 7.77 GiB free on the 39.38 GiB partition. The run was classified as failed at preflight with no score. A lower batch cap cannot split this singleton. No session was shortened, no precision was changed and no hyperparameter was silently adjusted. The sampled probes are feasibility checks, not complete model fits. [Probe results](results/feasibility.json)

### ASSIST2012 controlled learning rate

| Adam LR | Best validation AUC | BCE at best AUC | Best / completed | Hours | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| 0.00001 | Pending | — | — | — | — |
| 0.00005, reused | 0.756207 | 0.533101 | 23 / 28 | 1.90 | 9.37 |
| 0.0001 | 0.757443 | 0.530332 | 12 / 17 | 1.63 | 9.37 |
| 0.0005 | 0.759317 | 0.531562 | 7 / 12 | 1.08 | 9.37 |
| **0.001** | **0.760073** | **0.526233** | **4 / 9** | **0.60** | **9.37** |
| 0.005 | 0.727562 | 0.549238 | 4 / 9 | 0.87 | 9.37 |

[LR plot](results/assist2012-lr.png) · [Table](results/assist2012-lr.csv) · [AUC curves](results/roc_auc.png) · [Loss curves](results/loss.png) · [Resources](results/resources.png)

Only LR changed. Width stayed 256, heads 4, FF 2048, workers 2, dropout 0.10 and training cap 64. We began with feasible increases while deferring the likely longer lowest rate. All four new runs stopped after five consecutive epochs without strict validation AUC improvement, within the 100-epoch ceiling. LR 0.001 gained 0.003866 AUC over the reference. At 0.005 the score fell from 0.727562 at epoch four to 0.702753 at epoch nine while training AUC continued to rise. This run remained finite and is included as a full result. The best observed rate is a single-seed candidate. No claim is made about the pending rate, cross-seed significance or held-out gains.

### Joint study preparation

[ASSIST2012](optuna/assist2012.json), [Junyi](optuna/junyi.json) and [EdNet-KT1](optuna/ednet_kt1.json) are machine-readable grids for separate persistent studies. All original settings are included. ASSIST2012 retains the reference and three improving LRs for the joint grid. The weak 0.005 result is archived separately and 0.00001 remains a one-factor follow-up. Junyi and EdNet keep the controlled widths including potentially efficient smaller models. EdNet excludes width 256. For these two datasets we provisionally cap LR at 0.001 to avoid spending a full joint candidate on the highest rate before dataset-specific LR evidence. This is a budget choice, not a finding about either dataset. Dropout spans 0–0.5 in 0.1 steps. Training caps are 16, 32, 64 and 128 under the same token budget. Recheck atypical combinations before large runs.

The framework checks the grid, dataset metadata, seed, fixed settings, all recorded validation epochs and stopping history. The two original controls per dataset and matching new full curves were registered in disposable in-memory studies for an import-only validation. Counts were 8, 5 and 3 respectively. Repeated import added no duplicates. No trial was sampled or trained. Historical records outside the grid, pilots, incomplete runs and OOMs cannot serve as completed references. TPE and median pruning retain the existing implementation with longer warmups of 12, 10 and 10 epochs to reduce the risk of pruning slower widths prematurely. These are proposed guardrails, not validated optima.

### Remaining budget and next experiments

1. EdNet width 64 passed the memory probe. Width 32 took 1,053 seconds per epoch. Scaling by Junyi's measured 64-to-32 epoch ratio gives about 1,206 seconds per epoch or 13.4 hours for 40 epochs. Allow 12–16 hours with throughput uncertainty. After EdNet 32, only 5.7 hours remained, so the shorter independent ASSIST2012 LR trials used that time.
2. ASSIST2012 LR 0.00001 could take 1.9–9.6 hours for 28–100 epochs at observed rates of approximately 245–345 seconds per epoch. Reserve up to 10 hours. Recheck free space and leases before either deferred run. Width 256 on EdNet requires a separate technical decision.
3. For the other 32 proposed one-factor screens (7, 12, 13 by dataset), five epochs each at reference rates cost about 51.75 GPU-hours. An illustrative joint budget of twelve new candidates per dataset, ten stopped at warmup and two trained for the observed mean width duration, costs another 111.84 hours. [Calculation inputs](results/forecast.csv). Together with the two deferred runs the scenario totals approximately 177–189 additional hours. This updates the earlier 163-hour scenario with longer pruning warmups. It excludes five-seed stability, retention, and any extra promotions. No such allocation or launch has been made.

[Storage](storage.md) · [Commands](commands.md) · [Tracker](tracker.csv) · [All completed runs](results/completed.json) · [Epoch records](results/epochs.csv)

Recorded epoch times include training, validation and finite-state checks. Historical timings may include final evaluation and I/O. Peak GPU allocation differs from reservation. Historical Junyi and EdNet peak fields remain blank. No historical data, model or result was replaced.
