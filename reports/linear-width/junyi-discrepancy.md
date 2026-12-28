# Junyi metric investigation for HiTSKT with Causal Linear Attention

**The all-metric reproduction check remains failed.** No new test evaluation or threshold tuning was performed. The audit recomputed the four classification metrics from integer counts and compared the training revision d6c0ff4, which introduced the historical result, with the working tree. The source for model, attention, project seed and ktbench/metrics.py is byte-identical. Evidence is in junyi-metrics.json, ../linear-stage/results/replays.csv, ../HITSKT_REPRODUCIBILITY_ROOT_CAUSE.md and the original experiment directory.

## Arithmetic and alignment

Both paths mask valid logits, compute sigmoid in FP32, copy probabilities to a float32 array, widen for sklearn metrics and classify with probability >= 0.5. Neither rounds displayed scores before classifying, thresholds logits at 0.5 nor averages per-batch F1. BCE is the sum of batch means weighted by supervised count divided by total targets. Other metrics use the pooled target arrays with equal weight per interaction. The sorted order is for bucketing, not metric weighting. The current optional training-cap argument leaves evaluation unchanged. Rolling history metadata added after the original run does not change this dataset's mask rules.

The earlier indexed replay verified split hashes, ordered event lists, target-once coverage and correct labels over 2,456,402 test targets. The diagnostic used the original eight workers without extra event IDs and reproduced every indexed CUDA metric. The checkpoint hash before and after both was 2308c5bf0c850da1e55daf802a0853a30fac45eeed071c7162c68fc17bfa3bdd. Original and replay both used seed 42, epoch 32, evaluation mode, 15 prior sessions, cap 64, 32,768 tokens and bucket size 512.

| Counts | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| Historical inferred | 1471061 | 402794 | 384875 | 197672 |
| CUDA inferred | 1471070 | 402792 | 384877 | 197663 |

Using the known 1,668,733 positive labels, recall determines TP, and precision then determines FP after rounding counts to the nearest integer. Direct integer formulas reproduce all eight reported values exactly. This rules out a difference solely in sklearn classification arithmetic. There were nine more true positives and two fewer false positives, at least 11 changed decisions. The net change does not identify the number or identity of all disagreements.

## Limits

The absolute ROC-AUC delta is 4.74e-9, with BCE and MSE below 2e-9. Accuracy, precision, recall and F1 deltas are +4.4781e-6, +1.8703e-6, +5.3933e-6 and +3.4400e-6. All four exceed the fixed 1e-6 tolerance. The replay found 2, 41 and 446 scores within 1e-6, 1e-5 and 1e-4 of the cutoff. Earlier CPU diagnostics found no Junyi class changes from sigmoid precision alone. Small backend-dependent changes in pre-sigmoid model output remain plausible. Current CUDA replay used NVIDIA PyTorch 2.14.0a0+b2c75dd062.nv26.09 and CUDA 13.4 with NumPy 2.1.0 and sklearn 1.10.0. The original config identifies H100 MIG but does not fully pin the historical numerical libraries, kernels or precision flags. No historical per-event predictions are available for a paired comparison. Cause remains unproven. If recovered, compare aligned event logits, probabilities and numerical settings without tuning the threshold. The intact training and validation splits and ranking objective support continuing the validation-only comparison.
