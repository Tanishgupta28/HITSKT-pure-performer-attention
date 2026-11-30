# HiTSKT architectural ablation study

**11 of 15 ablations independently verified.** The three historical default HiTSKT runs provide the comparison baselines.

## Held-out test ROC-AUC

| Architecture | ASSIST2012 | Junyi | EdNet-KT1 |
|---|---:|---:|---:|
| Default HiTSKT | 0.7330 | 0.7978 | 0.7694 |
| No dropout | 0.7274 (-0.560 pp) | 0.7973 (-0.057 pp) | 0.7690 (-0.034 pp) |
| No positional encoding | 0.7342 (+0.120 pp) | 0.7980 (+0.019 pp) | Pending |
| Single attention head | 0.7331 (+0.006 pp) | 0.7979 (+0.006 pp) | Pending |
| Without attention | 0.6381 (-9.493 pp) | 0.7352 (-6.265 pp) | Pending |
| No layer normalization | 0.7329 (-0.010 pp) | 0.7981 (+0.032 pp) | Pending |

Parentheses show the change from default ROC-AUC in percentage points (pp). The [CSV](ablation_results.csv) also includes accuracy, precision, recall, F1, MSE, binary cross-entropy loss, target counts, training metadata and evidence paths.

## Findings

- **ASSIST2012.** Without attention yielded 0.6381 test ROC-AUC (-9.493 pp) and had the lowest score among the 5 verified variants. No positional encoding had the highest ablation score at 0.7342 (+0.120 pp).
- **Junyi.** Without attention yielded 0.7352 test ROC-AUC (-6.265 pp) and had the lowest score among the 5 verified variants. No layer normalization had the highest ablation score at 0.7981 (+0.032 pp).
- **EdNet-KT1.** No dropout yielded 0.7690 test ROC-AUC (-0.034 pp) and is the only verified ablation on this dataset.

## Pending experiments

- **EdNet-KT1 · No positional encoding.** Training checkpoint saved. Final evaluation and independent replay are pending.
- **EdNet-KT1 · Single attention head.** No local run artifacts recorded.
- **EdNet-KT1 · Without attention.** No local run artifacts recorded.
- **EdNet-KT1 · No layer normalization.** No local run artifacts recorded.

## Experimental design and verification

Each ablation was trained from scratch with seed 42. The runs reused the default model’s dataset-specific splits, ordered supervised targets, session grouping, causal and padding masks, shifted correctness, Adam optimizer and binary cross-entropy with logits. Strict improvements in validation ROC-AUC selected the checkpoint. Threshold-based test metrics use 0.5.

- **No dropout.** All dropout probabilities were set to zero.
- **No positional encoding.** Sinusoidal position encoding was removed from all four stages.
- **Single attention head.** All attention operations used one head at the original embedding width.
- **Without attention.** The four stages bypassed attention and retained their feed-forward residuals. Removing decoder cross-attention disabled retrieval of historical context and disconnected the encoder outputs from the training loss.
- **No layer normalization.** All LayerNorm modules were replaced with identity operations.

The [CUDA preflight](evidence/preflight.json) records default-model parity on bounded examples and variant checks. For each verified ablation, a separate CUDA evaluation reloaded the selected checkpoint and reproduced the validation and test metrics over the complete target sets. The [evidence directory](evidence/) contains each run’s configuration, dataset fingerprints, replay record, epoch metrics and training log. The baseline entries contain the historical benchmark configurations and results. Checkpoint SHA-256 values identify the weights used for the comparisons.

These are single-seed estimates on fixed splits. Small observed changes have no accompanying estimate of run-to-run variability. The attention ablation measures the impact of disabling attention and contextual retrieval together. A comparison with softmax attention would require a separate experiment.

## Figures

[ASSIST2012](assist2012_ablation.png) · [Junyi](junyi_ablation.png) · [EdNet-KT1](ednet_kt1_ablation.png) · [Combined](combined_ablation.png)

To refresh this publication from a workspace containing the run artifacts, run `python report_graphs/ablation/generate_ablation.py --source /path/to/workspace`. Use `--require-complete` for the final 15-run publication.
