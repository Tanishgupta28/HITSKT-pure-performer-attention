# HiTSKT with Causal Linear Attention
## Interim update at 29.74 hours, 22 December 2026 22:36 UTC

| Study | Imported full runs | New complete | New pruned | Active | Best new validation AUC | Best including references |
|---|---:|---:|---:|---:|---:|---:|
| ASSIST2012 | 9 | 8 | 2 | 0 | 0.758735 | 0.760073 |
| Junyi | 5 | 7 | 3 | 0 | 0.801035 | 0.801096 |
| EdNet-KT1 | 3 | 0 | 0 | 1 | Pending | 0.768177 |

The sequential queue started at 16:51 UTC on December 21. ASSIST2012 consumed about 6.63 hours and Junyi about 22.8 hours including process overhead. EdNet-KT1 was in its first epoch. Its first proposal used width 64, learning rate 0.00464230, dropout 0.481035 and training cap 32. No held-out targets were evaluated. The three studies in /workspace/hitskt-recovery/cla-joint have separate SQLite databases, compact best weights and latest states. The first 20 finished attempts consumed about 9 GiB. Approximately 107 GiB was free at the checkpoint. GPU memory was about 3,988 MiB at the sample. Threshold metrics for the historical Junyi replay remain unresolved.

The first ten attempts per dataset remain the priority. Further joint search depends on measured cost, data coverage and improvement. These are interim validation rankings, not locked winners. The earlier standalone sweeps are superseded.
