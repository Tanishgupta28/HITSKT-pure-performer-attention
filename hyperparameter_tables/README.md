# HiTSKT paper tables

## Consolidated tuning table

[Excel worksheet](hyperparameter_tuning.xlsx) · [LaTeX longtable](hyperparameter_tuning.tex) · [Three-page PDF](hyperparameter_tuning.pdf) · [Continuous PNG](hyperparameter_tuning.png)

The 28 December 2026 snapshot at 06:12 UTC covers 71 joint-study records, including 17 imported runs, and two additional measured pilot configurations. Full-study trial numbers are local to each dataset. Only completed full-study rows compete for the highest validation ROC-AUC. The bold EdNet-KT1 row is provisional during the extension. Held-out scores play no part in the ranking. At this snapshot EdNet-KT1 trial 16 is running, with a best validation ROC-AUC of 0.761625481 through five saved epochs.

- ASSIST2012 P2 and P4 are distinct configurations from the [two-epoch pilot](../reports/linear-stage/results/optuna-assist2012.json). Pilot references 0 and 1 repeat the full-study imports. The duplicate pilot proposal 3 was skipped before evaluation.
- EdNet-KT1 trial 6 resumed interrupted trial 5. Both records are shown for traceability. Count them as one configuration. Running and pruned rows show the highest saved validation score through the indicated snapshot.
- The original inputs are the [ASSIST2012 and Junyi trial exports](../reports/linear-joint/final), [EdNet-KT1 extension](../reports/linear-joint/ednet-extension) and [study contracts](../reports/research-release/contracts). The Excel cells retain numeric values. The print versions use 12 decimal places for learning rates, 10 for dropout and 9 for validation ROC-AUC.

Run `python -B scripts/hyperparameter_tuning.py` from the repository root with Python 3.12, XlsxWriter, Pillow, pdfLaTeX (times, longtable and geometry) and Poppler (pdftoppm). Add `--verify-live /workspace/hitskt-recovery/cla-joint-resumed` on the recovery host to check the four SQLite studies in read-only transactions. This command refreshes just the consolidated table using the latest available exports. The standalone TeX document compiles with two pdfLaTeX passes.

## Earlier tables

Each table has a numeric Excel worksheet, a LaTeX fragment, a 400 dpi PNG and a vector PDF. [All worksheets](all_tables.xlsx) and [all five pages](all_tables.pdf) use the same rows. The dataset order is ASSIST2012, Junyi, EdNet-KT1.

| Table | Contents | Excel | LaTeX | PNG | PDF |
|---|---|---|---|---|---|
| 1 | Official architecture and ASSIST2012 adapter | [XLSX](01_original.xlsx) | [TeX](01_original.tex) | [PNG](01_original.png) | [PDF](01_original.pdf) |
| 2 | Causal linear attention before optimisation | [XLSX](02_baseline.xlsx) | [TeX](02_baseline.tex) | [PNG](02_baseline.png) | [PDF](02_baseline.pdf) |
| 3 | Joint search protocol and attempt counts | [XLSX](03_search.xlsx) | [TeX](03_search.tex) | [PNG](03_search.png) | [PDF](03_search.pdf) |
| 4 | Highest validation ROC-AUC among completed new trials | [XLSX](04_sampled.xlsx) | [TeX](04_sampled.tex) | [PNG](04_sampled.png) | [PDF](04_sampled.pdf) |
| 5 | Selection locked before held-out testing | [XLSX](05_selected.xlsx) | [TeX](05_selected.tex) | [PNG](05_selected.png) | [PDF](05_selected.pdf) |

Use `\usepackage{booktabs,graphicx}` and, for example, `\input{hyperparameter_tables/05_selected.tex}` in a paper. Each fragment contains its own caption, label and double-column float. The JSON [evidence](evidence.json) retains the unrounded source numbers used for presentation.

**Reading the tables.** The three encoder counts are action, session and shifted correctness. CLA uses masked mean binary cross-entropy with logits. Official HiTSKT uses summed probability BCE with fixed windows. Trial numbers are local to each study. TPE uses three startup observations and 24 expected-improvement candidates, including historical observations in its history. The median pruner starts with one completed trial and uses epoch numbers as steps. The 20-attempt targets include prunes. The interrupted EdNet trial and its continuation count once. Test scores apply only to evaluated configurations.

Table 1 uses the [official preflight](../reports/original-hitskt-assist2012/preflight.json). Dashes indicate no corresponding run. Tables 2–5 use the historical full-run configs, [search plans](../reports/linear-joint/plans), [initial study exports and locks](../reports/linear-joint/final) and the [EdNet extension](../reports/linear-joint/ednet-extension). The latter can advance beyond this publication snapshot. Follow the [regeneration instructions](../reports/research-release/README.md) to check the studies and refresh all formats.
