# Verified HiTSKT attention heatmaps

CPU inference from the original validation-selected benchmark checkpoints. This run's status is **partial**.

| Dataset | Status | Best epoch | Recorded test ROC-AUC |
|---|---|---:|---:|
| ASSIST2012 | unavailable | 23 | 0.7329927471443225 |
| Junyi | verified | 32 | 0.7978262055191263 |
| EdNet-KT1 | verified | 30 | 0.7693648364413692 |

- **ASSIST2012**: experiments/hitskt/assist2012/full/best_model.pt (SHA-256 7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e)
- **ASSIST2012**: data/processed/assist2012/full/session_store/ (complete historically fingerprinted store)

Only verified datasets have figures. The three-dataset comparison is written only when all three datasets verify; missing datasets never receive placeholder panels. Test AUCs above are existing benchmark records, not a new full-cohort evaluation.

When two datasets verify, `hitskt_attention_heatmaps_available_datasets.png` provides an explicitly two-dataset comparison. ASSIST2017 is excluded even though an additional HiTSKT row exists in the benchmark CSV.

Each dataset has five anonymous students under `<dataset>/student_01/` through `student_05/`. The first is the representative primary figure; the other four are supplementary. Each component and trained layer has one mean and one figure per head, exact crop CSVs, a full `[head, query, key]` NPY including EOS/BOS where present, a cropped head NPY, and a verification JSON. Primary images and CSVs are one directory above this README. See [METHODOLOGY.md](METHODOLOGY.md), [VERIFICATION.md](VERIFICATION.md), [CAPTIONS.md](CAPTIONS.md), and [PAPER_SUBSECTION.md](PAPER_SUBSECTION.md).

## Reproduce

```bash
python report_graphs/generate_hitskt_attention_heatmaps.py --dataset all --threads 2
python report_graphs/generate_hitskt_attention_heatmaps.py --dataset junyi --threads 2
```

Options `--repo-root`, `--processed-root`, `--checkpoint-root`, `--store DATASET=PATH`, and `--output` support external source/data locations without modifying originals. Default output is `report_graphs/`. Exit status 2 means at least one requested dataset is unavailable or failed verification. The script never trains, uses CUDA, changes model code, or rewrites experiment files. No raw learner identifiers, absolute machine paths, or observed answer sequences are exported.

`--reuse-verified` rechecks every relevant output, checkpoint and store hash and requires identical benchmark source, software, thread count, DPI and inference/individual-figure code. It can regenerate comparison layout and prose without repeating unchanged inference. Each dataset retains the SHA-256 of its actual extraction generator. When present, `provenance/extraction_generator.py` is the exact archived extraction source.

The paper is available as `PAPER_SUBSECTION.md` and `paper_subsection.tex`. `OBSERVED_PATTERNS.md` adds component statistics from the full matrices. Reproduce this editorial export with `python report_graphs/summarize_hitskt_attention_heatmaps.py` after running the generator.
