# Final attention-figure QA

Junyi and EdNet-KT1 each have five deterministic test-cohort students, all four architectural components, two individual trained heads and their mean. The deliverable contains 123 PNGs: 120 component/head/student figures, two byte-identical representative primary copies, and one two-dataset comparison. Every PNG was decoded, checked at nominal 600 DPI and visually inspected. The comparison's colorbar label was corrected after visual inspection.

The independent export audit read 40 full head-stack NPY files, reconstructed all 120 component CSVs exactly, and confirmed the representative-copy hashes. Full matrices are finite and nonnegative, with exactly zero future weights; original padding was checked during inference. Full-row normalization respects the original denominator clamp. Cropped row mass is documented without renormalization.

| Check | Maximum absolute difference |
|---|---:|
| Reconstructed attention before output projection | 2.86102294922e-06 |
| Reconstructed attention after output projection | 8.58306884766e-06 |
| Complete valid-row normalization | 7.15255737305e-07 |
| Predictions with versus without hooks | 0 |
| Target/future-response intervention logits | 0 |
| Individual PNG cell-color bytes | 0 |
| Comparison PNG cell-color bytes | 0 |

Both checkpoints match their historical SHA-256 hashes, epochs, configurations and parameter counts. Each full dataset store matches all eleven historical fingerprints. Model/data source matches the historical implementation after CRLF-to-LF conversion only; raw and normalized source hashes are retained. Checkpoints, numerical stores and publication files use byte-exact hashes.

The exact generator used for numerical extraction is archived at `provenance/extraction_generator.py`. The final generator's inference and individual-figure code has the same structural SHA-256. The final all-dataset execution rechecked both checkpoints, stores and every relevant output before reusing verified matrices and regenerating comparison layout and prose. Dataset records retain the actual extraction-generator SHA-256. The separate summary script derives additional Session/Decoder observations and LaTeX prose from the saved full matrices.

ASSIST2012 remains unavailable because its original checkpoint could not be recovered. No ASSIST2012 primary image or three-dataset panel is supplied. The recovery scope and exact dependency are documented in `DEPENDENCY_RECOVERY.md` and `repository_recovery_audit.json`.

No model was retrained and no trained parameter, model architecture, benchmark result or pre-existing knowledge-state figure was modified. Raw data and checkpoints are excluded from the publication files.
