# HiTSKT recovery and next experiments

16 December 2026 · source a08f959 · no hyperparameter search started

## Ready for validation-only tuning development

The persistent recovery root is `/workspace/hitskt-recovery`. Use it directly from the repository root. No files need to be moved into historical experiment directories.

```bash
export R=/workspace/hitskt-recovery
source "$R/env/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
sha256sum -c "$R/checkpoints.sha256"
for d in assist2012 junyi ednet_kt1; do
  python "$R/verify_store.py" "$d" || break
done
```

The Python 3.12.3 virtual environment inherits NVIDIA PyTorch 2.14.0a0+b2c75dd062.nv26.09 and CUDA 13.4. Installed scikit-learn 1.10.0, pytest 9.2.0, Optuna 4.9.0 and gdown 6.5.2 with their missing dependencies. No PyTorch, CUDA or base package replacement. The base image and venv both report missing nvidia-cuda-cupti for cupti-python and incompatible nvidia-cutlass-dsl pins for quack-kernels and flash-attn-4. The current model passed GPU checks with these unchanged. Revisit if using those packages.

## Data and checkpoint evidence

Each store lives under `$R/<dataset>/session_store`. Downloaded sources matched all recorded hashes, including the extracted ASSIST CSV. All 33 historical store file hashes and nine ordered split ID hashes matched. Student, session, interaction, question, skill, target and example counts passed. All three zero-dropout configurations matched the default comparison settings except for dropout, so reuse the existing ablation evidence.

| Dataset | Students | Sessions | Train / validation / test targets | Checkpoint |
|---|---:|---:|---|---|
| assist2012 | 19,092 | 352,017 | 3,353,476 / 918,746 / 901,241 | New reproduction |
| junyi | 29,865 | 600,154 | 8,920,358 / 2,556,773 / 2,456,402 | Original preserved |
| ednet_kt1 | 116,548 | 2,577,988 | 49,458,444 / 14,520,975 / 13,429,870 | Original preserved |

- ASSIST2012 used scripts/preprocess_assist2012.py and scripts.verify_assist2012. Both the summary and verification JSON match the originals byte for byte.
- Junyi used the authors' hash-matched Junyi.csv, ktbench.data.flat and scripts/build_session_store.py.
- EdNet used the official KT1 and Contents archives and the existing report_graphs/rebuild_ednet_attention_store.py. Fifty source students matched the original parser on all six fields. This route produces the full session store and two timing arrays. It skips the general pipeline's intermediate Parquet and descriptive tables.
- Original Junyi and EdNet weights remain at experiments/hitskt/<dataset>/full/best_model.pt. Both passed hash checks before and after training. Their GPU tests used in-memory copies. Full historical CUDA replay for those two remains a separate task.

## ASSIST2012 reproduction

No original weights were found in accessible files, local Git history or the targeted Drive search. The newly trained checkpoint is `$R/assist2012-reproduction/best_model.pt`. Preserve its reproduction label even though its SHA-256 matches the historical record exactly.

```text
7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e
```

The unmodified scripts.train_hitskt used the original store, seed 42, two workers, width 256, four heads, FF 2048, Adam 5e-5, dropout .1, batch cap 64 and 32,768 token budget. Best epoch 23, stopped at 28. Validation AUC 0.756207060746916 and test AUC 0.7329927471443225. Recorded training run time 6,852 seconds. The entire metrics.csv matched byte for byte. Separate scripts.evaluate_checkpoint verified validation and test IDs and reproduced all test metrics exactly.

## Tests and resource limits

The CPU suite passed 147 tests with one CUDA-only skip and 24 multiprocessing fork warnings. A CUDA-enabled rerun of the ASSIST2009 and HiTSKT test files passed all eight including the skipped test. Real-store smoke tests performed a masked-loss backward pass, checked finite gradients and an Adam weight update, then checked repeat evaluation on one validation batch. Peak reserved memory was 1,804 / 558 / 286 MiB in table order. Smoke BCE values are diagnostic only.

The baseline log contains three CUDA allocator OOM warnings. PyTorch recovered automatically and completed the run without changing batch settings. Maximum observed device use at roughly 20-second intervals was 38,670 of 40,320 MiB. Sampled peaks can miss brief spikes. GPU use returned to 37 MiB. Recovery files occupy about 11 GiB with 189 GiB workspace free. Keep GPU jobs sequential and preflight worst batches.

## Updated execution order

The recovery and ASSIST2012 replay steps in HITSKT_OPTIMIZATION_PLAN_2026-12-16.md are complete. Keep its proposed grids and validation rules with these next steps.

1. Replay the original Junyi then EdNet checkpoints individually under the existing replay protocol. Record AUC, BCE and threshold metric differences at 1e-6. Keep prior CPU discrepancies and response timing qualifications visible.
2. Build and test validation-only tuning support before any search. The production trainer evaluates test automatically. Confirm default parity, split exclusion, RNG resume and memory headroom. Keep existing results immutable.
3. Screen Junyi, ASSIST2012 and EdNet sequentially. Vary width, learning rate, dropout and batch cap one at a time. Reuse historical default and zero-dropout curves. Screen up to eight new settings per dataset for five epochs, then review cost and stability.
4. After approval, run up to 12 additional Optuna configurations per dataset and continue the two best new candidates per dataset under original patience and epoch caps. The prior estimate of about 135 serial GPU-hours for screening, search and continuations remains provisional. Reestimate using actual trial times.
5. Compare history lengths 1, 3, 5, 10 and 15 on paired validation targets. Stratify by elapsed time and skill recurrence. Check same-seed repeatability and resume before separately approved paired seeds 43 and 44. Freeze choices before final evaluation and independent replay. Report holdout reuse and keep seed 42 primary.
