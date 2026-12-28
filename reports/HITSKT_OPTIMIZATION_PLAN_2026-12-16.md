# HiTSKT causal linear attention research plan

16 December 2026 · checkout a08f959 · inspection only · proposed decisions pending review

**First priority is to recover the three private session stores and the original ASSIST2012 checkpoint.** The latter blocks historical weight replay and paired baseline inference on ASSIST2012. It does not invalidate stored metrics or prevent independent new trials once the split is verified. No training, replay, installation, data rebuild or code change is part of this review.

## Evidence and controls

I compared the three completed HiTSKT directories under `experiments/hitskt/<dataset>/full` with the zero-dropout runs in [ablation evidence](../report_graphs/ablation/ablation_report.md). All six have completion markers. I checked best validation ROC-AUC and epoch against the epoch CSV and final test AUC against the last CSV row. These are recorded results, without fresh inference.

| Dataset | Width / heads / FF | Adam LR | Best / completed / cap | Validation AUC | Zero-dropout validation AUC | Historical test AUC | Recorded hours |
|---|---|---|---|---|---|---|---|
| ASSIST2012 | 256 / 4 / 2048 | 5e-5 | 23 / 28 / 100 | .756207 | .751846 | .732993 | 2.34 |
| Junyi | 128 / 2 / 1024 | 5e-5 | 32 / 37 / 50 | .800851 | .800177 | .797826 | 3.91 |
| EdNet-KT1 | 128 / 2 / 1024 | 8e-5 | 30 / 35 / 40 | .768177 | .767792 | .769365 | 23.17 |

Use [registry](../ktbench/hitskt_registry.py), [model](../ktbench/models/hitskt.py), [attention](../ktbench/models/performer.py) and [trainer](../scripts/train_hitskt.py). The legacy root main.py settings and older project-memory snapshot predate newer results. The action, session, shifted-correctness and decoder stages each have one layer. ELU+1 key/value prefix sums implement causal linear attention. FAVOR+ and response-availability V2 remain separate proposals. Preserve sinusoidal positions, BOS shifting, padding/EOS masks, complete action sequences, 15 preceding sessions, Adam without weight decay, masked BCE with logits, FP32, dropout .1, seed 42, bucket 512, 32,768 padded tokens and at most 64 examples unless specifically varied. Historical workers were 2/8/8 in table order.

| Dataset | Train targets | Validation | Test | Eligibility detail |
|---|---:|---:|---:|---|
| ASSIST2012 | 3,353,476 | 918,746 | 901,241 | Strict first-action arrival, includes first session, excludes simultaneous labels |
| Junyi | 8,920,358 | 2,556,773 | 2,456,402 | RollingSessionDataset excludes first sessions as targets |
| EdNet-KT1 | 49,458,444 | 14,520,975 | 13,429,870 | Same rolling rule, unanswered rows excluded |

Keep the original 10-hour boundaries, minimum five sessions, chronological last two fifth-sized blocks (floor separately for each holdout), earlier remainder in train and rolling past-only history. Raw partition counts can exceed scored counts. Reuse composite skill mappings. Preserve ASSIST2012's AlgebraSessionTargets dispatch. Verify event IDs and labels once per split against the original order before any sampler shuffle.

The [October audit](HITSKT_VERIFICATION_STATUS.md) covers **ASSIST2017**, Junyi and EdNet. Junyi and EdNet CPU AUC differences were below 1e-6 but some threshold metrics failed. Historical independent evaluations exist here for ASSIST2012 and EdNet. Junyi lacks a standalone independent_evaluation.json in full. Later [knowledge-state checks](../report_graphs/knowledge_state_heatmaps/VERIFICATION.md) and attention plots provide bounded evidence. They do not certify full replay or answer availability. The latest ablation publication verifies 11/15 variants including all three zero-dropout runs. Leave pending variants, DKT and Lumen untouched.

## Recovery runbook for after review

Run from the repository root in Bash. Commands below are proposed, unexecuted. Keep private files outside Git. Resolve an existing backup root from the original training workspace or snapshot before downloading anything. The local Git path history and [prior recovery audit](../report_graphs/attention_heatmaps/DEPENDENCY_RECOVERY.md) show no ASSIST2012 weights. A targeted Drive name search identified no verified backup. No remote backup path is known.

**Environment.** Python 3.12.3, NVIDIA torch 2.14.0a0+b2c75dd062.nv26.09, CUDA available, H100 MIG 3g.40gb 40,320 MiB visible, about 199 GiB workspace free. Device discovery alone cannot establish exclusive use. NumPy 2.1.0, Numba 0.64.0, pandas 3.0.6, PyArrow 25.0.1 and matplotlib 3.11.2 imported. scikit-learn is required by ktbench.metrics, pytest is needed for tests and Optuna for search. All three imports failed. Git LFS is absent. No separate optimizer configuration or Optuna runner was found. All three baseline config, stats, CSV, JSONL and final result sets are present. Last checkpoints are absent and unnecessary for new trials or inference. Do not resume originals.

```bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export R="$(mktemp -d /workspace/hitskt-review.XXXXXXXX)"
python -m venv --system-site-packages "$R/env"
source "$R/env/bin/activate"
python -m pip install 'scikit-learn>=1.3' 'pytest>=8' 'optuna>=4,<5'
python -m pip check
python -m pip freeze --all > "$R/environment.txt"
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_hitskt_performer.py tests/test_session_store.py tests/test_variable_batching.py
```

**Restore first.** Set BACKUP to the private repository snapshot root. Copy only missing stores. If the original host is remote, first mount the snapshot read-only or use scp -r for the same relative paths into an empty private directory. If the weights are unavailable, leave that replay explicitly blocked. Never substitute a last, ablation or retrained checkpoint.

```bash
export BACKUP=/absolute/path/to/private/snapshot
for d in assist2012 junyi ednet_kt1; do
  s="data/processed/$d/full/session_store"
  if [[ -d "$BACKUP/$s" && ! -e "$R/$d" ]]; then
    mkdir "$R/$d"
    cp -a "$BACKUP/$s" "$R/$d/session_store"
  fi
done
p=experiments/hitskt/assist2012/full/best_model.pt
if [[ -f "$BACKUP/$p" ]]; then
  cp -n "$BACKUP/$p" "$R/assist2012-best.pt"
  echo "7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e  $R/assist2012-best.pt" | sha256sum -c -
fi
```

**Fallback only for absent stores.** Reuse existing verified raw copies first. Otherwise save the [ASSIST2012 ZIP](https://drive.google.com/file/d/1cU6Ft4R3hLqA7G1rIGArVfelSZvc6RxY/view) as `$R/assist.zip`, and the official [EdNet-KT1](https://drive.google.com/file/d/1AmGcOs5U31wIIqvthn9ARqJMrMTFTcaw/view) and [Contents](https://drive.google.com/file/d/117aYJAWG3GU48suS66NPaB82HwFj6xWS/view) archives under the names below. Use the publisher download option. Do not use the legacy Kaggle/Riiid data. Junyi.csv is a 671,494,411-byte object represented locally by an LFS pointer. The direct media download avoids changing the tracked pointer and requires no Git LFS installation. If unavailable, download Junyi.csv from the [authors' dataset folder](https://github.com/pokerme7777/HiTSKT/tree/main/dataset) and enforce the same hash.

```bash
if [[ ! -e "$R/assist2012" ]]; then
  echo "7bb18f932f97e63c2eb34bb869c44cd4f46f4adec4d7fe02298578dbba572445  $R/assist.zip" | sha256sum -c -
  python scripts/preprocess_assist2012.py "$R/assist.zip" "$R/assist2012"
fi
if [[ ! -e "$R/junyi" ]]; then
  if [[ ! -e "$R/Junyi.csv" ]]; then
    curl -fL "https://media.githubusercontent.com/media/Tanishgupta28/HITSKT-pure-performer-attention/$(git rev-parse HEAD)/dataset/Junyi.csv" -o "$R/Junyi.csv"
  fi
  echo "8a18000806279ae4feae90a94a5af75b7688f2e4ba666c9a0662c75e1a404b6a  $R/Junyi.csv" | sha256sum -c -
  python -m ktbench.data.flat junyi "$R/Junyi.csv" "$R/junyi"
  python scripts/build_session_store.py "$R/junyi" "$R/junyi/session_store"
fi
if [[ ! -e "$R/ednet_kt1" ]]; then
  echo "0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535  $R/EdNet-KT1.zip" | sha256sum -c -
  echo "aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7  $R/EdNet-Contents.zip" | sha256sum -c -
  python -m ktbench.data.ednet --kt1-zip "$R/EdNet-KT1.zip" --contents-zip "$R/EdNet-Contents.zip" --output-dir "$R/ednet_kt1"
  python scripts/build_session_store.py "$R/ednet_kt1" "$R/ednet_kt1/session_store"
fi
```

**Acceptance.** The following compares all 11 files per store with the existing manifest and checks weights separately. The Junyi and EdNet weights already passed SHA-256 in this checkout. Investigate any mismatch before use, including possible serialization differences. Never edit expected hashes. Compare split counts and ordered event hashes to each no_dropout/dataset_verification.json under report_graphs/ablation/evidence.

```bash
python - <<'PY'
import hashlib, json, os, pathlib
P = pathlib.Path
root = P(os.environ["R"])
manifest = json.loads(P("report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json").read_text())
failed = []
for d in ("assist2012", "junyi", "ednet_kt1"):
    m = manifest["datasets"][d]
    files = {root/d/"session_store"/k:v for k,v in m["dataset_provenance"]["files_sha256"].items()}
    weights = root/"assist2012-best.pt" if d=="assist2012" else P(m["checkpoint"])
    files[weights] = m["checkpoint_sha256"]
    for p, expected in files.items():
        if p.is_file():
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == expected:
                    continue
        failed.append(str(p))
print("Missing or mismatched", failed)
raise SystemExit(bool(failed))
PY
```

## Proposed execution order after review

### 0. Establish comparability

1. Freeze source revision, environment, device UUID, driver, deterministic flags, TF32, worker count and file hashes. Confirm an exclusive allocation and CPU/GPU headroom. Follow the [existing replay plan](HITSKT_CHECKPOINT_REPLAY_PLAN.md) for Junyi and EdNet. Recalculate batch sizes and memory estimates for strict-time ASSIST2012 separately. Start with Junyi while locating ASSIST weights. Use fresh processes and preserve original batch shapes for historical replay. Check finite scores, target coverage, AUC, BCE, MSE and all threshold metrics at absolute tolerance 1e-6. Record any discrepancy without relaxing the gate or replacing the result.
2. After approval, add an isolated validation-only runner reusing the existing model, datasets, sampler, optimizer, metrics and early stopping. The production CLI takes no tuning parameters, always runs test, and restricts epoch overrides to tests. Its epoch helper reads the global batch cap and seed. Pass trial settings explicitly through model construction, sampler, RNG, logging and resume validation. Leave production defaults and the test-only guard intact. No global registry edits or architecture changes.
3. Test default parity on identical bounded batches, padding and future-label invariance, target-once coverage, test exclusion, resume versus uninterrupted training and rejection of mismatched configurations. Run the CPU test suite in an isolated checkout with private data excluded. Profile a typical and worst batch including backward and Adam state before each new shape. Linear attention still stores a prefix proportional to tokens × width² / heads. Reject infeasible settings explicitly. Preserve oversized singletons and never silently truncate, change precision or shrink the budget.
4. Use fresh private directories under `$R/runs/<dataset>/<study>/<trial>/<seed>`. Refuse collisions. Fingerprint data, full configuration, sampler, seed, code and trial budget. Keep metrics, checkpoint hashes, best and resumable state, RNGs, patience, batch statistics, peak allocated/reserved memory, throughput, runtime and failure reason. Check available disk before each trial including temporary checkpoint writes. Halt on nonfinite weights, gradients, scores or Adam moments. Archive safely before storage runs out.

### 1–4. One-factor screening

Use defaults in the table as a fixed reference for each row. Compare each candidate independently. Reuse the validation curves for defaults and zero dropout. Run Junyi first, then ASSIST2012 and finally EdNet. Do not transfer winners between datasets.

| Factor | Proposed new settings | Interpretation |
|---|---|---|
| Embedding dimension | ASSIST2012 128 and 192, Junyi and EdNet 64 and 96 | Change existing width only. Heads and FF stay fixed. Width also changes hidden states and per-head size. Report parameter count and memory. This first pass tests compression only. |
| Learning rate | 0.5× and 2× default, giving 2.5e-5 and 1e-4 or EdNet 4e-5 and 1.6e-4 | Keep Adam and schedule unchanged. Track early loss and diverging steps. |
| Dropout | .05 and .20 | Compare with .00 and .10 already available. Verify the actual dropout modules and disable them in evaluation. |
| Batch cap | 16 and 32 | Retain token budget and fixed evaluation batches. Compare sampler plans before running. Skip identical plans. Report realized examples, targets and optimizer steps per epoch. |

Screen up to eight new configurations per dataset for five full training epochs each using only train and validation. Compare best validation AUC through epoch five with historical curves at the same horizon. Inspect whether the historical ranking changes between epoch five and convergence. Early rankings are exploratory. Extend close or still-improving candidates before drawing conclusions. If the reference width wins, label the upper boundary unresolved and propose a larger-width memory test separately.

### 5. Joint Optuna search and selection

Create a separate persistent SQLite study per dataset, sequential TPE seeded 42, maximizing validation ROC-AUC. Use the feasible categorical widths and batch caps above including defaults, log-uniform LR over the screened range and dropout in {0, .05, .10, .15, .20}. Register comparable five-epoch results once. Exclude duplicates by configuration fingerprint. Propose up to 12 additional unique configurations per dataset, first four random, no pruning in the initial five epochs. Save trial states and sampler state for restart.

Promote the best two new candidates per dataset across both stages to the normal ceiling, continuing exact saved state. Include the historical default and zero-dropout results in the final validation comparison. Use strict improvement, patience five, min_delta zero, and the original ceilings. Pruned or short trials cannot win. Resolve exact AUC ties by lower validation BCE, then fewer parameters. Freeze the winner before test. Report search scope and uncertainty. A best observed setting is local to this budget.

**Compute estimate.** Recorded hours divided by epochs give about 5.0, 6.3 and 39.7 minutes per epoch. At historical rates the eight five-epoch screens cost about 34 GPU-hours total, then 12 more five-epoch trials about 51 hours. Two continuations per dataset to historical stopping lengths add about 50 hours. Total roughly 135 serial GPU-hours before replay, retention and stability. This is a planning estimate. Smaller batches, widths and stopping times change cost. Reforecast after Junyi's first two trials and review before committing EdNet time.

### 6. Memory retention

Treat retention as dependence of predictions on prior learning history. Track VRAM separately. Reuse the knowledge-state figures for illustration. Run inference with frozen baseline and selected weights on the same validation IDs using 1, 3, 5, 10 and 15 preceding sessions. Change only the available history. Preserve the current-session prefix and absolute target identity. Verify the 15-session control against the full evaluator and check paired equality where no history was removed. Report both all targets and those with 15 available sessions.

Stratify by time since the last previous session containing the same composite skill (10–24 h, 1–3 d, 3–7 d, 7–30 d, ≥30 d), with separate unseen and untagged groups. Use native verified clocks and half-open intervals. Keep ambiguous response timing flagged under [timing analysis](HITSKT_RESPONSE_TIMING_ANALYSIS.md). Report students, events, class counts, paired BCE and AUC changes, calibration and 95% student-cluster bootstrap intervals. Mark single-class AUC undefined. Interpret these as predictive associations, without claiming causal human forgetting. Lock bins and contrasts before any final test summaries.

### 7. Stability, final evaluation and deliverables

First repeat bounded seed-42 runs in fresh processes and compare batch IDs, logits, losses, optimizer state, parameters and resumed trajectories. Capture warnings because deterministic algorithms use warn_only. Separate same-seed repeatability from variation across seeds. Subject to separate approval, run paired default and winner studies with seeds 43 and 44 alongside existing 42, keeping splits identical. Use one run per unique configuration and seed. Four extra full runs per dataset would cost roughly 118 additional GPU-hours at historical rates. Preserve seed 42 as the primary benchmark. Report individual scores, mean, sample SD, range, best epochs, paired differences and failure rates. Three seeds give limited precision.

Freeze settings, seed policy and analysis before loading test data for new results. Evaluate each locked best checkpoint once, then independently replay for verification. Reuse prior test results for unchanged configurations. Report ROC-AUC, BCE, MSE, accuracy, precision, recall and F1 at .5 where applicable. Earlier test results are public within the project, so disclose holdout reuse. Do not tune on them. Assess paired uncertainty by resampling students with all their events, separately from seed variability.

Deliver an immutable recovery and parity ledger, per-dataset trial tables with failed trials, validation curves, accuracy versus cost plots, retention curves, seed comparisons, selected configuration manifests and independent replay records in a new report directory. Preserve aggregate-only exports and keep per-event files private. Mark unavailable baseline comparisons explicitly. Review the recovery status, compression-first grid, compute budget and optional extra seeds before execution.
