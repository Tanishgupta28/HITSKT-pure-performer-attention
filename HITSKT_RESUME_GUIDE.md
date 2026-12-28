# Resume HiTSKT with Causal Linear Attention

**Frozen on 28 December 2026 at 14:59:01 UTC.** The supervisor reassigned GPU time to LightSAKT. All HiTSKT workers, resource monitors, the original-model queue and the publication watcher are stopped. Keep the pause marker. No cleanup is authorized. Use this document before following earlier notes that describe live workers.

## Research record

The [status](status.txt) lists exact hyperparameters. [Held-out metrics](reports/linear-joint/final/heldout.csv) include target counts, BCE, AUC, accuracy, precision, recall, F1 and MSE at threshold 0.5. The [baseline comparison](model_comparison.xlsx), [comparison notes](model_comparison.txt), [graphs](report_graphs), [width controls](reports/linear-width), [pilot and replay results](reports/linear-stage) and [search analysis](reports/linear-joint/final) are historical evidence. The initial 50 new trials consumed 110.40 recorded epoch hours and produced 34 complete fits and 16 prunes. The separate short pilot, 11 controlled fits and 17 reference imports do not increase the new-trial count.

| Dataset | Closed / planned | Fits / prunes | Imports | New leader and validation AUC | Locked selection and validation / test AUC |
|---|---:|---:|---:|---|---|
| ASSIST2012 | 20/20 | 18 / 2 | 9 | #27 · 0.759906210 | #7 · 0.760073297 / 0.737569962 |
| Junyi | 20/20 | 12 / 8 | 5 | #21 · 0.801057869 | #2 · 0.801096211 / 0.798188239 |
| EdNet-KT1 | 13/20 | 5 / 8 | 3 | #12 · 0.767708592 | #0 · 0.768176953 / 0.769364854 |

All locked winners are prior runs, seed 42, dropout 0.1 and batch cap 64. Width and Adam learning rate are 256 and 0.001 for ASSIST2012, 256 and 0.00005 for Junyi, 128 and 0.00008 for EdNet. Gains over the project CLA default were 0.004577 and 0.000362 on the first two datasets. The EdNet replay used the default weights. The single-seed results do not establish significance or the effect of changing attention. The official softmax comparison is still pending. The initial completed-fit importance analysis found dropout and LR strongest on ASSIST2012, LR on Junyi. EdNet had too few completed fits for the ten-fit gate. Interpret early-epoch importance separately.

Use [the pause table](reports/pause-20261228/optuna_only_tuning.xlsx) for 54 unique started new configurations, including one interrupted run. Its PNG, PDF and LaTeX are adjacent. [Earlier tables](hyperparameter_tables) preserve the published snapshots, including the imports, baseline and selections. The [trial ledger](optuna_trials.txt) and [EdNet records](reports/linear-joint/ednet-extension) retain the individual SQLite IDs.

### What is interrupted

- Only the EdNet extension needs continuation. Three of ten additional configurations closed. #14 reached 0.767417193 at epoch 16 of 21, width 128, LR 0.00019397567586865248, dropout 0.09019980899231435, cap 64. #15 and #16 were pruned at epoch 10. The extension has 29.01 recorded hours including partial work.
- #17 stopped cleanly at epoch 11 after 25,308.43 seconds. Best epoch 10 gave validation ROC-AUC 0.766622923623101 and BCE 0.5219136755631566. Width 128, heads 2, feedforward 1024, Adam LR 0.00022811356989220293, dropout 0.16465254767896348, batch cap 32, budget 32,768 tokens, eight workers, seed 42, patience 5, ceiling 40. One consecutive non-improvement. Optuna marks the intentional interruption FAIL. The sole WAITING row #18 has resume_id 17 and fixed parameters. It must reuse directory 17 and begin epoch 12. Count these IDs once. Finish this attempt and six further validation-only configurations. Keep the lock on #0 and do not run another held-out evaluation.
- #5 previously stopped after epoch 1 during the filesystem lock incident. #6 completed it through epoch 6. Do not resume #5. RUNNING rows in cla-joint and joint-before-resume-20261223 are archival. The resumed EdNet database has eight COMPLETE rows including three imports, eight PRUNED, two FAIL and one WAITING.
- The original ASSIST2012 queue was idle. Only the CPU preflight ran, covering 3,353,476 train and 918,746 validation targets with 84,030,209 parameters. No checkpoint, optimizer, test score or completed epoch exists for this model. No original Junyi or EdNet run exists.
- The queue logged a shell syntax error near a closing parenthesis at line 63 after writing PAUSED. The stored script passes Bash syntax checks. The saved state passed CPU verification. Observe the first resumed invocation before leaving it unattended. No CUDA step or bitwise restart equivalence was tested.

## Locations and integrity

Use the original absolute paths. Training plans, study contracts, wrappers and symbolic links depend on them.

~~~bash
export P=/workspace/Hitskt/HITSKT-pure-performer-attention
export R=/workspace/hitskt-recovery
export W="$R/cla-joint-resumed" A="$R/original-assist2012" O="$R/original-hitskt"
export B=/workspace/HiTSKT-backup-20261228-1452
~~~

| Location | Contents |
|---|---|
| $W/{assist2012,junyi,ednet_kt1}/ | study.db, study.json, locked.json, heldout.json, individual trial directories and logs |
| $W/ednet_kt1/17/ | config.json, result.json, metrics.csv, best.pt, last.pt and training evidence |
| $W/ednet-extension/ | PAUSE, queue.log, train.log, resources.log, progress.log and before/ |
| $R/{assist2012,junyi,ednet_kt1}/session_store/ | verified stores, with absolute links under $W/data/ |
| $R/{cla-width,cla-stage,assist2012-reproduction}/ | controlled, pilot and reproduction runs |
| $O and $A | patched upstream clone, adapter, preflight, launchers, queue and publication logs |
| $P/experiments/hitskt/ednet_kt1/full/best_model.pt | locked EdNet winner from the Git base |
| $R/cla-width/{assist2012-lr-0.001,junyi-width-256}/best.pt | remaining locked winners |
| $B/state/ | protected copy of both source trees on the same workspace volume |
| $B/all-files.csv and $B/drive-receipts.csv | private full file inventory and verified remote IDs |

[BACKUP_MANIFEST.csv](BACKUP_MANIFEST.csv) covers 2,123 research paths, including all 155 checkpoints and 11 databases. Paths are those at the freeze before this guide was written. Digest symbolic links as the bytes of their stored targets. The complete inventory includes Git internals, environment and other files. The archived checkout had local research changes over 9747a611ff110de92e3b4bc3d676a24b822b2fe0. The separate pause bundle carries final tracked files including this guide. The snapshot preserves the original working tree and untracked files.

The [parts index](reports/pause-20261228/archive-parts.csv) maps each archive group to numbered pieces, sizes, SHA-256 and confirmed Drive coverage at the quota stop. All parts of a group are required. The private Drive folder and recovery key are provided separately. Keep the key in a separate secure vault. Never commit it. Keep the full ZIP, the handoff kit including Git bundle, and the key. The ZIP contains confidential encrypted data. The local transfer location under /mnt/data is temporary.

| File | SHA-256 at pause |
|---|---|
| ednet_kt1/study.db | 37c1894d0ee78b8958b764521c105c58b4e4b704ab4768c7382adc0b9b7aa1a7 |
| ednet_kt1/17/last.pt | 41485602cdf632eaa58dffc558d90a167415bea9aa8a50c98136bb05d584979a |
| ednet_kt1/17/best.pt | 05550a3d383eea90fcccbdfa1ed971495831a95b1e82dc67f5b81c14696a2473 |
| HiTSKT-state-encrypted.zip | 727b3fefd75c87abea65c43803f0e20bfae73bd8f2304f0efc4993a9652861cb |

## Restore on a fresh private host

For an intact, paused installation skip extraction and installation and go to **CPU checks**. Never overwrite an existing tree. On a replacement Linux host use Bash, GNU coreutils, tar, GnuPG, unzip with ZIP64, Git, util-linux and a compatible NVIDIA PyTorch base. Allow space for the ZIP, expanded parts, a 39 GB staging tree, a working copy and training headroom. Keep all of these private. Define P, R, W, A, O and B above first. Place the extracted handoff kit under /secure/kit and the key and transfer files under /secure. Run the following blocks in the same shell.

~~~bash
set -euo pipefail
umask 077
export KIT=/secure/kit KEY=/secure/recovery.key PARTS=/secure/parts STAGE=/secure/new-snapshot
cd /secure
sha256sum -c HiTSKT-state-encrypted.zip.sha256
test ! -e "$PARTS"
mkdir -m 700 "$PARTS"
unzip -q HiTSKT-state-encrypted.zip -d "$PARTS"
bash "$KIT/scripts/restore_hitskt_pause.sh" "$PARTS" "$KEY" "$STAGE" "$KIT/reports/pause-20261228/parts.sha256"
~~~

If all archive pieces are already downloaded individually, skip the ZIP commands and point PARTS at that directory. If using the protected local snapshot instead, use `export STAGE="$B/state"` and the kit saved with it. Only install on a host where both target paths are absent. The staged checkout retains the uncommitted originals. Clone its committed history and fast-forward the research branch from the bundle. Leave main untouched.

~~~bash
test ! -e "$R" && test ! -L "$R" || exit 1
test ! -e "$P" && test ! -L "$P" || exit 1
cp -a "$STAGE/hitskt-recovery" "$R"
mkdir -p "$(dirname "$P")"
git clone --no-hardlinks -b research/optuna-optimization "$STAGE/Hitskt/HITSKT-pure-performer-attention" "$P"
cd "$P"
git remote set-url origin https://github.com/Tanishgupta28/HITSKT-pure-performer-attention.git
git bundle verify "$KIT/HiTSKT-pause.bundle"
git fetch "$KIT/HiTSKT-pause.bundle" refs/heads/research/optuna-optimization
git merge --ff-only FETCH_HEAD
git fsck --full --no-dangling
git log -1 --format='%H %s'
~~~

The incremental bundle requires a08f959b6dfbf53bac7a17c262e89f82c2c3cbb4, included in the archived Git history and observed on origin/main. Compare the resulting commit to the handoff receipt. Never reset or switch the live research branch during a run.
### Emergency recovery from the partial Drive copy

The 50 verified pieces include six complete groups and fragments of project and resumed. Use the following only for an isolated recovery check if the complete snapshot is unavailable. This fallback needs the separate handoff bundle and Git base. It restores the interrupted trial, study databases, stores, environment and two controlled winners. The EdNet winner is tracked in the Git base. Missing older checkpoints and raw data make this insufficient for cleanup. Download the six complete groups to PARTS, use a new STAGE and the same KIT and KEY as above. The frozen index records which pieces made it to Drive.

~~~bash
set -euo pipefail
umask 077
mkdir -m 700 "$STAGE"
cd "$PARTS"
for group in protocol active stores winners environment pilot; do
    awk -v p="$group.tar.gpg.part" 'index($2,p)==1' "$KIT/reports/pause-20261228/parts.sha256" | sha256sum --strict -c -
    cat "$group".tar.gpg.part??? | gpg --batch --pinentry-mode loopback --passphrase-file "$KEY" --decrypt | tar -xf - --no-same-owner -C "$STAGE"
done
git clone --no-checkout https://github.com/Tanishgupta28/HITSKT-pure-performer-attention.git "$STAGE/research"
cd "$STAGE/research"
git bundle verify "$KIT/HiTSKT-pause.bundle"
git fetch "$KIT/HiTSKT-pause.bundle" refs/heads/research/optuna-optimization
git switch -c pause-check FETCH_HEAD
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' "$STAGE/hitskt-recovery/env/bin/python" -B scripts/verify_hitskt_pause.py "$STAGE/hitskt-recovery"
~~~

Keep absolute symlinks intact. Do not launch jobs against a staging path. The CPU check reads the explicit recovery directory. Use the full installation above for production.

## Environment and data

The captured virtual environment inherits system packages. The base used Python 3.12.3, NVIDIA PyTorch 2.14.0a0+b2c75dd062.nv26.09, CUDA 13.4 and an H100 MIG slice. Use a compatible host image with the same PyTorch build. The [environment inventory](reports/pause-20261228/environment-versions.txt) records installed distribution versions. The [local pins](reports/pause-20261228/requirements-local.txt) supplement the image. Reuse the restored environment at its original absolute path when compatible. If rebuilding, preserve the old env directory separately and run only on a fresh path.

~~~bash
if [ ! -e "$R/env" ]; then
    python3.12 -m venv --system-site-packages "$R/env"
    "$R/env/bin/python" -m pip install -r "$P/reports/pause-20261228/requirements-local.txt"
fi
cd "$P"
export PATH="$R/env/bin:$PATH" PYTHONPATH="$P" PYTHONHASHSEED=42
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -B -c 'import sys, torch, optuna, numpy, sklearn; print(sys.version,torch.__version__,torch.version.cuda,optuna.__version__,numpy.__version__,sklearn.__version__)'
git -C "$O" rev-parse HEAD
git -C "$A/XlsxWriter" rev-parse HEAD
~~~

Expected Optuna 4.9.0, NumPy 2.1.0 and scikit-learn 1.10.0. The [official adapter](reports/original-hitskt-assist2012/README.md) uses upstream 928441f33a2b67d6e8e49990f26faee1ebd7cf69 with the preserved main.patch and assist2012_adapter.py. XlsxWriter revision 6cb4444f8b38c2fe0a8b7668bb7e94d8f57113b3 is under $A. The optional table renderer needs pdfLaTeX with times, longtable and geometry, and Poppler. Rebuild only on the frozen snapshot with `TABLE_OUTPUT=/secure/new-table python -B reports/pause-20261228/render_table.py`.

### CPU checks

Run from the project root with the environment above, before any continuation. Do not run the reporting status subcommand during verification because it rewrites the reports. Use a normal Python interpreter with assertions enabled. Compare with [CPU restore](reports/pause-20261228/cpu-restore.txt), [split checks](reports/pause-20261228/split-checks.txt) and [verification notes](reports/pause-20261228/verification.txt).

~~~bash
set -euo pipefail
cd "$P"
test -f "$W/ednet-extension/PAUSE"
tail -5 "$W/ednet-extension/queue.log"
for lock in "$W/queue.lock" "$W/data/linear.lock" "$A/worker.lock" "$A/publication.lock" "$W/ednet-extension/report.lock"; do
    test -e "$lock"
    flock -n "$lock" true
done
for s in scripts/ednet_extension.sh "$A/queue.sh" "$A/launch.sh"; do bash -n "$s"; done
CUDA_VISIBLE_DEVICES='' python -B scripts/verify_hitskt_pause.py "$R"
for d in assist2012 junyi ednet_kt1; do
    CUDA_VISIBLE_DEVICES='' python -B reports/research-release/recovery/verify_store.py "$d"
done
df -h /workspace
~~~

The verifier opens the originals read-only and uses a disposable SQLite copy to select #18, check fixed parameters and recover 11 intermediate scores. It loads the model, Adam, CPU RNG states and early stopping from the history and checks saved CUDA RNG data. It performs no optimization. The verifier is specific to the frozen snapshot and should fail after the study advances.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| ASSIST2012 | 3,353,476 | 918,746 | 901,241 |
| Junyi | 8,920,358 | 2,556,773 | 2,456,402 |
| EdNet-KT1 | 49,458,444 | 14,520,975 | 13,429,870 |

Restore the verified stores in preference to rebuilding. Only if a store is missing, use the authorised original input files in a fresh private directory. Run the following in a subshell with R pointing to that separate copy. Compare file hashes and ordered event IDs before adopting any replacement. Retain ASSIST2012 timestamp restrictions and the Junyi and EdNet first-session exclusions. See the [preprocessing record](reports/HITSKT_OPTIMIZATION_PLAN_2026-12-16.md).

~~~bash
(
set -e
export R=/secure/rebuild-inputs
python -B scripts/preprocess_assist2012.py "$R/assist.zip" "$R/assist2012"
python -B -m ktbench.data.flat junyi "$R/Junyi.csv" "$R/junyi"
python -B -m ktbench.data.ednet --kt1-zip "$R/EdNet-KT1.zip" --contents-zip "$R/EdNet-Contents.zip" --output-dir "$R/ednet_kt1"
for d in junyi ednet_kt1; do python -B scripts/build_session_store.py "$R/$d" "$R/$d/session_store"; done
for d in assist2012 junyi ednet_kt1; do python -B reports/research-release/recovery/verify_store.py "$d"; done
)
~~~

## Only after the research pause is lifted

Use the allocated GPU environment. Allow at least 13 GiB free for the extension and maintain enough headroom for future checkpoints. No jobs should be running, the five locks should be free, and all checks above should pass. Do not manually edit the SQLite records, remove the marker or use the old supervisor. The worker acquires the queue lock and clears the marker. Run once.

~~~bash
cd "$P"
bash scripts/ednet_extension.sh resume
tail -F "$W/ednet-extension/queue.log" "$W/ednet-extension/train.log"
~~~

Confirm trial 18 reuses directory 17 and continues at epoch 12. The runner restores last.pt including model, Adam, history and RNG. best.pt is the selection checkpoint. Invocations sample with seed 42 plus the prior record count, using the same median pruner and plan. If the continuation differs or a shell error recurs, request an epoch-boundary stop from another terminal with `bash scripts/ednet_extension.sh stop`, wait for PAUSED and check the locks and log. Do not run an additional trial to repair a failed launch. ASSIST2012 and Junyi CLA studies, the initial EdNet block and #5/#6 are finished.

After FINISHED and ten closed extension attempts, launch the official ASSIST2012 comparison once from the repository. Its queue checks counts, locks, existing results and 12 GiB free space. It starts a first fit using width 256, four heads, FF 2048, dropout 0.1, LR 5e-5, cap 64, 16 sessions, action size 64 including EOS, seed 42, maximum 100 epochs and patience five.

~~~bash
cd "$P"
grep -q ' FINISHED$' "$W/ednet-extension/queue.log" || exit 1
test ! -e reports/original-hitskt-assist2012/final_results.json || exit 1
nohup setsid bash "$A/queue.sh" </dev/null >>"$A/queue.log" 2>&1 &
tail -F "$A/queue.log" "$A/train.log"
~~~

After the official evaluation check coverage of 901,241 targets, the selection digest and epoch history. Run `python -B reports/original-hitskt-assist2012/publish.py` only after final_results.json exists. Review updated comparisons, tables and reports manually. The former automatic publisher is disabled.

## Remaining analysis and known gaps

Follow the [analysis protocol](reports/linear-stage/methodology.md). Use frozen validation IDs and compare 1, 3, 5, 10 and 15 prior sessions. The primary retention contrast is BCE at one versus fifteen for targets with at least fifteen prior sessions. Stratify by elapsed time and skill history. Use 2,000 paired student bootstrap draws. For stability compare same-seed uninterrupted and restarted batches, gradients, optimizer moments and trajectories. Then pair seeds 42–46, reuse eligible seed 42 runs and collapse identical EdNet models. Freeze contrasts before further evaluation. No retention or multi-seed runs have started.

EdNet width 256 exhausted memory. Standalone EdNet width 64 and ASSIST2012 LR 1e-5 controls are pending. Junyi replay matched AUC but four threshold metrics missed tolerance. Original per-target scores are unavailable. EdNet DKT and four ablations lack verified full test results. The zero-byte historical DKVMN metrics file is preserved. No test scores have been imputed.

## Publication and storage

The local research branch is research/optuna-optimization. Remote publication is blocked by unavailable Git authentication and connector HTTP 403. The observed GitHub repository size was 866,628 KiB. Git LFS is unavailable locally and quota could not be confirmed. Keep databases, recovery keys, original inputs, student records, machine logs and new large model files out of Git. After write access is restored, verify the branch and push only the reviewed commits.

~~~bash
git branch --show-current
git push -u origin research/optuna-optimization
git rev-parse HEAD
git ls-remote --heads origin refs/heads/research/optuna-optimization refs/heads/main
~~~

Require matching local and remote branch hashes. Never force-push or merge into main. The handoff receipt records the post-commit hash and storage measurements. At freeze, the workspace volume was about 224 GiB with 133 GiB used and 91 GiB available. The protected state occupies about 36.13 GiB on the same volume. The full encrypted part set is 33,158,778,961 bytes. Google Drive verified 4,722,706,405 bytes in 50 parts, leaving 28,436,072,556 bytes in 286 parts unconfirmed after the quota error. Complete transfer to durable private storage and verify all hashes, key access, Git bundle and a fresh restore before considering cleanup.

**Safe to delete now — nothing.** The two possible future cleanup targets are only /workspace/Hitskt/HITSKT-pure-performer-attention/ and /workspace/hitskt-recovery/ (about 36.13 GiB combined before documentation, subject to filesystem accounting). Preserve the protected copy, the parent directories and unrelated projects. No deletion was performed.
