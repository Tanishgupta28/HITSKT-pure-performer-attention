# Dependency recovery

The original model and experiment records were read from main at `dd196b3c964552df119d8f8f62e31296cd64c970`. The three requested results are epoch 23 / AUC 0.7329927471443225 for ASSIST2012, epoch 32 / 0.7978262055191263 for Junyi, and epoch 30 / 0.7693648364413692 for EdNet-KT1. The additional ASSIST2017 HiTSKT row is outside this request.

## ASSIST2012 checkpoint: not recovered

All six remote branch tips, their expected-checkpoint-path histories, the one tag and release, and the complete 343-commit reachable history were inspected. The expected checkpoint path has no commits on any of those branches. Enumerating added/deleted paths across the complete history also found no ASSIST2012 checkpoint. The release contains a 182,158-byte encrypted Junyi input extract, not an ASSIST2012 model. The allowed Actions run listing returned zero workflow runs. The connector rejected the direct artifacts endpoint, so inaccessible or expired artifacts cannot be ruled out. See [repository_recovery_audit.json](repository_recovery_audit.json) for the searched refs and precise scope.

The missing model is `experiments/hitskt/assist2012/full/best_model.pt`, SHA-256 `7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e`. It must be recovered from the original training workspace or an exact backup. The [experiment report](../../reports/ASSIST2012_EXPERIMENT_REPORT.md) explicitly keeps local checkpoints outside Git. Public ASSIST2012 source data can be processed using the existing `scripts/preprocess_assist2012.py`, but reconstructing data cannot recover the trained parameters. No alternative checkpoint or newly trained model is used, and no ASSIST2012 attention image is generated without that dependency.

## Junyi: original data reconstructed

A local copy of the [original authors' Junyi CSV](https://github.com/pokerme7777/HiTSKT/tree/main/dataset) matches SHA-256 `8a18000806279ae4feae90a94a5af75b7688f2e4ba666c9a0662c75e1a404b6a`. The repository's unchanged `ktbench.data.flat` and `scripts/build_session_store.py` reconstructed the full dataset. Windows CRLF was converted to LF in the newly generated `_SUCCESS` and `metadata.json` text files. All eleven resulting store hashes, including every numerical array, match the prior knowledge-state manifest exactly. The checkpoint hash is `2308c5bf0c850da1e55daf802a0853a30fac45eeed071c7162c68fc17bfa3bdd`.

```bash
python -m ktbench.data.flat junyi /path/to/Junyi.csv data/processed/junyi/full
python scripts/build_session_store.py data/processed/junyi/full data/processed/junyi/full/session_store
```

## EdNet-KT1: official full archives

The [official EdNet repository](https://github.com/riiid/ednet) links the [KT1 archive](https://drive.google.com/file/d/1AmGcOs5U31wIIqvthn9ARqJMrMTFTcaw/view) and [contents archive](https://drive.google.com/file/d/117aYJAWG3GU48suS66NPaB82HwFj6xWS/view). Both were downloaded into the private work directory. Their SHA-256 hashes are `0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535` and `aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7`, respectively. The existing verified checkpoint hash is `58d4b1f393d0fa8ec372ba8bcc00cc8b7168d37817d4badfd26ee42abffd03c8`.

The unchanged full preprocessing path was started. A focused Arrow-based session-store rebuilder is also supplied as `../rebuild_ednet_attention_store.py`: it reuses the original mappings, sorted source-student order, unanswered filter, session rule and splits, while avoiding unrelated descriptive audit tables. Fifty genuine source-student parses were compared against the original parser, with exact agreement in all six consumed fields. A rebuilt store is accepted only if **all eleven historical store fingerprints match**. Full-length source-aligned elapsed-time and bundle arrays support the same availability checks without uploading private raw data. The inference manifest records which verified data route was actually used.

The focused rebuilder skips files whose first-to-last timestamp span is below 40 hours: in the accepted immutable source, whose original full preprocessing report records zero nonmonotonic transitions, five sessions separated by four gaps of at least ten hours are impossible within a shorter span. This necessary eligibility filter does not relax the cohort definition. Exact final fingerprints remain the acceptance criterion. The earlier general preprocessing attempt was stopped; its incomplete output is never used for inference.

Source-code comparisons normalize only CRLF to LF to account for Windows checkout conversion. The inference manifest records both raw and normalized source hashes. Checkpoints, numerical stores and all publication artifacts are always hashed as unmodified bytes.

```bash
python report_graphs/rebuild_ednet_attention_store.py \
  --repo-root . --kt1-zip /path/to/EdNet-KT1.zip \
  --contents-zip /path/to/EdNet-Contents.zip \
  --output data/processed/ednet_kt1/full/session_store
```

Raw datasets, processed stores, timing arrays and checkpoints stay outside the publication commit. EdNet is released by Riiid under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
