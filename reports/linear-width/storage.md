# Storage audit for HiTSKT with Causal Linear Attention

20 December 2026, before training. The mounted workspace reported 221.40 GiB total, 196.84 GiB used and 24.56 GiB free by df. Summing live directories on that mount by du accounted for about 67.48 GiB. The rest cannot be assigned precisely from a client mount. Project totals appear in storage.csv. Private filesystem listings are excluded.

## Source of the change

The 19 December daily snapshot included approximately 160.75 GiB for an unrelated workload. HiTSKT and its recovery tree accounted for about 13.53 GiB on the live mount. Snapshots may retain blocks that are no longer live. Shared blocks, snapshot retention and quota accounting cannot be disentangled from df and du alone. Snapshot sizes must not be added to live usage as independent bytes.

## Project inventory

Raw inputs 5.10 GiB, core session stores 1.68 GiB, timing arrays 1.23 GiB, other preprocessing files 0.19 GiB. Historical best checkpoints 1.28 GiB, historical last state 0.94 GiB, prior stage best files 0.82 GiB and additional last states 1.29 GiB. Outputs and logs used about 60 MiB and caches 48 MiB. See storage.json for Git, environment and other categories. Allocated file blocks are counted once per inode. Best files hard-linked to last count only once. The audit found no separate byte-identical checkpoint copies by SHA-256, and no leftover project .tmp, .link or .part files. Python bytecode and pytest caches are regenerable but savings would be negligible. No cleanup is needed or proposed. No previous data, caches, checkpoints, snapshots or other users' files were removed.

## Admission and management

New best.pt contains inference weights, model and experiment configuration, epoch and validation AUC. Last.pt retains the complete resume state including weights, Adam, RNGs and the epoch history used to reconstruct patience. A same-directory temporary file and atomic replacement protect each save. The next resume repairs a missed best save if the newest epoch improved. Historical files are untouched. This saves roughly two thirds of a best file when best and last differ. At a new best the old hard-link strategy used fewer bytes, but the compact best is independently portable. The queue checks for 12 GiB free on admission. Each epoch checks for 10 GiB plus 16 bytes per parameter and 64 MiB overhead. A shortage stops the job without changing the training configuration.

For P parameters, allow about 16P bytes persistent and 28P during a replacement including old last, best and new last. All six proposed non-baseline widths together would retain about 0.56 GiB before logs. Five new ASSIST2012 learning rates at 84,014,081 parameters each would retain 6.26 GiB. Add 0.94 GiB temporary for the largest save and 1 GiB log/serialization margin. Even the complete proposed grid is under 9 GiB additional, within the initial free space after a 10 GiB reserve. The EdNet-KT1 width 256 memory failure further reduces disk needs. This projection excludes any future full Optuna study. The resource log records sampled free bytes and GPU MiB every 20 seconds.

## After the runs

At 09:02 UTC on December 21 the mount reported 113.54 GiB free, versus 24.56 GiB on admission. Live projects and filesystem accounting changed during the long run. The increased free space was external to this work. No cleanup was performed. The stage directory occupied 5,791,498,240 allocated bytes (5.39 GiB) at the post-run measurement, mostly eight checkpoint pairs. The minimum sampled free space was 17.76 GiB. Each new best file was loaded for inference compatibility and each last file checked for complete finite training state. SHA-256 fingerprints are recorded in weights.sha256. Space for the two pending controlled runs should be rechecked immediately before launch. Allow approximately 2.3 GiB including a temporary save for an ASSIST2012 trial, plus the 10 GiB reserve.
