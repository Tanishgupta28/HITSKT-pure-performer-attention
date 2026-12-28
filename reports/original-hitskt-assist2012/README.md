# Original HiTSKT on ASSIST2012

The [official source](https://github.com/pokerme7777/HiTSKT/tree/928441f33a2b67d6e8e49990f26faee1ebd7cf69)
was cloned to `/workspace/hitskt-recovery/original-hitskt` from branch main.
The run uses commit `928441f33a2b67d6e8e49990f26faee1ebd7cf69`.
The model, sublayers, masks and attention files are byte-identical to that commit.
The entry point checks both the import locations and their Git object hashes.
Original scaled dot-product softmax, session distance weighting, positional
encoding, four attention stages, question-attempt embeddings, and sigmoid
output are unchanged. The unused upstream embedding is included in the count
of trainable parameters. No project model was substituted.

## Adapter and compatibility

- The only changes in the clone are `main.patch` and a new `assist2012_adapter.py`.
  The patch parses learning rate and dropout as floats and adds the ASSIST2012
  dispatch, seed and CPU verification option. Other dataset entry points stay intact.
- The adapter replaces the upstream CSV loader and epoch loop for ASSIST2012.
  It uses the existing Python 3.12.3 / NVIDIA PyTorch 2.14.0a0 CUDA 13.4 environment.
  The original layers require no downgrade or changes. Metrics collect detached
  batches on one device and move to CPU once per split. Adam is unchanged.
  Checkpoints use state dictionaries compatible with weights-only loading.
- Exactly the requested flags appear in `launch.sh` and `preflight.json`.
  The project seed helper initializes Python, NumPy, CPU and GPU RNGs with 42,
  disables cuDNN benchmarking and requests deterministic algorithms in warning
  mode. Batch permutations use a CPU generator seeded by 42 plus epoch.
  Exact bitwise equivalence across platforms is not claimed.
- Only the workbook writer uses an isolated XlsxWriter checkout under
  `/workspace/hitskt-recovery/original-assist2012/XlsxWriter`, revision
  `6cb4444f8b38c2fe0a8b7668bb7e94d8f57113b3`. No installed GPU package was changed.

## What is matched

The source is the verified ASSIST2012 store in
`/workspace/hitskt-recovery/assist2012/session_store`. File hashes and ordered
target IDs are checked against the project's ASSIST2012 verification manifest.
We retain every split, student, session, and target, including first sessions
with empty history. Sessions follow the project's ten-hour inactivity rule.
All timestamps within a student increase strictly. The input contains only
the same student's previous 15 sessions plus the official session terminator.
Histories may use already observed earlier answers during rolling evaluation.
The question counter is the one-based occurrence within the student and problem,
computed by stable chronological rank without using outcomes. Vocabulary sizes
follow upstream global ID maxima plus three. The maximum attempt index is 21.

The official action size of 64 reserves the last slot for EOS. The upstream
loader would discard earlier targets for long sessions and skip first sessions.
Instead, history uses the last 63 interactions, and the first target window
scores up to 63 actions. Every subsequent window shifts one step and scores
only its newly arrived last action. No context action is scored twice. Correctness
starts with BOS 5 and shifts one place, with PAD 2, action EOS 3 and session EOS 4.
No later session, current response or future response enters the current prediction.
The preflight directly checked the attention weights for causal and padding masks
and tested prediction invariance after perturbations. Padding-only action outputs
are discarded by session masking. The test view is built only after validation
selection and checkpoint locking. Train and validation targets are disjoint.

The original training objective is summed per-batch BCE on probabilities.
Reported BCE is total BCE divided by scored targets. The project uses mean masked
BCE with logits. The official run uses batches of 64 windows, including a shorter
last batch. The causal model uses a maximum of 64 examples and a 32,768-token
budget, with variable-length context. The width, head count, feed-forward size,
depth, base learning rate, dropout, nominal batch size, prior session count,
Adam, seed, epoch ceiling, validation criterion and patience match the causal
baseline. The selected causal configuration additionally uses LR 0.001.
These are model-system comparisons. Windowing, reduction, embeddings and other
implementation differences preclude an attention-only causal claim.

## Execution and evidence

The separate queue checks for the EdNet extension completion marker, ten closed
attempts and exclusive queue and training locks. It never launches a study or
reruns a completed original fit. The live run directory is
`/workspace/hitskt-recovery/original-assist2012`. It contains the preflight and
training logs, the best weights (`best.pt`) and a rolling checkpoint (`last.pt`)
with Adam state, RNGs and epoch history. The copies of both shell scripts and
the adapter in this report accompany the clone patch. From the project root,
`CUDA_VISIBLE_DEVICES='' bash /workspace/hitskt-recovery/original-assist2012/launch.sh --verify-only`
performs the CPU checks. The queue script is for an unfinished run only.

Selection uses strictly higher validation ROC-AUC, patience five, minimum delta
zero, maximum 100 epochs. The best epoch is reloaded and hashed before held-out
evaluation. Accuracy, precision, recall and F1 use probability >= 0.5.
The training timer includes setup, train/validation metrics and checkpoint I/O,
excluding queue time and test. Epoch time excludes saving. GPU peaks are
PyTorch allocated and reserved memory, not whole-host usage.
