# Figure captions

**Junyi primary.** Mean across 2 trained Action Encoder heads for the first 15 chronological interactions in a completed historical session of deterministic test-cohort student_01. Rows are query exercises; columns are historical exercise keys. ELU+1 coefficients use the original causal masks and denominator, with the complete original history retained during inference. The upper triangle is exactly zero. Colors use a common linear [0,1] Reds scale.

**EdNet-KT1 primary.** Mean across 2 trained Action Encoder heads for the first 15 chronological interactions in a completed historical session of deterministic test-cohort student_01. Rows are query exercises; columns are historical exercise keys. ELU+1 coefficients use the original causal masks and denominator, with the complete original history retained during inference. The upper triangle is exactly zero. Colors use a common linear [0,1] Reds scale.

**Component/head supplements.** Attention in the Action and Session self-attention stages, shifted Correct/Padding self-attention, and Decoder cross-attention. Correct/Padding crops omit BOS without renormalizing; Decoder keys explicitly include BOS. Full matrices retain the special tokens. Students 02–05 use the same deterministic rule and color scale.

**Combined available-dataset comparison (Junyi, EdNet-KT1).** Representative Action Encoder means for the verified datasets, using the same 15-exercise crop and fixed [0,1] Reds scale. Each panel is an individual selected student's case; differences do not estimate population-level dataset effects. ASSIST2012 is omitted when its checkpoint is unavailable.
