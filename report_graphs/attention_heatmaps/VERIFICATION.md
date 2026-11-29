# Verification

Run status: **partial**. Largest absolute attention-output reconstruction error including the original output projection: **8.58306884765625e-06**.

Float32 output comparison tolerance: `atol=2e-05`, `rtol=2e-05` per element. Full-row coefficient normalization tolerance: `atol=2e-6`, `rtol=2e-6`. Hook prediction parity is required to be exactly zero. Target/future response intervention comparisons use `atol=1e-6`, `rtol=1e-6` on logits.

Every processed attention call verifies finite nonnegative coefficients, exactly zero future and padded-key weights, complete valid-row normalization with the original `1e-6` clamp, coefficient-times-value reconstruction before projection, and reconstruction after the original projection and final query mask. The check covers all historical session batch elements, all heads, all valid positions, EOS/BOS, and padded positions. Figures are exported only after model prediction parity and response-causality checks pass. Model parameters and architecture are unmodified. Each PNG is decoded and its resolution and every matrix-cell color checked. Each CSV/NPY is read back and compared to the actual plot array.

- **ASSIST2012**: experiments/hitskt/assist2012/full/best_model.pt (SHA-256 7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e)
- **ASSIST2012**: data/processed/assist2012/full/session_store/ (complete historically fingerprinted store)

The [manifest](reproducibility_manifest.json) and each student's `verification.json` contain the actual per-call maximum errors, complete dimensions, omitted positions, row-sum ranges, color scales and fingerprints. Unavailable datasets have no numerical reconstruction result. Research observations must be limited to verified datasets.

| Dataset | Component | Maximum error before output projection | Maximum error after output projection | Maximum full-row normalization error |
|---|---|---:|---:|---:|
| Junyi | Action Encoder | 9.53674316e-07 | 1.43051147e-06 | 5.36441803e-07 |
| Junyi | Session Encoder | 1.1920929e-06 | 8.34465027e-07 | 3.57627869e-07 |
| Junyi | Correct/Padding Encoder | 1.07288361e-06 | 8.34465027e-07 | 7.15255737e-07 |
| Junyi | Decoder cross-attention | 1.66893005e-06 | 9.53674316e-07 | 4.76837158e-07 |
| EdNet-KT1 | Action Encoder | 2.86102295e-06 | 8.58306885e-06 | 5.96046448e-07 |
| EdNet-KT1 | Session Encoder | 2.86102295e-06 | 7.62939453e-06 | 3.57627869e-07 |
| EdNet-KT1 | Correct/Padding Encoder | 1.43051147e-06 | 3.81469727e-06 | 4.17232513e-07 |
| EdNet-KT1 | Decoder cross-attention | 9.53674316e-07 | 7.15255737e-07 | 4.76837158e-07 |
