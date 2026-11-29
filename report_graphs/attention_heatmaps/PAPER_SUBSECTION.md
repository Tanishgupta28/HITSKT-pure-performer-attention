# Attention Heatmaps

We visualize internal attention coefficients of the validation-selected HiTSKT benchmark to examine how its hierarchy weights available information. For each head, the trained query and key projections are transformed by \(\phi(x)=\mathrm{ELU}(x)+1\). Although inference computes linear attention using prefix sums, equivalent coefficients can be reconstructed as
\[
a_{ij}=\frac{\mathbf1[j\le i]m_j\,\phi(q_i)^\top\phi(k_j)}
{\max\{\phi(q_i)^\top\sum_{t\le i}m_t\phi(k_t),10^{-6}\}},
\]
with padded queries set to zero. Multiplying these coefficients by the original projected values and applying the original output projection reproduces the model's attention output within the documented floating-point tolerance. This formulation does not use softmax or FAVOR+ random projections.

The lower triangle expresses the permitted chronological information flow: a query cannot attend to a future key. The Action Encoder weights completed exercise interactions; the Session Encoder weights completed session representations. Correct/Padding inputs contain previous outcomes through a one-position shift, while the Decoder uses target-question queries and shifted-correctness memory keys. Consequently the Decoder's diagonal is permitted without exposing the target answer. Special tokens and the configured historical context remain in inference; cropped figures are not renormalized.

Five test-cohort students are selected deterministically for each available dataset, without inspecting attention. The representative is the first eligible student; other students and individual heads appear in the supplement. These are observational case studies drawn from genuine held-out sessions, rather than estimates of population-level dataset differences.

For Junyi, the representative Action mean diagonal ranges from 0.04981 to 1.00000. For its fifteenth query, the largest coefficient is assigned to historical exercise 4; the five most recent displayed keys receive total weight 0.32017. The displayed Correct/Padding row sums range from 0.06350 to 0.11926, reflecting omitted BOS and intervening key positions. Full head matrices and per-student statistics accompany the figures.

For EdNet-KT1, the representative Action mean diagonal ranges from 0.03237 to 1.00000. For its fifteenth query, the largest coefficient is assigned to historical exercise 9; the five most recent displayed keys receive total weight 0.36907. The displayed Correct/Padding row sums range from 0.06218 to 0.46836, reflecting omitted BOS and intervening key positions. Full head matrices and per-student statistics accompany the figures.

The requested three-dataset comparison is incomplete because some original dependencies are unavailable. We make no observed-pattern claim for unavailable datasets and provide no fabricated comparison panel.

<!-- component-observations -->
For Junyi, the last displayed Session Encoder query is historical session 7; its largest coefficient is 0.17078 on historical session 6. The terminal Session EOS query, retained in the full matrix, assigns weight 0.12017 to its own EOS key. At the last displayed Decoder query, target-session exercise 145, the full BOS-memory coefficient is 0.00833, and the displayed key subset retains total weight 0.12185.

For EdNet-KT1, the last displayed Session Encoder query is historical session 7; its largest coefficient is 0.23765 on historical session 3. The terminal Session EOS query, retained in the full matrix, assigns weight 0.11645 to its own EOS key. At the last displayed Decoder query, target-session exercise 16, the full BOS-memory coefficient is 0.28692, and the displayed key subset retains total weight 0.96903.
<!-- /component-observations -->

Attention weights describe internal information weighting. They do not by themselves establish causal feature importance or actual skill mastery. These attention matrices are distinct from the earlier knowledge-state heatmaps, which visualized predicted correctness over skill-specific question banks.
