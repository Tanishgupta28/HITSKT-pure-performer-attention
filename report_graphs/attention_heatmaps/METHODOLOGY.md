# Methodology

For each head, actual linear projections from the unmodified trained forward pass give
\(q_i=\phi(W_Qx_i), k_j=\phi(W_Kz_j), v_j=W_Vz_j\), where \(\phi(x)=\mathrm{ELU}(x)+1\).
The equivalent coefficient is

\[
A_{ij}=m_i^Q\,\mathbf1[j\leq i]\,m_j^K\,
\frac{q_i^\top k_j}{\max(q_i^\top\sum_{t\leq i}m_t^K k_t,10^{-6})}.
\]

This uses the original prefix-sum denominator, causal mask, key mask and query mask. There is no softmax, random feature map, FAVOR+ projection or square-root scaling. The exact head output is \(\sum_j A_{ij}m_j^Kv_j\); concatenate heads, apply the original output projection and query mask. Hooks observe real q/k/v projections and output-projection inputs during inference; all model modules run in evaluation mode. Coefficients are reconstructed in query chunks while every original input, special token and permitted historical session remains in the original model computation.

## Architectural interpretation

- **Action:** exercise interaction embeddings (question + skill + observed response), within a completed historical session. Display its first 15 actions. Action diagonal weights legitimately include that historical exercise's response; these are completed history, not target answer inputs.
- **Session:** completed session EOS representations. Display every retained real historical session, up to 15; hide the terminal session EOS in the figure but retain it in the full matrix and computation.
- **Correct/Padding:** the completed-history state plus shifted correctness embeddings. Display the second through sixteenth eligible response-group starts; a tick rN identifies the previous outcome at shifted position N. BOS at position 0 and intervening positions are omitted from the crop. Rows generally sum below one because all omitted valid keys remain in the original denominator. These are already available outcomes, rather than answers to the corresponding target prediction.
- **Decoder:** target question + skill + position queries attend to encoded shifted-correctness memory. Display the first fifteen eligible response-group starts. Query tick qN is target-session exercise N; key tick rN is the memory at shifted position N, and BOS labels position 0. This is cross-attention, not direct exercise self-attention. The inclusive causal diagonal is safe because correctness has been shifted.

Every full NPY contains all valid positions, including special tokens, for the selected batch element and attention layer. All other historical batch elements and all padding are numerically verified too. Full valid rows sum to their unclamped denominator divided by the clamped denominator; padded-query rows are zero. Crops are never renormalized. EOS is after all displayed queries and cannot influence them through causal attention. Correct/Padding's omitted BOS contribution is explicitly retained in normalization. The mean uses an unweighted arithmetic mean across trained heads within one layer, never across students or datasets.

## Deterministic selection and availability

Rank test-cohort learners by SHA-256('42:<processed learner ID>'), digest-byte order. For each learner choose the earliest test session with >=16 available response-group boundaries and at least one historical session of >=15 actions, retaining the original last <=15 completed sessions. Merge equal target timestamps (and adjacent same-bundle EdNet rows) into response groups. Require all retained historical outcomes to be available before the target begins. Only group-start queries with all previous outcomes available are display-eligible. EdNet availability uses prefix-max delivery-plus-elapsed closure; exclude recurring noncontiguous bundles. Select the latest retained historical session of >=15 actions for the Action plot. Use its first 15 actions, all real historical sessions for the Session plot, shifted the second through sixteenth eligible group-start positions for Correct/Padding, and the first fifteen for Decoder. These target-level positions may be nonconsecutive; the complete original target session is preserved and crops are not renormalized. Take the first five eligible distinct learners; student_01 is representative. Selection never consults model outputs or attention values.

The benchmark holds out later sessions within learners; these are held-out test interactions, not necessarily unseen student identities. Displayed target queries start response groups, so tied current-group outcomes are excluded by the original positional causal mask. EdNet timing comes from the original processed shards or the full-length source-aligned auxiliary arrays created by the verified rebuilder. Its bundle completion is estimated by delivery plus elapsed time, not an exact feedback timestamp. No causal claim about unobserved feedback timing is made. All target-session actions remain in inference, with causal masks ensuring later actions cannot affect earlier displayed queries.

On Windows the script imports the exact original HiTSKT/Performer source modules through a package namespace, bypassing only the unrelated RKT imports in the package initializer that require Unix resource. No HiTSKT class, trained parameter or forward implementation is replaced.

All PNGs use Reds, fixed linear limits [0,1], nearest-neighbor rendering, and 600 DPI by default. The exact plot arrays are read back from lossless numerical exports and checked; each cell center in each individual PNG is compared to the expected colormap byte value. Source, checkpoint, store and output hashes are recorded. No visual reference image was present among this chat's supplied files; styling follows the written figure specification.
