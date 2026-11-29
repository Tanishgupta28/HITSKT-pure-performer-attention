# Observed component patterns

These values use the mean across trained heads for the representative student_01. Each quantity is recomputed from a verified full NPY, including special-token mass.

| Dataset | Historical sessions | Peak key at last real Session query | Session EOS self-weight | Last displayed Decoder query | Full BOS coefficient | Displayed Decoder mass |
|---|---:|---:|---:|---:|---:|---:|
| Junyi | 7 | 6 | 0.12017 | 145 | 0.00833 | 0.12185 |
| EdNet-KT1 | 7 | 3 | 0.11645 | 16 | 0.28692 | 0.96903 |

For Junyi, the last displayed Session Encoder query is historical session 7; its largest coefficient is 0.17078 on historical session 6. The terminal Session EOS query, retained in the full matrix, assigns weight 0.12017 to its own EOS key. At the last displayed Decoder query, target-session exercise 145, the full BOS-memory coefficient is 0.00833, and the displayed key subset retains total weight 0.12185.

For EdNet-KT1, the last displayed Session Encoder query is historical session 7; its largest coefficient is 0.23765 on historical session 3. The terminal Session EOS query, retained in the full matrix, assigns weight 0.11645 to its own EOS key. At the last displayed Decoder query, target-session exercise 16, the full BOS-memory coefficient is 0.28692, and the displayed key subset retains total weight 0.96903.

Action figures show the first 15 exercises of a completed session; their early diagonal and row sums reflect the permitted prefix. The Action EOS summary can attend to later exercises in that completed session, which are available before the target session. Session plots show real historical queries and omit the terminal EOS query; the full matrix records the actual summary-token weights. Correct/Padding and Decoder crops can omit different amounts of context, so their displayed color intensity and row mass cannot alone establish dataset differences. The paper subsection reports Action and Correct/Padding observations and includes the Session and Decoder observations above. These selected cases describe internal weighting, without establishing causal importance, population differences or actual mastery.
