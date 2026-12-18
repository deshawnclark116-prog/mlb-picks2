# Original margin architecture shooting correction — winner test
Successful workflow 50400573941, artifact 17271569044. 8,620 non-neutral prior-only historical training rows (2024–25); same HGB architecture and same matched training set in all three fits. Fixed revisions: (1) replace the two subtractive eFG matchup inputs with additive offense+opponent-allowance inputs; (2) same sign correction plus prior-only shot opportunity features. For exact archive testing, transfer the paired historical-model margin delta bounded to six points to the original immutable probability in z-score space using original SD; protect original 80%+ and uncovered/neutral games. Historical evaluations use original-like reconstruction, not the exact deployed model or original 2023–26 training corpus; target and prior UTC day excluded. Three software tests passed. No production changes.

| Competitive cohort | Original | Sign repair | Sign repair + volume |
|---|---:|---:|---:|
| 2026 paired reconstructed | 2144/3408 | 2144/3408 | 2170/3408 |
| 2027 paired reconstructed | 304/502 | 305/502 | 310/502 |
| Exact archive (all 456) | 276/456 | 278/456 | 278/456 |
| Exact eligible subset (379) | 230/379 | 232/379 | 232/379 |

Volume repair exact: 21 fixed, 19 broken, 40 flips, +2 correct, competitive Brier improves 0.230681 to 0.227846. Exact original bands: 50–60 82/162 to 83/162; 60–70 91/156 to 92/156; 70–80 103/138 unchanged; 80%+ 394/422 unchanged by design. Sign-only exact Brier worsens to 0.233545, reject. Volume historical competitive Brier 0.225019 -> 0.223020 and 0.233474 -> 0.225663. Unrestricted paired reconstruction volume gains +27 and +5 competitive wins, consistent direction but not a production-equivalent test. Nominal paired binomial p on exact changed winners 0.875 (independence assumption not assured); net gain not reliable statistical evidence. Historical cohorts and exact archive previously examined, so no independently replicated improvement; no deployment or fresh frozen forecasts. Record progress and next: use new receipt dates not used in development, require an adequately sized prospective comparison, and investigate the specific 19 newly broken winner decisions.
