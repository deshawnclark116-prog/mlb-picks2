# Opponent-adjusted dynamic rotation and home-side diagnostic, Dec 18
Research only. Original immutable 950 T24 receipts, 878 grades; historical quote coverage 683; exact fixed two-sided -300/+300 cohorts. Full source quote artifact: GitHub action 50408523134 / artifact 17276596864. Model never consumes prices. At each receipt train solely on grades strictly earlier than first seen timestamp (14-day recency half-life, strong fixed ridge penalties). Predict separate offense and allowance score residuals with expected (prior three-game) rotation exposures, not observed current lineups or individual defensive assignments. Compare mechanical baseline, team-only, rotation, and pooled style interactions; no price or result leakage for per-receipt fit. Previously inspected archive and research choices are not independent validation.

| Fixed closing cohort | Original wins | Dynamic team | Dynamic rotation | Market favorite |
|---|---:|---:|---:|---:|
| Dec 2–17 (268) | 150 | 155 | 159 | 153 |
| Dec 2–17 original 50–69% (183) | 92 | 98 | 102 | 99 |
| Dec 8–12 (88) | 47 | 49 | 51 | 45 |
| Dec 13–17 (40) | 24 | 23 | 23 | 25 |

Target 50–69% group: rotation fixes 29 misses, breaks 19 wins, exact paired two-sided binomial p=0.1934 (not conclusive). Full opening cohort n=272 original 153, rotation 165; 50–69% n=183 original 91, rotation 105. Holdout opening n=42 original 26, rotation 24. No promotion. Pooled style model worsened holdout. Direct player effect relative to team-only small and uncertain.

Home designation skew: 203/268 original home selections, 186/268 rotation, actual home wins 141/268. Nonneutral closing n=247, original home selections 190 vs actual 128; original winners 139, rotation 147. The rotation changes to away corrected 23 vs broke 10 on all 268, changes to home corrected 6 vs broke 10. Prequential home margin residual recalibration reduces home selections to 180/247 but does not improve wins (139). Post-hoc away-only rotation gate 151/247 vs 139/247 (validation 50/78 vs 44/78; holdout 23/36 vs 22/36); this rule was derived after seeing the same outcomes and is not confirmed. Do not promote or treat as a betting strategy. The new hypotheses are frozen separately before tip for prospective test. 26 future receipts frozen, 21 previously observed source quotes, 10 fixed two-sided competitive games. No new quote availability or execution verified; no wagers, no production changes. Three unit tests passed, checking strictly previous grade availability, future-grade invariance and distinct attack/allowance features.
