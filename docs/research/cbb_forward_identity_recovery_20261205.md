# CBB forward identity recovery — December 5, 2026

Read-only audit run 47543390962 succeeded. No forecasting model changes or production deployment. Two neutral-site fixtures, 401920536 (Louisville/Creighton) and 401925830 (North Texas/Drake), had home/away reversed between first-seen receipts and both current schedule parquet and ESPN live scoreboard. All three original frozen graders failed globally with final identity mismatch. Exclude these receipts rather than infer a corrected prediction. Preserve bytes and strict identity check.

## Recovered first-seen comparative results
| Family | Same games | Champion | Best accuracy arm | Brier champion / arm |
|---|---:|---:|---|---|
| v4 fixed nine | 67 | 53 | graph_direct 56 | .12381529 / .11680846 |
| v5 distinct | 53 | 42 | component_half_blend 44 | .12314352 / .12359562 |
| v6 independent | 50 | 40 | independent_joint 42 | .12438295 / .11960756 |

Competitive champion 60–80% subset: fixed-nine 17/22 champion, graph_direct 16/22, roster_blend and v2_margin 18/22; independent family 12/16 champion, independent_joint 13/16 with Brier .14591191 vs .16896373. No promotion: small sample, multiple comparisons, capture timings not matched, family cohorts overlap.

## Recent champion (exact T24)
Dec 2 52/71, Dec 3 17/29, Dec 4 16/21; 85/121, Brier .17654161, mean confidence .76613636. 80%+ 47/49; 60–79% 29/53. Direct ESPN final-source verification completed without source errors or unverified games. This replaces prior provisional Dec 4 count. No profitability inference.

## Repair
research_cbb_quarantine_patch.py at b71e8832ff4aa8fa707ac894ab4e71221b4f2ebd; separate archive mismatch and final mismatch quarantine records, never change original prediction bytes or grade bytes. Single-game grade remains strict. Full integration regression run 47543531290 against copies of existing state; do not deploy until result verified. No automatic winner selection or rescue tuning. Continue independent event model research only with distinct architecture and prospective matched evaluation.
