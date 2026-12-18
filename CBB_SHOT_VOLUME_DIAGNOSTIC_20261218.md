# Three-point shot opportunity and volume diagnosis
Workflow 50399531915 completed successfully, artifact 17272685565. 21,219 final-score-validated historical games (2024–27), 19,332 training team-side rows from 2024–25. 4,869 held-out 2026 games, 1,088 held-out 2027 games. 735 exact graded receipt/game/team/final matches with adequate prior history, including 453 competitive and 178 competitive losses. Three unit tests passed including leakage guard, factor accounting, serialization. No new winner model; no live changes. Retrospective reused archive; no prospective verification.

3PA MAE (attempts per side):
| Set | Last 3 | Last 10 | Offense alone | Direct matchup | Factor + prior opponent-style response |
|---|---:|---:|---:|---:|---:|
| 2026 | 4.901 | 4.462 | 4.388 | 4.135 | 4.127 |
| 2027 | 5.143 | 4.782 | 4.593 | 4.354 | 4.348 |
| Competitive receipts | 5.134 | 4.717 | 4.569 | 4.346 | 4.353 |
| Competitive losses | 5.237 | 4.866 | 4.643 | 4.495 | 4.508 |

Direct matchup competitive MAE improves 7.86% vs last-ten-game baseline and 15.35% vs last-three. Shared team shooting accuracy calibration produces three-point make-gap error 3.207 vs 3.275 (last ten) and 3.412 (last three). Improvement modest in made-shot gap; not a reduction in full margin or winner error. More complicated similar-opponent response has no reliable meaningful advantage over direct matchup.

Factor identity: 3PA = approximate possessions * FGA/approximate possessions * 3PA/FGA. Competitive final-volume oracle replaces a single estimated factor using realized data while keeping others forecast. Factor forecast MAE 4.361; realized pace 4.371, realized field-goal opportunity rate 4.097, realized three-point share 2.049 (53.0% lower). These are hindsight accounting tests, not estimates of feasible improvement or causation. Since pace and FGA/pace are algebraically coupled, replacing either independently can increase errors; only compare as diagnostic. Archived approximate pace MAE 4.195 possessions; factor predicted pace MAE 4.153. Realized three-point share error is the primary remaining opportunity, not evidence that all variance is predictable. Next targeted test: pregame shot-selection response by opponent-specific shot mix, opponent-adjusted histories and observable game script; split 2P/3P attempt shares by play-by-play state, with final game states as outcomes only. No production deploy or change to existing probabilities.
