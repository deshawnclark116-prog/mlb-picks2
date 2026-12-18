# Player-level three-point component audit
Initial run 50394724284 computed the analysis but failed JSON serialization of a NumPy coverage integer. Fixed in 85ec9a166824dfd749fe4a88e25aef2c7376ddf3; rerun 50394978518 succeeded; artifact 17270107055. Three unit tests passed. No change to live or winner forecasts.

21,091 / 21,219 team/schedule-valid games had both player boxes verified against team 3PM/3PA and plausible total minutes. 9,266 training team-side rows from 2025; 4,728 2026 and 1,040 2027 historical held-out games. 696 exact archive receipts met prior coverage and target box validity (435 competitive, 174 losses); 432 competitive non-tied 3P percentages. This is a component test against a reconstructed team-only 3P rate with opponent allowance, not the original's full forecast. Exact receipt and earlier-day conservative cutoffs, no target attempts or participation used in pregame features. Reused archive: exploratory.

| Component | Competitive 3P% direction | Team 3P% MAE pp | 3PM gap MAE (makes) |
|---|---:|---:|---:|
| Team | 219/432 | 8.363 | 3.420 |
| Player stable | 217/432 | 8.348 | 3.417 |
| Recent shooting role | 218/432 | 8.354 | 3.421 |
| Recent player form | 226/432 | 8.359 | 3.423 |
| Realized allocation oracle | 215/432 | 8.355 | 3.405 |

Player form direction improves 7/432 but does not improve the pregame made-three gap; do not promote. On 2026 holding out, recent role improves direction 2567 vs 2500 /4679; 2027 554 vs 558 /1033; weak inconsistent effects. Actual shooter shares are a hindsight-only oracle with default prior for shooters absent from past predicted allocations, not exact pregame knowledge. Oracle shot allocation yielded negligible reduction in pregame gap error. Mean total variation between forecast and observed shooter attempt shares 0.301, with 2.9% of realized attempts from unforecast shooters (role allocation is uncertain even among known shooters).

Competitive games: team 3PA prediction MAE 5.13 attempts using last three games, 4.70 using longer lookback. The team baseline 3PM MAE is 2.499 makes pregame, 1.894 when given actual target attempts (hindsight only). Team-to-team 3PM gap MAE 3.420 makes = 10.26 points of three-point scoring differential, not game-margin MAE. Conditional standardized count residual SD 1.040 compared to nominal independent-binomial 1; this is a rough diagnostic, not proof of irreducible randomness, since shot quality, dependence and parameter uncertainty are unmodeled. Loss-only sample has 1.103 SD but is selected on outcome. Next: forecast shot volume at the team/possession and matchup level (attempt frequency, opponent allowance, 2P/3P tradeoff, pace), test against actual attempts before judging winner accuracy. No new game-winner challenger, no deployment.
