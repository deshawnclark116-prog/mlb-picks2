# NFL clean-sheet research registry — 2026-11-29

## Mandate
Build an independent NFL forecasting system from raw football data. The production
model is a benchmark only, never a template. No promotion based on deployment,
feature count, small gains, or different cohorts. No tuning on a failed final
holdout. Compare identical player/game/market/actual identities and report
availability/coverage, calibration and error; no claims of betting ROI.

## Source and cutoff discipline
- nflverse raw game schedules/scores, weekly player statistics and play-by-play.
- Timestamped depth charts from 2025 onward: capture strictly before the T90
  cutoff; expected depth rank is not confirmed active or official starting status.
- Historical feature updates are strictly prior-week (player and play-based
  engines) or prior-date (score-state engine). All tests are retrospective;
  none are certified prospective holdouts merely because chronology is enforced.
- Missing source identities and unresolved actuals are reported, not converted
  into losses, wins or zeros. Multiple markets/thresholds on one player are
  correlated observations, not independent games.

## Independent candidates and actual results

| Candidate | Outcome |
|---|---|
| Score-state model with paired residuals | 2024 66.9%, 2025 60.9%, 2026 64.1% winner accuracy. Lost to last-five baseline in 2025; not promoted. |
| Cross-player conditional analog distribution | 270,667 graded player-market outcomes; 2026 broad yardage MAE 11.45 rushing / 17.30 receiving / 65.52 passing. Matched incumbent: 138 rushing rows, 30.12 vs 29.25; 271 receiving rows, 29.61 vs 28.25. **Fails incumbent comparison.** |
| Paired whole-game scenario retrieval | Raw PBP and preweek role ranks; 1,303 team outcomes / 200,646 player-market outcomes. Winner accuracy 2024 63.2%, 2025 62.4%, 2026 62.3%. No promotion. |
| Timestamped depth-chart evidence | Expected QB1 identified actual leading passer in 2025 89.3% vs 80.4% prior-usage (542 paired team-games); 2026 92.5% vs 80.0% (335 paired team-games). Not official starter/inactive verification. |
| Direct unit-matchup model | Shared-orientation ridge scoring plus paired out-of-sample residuals; 1,147 graded games. 2024 winner accuracy 65.8%, 2025 62.7%, 2026 59.9%. 2026 archived spread/total direction 56.5%/43.5%; not certified wagers. No promotion. |

| Depth-aware paired whole-game scenarios | 178,989 verified player-market outcomes. Matched incumbent: 138 rushing rows, 31.29 vs 29.39; 240 receiving rows, 29.63 vs 27.62. Fails incumbent comparison. 2026 winner accuracy 59.9%. No promotion. |

| Ordered raw-play event neural network | 209,531 plays; 793 train games (2021–23), 712 evaluation games (2024–26). Winner accuracy 53.3%, 53.9%, 51.5%; nearly constant home-win output. Matched rushing error 34.98 vs incumbent 29.25 (140), receiving 32.00 vs 28.00 (278). Rejected; no rescue tuning on these seasons. |

## Reproducibility
- Team backtest: research/nfl_clean_sheet/team_backtest.json
- Raw player results: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46280605461
- Matched player and calibration audit: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281161863
- Whole-game scenario validation: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281023988
- Timestamped lineup audit: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281416363
- Unit-matchup model: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281701233
- Raw event network failed test: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46283016111
- FTN manual tactical charting information-value experiment: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46284132824 (not yet validated at registry update)
- Depth-aware scenario and matched audit: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281890028

## Boundaries
No production changes. No approved replacement. The historical tests are not
profitability claims. A full live model still requires actual pregame availability
verification, exact game/player identity, immutable original forecasts, comparable
baselines, and a new untouched forward evaluation. Do not deploy merely because
the code runs or a baseline is beaten on a broad cohort.
