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
- FTN manual tactical charting information-value experiment: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46284132824 (completed; see December 3 closure below)
- Depth-aware scenario and matched audit: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/46281890028

## Boundaries
No production changes. No approved replacement. The historical tests are not
profitability claims. A full live model still requires actual pregame availability
verification, exact game/player identity, immutable original forecasts, comparable
baselines, and a new untouched forward evaluation. Do not deploy merely because
the code runs or a baseline is beaten on a broad cohort.

## December 3 closure and diagnostic re-entry
The FTN tactical charting experiment finished successfully (run 46284132824, job 141412770838). The combined tactical model lost on identical incumbent yardage outcomes: rushing MAE 68.05797 vs 29.25145 (138), receiving MAE 28.60710 vs 28.26494 (271). 2026 team combined winner accuracy .57485 and Brier .248407, versus conventional-only .57485/.258011; no full-model promotion. FTN coverage was 99.4–100% across 2022–26, so failure is not explained by simple chart coverage. High-usage rushing errors were extremely large; investigate role/sample construction before treating this as a valid negative result on the data source itself. Freeze this implemented architecture. No rescue tuning on consulted seasons.

Current production first-seen numerical grade, main commit 74ac4a4ce028441ba021450031cf430e7ff71ab0: 1,211 graded of 1,629 admitted, 418 unresolved; another 857 excluded for unverified first-seen timestamps. 463 exact GSIS matches and 748 same-team unique-name matches. First-seen diagnostic only, not necessarily final confirmed pregame cards. Rushing 462, MAE 21.32987, signed median error (projection minus actual) -6.39567, 124 overprojected >=10, 62 actual zeros. Receiving 749, MAE 21.14887, signed error -6.18999, 221 overprojected >=10, 165 actual zeros. Week 12 129 rows, MAE 27.88682 vs 18.09081 week 6. 49 recent repeated-overprojection combinations; eight have three of three errors >=10 yards.

Prior-week same player ID/team/market recurrence test: use last two earlier graded forecasts, both signed errors >=10 yards. Rushing flagged 18 subsequent rows, MAE 15.6722, 6/18 further >=10 overprojections; comparable available-history nonflagged 210, MAE 23.5405, 50/210 further >=10 overprojections. Receiving flagged 33, MAE 18.4818, 11/33 further >=10 overprojections; nonflagged 327, MAE 24.1024, 91/327. These cohorts differ by role/volume, cannot establish incremental value. Repeated overestimation is not a universal MAE deterioration and must not trigger automatic penalties. IDs may split across providers; no name-only merging across teams or weeks. No sportsbook or target accuracy claims.

Next research: exact final-pregame paired receipts, T90 verified active and quarterback evidence, opportunity-level error decomposition and role-matched high-usage cohorts. Distinguish actual zero from unverified absence. Do not optimize ranking until the event and denominator are identical. New statistical hypotheses must be compared with both existing production and independent direct L1 benchmark on comparable targets and prospective weeks. No changes to production or NBA.

## December 3 — market-specific cohort and exposure-distribution experiment
Recovered completed compute outputs from Actions 47215112949, job 144642464140. The run's final repository push failed with a non-fast-forward conflict; the actual model computation succeeded. Full logged market results recovered in research/nfl_role_separated_lab/recovered_results.json. Matched incumbent MAE: rushing 23.49352 (386), pooled direct L1 24.08771, position-separated 24.31002; receiving 22.92210 (629), pooled direct L1 23.17795, position-separated 23.07184. Neither variant beats incumbent; freeze as research only. On broad 2026 high-prior-usage cohort pooled rushing MAE 27.87016 (401), receiving 27.31712 (789), but these are not incumbent matched scores.
 
First-seen archive threshold diagnostic: using integer actual >= ceil(original numerical median), rushing 231/462 (50.00%), receiving 341/749 (45.53%). V2_context source 226/452 and 334/731 respectively. No numerical probability tags in the report. These are all resolved rows, not final top-four picks or calibration tests; a median is not a high-confidence target. 418 admitted unresolved rows remain excluded. No comparison to a sportsbook line or betting performance.

New independent hypothesis in research/nfl_exposure_distribution_lab/engine.py: estimate discrete opportunity PMF (carries or targets) from preweek player/team/opponent features; train conditional yardage survival given opportunity and marginalize over predicted PMF. Actual opportunity is used only as training outcome and a labeled diagnostic oracle, never as a prospective input. Compare with direct unconditional survival model and direct L1 on same cohort; report grid Brier/logloss, five-yard-grid median MAE, high-prior-usage cohort and matched incumbent MAE. Fit 2022–23; evaluate consulted 2024–26, no promotion claims. Candidate admission, identity and unresolved rows preserved as role-separated test. Fixed threshold grid 0–200 by 5, carries capped 36, targets capped 20, zero-floor median, disclosure of grid approximation. Workflow .github/workflows/nfl_exposure_distribution_research.yml launched run 47215963068; results not yet verified at registry update. No statistical changes to production or NBA.

## December 3 — completed opportunity-marginalized experiment
Actions 47215963068 succeeded; research/nfl_exposure_distribution_lab/results.json. Matched rushing 386: incumbent 23.49352 MAE, direct CDF 23.86528, marginalized exposure 24.98964, actual-exposure oracle 13.14767. Receiving 629: incumbent 22.92210, direct CDF 22.87281, marginalized exposure 23.49762, actual-exposure oracle 17.39905. Marginalized exposure also lost to direct CDF on both matched fixed-grid Brier and log loss. No promotion. Oracle improvements relative to incumbent 44.04% rushing, 24.09% receiving are nondeployable diagnostic comparisons, not attainable performance promises. High-prior-usage 2026 predicted exposure MAE 4.77926 carries / 2.44042 targets; matched 4.22984 / 2.17195. Prior-appearance missing outcomes remain unresolved (2871 rushing, 5368 receiving across all years). The actual opportunity gap motivates a new information test, not rescue tuning of this failed PMF architecture.

Next independent experiment: research/nfl_team_budget_lab/engine.py. On timestamped T90 depth-chart covered cohorts (fit 2025, evaluate consulted 2026), compare historical workload, direct count, depth-enhanced count, and team total × player share. Shared team budget regression uses earlier offensive and opponent workload, shares constrained to sum <=1 over all historical-eligibility candidates including unresolved outcomes. Depth chart rank and expected QB information are not official active confirmations. Compare actual team budget oracle against actual player count oracle, plus direct yardage L1 with/without depth evidence and matched incumbent. Team total derived from observed offensive box rows. Conditional yardage at point opportunity is a diagnostic, not a fully marginalized distribution. All results remain retrospective; no production modification. Workflow commit 76ef6f9ffe278c03423218cae40b9c6e18e1d935. Results pending at registry update.

## December 3 — completed team budget test and new snap participation source
Actions 47216708346 succeeded; research/nfl_team_budget_lab/results.json. Matched rushing 386: original 23.49352, depth-direct yardage 23.95973, team budget/share 24.67140, actual team budget oracle 21.64450, actual player count oracle 13.27243 MAE. Receiving 629: original 22.92210, depth-direct 23.38927, team budget/share 23.82616, actual team budget oracle 23.01508, actual individual count oracle 17.33914. Team total errors 6.178 carries/6.612 targets per team-game. Neither implemented allocation nor direct depth arm beats incumbent. The two oracle arms are conditional on unobservable outcomes, not deployable and not an additive causal decomposition. On matched data, depth opportunity MAE 4.09850 carries/2.12210 targets. Actual team budget still leaves opportunity MAE 3.50362 carries/1.91301 targets. Freeze the implemented architecture; role allocation remains a useful research question.

New information experiment: research/nfl_snap_information_lab/engine.py. nflverse PFR snap counts for 2022–26 and unique PFR-to-GSIS identity crosswalk. Prior-week snap counts/share, opportunities per snap, same-position competition and history gap. Fit 2025, evaluate consulted 2026, same depth-eligible snap-covered resolved cohort for depth-only and depth+snap variants. Compare opportunity MAE, yardage MAE, predicted snap mediation, actual-snap oracle on snap-verified outcomes, matched incumbent. No current-game snaps used for inference. Missing records never assigned zero, unique identity joins only. Prior-appearance gate still excludes new players without history. Fixed prior model parameters; no optimization on held-out seasons. Workflow commit e7d65133b8dbd484d449e02f47cf1465ceb456e6. Results not verified at registry update. No production or NBA changes.

## December 3 — snap information result and injury displacement test
Actions 47217200036 computed and saved research/nfl_snap_information_lab/results.json. Unique identity crosswalk 23,296, snap rows 117,930. Matched rushing 386: original 23.49352 MAE, depth only 23.95973, depth+snaps 23.94046, actual snap oracle 20.66652. Receiving matched 625: original 22.99568, depth only 23.45244, depth+snaps 23.50095, actual snap oracle 21.88008. Matched opportunity MAE depth+snaps 4.05488 carries and 2.09322 targets, versus actual-snap oracle 2.96602/1.76612. No promotion; historical snaps alone give weak incremental signal, especially receiving. Actual snaps are nondeployable oracle. Freeze this architecture.
 
Participation data from FTN via nflverse is released after the season and cannot serve as a current-season live route source without independently verified real-time access. No invented route counts. New injury displacement experiment in research/nfl_personnel_displacement_lab/engine.py uses nflverse injury records with date_modified strictly before T90, GSIS IDs, explicit own injury/practice flags, teammate injury/practice flags weighted by previous market-specific opportunity and same-position competition, expected QB flags, and report coverage flags. Compare same-cohort depth+snap control to injury augmented model. Fit 2025, evaluate consulted 2026. Missing reports not proof of health, timestamps not proof of historical publication, and unresolved outcomes not inferred zeros. Report separate explicit OUT coverage/actual resolution, not official active status. Original workflow had a local variable shadowing the output path argument; corrected in cddebcd1d6239cd780b5ce3d8db707e5bfc1104f. Corrected workflow commit bb868cd04f653310ac44199fb5f0087cbfd2fa89. Results pending. No changes to production or NBA.

## December 3 — injury as-of gate blocked; role-regime hypothesis
Personnel displacement runs 47217727358 and 47218674567 fail closed before training: both 2025 and 2026 nflverse injury CSV headers lack date_modified or any other report timestamp. They contain season, season_type, game_type, team, week, gsis_id, position, names, report_primary_injury, report_secondary_injury, report_status, practice_primary_injury, practice_secondary_injury, practice_status. These week-level tables cannot certify T90 information availability. No injury effect result; do not claim the model was tested and rejected. Reopen only with independently timestamped archival source or actual prospectively recorded reports. No substitution of kickoff date or artificial timestamp.

New role regime mixture test: research/nfl_role_regime_lab/engine.py and .github/workflows/nfl_role_regime_research.yml. Fixed training 2025, consulted retrospective 2026. Same prior-appearance/depth/snap cohort, explicit opportunity and snap trajectory features for both direct distribution and regime experts. Regimes are actual opportunity relative to prior three-game mean: contraction below mean minus max(2 carries or 1.5 targets, 35% of mean); expansion above mean plus same band; otherwise stable. Train pregame multiclass regime probability and independent conditional survival heads, marginalize using probabilities. Compare direct CDF with identical features, direct L1, fixed-grid Brier/log loss, incumbent MAE and actual-regime diagnostic oracle; report regime accuracy versus always stable and three-class Brier. Regime labels are opportunity deviations not evidence of coaching intent; actual regime not used in prospective prediction. Missing outcome excluded, no route counts invented. No rescue tuning, no promotion on consulted data. Workflow commit 1a7d97a240d99828403eb98b646cb2c41f815. No production or NBA changes.
