# CBB competitive lab — Dec 18, 2026 (research only)

Goal: discriminate winners in the champion's sub-80% games, earn genuine high-confidence coverage without inflating percentages; moneyline only, no market inputs. Leave production champion and receipts untouched.

## Immutable archive, measured locally

State pinned to 0eb2236310a3b2bfd4c5578e0e2d555e987266cc. Complete T24 tree: 950 first-seen originals and 878 graded official finals, all joined on source receipt SHA. Counted winners from actual scores, not ambiguous `moneyline_home_correct`. Missing Dec 1 and ungraded latest slates are not invented.

| Champion band | Correct / graded | Accuracy |
|---|---:|---:|
| 50–60% | 82/162 | 50.6% |
| 60–70% | 91/156 | 58.3% |
| 70–80% | 103/138 | 74.6% |
| 80–90% | 128/147 | 87.1% |
| 90%+ | 266/275 | 96.7% |

Champion below 80%: 276/456 (60.5%). Above threshold: 394/422 (93.4%).

Fixed candidate definitions: direct matchup classifier, direct matchup + player-rotation + schedule-network classifier, hybrid of that classifier with champion margin, dynamic opponent-linked residual graph. Train only on finals whose grading timestamp predates the earliest receipt in the evaluation block. At feature construction use only grades strictly before each receipt, and for prior roster comparisons only earlier capture batches. Preserve all champion 80%+ forecasts. No market fields read. Older retired close-game rule is a descriptive reference only; it was designed using portions of this archive.

| Under-80% cohort | Dec 8–12 (125) | Dec 13–16 (57) |
|---|---:|---:|
| Champion | 79 | 37 |
| Opponent residual graph | 75 | 39 |
| Direct matchup | 75 | 35 |
| Direct player + graph | 72 | 36 |
| Hybrid player + graph | 72 | 36 |
| Retired close-game rule (reference) | 81 | 36 |

No candidate qualified on both validation accuracy and Brier. **No promotion.** The graph's post-hoc 80%+ subset among 182 competitive games had 26/31 correct (83.9%), but the champion selected the same winners in all 31. Brier 0.1355 vs 0.1418 on that subset. This is a selection/calibration hypothesis, not an independently validated win-selection improvement; freeze before prospectively testing. Sample is small, and even the chronological holdout is from a previously examined archive. No claim of profitable wagering or additional actual winner accuracy.

## Next architecture (historical trial)
Independent team/player identity graph using verified official final margins, with player exposure from trailing 5 completed games only. No champion regressors and no odds. Team-only, player-only, and combined sparse regularized graph models compete against identical games with weekly forward cutoffs. Compare season by season, full slate, close subset defined by team-only benchmark, and rotation-covered subset. Future athlete identities cannot be fit on later results; unknown players have zero (shrunk) coefficients. Estimated minutes are prior observation, not proof of availability. This does not yet compare directly to champion on identical historical games and does not authorize promotion.

Workflow on this research branch downloads source parquet (2023–27), runs leakage guards, reconstructs the pinned live archive and executes historical graph trials, with evidence artifacts. No production deploy or state writes. Results pending a successful run.

Reproduce archive: `python cbb_competitive_research.py /path/to/cbb_forward/champion_v1 --out lab.json`.

### Historical trial completed successfully
Workflow run 50337376375, artifact 17245735254. 15,012 games in seasons 2025–27, built from five source seasons. The combined team/player graph beat its team-only baseline in each evaluation season and was better calibrated at the fixed score scale, but it is not yet better than the live champion. Close subset results (defined by team-only margin):
- 2025: 2476/3901 (63.47%) vs team-only 2366/3901 (60.65%).
- 2026: 2297/3665 (62.67%) vs team-only 2200/3665 (60.03%).
- 2027: 749/1126 (66.52%) vs team-only 727/1126 (64.56%).

An approximate same-game comparison (by game ID and final margin) on 876 of 878 real receipts gave 668/876 for combined vs 670/876 champion; on 455 sub-80% games, 274/455 vs 276/455, worse Brier. Those historical reconstructions had game-day rather than receipt-time snapshots, so do not treat as equivalent first-seen forecasts. Next run uses conservative original receipt cutoffs (previous entire UTC day omitted), weekly past-only graph fits, and probability calibration on 2025 and 2026 only. A fixed 75/25 champion/graph combination is a further retrospective hypothesis, not a tuned promotion. The historical summary file records the completed first run.

Source gap: all 950 archived champion receipts had unconfirmed lineups and no verified injury source. Past player availability probe also found no confirmed lineups or injury reports among 64 games (run 46200902322). More boxscore-derived rotation features cannot alone solve this source gap.

### Exact-cutoff comparison completed successfully
Workflow run 50338066610. Matched 876/878 archive games by official final margin and exact team identities. Original receipt date minus one whole UTC day was the rotation snapshot; model fitting used only preceding weeks and probability scale fitted on seasons 2025 and 2026. This is still retrospective, not a prospectively frozen forecast.
- Champion 670/876; independent team+player 667/876; 75/25 blended 666/876.
- Same 455 champion-under-80% games: champion 276/455 (60.66%), combined 273/455 (60.00%), blend 272/455 (59.78%).
- Combined added 100 purported 80%+ predictions in that subset but only 65 won; blend added 15 and 10 won. **Reject both as production replacements.** Do not confuse more high percentages with more accurate predictions.

Official conference availability pathways verified by conference policy pages: ACC https://theacc.com/sports/2025/8/28/availability-reporting.aspx ; SEC https://www.secsports.com/reports ; Big 12 https://big12sports.com/sports/2025/8/21/availability-reporting.aspx ; Mountain West https://themw.com/sports/2026/8/21/reports.aspx . Official pages are conference-game limited. Big East historical 2025–26 archive also exists; current season coverage not verified. The new probe retrieves ordinary public report pages/frames, hashes visible text and timestamps capture. It deliberately emits no player statuses: exact event/team/player mapping, report timestamp, and unknown-versus-empty distinction must be implemented and measured before any model use. No production job is modified.

### Official source probe completed
Run 50338481395, artifact 17245173669; all 7 public pages responded. The ACC and Big 12 archive frames returned no archive data in the observed views; SEC and Mountain West pages had no verified player rows in this probe. The historical Big East 2025–26 archive exposed a rendered table: **627 rows (560 Out, 67 Questionable) across 120 distinct team-pair/date games**. This is actual data, not a simulated availability source. It has game dates but not original publication times; prior-year coverage is not proof of current season coverage. The next checker matches the official report to exact game pair/date and prior-observed names/IDs, verifies completeness of player boxes, then measures recorded status against actual participation. It does not infer missing statuses or modify the champion.

### Availability reports verified against official participant boxscores
Run 50339105139: 627/627 entries matched 120 exact team-pair/date games. 413 reports had unique prior-observed athlete IDs and complete official boxes. 354/354 graded Out entries did not play; 31/59 Questionable entries played, 28 did not. 214 identities remained unresolved (no guessing). These results validate status signal in the historical source, not a profitable or live model. The next fixed experiment reduces expected rotation exposure to zero for Out and half for Questionable, reallocates minutes only to prior observed players, and measures paired winner outcomes vs the unmodified team/player graph. No status is inferred for unreported players. No forward timestamps in archive; strictly retrospective hypothesis.

### Rotation adjustment trial completed successfully
Run 50339582365: 120 matched games, 84 had a nonzero player model margin change. Baseline and fixed availability adjustment each picked 81/120 winners (67.5%); same 50/86 (58.14%) on the baseline-defined competitive cohort, zero winner flips, slightly worse overall Brier (0.212038 vs 0.211952). **Reject this naive rotation adjustment.** The availability source is real and accurately identifies known Out players, but this particular exposure reallocation did not improve winner prediction. Possible next mechanisms to test (not claimed): sudden loss versus persistent absence; replacement quality and role-specific lineup fit; model player effects conditional on roster changes rather than additive weighted identity alone. Must evaluate new candidates on untouched future data with real pretip publication snapshots. Live champion unchanged.
