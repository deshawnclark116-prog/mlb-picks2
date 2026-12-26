# December 26 settlement recovery review — hold production

Read-only replay of archived recovery artifacts. No model, serving threshold, prediction,
grade, or expected training checksum was modified. The recovery populations are not
comparable to historical aggregate ledgers. No model promotion or performance claim is
authorized by this review.

## Deployment checkpoints

| Check | Result |
| --- | --- |
| NFL scope/overlap and symmetric provisional accounting | Reconciled |
| NFL participation terminal classification | Blocked on ID crosswalk and explicit participation evidence |
| NHL API path shadow smoke | 50 historical finals verified, 11 Dec 26 events discovered, no fetch errors; future finals still untested |
| CBB common canonical events | 52 challenger games; provisional, cutoff/market parity still outstanding |
| CFB recovery | 659 canonical unresolved; exact original ephemeral database unavailable |
| NBA minutes and DNP hygiene | Actual minutes matched for all 141 recovered player-games; prediction conditional contract still unverified |
| Soccer integrity | Cohort assertion failed; no bypass |
| Tennis regular/audit reconciliation | Exact comparison complete; retirement/identity gaps still open |
| Watchdog | 13 local contract tests including synthetic HTTP 400, identity mismatch, >6h stale final; no live alert transport certification |

## NFL: 1,436 versus 1,348 is not an 88-row deficit

Historical main record: 1,436 distinct rows across Weeks 1–16. Recovery: Christmas Day
only, 62 first-seen serving rows and 1,286 numeric New Engine rows (includes separate
T24/T90 forecasts). 16 exact original records overlap (season, week, team, opponent,
player ID, market, pick, line, source); 1,420 historical records outside the exact
serving intersection and 46 serving recovery rows outside the historical intersection.
Do not add or subtract the denominators as if the datasets were identical.

All 191 provisional rows belong to the Dec 25 Eastern slate: 187 New Engine numeric,
2 serving numeric, 2 directional TD hits. No provisional losses among the two
directional rows, and one additional TD row remains participation-unverified. Coverage
on the whole recovery is 632/1348 (46.9%); 191 provisional and 525 unresolved.

| Market | Verified W–L | Provisional W–L | Other pending | Verified hit rate | Possible bounds (all nonverified treated as unknown) |
| --- | --- | --- | --- | --- | --- |
| Fixed-line sacks | 12–4 | 0–0 | 1 | 75.0% | 70.6–76.5% |
| Anytime TD | 5–11 | 2–0 | 1 | 31.3% | 26.3–42.1% |

TD verified Brier .2518, log loss .6968. Model mean p .3753; mean raw one-sided
implied p .4162. On the 16 already-recorded FanDuel quotes, a purely counterfactual
equal-unit return is -2.25 units (-14.1%); average model EV at those archived quotes
is -5.3%. No validated quote timestamp/closing price or two-sided no-vig probability,
no claim of executable prices, CLV, or actual wager results. Sacks lack bookmaker
quotes, so 75% has no documented pricing-edge interpretation.

Participation diagnostic only: 525 rows / 101 player-games. Compact exact-name plus
event/team inspection of archived ESPN boxscores and normalized NFLverse rows found
59 rows / 15 player-games with same-team athlete evidence (candidate join or naming
defect), 69 / 11 injury-list-only (Out/IR, not explicit game participation proof),
397 / 75 no exact athlete match in either available source. Do not use compact names
to auto-settle or infer DNP. Obtain verified provider player IDs and game participation.

## NHL

Dec 17–26 shadow report: 50 score/boxscore finals with cross-provider score agreement;
11 Dec 26 events discovered, zero final at capture; no source errors. 86 legacy
directional verified (43–43), 13 legacy directional unresolved; 36 V2 numeric
verified, 13 V2 numeric unresolved. Actual directional bounds are 43/99 to 56/99
(43.4–56.6%), since 13 unresolved belong to numeric-only V2. All 26 unresolved
rows lacked the original exact player ID in NHL PBP roster and official boxscore.
That is not dual-source proof of DNP or a void. Do not compare 50% to historical
58.9% as a causal trend without market mix and coverage.

## CBB

34 champion forecast receipts represent 30 unique games; four have two horizons.
All 34 required neutral orientation repair. Only two champion game IDs overlap the
challenger common cohort. Do not compare champion 21–13 to challenger full slate.
Same 52 provisional challenger events (shared event identity, not certified
identical cutoff): V4 graph_direct 43–9, Brier .12692/log loss .38934; V5
component_half_blend 44–8, .12614/.39064; V6 independent_joint 44–8, .12324/.38537.
Two neutral repairs per family within the common set. Only one win separates V4
and V5/V6; V5 and V6 tie. Available local verified close receipts had zero overlap,
so no closing no-vig competitive strata reported. Model confidence is not market
probability. Do not claim superiority.

## CFB

Historical 1,677–977 among 2,654 grades, 659 unresolved / 3,313. Possible bounds
50.6–70.5% (assume all unresolved eligible decisions). Exact unresolved categories:
512 missing player stats, 147 unresolved event IDs. Separate raw scan: 845 unmatched
rows (not 659 canonical), including 261 no event ID, 388 missing players, 54 start
revisions, 47 not completed, 2 stat fields absent, 3 opponent unmatched, and 90
exact outcome candidates. Raw joins include duplicate/excluded predictions; don't
promote any until canonical original lineage is proven. Draft PR #231 preserves the
future ephemeral snapshot; historic snapshot not recoverable from that artifact.

## NBA

564 provisional numerical outcomes = 141 exact player-games × four stats.
All 141 have actual minutes, no zero minutes and no explicitly DNP row in the
numeric sample. Separate 76 explicitly DNP, 92 participation unknown, 104 awaiting
official. Median played 22 minutes. PTS MAE 4.63 overall; starters 66 / 5.43, bench
75 / 3.93, under 15 minutes 38 / 3.31, 28+ minutes 50 / 5.57. Confirms workload
mix accounts for the lower aggregate error; no proof conditional prediction contract
is equivalent to actual played-only sample.

Main V5 summary fetched during review: first-seen all ranked n=20,893,
55.4% actual vs 55.6% stated; top4 n=1,305, 67.5% actual vs 74.8% stated.
Last-seen all ranked n=22,631, 55.9% actual vs 55.6% stated; top4 n=1,350,
66.3% actual vs 74.5% stated. Gap is concentrated in ranked top-K; causal
optimizer's curse versus other miscalibration still requires prospective tests.

## Soccer

79 single-source provisional outcomes, three awaiting; archived receipt sources
do not establish precise kickoff or a matching training cohort. Three outcome
classes (home/draw/away). Model vs incumbent: 42–37 vs 40–39, Brier .57767 vs
.60984, log loss .97864 vs 1.01888; 37 both correct, 34 both wrong, five model-only,
three incumbent-only. 9–0 in the model's >=65% confidence subset remains tiny
and no closing odds attached. Verified actual workflow run 51998955362 (frontend)
failed with `AssertionError: historical training or replay cohort changed; no silent deployment`.
Neither the expected cohort nor model was changed. Training-integrity and
settlement-health statuses remain independent.

## Tennis

Existing draft #232 artifact (run 51992606106): 1,577 original rows, 443 legacy,
1,445 source-only audit. 413 agree; 30 regular-only excluded from audit;
1,032 audit-only (the moneyline omission); 102 neither. 132 exclusions consist
of 75 incomplete retirement/walkover, 51 player identity mismatch and six no
unambiguous final competition. Source audit is not a dual-source quorum and per-line
Git pregame proof remains incomplete. No merge or void without the relevant rules.

## Reproducibility

`settlement_recovery_review.py --audit-dir <unpacked-shadow-root> --cfb-report <report.json>`
reads original artifacts only and emits JSON with input SHA-256s. Use the previous
recovery-run artifacts and exact main NFL historical record, not rerun predictions.
The pure quality gate validates fixed probability bins, correctly scoped bounds,
paired unique events, one-sided quote diagnostics and deterministic simulated
fault signals. The GitHub Actions staging workflow only has read permission.
No actual pager/notification delivery test, scheduling, circuit-breaker persistence
or production-WORM storage is implemented by this PR. The five deployment gates
remain closed until remaining evidence and live transport tests pass.
