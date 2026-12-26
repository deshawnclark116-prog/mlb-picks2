# Frozen CBB competitive-signal investigation (draft)
All five estimators remain frozen. R4 remains primary research challenger;
Hybrid V1 remains incumbent. No fitting, pricing recommendations or promotion
based on the Dec 22–23 sample. Closing market is an evaluation benchmark only.

## Operational repairs
Review and validate the neutral identity and empty-slate patches before
deployment. Legacy pinned forecast commit IDs remain unchanged. Exact-team
final orientation passes unchanged; only a reversed pair with matching
neutral, event, UTC tip, score map and an independent official final summary
may align by original team IDs. Log corrections and quarantine conflicts.
Never change an original receipt, overwrite an existing grade or loosen
pre-tip cutoffs. Empty forecast is allowed only when the fresh schedule
positively bounds the two-day horizon with no listed events; otherwise fail.
Existing finals still grade; no paid odds calls.

## Availability-first observer, not a new estimator
For each official conference report, archive original bytes, source URL,
source publication/update time when explicitly supplied, retrieval UTC,
SHA-256, parsed status, report scope, game/team/player IDs and mapping
confidence. A report retrieved after a checkpoint cannot attach to that
checkpoint even if its stated publication is earlier. Unknown report,
not submitted, no listed injury and explicitly available are different.
Compare same-game T120/T60/T15 only when receipts exist. Record unavailable,
fetch_failed, unchanged, changed_but_unconsumed, and consumed separately.
Do not infer availability from postgame participation or treat no report as
full health. Start with two sources whose actual report provenance and ID
mapping have been validated, then expand deliberately.

A zero-training missing-minutes proxy: sum each newly unavailable player's
lagged minutes per played game, using only completed pre-checkpoint games.
Track baseline roster, recent minutes share, primary creator/center proxy
and replacement depth separately (do not treat missing minutes as a causal
point estimate). Identify questionable status separately; do not assign
arbitrary absence probabilities. No player-level matchup matrices yet.

## Paired frozen evaluation
One game per target horizon; distinct game IDs, date clusters, verifiable
D-I membership, same forecast hashes and final orientation. Evaluate all
D-I, market-defined <=65% and >65%, plus unbenchmarked separately. Use home
orientation consistently: market gap = closing p(home) - model p(home);
outcome residual = outcome_home - model p(home). Assess Brier/log-loss,
margin MAE, descriptive reliability, sign accuracy, common disagreement
sets and squared-error decomposition. Report raw counts and coverage.
Estimate calibration slope only descriptively when both outcomes and
adequate probability variation exist; mark unstable/undefined slopes.
Closing market selection is retrospective, not deployable. Do not
interpret correlation with a market gap as incremental prediction value.

Proposed primary decision gate, to agree before first prospective outcome
review: at least 200 distinct market-defined competitive games across 30
graded dates with adequate report coverage; paired date-clustered intervals.
Until then report descriptively. No fitting on this prospective test set.
Availability, style (pace, 3PA rate, turnover pressure, ORB, FTR), roster
continuity and venue/travel are separate audits; predefine each feature and
direction before inspecting outcome splits. Apply no new feature to the
forecast until a separate chronological development cohort and untouched
confirmation cohort can be specified.
