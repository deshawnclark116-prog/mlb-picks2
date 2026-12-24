# Availability / replacement audit — research-only draft, 2026-12-24

No fitting, forecast changes, routing, odds calls, backfill certification or market
value claims. This branch provides a normalized contract and raw-public-source
probe, not a live parser. A candidate request retrieving JS shell / empty page is
not proof of a submitted report. Verify real player rows, publication stage,
season, team and game scope before promoting a source adapter.

## Source-specific policy boundaries
- ACC: https://theacc.com/sports/2025/8/28/availability-reporting.aspx —
  league basketball night-before and two-hour reporting; the source distinguishes
  earlier statuses from game-day statuses.
- Big 12: https://big12sports.com/sports/2025/8/21/availability-reporting.aspx and
  https://admin.big12sports.com/news/2025/8/13/general-big-12-conference-to-begin-player-availability-reporting-for-football-womens-and-mens-basketball.aspx —
  basketball uses available / game-time decision / out; do not import football's
  percentage designations or season-out disappearance policy by assumption.
- SEC: https://www.secsports.com/reports — conference basketball night-before
  and game-day reports, earlier statuses distinct from game-day labels.
- Historical Big East announcement applies to 2025–26; verify current season before
  enabling. No automatic "all teams healthy" inference for leagues without reports.
- An explicit season-out notice can create a season/team/athlete lock, but generic
  OUT cannot. A later disappearance is not a release; only independently verified
  explicit resolution closes a lock. Conflicting evidence quarantines.

## Temporal and identity contract
Keep original source bytes in immutable storage along with SHA, observed URL,
reported timestamp if present, retrieval and first-seen UTC, parent forecast hash,
exact season and game IDs, team ID, athlete ID, coverage/scope, normalized status
and raw evidence. Both retrieval and first-seen must occur at or before target
checkpoint; never use later archives to certify an earlier prediction.
Non-submitted, missing, unparsed, no report, fetch failure, omitted player and
explicit AVAILABLE are distinct. Both team reports must be independently
verified before comparing team differences. Source adapter must prove the
exact event, team and athlete match; normalized contract does not itself
perform this crosswalk or independently certify hash provenance. Do not
infer player ailments, minute limits or full health.

## Absence novelty
Define M_active = regulation-normalized minutes per *played* eligible team game
and f_played = weighted fraction of eligible team games played.
For explicitly OUT, M_active × f_played equals weighted minutes per eligible
team game, a descriptive displacement proxy. A chronic absence carries little
recent-window displacement, yet may remain in a long-season prior. Store
last 3, last 10, season-to-date, plus a normalized 60-day weighted history as
separate lenses. They are not exact attribution weights for R4, R2, Elo or
Hybrid V1. Team strength contains priors and opponent-graph dependencies.
Do not subtract the proxy from a predicted margin or fit novelty coefficients.
Compute both absolute volume and direction signed by home/away.
Preserve unknown eligible-game rows in the window; they are not verified
zero-minute games. Transfers and roster eligibility are separate. Normalize
overtime to 40 minutes; no assumption that a 45-minute game has 200 team minutes.
Report potential first/second game-back after prior confirmed absence, separately
from observed availability. No restriction claim unless verified.

## Separate role primitives, not a composite
Use pre-checkpoint played-game minutes, usage and scoring efficiency, AST/TOV,
creation and ball-security, rebound and rim-protection proxies, playing-time
stability, and role-matched eligible backups. Team-relative TS and on/off
are contextual, not team-independent. Do not estimate lineup co-occurrence
from shared game participation: requires validated substitution/lineup stints.
No RAPM/BPR claim without identification and adequate coverage.
If several players are absent, allocate shared backup minutes jointly,
within feasible roster/position constraints and 200 regulation team minutes;
never let a backup fill two simultaneous vacated roles. Before any point impact,
validate the allocation against future actual rotations in a separate study.

## Read-only evaluation
Proposed primary fixed cohort >=200 unique market-defined competitive games
(<=65% closing no-vig favorite) across >=30 distinct graded dates and predeclared
coverage threshold. Log scheduled, paired, source-covered, both-team covered,
player mapped and fully graded denominators. Do not replace missing by zeros.
Analyze home-signed market probability gap and realized probability residual
separately, plus actual-minus-projected point-margin residual, Brier, log-loss,
MAE, and agreement/disagreement. Market gap may measure public pricing policy
rather than basketball truth; association with both targets is not proof of
causal or incremental predictive value. No fitted effects on the evaluation
window; predefine directional hypotheses and adjust/label multiplicity.
Use date-clustered uncertainty and a distinct chronological confirmation cohort
before any proposal to deploy. Compare against plain minutes displacement first.
