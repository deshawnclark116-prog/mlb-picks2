# Third-pass shadow review — hold production

The prior quality gate GitHub Actions run 52019745549 passed. No model, forecast or
grade modifications. This change adds a durable SQLite breaker/outbox prototype
and public-source participation smoke, pending real deployment/storage and alert delivery.

Tennis: of 75 incomplete forecast rows, 13 explicit walkovers, 41 first-set-completed
retirements with matching names, 11 prior-to-first-set-completion retirements with
matching names, 8 matching-name retirement rows with first-set ambiguity, 2 additional
retired rows with original/final player-name mismatch. (These are forecast rows, not
distinct matches.) Among 30 regular-only rows, 20 overlap the incomplete cohort:
14 completed-first-set retirements, 3 pre-first-set retirements, 2 walkovers,
1 ambiguous. No sportsbook-specific grade inferred without a dated policy, recorded
book, original market and independent identity/participation evidence.

NBA points MAE / mean actual points (provisional played sample): 66 starters
5.43 / 15.50 = 35.0%; 75 bench 3.93 / 5.93 = 66.3%; 38 under-15 min
3.31 / 2.61 = 127.0%; 53 15–<28 min 4.70 / 8.57 = 54.8%; 50 28+ min
5.57 / 18.30 = 30.4%. The small raw bench MAE is not superior relative precision.
No global calibration adjustment.

Soccer: summed multiclass 3-way Brier .57767 vs .60984 (normalized per class
.19256 vs .20328). Exact two-sided McNemar p=.7265625. No model promotion. Earlier
training cohort assertion remains unchanged; deterministic training row/column
diff still blocked until a pinned historical training matrix is obtained.

NFL: previous bookmaker 41.6% is RAW one-sided implied, not devigged. Source
qualification downloads released PFR-backed snap counts, NFLverse crosswalk and
weekly roster, preserves bytes and checks schema. Exact stable IDs only qualify
positive snaps as evidence; compact-name candidates never settle, roster status
is not a game-specific inactive list, missing snap rows never imply DNP. A
positive snap does not alone establish any stat line or sportsbook market result.

NHL: score + PBP/box roster consistency current-day shadow. Same-provider
roster/gamelog absences are NOT an independent void verification. No changing
grade or player IDs and no assuming pregame matches already have final data.

Watchdog: transactional SQLite state and idempotent observations survive process
restart at the same database path; alert outbox is persistent and only acked by
a caller with actual delivery receipt. Tests demonstrate two-run contract failure,
retry dedup, provider isolation, and reset after success. This is a prototype:
ephemeral GitHub runners still require an external durable volume/state backend,
real authenticated notification transport and explicit end-to-end delivery test.
No live production deployment permitted.

CFB original historic snapshot remains unavailable. Draft #231's evidence contract
CI passed; this is NOT a deployed archiver. Canonical legacy rows must not be
bulk-declared void or unrecoverable without row-level justification.
