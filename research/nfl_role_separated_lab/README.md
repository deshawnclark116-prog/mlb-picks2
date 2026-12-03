# December 3 — incumbent sanity check and market-specific role experiment

No production or NBA modifications. Consulted data only. Source: main commit 74ac4a4ce028441ba021450031cf430e7ff71ab0, docs/nfl_numeric_forward_grade.json, 1211 graded rows with no duplicate season/week/player ID/team/market keys.

## Incumbent vs naive recent-history estimates
Same player ID, team, market; only prior graded weeks; require at least three prior matched outcomes. Do not claim this is the complete actual game log. MAE on identical evaluated rows:

| Market | N | Incumbent | Last 3 median | Last 3 avg | Last actual | 50/50 incumbent and last 3 median |
|---|---:|---:|---:|---:|---:|---:|
| Rushing yards | 144 | 23.5826 | 26.7083 | 24.6134 | 31.0139 | 24.3601 |
| Receiving yards | 221 | 25.5213 | 28.8054 | 28.3665 | 33.6787 | 26.6367 |

Additional conservative first-seen timing test: exclude earlier graded games whose kickoff + 6 hours is not strictly before the current first-seen timestamp. Actual historical publication time unavailable, so this is an approximation, not an as-of guarantee.

| Market | N | Incumbent | Last 3 median | Last 3 avg | Last actual | 50/50 |
|---|---:|---:|---:|---:|---:|---:|
| Rushing | 135 | 23.8933 | 27.3185 | 24.9185 | 31.2963 | 24.8793 |
| Receiving | 209 | 25.9249 | 29.1962 | 28.7735 | 35.7129 | 27.0467 |

No simple recent-history replacement earns promotion.

## New question
The failed tactical architecture admitted all offensive positions into all non-QB markets, with candidate eligibility based on position-specific combined role volume, not the particular market's exposure. This can create many structural zero rows. It is a hypothesis for the high-usage rushing failure, not a proven causal explanation.

New independent experiment: market-specific historical opportunity admission (carries, targets or passing attempts), then an identical feature set and cohort for a pooled conditional median regressor versus separate position-specific regressors. Use prior-week raw player stats, team competition, opponent position totals, prior exposure, historical production and opportunity-normalized efficiency. No odds or current-week actuals as features. Evaluate seasons 2024–26 after training 2022–23, disclose coverage and unresolved players, matched incumbent numerical MAE and high-prior-volume strata. Same-name fallback only if unique in same team/week/market and exact outcome agrees; identity is less strong than ID match. Current outcome is used for grading only. No calibrated reach probabilities or top-four claim.

The new experiment is not a rescue-tuned version of FTN; it isolates cohort and role separation, with the old tactical branch frozen. All seasons have previously been consulted and cannot qualify as untouched holdout. A genuine final-pregame prospective challenger evaluation remains necessary.
