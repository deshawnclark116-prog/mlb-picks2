# Game-state challenger, 2026-12-18

Run: https://github.com/deshawnclark116-prog/mlb-picks2/actions/runs/50361968677 (success).
Four seasons: 21,264 completed games, 20,786 validated play-by-play states. Training rows 9,524; residual fit 4,769. Only prior completed games enter features, excluding the prior UTC calendar day. Three challengers use first/second-half segments, conditional lead/trail and late-game states, or both; these are performance proxies, not evidence of individual psychology or causation.

Competitive evaluation (correct / matched games; baseline probabilities >=80% protected):
| Set | Baseline | Segment | Conditional | Both |
|---|---:|---:|---:|---:|
| 2026 season | 2082/3370 | 2077/3370 | 2088/3370 | 2096/3370 |
| 2027 season to date | 431/687 | 428/687 | 427/687 | 428/687 |
| Exact archived T24 champion | 275/453 | 272/453 | 267/453 | 267/453 |

The T24 archive contains 878 graded records; 736 matched with eligible PBP history and 453 competitive. These are exploratory and reused holdouts, not independently replicated improvements. Reject all three variants for production; don't rerun the holdout to select a lucky variant. No change to production or prior frozen predictions.

High Point prior first-half margins for the originally frozen three reference game IDs: +23, +2, +36, mean +20.333. Supplement timestamp 2026-12-18T18:37:43Z, before target tip 2026-12-19T01:00Z. Original baseline artifact untouched. This is a stringent raw-margin test that does not control for opponent; a miss cannot establish a failed coaching intervention. The grader can now load validated PBP states with --pbp-data, --pbp-season and use the supplemental artifact with --frozen-baselines. Target result is still pending.
