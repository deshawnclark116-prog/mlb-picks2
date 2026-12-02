# CBB research registry — December 2, 2026

Production champion: CBB_HYBRID_V1; unchanged. Research is odds-independent.
All 2025, 2026 and current 2027 data have now been examined. No further retrospective results are untouched validation.

| Branch | 2025 Brier | 2026 Brier | 2027 Brier | Status |
|---|---:|---:|---:|---|
| Production reconstruction | .177770 | .177700 | .140001 | Live incumbent |
| Dynamic strength tree | .169052 | .169612 | .135053 | Historical comparison benchmark |
| Multiscale | .167875 | .168294 | .131629 | Historical probability benchmark |
| Graph ensemble | .167585 | .168377 | .134322 | Frozen: failed 2027 gate |
| Player v2 | .167012 | .166970 | .128908 | Promising diagnostic, not selected on 2025 |
| Dual player ensemble | .166992 | .167252 | .128726 | Frozen prospective candidate; failed 2026 significance gate |
| Shuffled player control | .167964 | .168638 | .132465 | Negative control, no serving |
| Four factors v2 | .167626 | .167549 | .131974 | Frozen: failed 2027 gate |
| Joint latent player/team | pending | pending | pending | Research-only |

## Forward protocol

- Separate state branch: cbb-independent-research-state.
- Save all frozen candidate probabilities, not only the apparent historical winner.
- No sportsbook inputs, no current-game final participants, no future results.
- Each original is exclusive-create, keyed by ESPN game ID, with UTC timestamps, source commit and SHA256.
- Grade against completed official schedule matching both team IDs; never overwrite the original.
- First run and grader are branch-push workflows; a recurring default-branch workflow is not yet installed.
- Before promotion, require a genuinely fresh paired cohort, at least 500 games and 30 game-days, with 95% date-block bootstrap interval for candidate-minus-incumbent Brier strictly below zero; no log-loss degradation, no winner-accuracy degradation, and no substantial deterioration of high-confidence selections. Report neutral and road slices with uncertainty and coverage. If multiple candidates are compared, predeclare a single primary candidate or correct for multiple comparisons before declaring a winner. No automatic promotion.
- Player box-score availability is not a verified pregame roster. Joint latent ratings are regularized game-level associations, not identified on-court plus-minus.
- Future genuinely new information: verified preseason rosters, player availability, transfer eligibility, actual travel/site geography, and play-by-play possession sequences.

## Reproduction

- Round 1: workflow run 46987703894
- Round 2: 46988629627
- Round 3: 46988824600
- Round 4: 46989419974
- Round 5: 46989581829
- Round 6: 46990223344
- Independent grader: 46990377673
