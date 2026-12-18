# Price-specific CBB baseline diagnostic — 240-game pilot
Successful source run 50408089500; 240 deterministic hash-selected graded receipts (878 available), 191 verified Draft Kings explicit opening/closing two-sided quotes, 49 no explicit quote. ESPN core event/competition ID and both team $ref IDs matched; provider normalized to reject live, current data never used as historical odds. First 120-probe run 50407762938 returned source fields but rejected spacing in provider; fixed and reran. Source quotes lack verified receipt-time availability, thus theoretical flat-unit opening/closing price benchmarks, not realized bets or a claim of executable return. Odds do not enter the model. Missing quotes not imputed. Same-game market favorite comparison is not a separate selection system.

| Price group | Open W/N | Open ROI | Close W/N | Close ROI |
|---|---:|---:|---:|---:|
| All verified | 124/191 | -12.13% | 124/191 | -11.04% |
| -300 to +300 | 39/88 | -16.30% | 41/94 | -20.09% |
| Moderate favorites | 25/60 | -32.02% | 29/67 | -31.16% |
| Underdogs +100 to +300 | 14/28 | +17.39% | 12/27 | +7.37% |
| Heavy favorites (<-500) | 69/74 | -0.14% | 68/74 | -1.67% |

Closing target cohort market favorite was 46/94 vs model 41/94, model paper ROI -20.09% vs market favorite -22.21% (the market favorite may have a price outside the target band; same games, not same-side price rule). Model/market disagreement 14/33, -0.31% close ROI; agreement 27/61, -30.79%. Small exploratory sample, selected close-price cohorts can differ from opening cohorts; do not infer underdog strategy from sample. Need full archive with same deterministic protocol and new prospective receipts. 25 future pre-tip aggregator-quoted games captured in CBB_MARKET_SHADOW_20261218.json, 11 target range, all pending at freeze, displayed price snapshot 17:00 ET observed 18:09 ET; not verified executable, no bets or deployment.

Fixed-cohort audit: both sides must have a quote within the predeclared target band. The closing pilot cohort is unchanged (94); opening shrinks to 87. Closing predicted mean 64.91% vs actual 43.62%; Brier 0.2842 vs two-sided normalized market 0.2551. On opening fixed cohort both methods win 38/87. Existing odds-free challenger scripts rerun with frozen original chronological train/validation/holdout dates and both-side price cohort, no price used for fit or prediction. Closing validation n=26, original 13 wins, no challenger more wins; holdout n=10, prior close rule 5 vs original 4, all others 4. Far too small for inference; candidate results exploratory.
