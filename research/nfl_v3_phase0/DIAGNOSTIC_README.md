# Phase 0 diagnostic follow-up — HOLD V3

**Not a production change.** Source scorecard and serving ledger pinned in
snapshot_manifest.json; full graded and unverified shadow scorecard was
retrieved from the same pinned commit. 2,831 original receiving/rushing
serving rows, 6,333 graded and 5,316 unverified V2 yardage rows. No player
name candidate was admitted to the exact-ID cohort.

## Results (executed)
- Over-only, re-ranked by original directional probability before resolving:
  top 2 54/96 = 56.25%; 3–5 31/61 = 50.82%; 6–10 7/9 = 77.78%.
  At >=60%: top 2 45/78 = 57.69% (mean assigned 71.99%);
  3–5 16/27 = 59.26% (mean assigned 64.53%); no rank 6+.
  This is directional yardage replay, not the actual full historical UI board.
  At the floor with one-sided price+book present, top 2 29/56 = 51.79%.
- 46 settled original joint-rank 1–2 Overs versus 50 rank 6–10: mean line
  20.89 vs 49.20; mean/median both observed for 26 vs 2 rows.
  Sigma, snap share and prior/current usage were unavailable in both groups.
  No inferred sigma from 10/90 quantiles, no invented snap or role evidence.
  See over_autopsy.csv.
- 2,212 eligible Serving rows: 338 exact shared medians; 1,874 unmatched:
  1,039 no strict T90 game coverage (192 zeros), 291 exact ID in other
  horizons (11 zeros), 479 unique normalized-name/team/game/market T90
  candidate under a different ID (135 zeros), 65 without exact or name
  candidate (8 zeros). ID candidate != verified crosswalk. There were
  no exact-key T90 unverified rows in this classification. NO_UNIQUE_PLAYER_ACTUAL_NOT_ZERO
  occurs in the unverified V2 archive at other IDs, not proof of a missing
  zero at an exact key. The unmatched rows carry 346 of 350 Serving zeros.
  Shared rushing actual mean 66.47 vs 36.98 unmatched; receiving 63.30
  vs 34.17. Line evidence in the matched set is very sparse (6/338).
- CR2 intercept-only pair estimator with Satterthwaite df:
  receiving V2 minus Serving median MAE +0.8608 (12 week clusters,
  df 9.998, 95% CI [-0.1012,1.8228], p=.0742); game sensitivity
  [-0.4139,2.1354]. Rushing +0.0468, week CI [-2.3503,2.4439].
  The older percentile bootstrap positive-only receiving interval is
  not decisive. The new function is also the small-cluster branch
  of the original paired harness.
- QB source correction: Q is attempts divided by team dropbacks, which
  can include sacks and scrambles, even for a full-game starter. The
  universe includes participating QBs with prior-3 average attempts >=15,
  not necessarily one QB per team game. The new runner replays the
  original model and produces observed residual/quantile histograms,
  snap-share proxies, verified taxonomy only with external evidence.
  Current source revisions may change exact original n/values; manifest
  records byte hashes. Do not interpret as a verified exit cause or a
  predictable double-digit improvement.

## Receipt observer 
The existing original MNF T24 joint batch header has genuine model SHA,
generation at 2026-12-21 01:13:23 UTC, cutoff 01:15 UTC. A new observer
cannot backdate its own capture; archives that miss time/odds/starter
gates are quarantined. The raw joint batch contains a 99-quantile grid,
which improves over the three-quantile grade but is not exact raw draws.
Receipt is keyed by game/model/model commit/horizon/run, includes raw
bytes/hash and explicit rejection flags; unknown model SHA stays unknown.
The one-game observer only reads established producer artifacts; no prediction
generation or publication. A later T30/T10 read of an old T90 source is
explicitly marked source-horizon mismatch. Schedule delays are visible, not
backfilled. A successful future job is required before any prospective claim.

## Run
Rebuild compact inputs with the existing prepare script (now also emits
v2_all.jsonl). Then:
```sh
python research/nfl_v3_phase0/nfl_v3_phase0_diagnostics.py --serving evaluator_only/serving.jsonl --v2 evaluator_only/v2_all.jsonl --out evaluator_only/phase0
(cd research/nfl_v3_phase0 && python -m unittest test_nfl_v3_phase0 test_nfl_v3_diagnostics -v)
```
