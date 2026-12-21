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

## Execution follow-up (same night; no model promotion)
- Official current nflverse player crosswalk verified all 479 suspected
  ID mismatches plus 51 other name-missed rows; 530 rows had equal team,
  actual and valid medians at canonical T90. Revised mutually exclusive
  unmatched reasons: 1,039 no strict T90 game, 291 horizon, 530 verified
  ID mismatch (138 zeros), 14 no canonical forecast in archive (5 zeros).
  No exact canonical zero-truth unverified row in this classification.
- Supplementally rejoining those 530 with the original 338 yields 868
  candidate pairs, of which 10 collide under canonical keys and are
  quarantined (5 duplicated game/player/stat keys). Of 858 unique
  paired rows, rushing n=336 zero rate 11.31%, MAE 20.81 vs 20.38,
  V2 minus serving week CR2 CI [-1.89,+1.03]; receiving n=522 zero
  rate 19.92%, MAE 22.04 vs 22.23, CI [-0.56,+0.94]. These zero rates
  are close to the native Serving zero rates 11.61% / 18.42%.
  The source crosswalk is current and byte-hashed; this is a retrospective
  sensitivity analysis, not a rewrite of the frozen original cohort.
- QB residual replay completed successfully: 538 qualifying 2025
  QB-player rows, 501 distinct team games. Overall median residual +3.66 pp;
  >=95% offensive snaps (414) +5.56 pp, <95% (124) -15.52 pp.
  Exactly 100% snaps (373) median +5.60 pp; 79.1% underpredicted.
  Early 2026 current source n=98, not original n=96. All exit causes
  remain unknown absent independently verified evidence.
- Isolated Q oracle decomposition also executed. 2025 MAE 66.38 -> 48.40,
  17.97 yd overall gain. Full/near-full participation 58.09 -> 53.42,
  +4.67 yd gain; reduced participation 94.05 -> 31.67, +62.38 yd gain.
  Reduced participation contributes 80.0% of total absolute error reduction;
  this is oracle sensitivity, not expected pregame performance. Current
  source replay differs slightly from original report's 66.52 -> 48.13.
- Actual MNF T24 observer job 50708703563 and repeat 50708856961 succeeded,
  both appended receipts to the dedicated archive branch. First pass
  counted the V2 checksum footer as a row; fixed reader verified the exact
  footer SHA and 321 forecast records, with 15 Serving rows. Both runs
  preserve original raw bytes; all receipts uncertified because timing,
  source publication and market/starter metadata are incomplete. The
  T90/T30/T10 scheduled observer is active on main; it does not invoke
  either model and cannot certify a new horizon from an older forecast.
