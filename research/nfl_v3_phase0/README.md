# NFL V3 Phase 0 — initial evidence dump (2026-12-20 ET)

**HOLD: do not start V3-1.** These are real retrospective results, not an untouched holdout or prospective promotion. No live model/threshold/feed changed.

## Architecture and source identity

- Repository main source and existing grade files pinned to `ee32217fb560dd64fe9e3cb9f79f1535623e8626`; shadow-state archive ref pinned to `a3f5d507aabe0ecc63ff0d3e66ad1fc786fc3f38`. This does not assert the Render deployment SHA or prove every historical forecast used exactly that code.
- Serving: `nfl_serving_builder_a.py`, a changing public forecast path (historical usage simulations, context model including spread/total when used, eligibility and publication filters). Grade archived first-seen serving rows via `nfl_grade_all_pregame_predictions.py` and separate `nfl_numeric_forward_grade.py`.
- V2 research: `nfl_phase1d_runner.py` and Phase1E original forecast grades via `nfl_v2_firstseen_true_stats_backtest.py`; independently frozen joint simulations with participation and T24/T90 distinctions. Do not confuse the market-context serving helper also named `nfl_yardage_v2.py` with the shadow joint engine.
- Source blob IDs are in snapshot_manifest.json. Existing scorecard aggregate: 5,212 serving predictions all markets, 4,016 verified, 1,196 unverified; research 72,612 archived game/horizon/stat rows, 37,017 graded, 35,595 unverified. These all-market counts do not represent independent games.

## Correction of earlier discussion

The original Phase1C report and code label **S0 static and S1 dynamic**. Dynamic actually **worsened** pooled development CRPS:
| Stat | S0 static | S1 dynamic |
|---|---:|---:|
| Rush yards | 7.9157 | 8.0243 |
| Receiving yards | 7.8141 | 7.9178 |
| Passing yards | 30.4509 | 32.1682 |

The previous conversational interpretation was reversed. S0 was retained. This does not prove all dynamic architectures fail.

## Matched archived yardage audit

Native serving inputs: 1,084 rushing and 1,747 receiving rows (of which 844 and 1,368 independently graded with a valid pregame ledger). No serving passing rows in this grade. V2 extraction: 6,333 graded yardage forecast rows spanning all four horizons, obtained by reading the entire graded-row portion of the very large original scorecard in overlapping chunks and deduplicating forecast IDs.

| Metric | Serving rush | V2 strict T90 rush | Serving rec | V2 strict T90 rec |
|---|---:|---:|---:|---:|
| Graded actual count | 844 | 603 | 1368 | 1481 |
| Actual zeros | 98 | 122 | 252 | 440 |
| Actual negative | 13 | 27 | 6 | 14 |
| Median forecast MAE (native, differing rows) | 20.90 | 15.32 | 22.98 | 15.30 |
| Median forecast count | 799 | 603 | 1286 | 1481 |

Paired on exact game/player-ID/market + equal team/actual, separate horizons, no fuzzy mapping. On T90:

| Stat | Shared medians | Serving MAE | V2 MAE | V2 minus serving, 95% week-block CI |
|---|---:|---:|---:|---|
| Rush | 112 | 28.54 | 28.59 | +0.05 [-2.10, 1.86] |
| Receiving | 226 | 29.86 | 30.72 | +0.86 [0.16, 1.73] |

Week-block inference is tentative with 12 clusters; game-bootstrap sensitivity for receiving [-0.43, 2.09]. Different actual capture times; incomplete provider-ID equivalence; not an unbiased starter/prop-eligible cohort. Both models look worse when restricted to common rows. V2's low native MAE is not proof it beats serving. T90 passing native median MAE 71.08 (170 rows). No cross-model passing comparison.

Original numerical grader at current main (different subset): 607 rushing 21.929 median forecast MAE, 981 receiving 22.518; separate first-seen grader skipped 857 unverifiable first-seens and 387 ungraded. Do not equate that run or Phase1C development CRPS with this broader original serving grade. Full CRPS from the frozen archives remains unidentifiable: only mean/p10/p50/p90 retained in the accessible grade. Report exact 3-quantile mean pinball loss and interval coverage, not approximated CRPS. V2 exact batch generation timestamp null in all T90 yardage grade rows; nominal horizon verified by existing grader, not fresh exact-source publication proof. No historical pulled-prop flags; no starter_verified=true in serving yardage ledger matching current grade, false 592, missing 2,239. False is not proof of nonstarter. No claim of strict prop-eligible cohort.

## 2x2 game-winner ablation (new execution)

Data: downloaded nflverse public schedules and 2016–2026 stats_team weekly CSVs. Inputs content-hashed. Fixed fit 1,629 games through 2023, 606 identical retrospective eval games (2024/25/2026 W1-14); no odds feature, exclude ties and insufficient history. Exact original diagonal replicated.

| Feature set | Logistic accuracy / log loss | Tree accuracy / log loss |
|---|---|---|
| Season | 64.19% / .63246 | 63.53% / .64585 |
| Rolling + season | 63.86% / .63031 | 62.05% / .64649 |

Rolling logistic improves Brier (.22058 vs .22133) and log loss (-.00215) yet 95% week-block log loss CI [-.01131,.00614] spans zero. **Inconclusive**, don't cut feature family nor promote. Tree comparison indicates estimator confounding; both week and game cluster sensitivity available. Source historical publication timestamps unverified; not prospective. Close-game market calibration not executed.

## Ranking audit

483 original pregame directional serving yardage candidates with a valid original line and probability. Re-ranked per game by logged probability before grading (not actual published UI rank). Raw rank groups:
| Group | Candidates | Settled W/L | Hit rate | Mean assigned probability |
|---|---:|---:|---:|---:|
| 1–2 |142|116|61.21%|79.57%|
| 3–5 |137|117|62.39%|71.19%|
| 6–10 |148|133|62.41%|64.68%|

Unresolved rows not losses. Top confidence group is overconfident and did not outperform lower groups descriptively. Prior-week binned calibration diagnostic available but ranks don't monotonically improve; different subset (first week unavailable). Zero candidates with certified same-line two-way quote + source timestamp in current ledger; block market EV/uncertainty EV/CLV. Do not infer paired price from fair_prob, one-sided prices or closing odds. Raw band details in phase0_results.json.

## Prior-development oracle recovery

Existing 2025 and early-2026 error-budget study contains full component coalitions; exported actual single-swap and sequential coalition results (not a new frozen-serving six-swap experiment).
- 2026 rush n=148: baseline 25.631; perfect carry share 17.989; perfect team volume 21.9496; both 13.0003.
- 2026 rec n=390: baseline 22.5919; perfect target share 15.7042; perfect team targets 21.8074; both 15.1354.
- 2025 rec route chain n=2,292: baseline 22.6075; team dropbacks+route participation+target per route oracle 16.4258.

These oracle swaps reveal sensitivity only. They cannot quantify predictable gains; reverse causality and conditional-on-appearance selection matter. Requested frozen model simulated-component cascade (script/plays/snaps/routes/opportunities/availability) and four injury strata remain blocked by lack of matching archived intermediate predictions and independent exit evidence. No fabricated exits or injury counts.

## Freeze and remaining work

- Baseline code/archives pinned, read-only audit utilities executed, and proposed gate contract recorded. Local receipt writer rejects late/uncertain source capture and duplicate writes; tested with synthetic unit fixtures only. It is **not integrated with live scheduler or immutable external storage**, and cannot freeze past games. No prospective prediction captured by this branch. Existing shadow ledger remains intact.
- Before V3-1: reconstruct canonical point-in-time cross-provider ID mapping and verified prop-eligible roster, capture actual distribution samples or sufficiently dense quantiles and compute same-row CRPS; establish exact odds/pulled flags and publication timestamps; instrument production/shadow to archive intermediate component predictions and ground-truth exits; deploy and smoke-test pregame append-only receipts with archive hashes. These are blockers, not completed deliverables.
- Phase0 contract uses provisional 1% noninferiority margins and minimum sample/checkpoint, chosen before V3 model work, subject to review. No V3 training or promotion.

## Reproduction

From full repo files at pinned source SHA, pass archived JSON and original log to `nfl_v3_phase0_prepare.py --serving ... --v2 ... --ledger ... --out evaluator_only/`; pass resulting serving.jsonl and v2.jsonl into `nfl_v3_phase0_audit.py --serving ... --v2 ... --out results.json`. Archived paired input hashes reflect current compact representations; key/order encoding may change bytes in re-export without changing rows. Game ablation source URLs and commands as per original research file, then `python nfl_v3_game_ablation.py --games games.csv --team team*.csv --out game_ablation.json`. Run `python -m unittest discover -s . -p 'test_nfl_v3_phase0.py' -v` from this directory.
