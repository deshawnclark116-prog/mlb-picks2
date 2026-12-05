# CBB Bayesian covariance challenger — Dec 5, 2026

Independent state-space margin forecasting using full cross-team posterior covariance, heavy-tailed game observation update, venue parameter and team-specific pregame volatility/pace. No V1 projected scores, probabilities, or blending. Temperature fit on prior seasons only. Fixed architecture: DF 6, initial team SD 18, offseason SD 10, carry .65, daily process variance .22, home prior 5/100 possessions, venue SD 2, residual volatility prior SD 17, prior count 12. Same-day forecasts frozen before updating state. Historical benchmarks are the existing multiscale and player-network trees and fixed dual-player ensemble; no claim of untouched historical validation.

Workflow 47543964384 / commit 4cd38cdadc740b4588358db1d59927b531ea5d07. Compare chronological 2025/2026/2027 on identical rows, winner accuracy and Brier/log-loss, paired date-block Brier interval, competitive incumbent 60–80% subset, neutral sites, disagreements and unique correct predictions. No automatic promotion and no parameter rescue on already examined seasons.

## Recent production error attribution (verified Dec 2–3 T24 only)
100 games 69 wins. Average picked-side forecast margin +13.808, actual +13.750. Within 60–79% confidence: 23/42 wins, forecast margin +6.757, actual +3.976. The 19 losses: forecast +6.358, actual -8.632; picked team scored 6.579 points below forecast, opponent 8.405 above. Picked team below forecast in 15/19; opponent above forecast 17/19; both 13/19. Home selections 22/37, away 1/5 (very small sample), neutral zero. These are descriptive conditional loss attributions, not causal evidence or a justification for automatically downweighting road teams. Do not optimize against this sample.

## Completed diagnostic results — freeze full replacement

Run 47543964384 succeeded; 26,874 raw history games; evaluation 14,414 games. 2025 dual 4682/6285, covariance 4682; Brier .166992 vs .167479. 2026 dual 4668/6299, covariance 4673; Brier .167252 vs .168793. 2027 dual 1459/1830, covariance 1452; Brier .130834 vs .137181; paired Brier delta CI [.002025,.010822], significantly worse. Competitive cohort hits covariance vs dual: 1689/2510 vs 1702, 1653/2484 vs 1656, 301/494 vs 309. Neutral-site Brier improved in all three years, but accuracy did not consistently improve. No routing or selective promotion based on these inspected cohorts. Rejected full replacement; no retuning.

Next independent architecture: shared GRU/attention encoder over 12 raw historical game observations per team, including opponent pre-meeting profile, recency, venue, prior rotation concentration. Antisymmetric pair head directly predicts wins and jointly learns margin; no incumbent inputs. Fixed training 16 epochs with BCE and margin auxiliary loss. Workflow 47544796767 commit d482cd9615fb03f36a172b6caa43e30423a51744; identical chronological cohorts vs dual player benchmark. No promotion from seen seasons.

## Neural ordered history completed — reject

Run 47544796767 success. 2025 4518/6285 vs dual 4682, Brier .178254 vs .166992; 2026 4591/6299 vs 4668, Brier .178530 vs .167252; 2027 1427/1830 vs 1459, Brier .143526 vs .130834. All paired Brier intervals strictly positive (worse). 1,885 distinct winner disagreements, net -273 wins. Freeze no retuning.

## Next investigations — Dec 5

Raw spatial audit run 47545414856 succeeded: 217,852 text-parsed field goal attempts from 1,822 current-season games, four coordinate columns, 51 distinct raw x and 85 distinct raw y values. Non-null alone does not establish accurate location, tracking precision, or complete reconciliation. New spatial signal experiment 47545671846 / d10088e1289c729c2cc2a018689aff19f53bacff requires exact FGA, FGM, 3PM, 3PA for both teams and valid coordinate ranges. Compare nine coarse coordinate buckets to two/three-only control with identical historical feature model, plus dual player benchmark. This is new source information, not a new independent full model.

Independent team-specific opponent-response experiment 47545535935 / c546f55d54c973576be61f01ef506134e7a5a286 uses causal per-team ridge regressions of opponent-adjusted scoring residuals on opposing offensive/defensive style, true three attempt rates, and additive-control ablation. Same seasonal cohorts, no model promotion, no parameter rescue.

## Completed team-specific response experiment — reject

Run 47545535935 succeeded; 53,750 valid true 3PA-rate team box rows. 2025 response 4625/6285 vs dual player 4682, Brier .170496 vs .166992. 2026 response 4661/6299 vs 4668, Brier .170598 vs .167252. 2027 response 1457/1830 vs 1459, Brier .135764 vs .130834. All paired Brier intervals against dual player strictly worse. Team-specific response vs its additive control Brier differences not significant in any season; no reliable incremental signal from this specification. Total -66 correct vs dual player. Freeze this design, no retuning. Spatial signal test in progress separately.

## Spatial shot-location model completed — not promoted

Run 47545671846 succeeded. Both teams' FGA, FGM, 3PA and 3PM and coordinate range reconciliation: 506/6115 (2023), 358/6149 (2024), 1514/6133 (2025), 6029/6274 (2026), 1744/1822 (2027). Coverage shift is substantial. Spatial vs dual player: 4683 vs 4682 wins / 6285, 4628 vs 4668 / 6299, 1461 vs 1459 / 1830; total -37. All paired Brier intervals vs dual include zero; spatial vs coarse two/three control significantly worse in 2026 (CI [.000254,.001469]). Competitive 2027 both 309/494. No location-specific gain established. Freeze the specification; do not optimize the inspected seasons.

## New passing-network signal hypothesis

Run 47548322306, commit 1591071b856f6980312c7f0ab9452141bad70e93. Reconcile named passer-scorer pairs from explicit assist wording and athlete IDs to team assist total, individual assist counts, and shooter made-field-goal capacity. Past-only weighted connection strength and retention under projected prior rotations. Pair features tested against individual marginals on identical rows, plus unchanged stronger research benchmark. Require sufficient reconciled data, no automatic promotion, no current-game player identities, no causal or tracking claims. Separate experiment from previously rejected spatial specification.

## Passing-network experiment completed — no promotion

Run 47548322306 succeeded. 604,401 reconciled assist events across 45,699 team-game records. Pair-network correct winners vs dual-player: 4700 vs 4682 / 6285 (2025), 4660 vs 4668 / 6299 (2026), 1457 vs 1459 / 1830 (2027). Net +8 / 14,414, but competitive cohort -3 wins, current-season Brier .131848 vs .130834; all three paired Brier CIs vs benchmark and vs individual-marginal control include zero. No consistent incremental predictive signal, no retuning on the inspected cohorts. The evidence supports preserving the strongest benchmark rather than promoting a passing-pair overlay. Current limitations: no verified historical pregame availability, pair counts are observational, not causal. Production unchanged.
