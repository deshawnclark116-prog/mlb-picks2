# NFL upset research V1 (not production)

This experiment predicts outright game winners independently from market prices. It does not modify the production player-prop system. First test: season-only logistic baseline vs rolling 3/6-game matchup tree. Historical team stats from nflverse stats_team and schedules releases; train 2016–2023; retrospective evaluations 2024, 2025 and 2026 through Week 14. This deliberately excludes the discussed Week 15 games. No promotion: rolling challenger underperforms on pooled accuracy, Brier, and upset recall.

Reproduce:
```
python -m pip install pandas numpy scikit-learn
curl -fL https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv -o games.csv
for y in $(seq 2016 2026); do curl -fL https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_${y}.csv -o team${y}.csv; done
python nfl_upset_research_v1.py --games games.csv --team team*.csv --out report.json
python -m unittest test_nfl_upset_research_v1.py
```

Next experiment: opponent-adjusted recent efficiency with shrinkage, separate QB availability scenarios, and timestamped primary-source reports. No arbitrary point adjustment from news. For every game, collect team injury reports including practice participation (even if no official game designation), coordinator/role changes, prior QB hits and recent offense and defense splits, source URL and exact capture time. Unknown is not healthy. Require factual evidence on both sides, not just underdogs, and archive before kickoff. Human hypotheses about motivation/letdown require separate labels, supporting and counterevidence, and must not be represented as observed facts. Fit any evidence-based adjustment using past-only training and evaluate subsequent untouched matchups, including games not flagged. Do not edit stored predictions.

Week 15 Carolina/Cincinnati research case (retrospective case, **not** an original pregame forecast):
- Dec 6 Browns official postgame report: 18 QB hits, five sacks. https://www.clevelandbrowns.com/news/browns-offense-records-170-rushing-yards-in-week-13-win-by-the-numbers
- Dec 18 Bengals report: Burrow ribs, limited practice, no game designation. https://www.bengals.com/news/week-15-2026-injury-report-panthers-bengals
- Dec 17 Panthers coordinator report: 17 sacks over last six vs 10 first seven. https://www.panthers.com/news/three-takeaways-from-coordinators-thursday-including-the-need-for-pressure-on-joe-burrow
- Dec 16 Bengals preview: Carolina had won four of five. https://www.bengals.com/news/scouting-report-week-15-2026-carolina-panthers
- Possible trap-game context, not a proven emotional state; coach explicitly stressed focus. https://www.bengals.com/news/quick-hits-zac-taylor-week-15-2026-panthers

The historical experiment does not incorporate these article findings. No game-day news ingestion, automatic capture, or calibrated injury adjustment exists yet. No ROI claim.

Evidence intake: `nfl_upset_evidence_v1.py --input evidence.json --out-dir receipts` validates timestamps and team identity, separates factual claims from hypotheses, records factual coverage for each team, and refuses to overwrite a receipt. It is a manual input contract, not an automated news crawler or independent fact verifier; upstream must attest real capture time. Synthetic test data are not real forecasts.
