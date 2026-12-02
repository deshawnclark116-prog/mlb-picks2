# HANDOFF: what this project is, what is done, what is not

Last updated: 2026-12-02. Written in plain language on purpose. If something breaks or a new person (or a new AI session) picks this up, start here.

## 1. What this is

A multi-sport prediction system. Two GitHub repos work together:

| Repo | What lives there |
|---|---|
| `mlb-picks2` | Models, data, research and the scheduled jobs that publish predictions: **NFL**, **CBB** (college basketball), CFB, NHL, MLB. |
| `mlb-picks3` | The website (frontend) plus the **NBA** pipeline (`nba/`) and its scheduled jobs. |

Both repos are public, so GitHub Actions minutes are free.

## 2. Rules the owner has set (do not break these)

1. **Never use sportsbook lines inside a model.** Lines may be used only to *grade or compare* when the owner asks.
2. **NFL numbers are judged as hit or miss on the projected number.** No "safe numbers". The projection is either reached or it is not.
3. **Only grade players who actually play.** The frontend does not show inactive players.
4. **CBB: moneylines only.** No spreads, totals or props for now. The CBB model has no props.
5. **NHL: hands off.** Do not run or edit the NHL forward routine. Read and grade only.
6. **Do not fabricate matchups.** Say what is known; show actual results.
7. **Report honestly.** If a test does not hold up, say so. Several earlier claims were retracted (see section 8).
8. Plain, simple language. Stop re-asking permission for obvious next steps.

## 3. Status by sport

### NBA (repo `mlb-picks3`): working, results not yet graded
- **Model:** V5 possession-level simulation blended with V4, lineup overlay. Code: `nba/nba_v5_forecast.py`.
- **Featured picks** (the four per game on the site) are now **points, rebounds, assists and threes only** (PR #163). Steals, blocks and turnovers stay on the full model board. Tests encode this.
- **Starters:** NBA posts *Confirmed* lineups about 30 minutes before tip; earlier it lists *Expected* starters. A player listed as an expected starter with no injury flag now counts as `EXPECTED_STARTER` (shown "STARTER EXPECTED") until the official lineup posts, then becomes `CONFIRMED_STARTER` (PR #164). Expected lineups never count as confirmed inside the simulation.
- **Automatic lineup checks:** workflow `nba_v5_lineup_watch.yml` reads tonight's tip times from the board and runs the lineup poll **28, 18 and 8 minutes before each tip** (PR #165). It exists because GitHub's own 5-minute cron fires only 1 to 4 times a day.
- **Roster-match fix:** traded or newly added starters (for example, Watson and Haliburton on Dec 1) were missing from the lineup matcher, so whole teams went unverified. The matcher and validator now use the same ESPN-recovered current-roster players as the forecast (PR #166).
- **Verified working Dec 1:** the 7:00, 7:30, 8:00, 8:30 and 9:00 games each got a forecast with confirmed starters.
- **Not done / open:**
  - No V5 results have been graded against actual outcomes. The probabilities are labelled **uncalibrated**.
  - On Dec 1, 1 of 16 teams still did not match its starters (cause not traced).
  - Two push-triggered checks failed on Dec 1: a mobile-browser test for the CFB/NHL screens and a historical-results publishing job. Not confirmed whether they were already failing before the NBA changes.
  - The featured picks lean heavily on threes. Check results before assuming that is good.

### CBB (repo `mlb-picks2`): well calibrated on history, live record has gaps
- **Model:** `CBB_HYBRID_V1` champion in `cbb_game_engine_v0.py` (on `main`): gradient boosting for margin, ridge for totals, special neutral-site handling.
- **Live record:** saved first-seen picks live on branch **`cbb-forward-state`** under `cbb_forward/champion_v1/` (`originals/` = the pick, `grades/` = the result). A pick must be saved before tip to count.
- **Evidence:**
  - Older holdout (5,591 non-neutral games, 2025-26): calibrated at every level (e.g. 60-70% picks stated 65.1%, won 64.3%).
  - This season (1,356 non-neutral games, model trained only on earlier seasons): also calibrated (60-70% stated 65.2%, won 65.4%).
  - Live first-seen picks (184 graded): the 50-80% range stated 64.3% and won 56.9%. That gap is only about 1.6 standard errors, so it is **not proven**. Most of it sits in neutral-site games and road-team picks.
  - **Neutral-site games are the one repeated soft spot**: this season 244 games stated 60.9%, won 57.0%.
- **Versus DraftKings (148 graded games, lines pulled after the fact so probably closing lines):** winner picked 66.2% (model) vs 64.9% (book). The book's percentages scored slightly better. When the two disagreed on the winner, the model was right in 16 of 30. By underdog size: short underdogs (even to +149) won 12 of 16, +150 to +249 won 1 of 8. Small samples. Treat as a hypothesis, not a rule.
- **Heavy favorites (80%+):** the model is accurate, but most are priced -800 or worse and many have no line at all. Break-even at -800 is about 89%.
- **Known gap:** the forward job saved **no picks for Dec 1** (saves jump from Nov 30 to Dec 2). Fix this first.
- **Planned next:** (1) investigate neutral-site handling; (2) schedule the daily save from game times like the NBA watcher; (3) a daily "trust report" (stated vs actual by confidence level, with a neutral-site flag); (4) re-check calibration at about 300 graded live games, and only then consider shrinking mid-range picks toward 50% using live results only.

### NFL (repo `mlb-picks2`): live, but the hit rate is only about 52%
- **Live yardage model:** `nfl_yardage_v2x` (PR #203): XGBoost trained 2016+, uses injuries, practice status, teammates out and snaps. About 2% closer to actual yards than the previous model. Falls back to `nfl_yardage_v2`.
- **Reality check:** the projection is a median, so it is reached about 50 to 55% of the time at every size (receiving 52.4%, rushing 50.5% on 6,430 walk-forward games). The average miss is about 15.7 (rushing) and 16.8 (receiving) yards even with perfect workload knowledge.
- **Tested and did not help:** team matchup, scheme, defender, offensive-line, box-count and gap features (a control with a random opponent overturned one apparent rushing gain); a whole-game play simulation; subset selection (subsets that hit 57-60% in 2024 fell to 47-54% in 2025-26); a chance-of-playing screen (only about 8% of projections are duds, so dropping them lifts the hit rate by roughly 1 to 2 points at most).
- **What did replicate:** better per-player efficiency estimates (receiving about 1.7 to 1.9% better). Not enough to change the hit rate.
- **Still in the builder, rejected by the owner:** the "safe number" layer in `nfl_serving_builder_a.py` (fields `safe_number`, `safe_number_probability`). It can be removed on request.
- **Open options:** paid player-tracking data (routes, separation, blocking); a probability-based top-four selector (the frontend currently can only rank picks that carry `nba_style_reach_probability`).
- Research is in `research/nfl_intel/` (start with `AUDIT_AND_RESULTS.md`) and `research/nfl_model_tests/`.

### NHL: paused
Per the owner, do not run or edit the NHL forward routine. Shot-count V2 forecasts are paused.

### MLB / CFB / soccer / tennis
Not worked on in the latest sessions. Their workflows still exist in `.github/workflows/`.

## 4. How things run

- **Scheduled jobs are best-effort.** GitHub cron often fires only a few times a day. Anything time-critical should be scheduled from tip times, as `nba_v5_lineup_watch.yml` does. The CBB daily save should be changed the same way.
- **GitHub API:** the built-in GitHub MCP is retired; use `gh api` (REST). GraphQL is refused, so `gh pr` and `gh search` do not work. Force-push is denied.
- **Hosting:** the owner cannot currently pay for Render. Anything needing a paid server will not run.
- **Sandbox sessions** can lose background jobs silently and are ephemeral. Commit and push work you want to keep. Run long jobs detached and save results as they come.
- **Clocks:** the machine clock is UTC. Games are scheduled in ET (UTC minus 5 in winter). "Yesterday" for the owner means the ET date.

## 5. Where to look first when something seems wrong

| Question | Look here |
|---|---|
| Did tonight's NBA forecast run? | Latest commits to `docs/nba_v5_latest/latest.json` in `mlb-picks3` ("NBA V3 latest run + V4 + V5 shadow"); each game has `forecast_at_utc` and per-player `starter_evidence`. |
| Did lineup checks fire? | Actions tab: "NBA V5 lineup watch" log shows `NBA_V5_LINEUP_WATCH_PLAN` and `..._CHECK` lines; "NBA V5 official daily-lineups pretip poll" shows the feed result. |
| Which NBA starters failed to match? | The poll log's `reasons` field, e.g. `NBA_STARTER_UNMATCHED_OR_AMBIGUOUS_ESPN_ROSTER`. |
| CBB picks and results | Branch `cbb-forward-state`, `cbb_forward/champion_v1/`. |
| NFL model and tests | `nfl_yardage_v2x.py`, `nfl_serving_builder_a.py`, `tests/test_nfl_*`. |

Run the test suites before shipping: `npm test` in `mlb-picks3` (253 JS tests plus Python NBA tests: `python -m unittest discover -s tests -p "test_nba_v5*.py"`), and `pytest tests/test_nfl_*.py` in `mlb-picks2`.

## 6. Prioritized to-do list

1. **CBB:** fix the missing daily saves (Dec 1 has none); schedule the save from game times.
2. **CBB:** investigate neutral-site calibration; add the daily trust report.
3. **NBA:** grade V5 picks against actual results; check whether picks that are mostly threes are actually good; trace the one unmatched team.
4. **NBA / CFB / NHL:** find out whether the two failing push checks pre-date the NBA changes.
5. **CBB:** at about 300 graded live games, re-check the mid-range gap and decide whether to shrink.
6. **NFL:** owner decision on removing the safe-number layer; decision on buying tracking data.

## 7. Open questions for the owner

- Remove the NFL safe-number layer from the board? (Pending.)
- NBA starter data: the project uses the public NBA daily-lineups feed. A licensed source (for example, Rotowire) was discussed but not decided; the feed's data-use rights are not independently established.
- Whether to track a "75-90% only" CBB line separately. The owner chose to wait.

## 8. Things that were claimed and then retracted (do not repeat)

- A "chance-of-playing" screen lifting the NFL hit rate from 55% to 63%: that came from one week of 94 players and does not hold (about +1 to +2 points at most).
- NFL rushing "matchup" gains: they were the player's own efficiency; a random-opponent control showed no matchup effect.
- CBB early-season overconfidence: based on a simpler model; the real champion did not show it.
- A handicapper "information edge" claim and some NBA-versus-NFL gain claims were withdrawn.
- "Did not play" was once inferred from "no stat line"; use snap counts instead (inactive versus active with no production).
