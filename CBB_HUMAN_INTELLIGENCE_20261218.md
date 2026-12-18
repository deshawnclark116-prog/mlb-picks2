# CBB human intelligence challenger — pregame evidence lab

Research branch only. No production modification, publication, confidence boosts, or sportsbook lines.

## First prospective capture
December 18, 2026, 11:45:45 a.m. Eastern, before all 19 scheduled tipoffs. Manually reviewed public web-search results, news reports and official team previews. 32 distinct reviewed sources cover 19 games, 12 both teams; 14 games have coded facts. Five social links/attempts are profile-only, inaccessible, or video metadata only. No direct social post content is verified. An official link to a social profile proves the account association, not the content of a post. The frozen seed stores original T24 receipt identifiers and SHA, source URLs, observed timestamps, dates when known (not fabricated publication times), paraphrased facts, and missingness. No outcomes. This is a later pregame snapshot, not a T24 snapshot; comparisons must consider the timing gap. Independent reports and team news need corroboration, and official previews may be selective.

## Model
Code captures documented preparation, coach-identified issues, academics/rest, travel, new coaches, unusual start times, first ranked opposition, roster/availability changes when confirmed. It does not score vibes, infer private emotions, or count repeated reporting as independent evidence. Zero, unknown and conflicting reports are distinct. Social content needs a specific post, source account verification, precise publication timestamp and reviewed paraphrase; a linked profile or video title is not evidence of content. Current seed has no confirmed social features. Current exact source association and factual coding are manually reviewed, not fully automated.

Run:
```bash
python -m unittest -v test_cbb_human_intelligence
python cbb_human_intelligence.py CBB_HUMAN_SOURCE_SEED_20261218.json
python cbb_human_source_probe.py CBB_HUMAN_SOURCE_SEED_20261218.json source-probe.json
```

The source probe checks public page reachability and extracts publication metadata and linked social URLs; these are unreviewed and not promoted into model features. Retrieval after tip is only a source-access diagnostic. No scraping gated accounts. The research workflow runs tests and probes on research branch pushes; no daily scheduled collection is installed.

## Validation
For externally audited graded JSONL rows with `snapshot`, `home_win` and `grade_observed`, invoke the script with `--graded`. Evaluate chronological held-out capture-date blocks with only grades known before block cutoff and at least 100 earlier competitive games; compare frozen champion, intercept-only recalibration, and regularized evidence-offset model on identical rows. Report accuracy, Brier and log loss. This is exploratory; minimum is not a promotion rule. Require a sufficiently large independent test set, uncertainty intervals and matched-time control (same later cutoff without news), separate missingness/coverage controls, human-only ablations and no degradation in strong favorites before even considering deployment. No new actual performance has been established. The current strong-favorite champion is untouched.
