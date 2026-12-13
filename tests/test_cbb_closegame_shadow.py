import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cbb_closegame_shadow as S


def receipt(**kw):
    base = dict(game_id="1", home="H", away="A", home_team_id="10", away_team_id="20",
                tip_utc="2026-12-13T23:00:00+00:00", first_seen_utc="2026-12-13T05:00:00+00:00",
                checkpoint="T24", neutral_site=False, home_prior_games=10, away_prior_games=9,
                estimated_margin_sd=13.25, model_version="CBB_HYBRID_V1",
                projected_home_margin=5.0, probabilities={"home_win": 0.6462})
    base.update(kw)
    return base


class RuleTests(unittest.TestCase):
    def test_close_non_neutral_game_is_shrunk_and_shifted(self):
        m, p, used = S.adjust(receipt(projected_home_margin=5.0))
        self.assertTrue(used)
        self.assertAlmostEqual(m, 0.80 * 5.0 - 1.50, places=4)
        self.assertLess(p, 0.6462)

    def test_lopsided_close_and_neutral_and_early_games_are_untouched(self):
        for kw in (dict(projected_home_margin=12.0),          # not close
                   dict(neutral_site=True),                   # neutral site
                   dict(home_prior_games=4),                  # too few games played
                   dict(away_prior_games=6)):
            r = receipt(**kw)
            m, p, used = S.adjust(r)
            self.assertFalse(used, kw)
            self.assertAlmostEqual(m, float(r["projected_home_margin"]), places=6)

    def test_an_away_lean_is_pushed_further_toward_the_away_team(self):
        m, _, used = S.adjust(receipt(projected_home_margin=-4.0))
        self.assertTrue(used)
        self.assertAlmostEqual(m, 0.80 * -4.0 - 1.50, places=4)

    def test_a_small_home_lean_can_flip_to_the_away_team(self):
        m, p, _ = S.adjust(receipt(projected_home_margin=1.0))
        self.assertLess(m, 0)
        self.assertLess(p, 0.5)


class PipelineTests(unittest.TestCase):
    def test_derive_is_immutable_and_grade_scores_both_models(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig, shadow, cgrades, sgrades = (root / x for x in ("orig", "shadow", "cgrades", "sgrades"))
            (orig / "T24/2026/12").mkdir(parents=True)
            (orig / "T24/2026/12/1.json").write_text(json.dumps(receipt(projected_home_margin=1.0)))
            self.assertEqual(S.derive(orig, shadow), 1)
            self.assertEqual(S.derive(orig, shadow), 0)        # never rewritten
            out = json.loads((shadow / "T24/2026/12/1.json").read_text())
            self.assertEqual(out["champion_p_home_win"], 0.6462)
            self.assertLess(out["probabilities"]["home_win"], 0.5)
            # away team wins by 3: the champion picked home, the shadow picked away
            (cgrades / "T24/2026/12").mkdir(parents=True)
            (cgrades / "T24/2026/12/1.json").write_text(json.dumps(
                {"grade": {"status": "GRADED", "home_score": 70.0, "away_score": 73.0}}))
            self.assertEqual(S.grade(shadow, cgrades, sgrades), 1)
            g = json.loads((sgrades / "T24/2026/12/1.json").read_text())
            self.assertTrue(g["moneyline_pick_correct"])
            self.assertFalse(g["champion_pick_correct"])
            self.assertLess(g["shadow_brier"], g["champion_brier"])
            self.assertEqual(S.grade(shadow, cgrades, sgrades), 0)

    def test_a_tie_or_ungraded_game_is_not_scored(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig, shadow, cgrades, sgrades = (root / x for x in ("orig", "shadow", "cgrades", "sgrades"))
            (orig / "T24").mkdir(parents=True)
            (orig / "T24/1.json").write_text(json.dumps(receipt()))
            S.derive(orig, shadow)
            (cgrades / "T24").mkdir(parents=True)
            (cgrades / "T24/1.json").write_text(json.dumps({"grade": {"status": "PENDING"}}))
            self.assertEqual(S.grade(shadow, cgrades, sgrades), 0)


if __name__ == "__main__":
    unittest.main()
