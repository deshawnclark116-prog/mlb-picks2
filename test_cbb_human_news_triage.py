import unittest
from datetime import datetime, timezone
from cbb_human_news_triage import triage
AT=datetime(2026,12,18,17,tzinfo=timezone.utc)
URL="https://school.test/news/2026/12/18/mens-basketball-preview"
ROW=dict(game_id="1",team_id="2",side="h",receipt_sha="a"*64,tip="2026-12-18T23:00:00Z",source_urls=[URL])
def test_page(t,url=URL,at=AT,row=ROW): return triage(t,url,at,row)
class TestTriage(unittest.TestCase):
    def test_absence_and_rotation(self):
        x=test_page('<article><p>The guard will miss Friday’s game with a shoulder injury.</p><p>The replacement has earned more minutes in the limited rotation.</p></article>')
        self.assertEqual(len(x),2); self.assertIn("absence_current_candidate",x[0]["categories"]); self.assertIn("rotation_role",x[1]["categories"])
        self.assertTrue(all(c["facts"]=={} and c["status"]=="unreviewed_candidate" for c in x))
    def test_uncertain_is_not_confirmed(self):
        x=test_page('<main><div itemprop="articleBody"><p>The injured guard’s status remains unclear for Friday.</p></div></main>')
        self.assertIn("availability_uncertain",x[0]["categories"]); self.assertNotIn("absence_current_candidate",x[0]["categories"])
    def test_previous_game(self):
        x=test_page('<article><p>He missed the last game because of injury.</p></article>')
        self.assertNotIn("absence_current_candidate",x[0]["categories"])
    def test_filtered_sections_and_duplicates(self):
        x=test_page('<article><nav><p>The guard has a serious ankle injury.</p></nav><p>Buy tickets and attend open practice this week.</p><aside><p>The point guard is questionable for tomorrow.</p></aside><p>Coach Smith said the team practiced transition defense.</p><p>Coach Smith said the team practiced transition defense.</p><blockquote class="twitter-tweet"><p>The team practiced a new lineup.</p></blockquote></article>')
        self.assertEqual(len(x),1); self.assertIn("coach_attribution",x[0]["categories"]); self.assertIn("preparation",x[0]["categories"]);self.assertIn("matchup_or_execution",x[0]["categories"])
        self.assertNotIn("Coach Smith",str(x))
    def test_wrong_sport_source_time(self):
        page='<article><p>Coach said the player will miss the game.</p></article>'
        for u in [URL.replace("mens","womens"),URL.replace("12/18","11/18"),URL.replace("12/18","12/19"),URL.replace("school.test","other.test")]:
            self.assertEqual(test_page(page,u),[])
        self.assertEqual(test_page(page,at=datetime(2026,12,18,23,tzinfo=timezone.utc)),[])
    def test_unstructured(self):
        x=test_page('<main><p>He will miss the next game because of injury.</p></main>')
        self.assertEqual(len(x),1);self.assertEqual(x[0]["scope"],"page_context_unverified");self.assertEqual(x[0]["facts"],{})
    def test_sidearm_direct_body(self):
        x=test_page('<div class="sidearm-story-body">The starting guard will miss Friday with an injury.<br/>Coach Smith said the team practiced transition defense.</div>')
        self.assertEqual(len(x),2)
    def test_jsonld_article_body(self):
        x=test_page('<html><script type="application/ld+json">{"@type":"NewsArticle","articleBody":"The starting guard will miss Friday with an injury. Coach Smith said the team practiced transition defense."}</script></html>')
        self.assertEqual(len(x),2)
    def test_identity(self):
        x=test_page('<article><p>Coach said the team has been working on transition defense.</p></article>')[0]
        self.assertEqual(x["receipt_sha"],ROW["receipt_sha"]);self.assertEqual(x["team_id"],ROW["team_id"]); self.assertEqual(len(x["paragraph_sha256"]),64)
if __name__=="__main__": unittest.main()
