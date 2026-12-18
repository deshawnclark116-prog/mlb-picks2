import unittest,json
from pathlib import Path
from datetime import date,datetime,timezone
from cbb_human_x_discovery import page_links,page_post_links,pretip,crawl_team,safe_site,recent_status
BASE="https://school.test/news/2026/12/17/mens-basketball-preview"
ALLOWED={"school.test"}
POST="https://x.com/SchoolMBB/status/2133369656824279223"
class TestDiscovery(unittest.TestCase):
    def test_mens_account_only(self):
        page='<a aria-label="Men\'s Basketball X" href="https://x.com/SchoolMBB">X</a><a aria-label="Women\'s Basketball X" href="https://x.com/SchoolWBB">X</a><a href="https://x.com/Athletics">X</a>'
        accounts,_=page_links(page,BASE,ALLOWED,date(2026,12,18))
        self.assertEqual(list(accounts),["schoolmbb"])
    def test_article_filter(self):
        page='<a href="/news/2026/12/16/mens-basketball-recap">valid</a><a href="/news/2026/12/19/mens-basketball-recap">future</a><a href="/news/2026/12/16/womens-basketball-recap">wrong sport</a><a href="/news/2026/10/16/mens-basketball-recap">old</a><a href="https://other.test/news/2026/12/17/mens-basketball-recap">other</a>'
        self.assertEqual(page_links(page,BASE,ALLOWED,date(2026,12,18))[1],["https://school.test/news/2026/12/16/mens-basketball-recap"])
    def test_verified_status_only(self):
        page=f'<a href="{POST}">post</a><a href="https://x.com/Other/status/2133369656824279222">other</a><a href="https://x.com/SchoolMBB">profile</a>'
        posts=page_post_links(page,BASE,{"schoolmbb":{}})
        self.assertEqual(len(posts),1);self.assertEqual(posts[0]["method"],"public_status_link")
    def test_embedded_precedence(self):
        page=f'<a href="{POST}">post</a><blockquote class="twitter-tweet"><p>test</p><a href="{POST}">December 17, 2026</a></blockquote>'
        posts=page_post_links(page,BASE,{"schoolmbb":{}})
        self.assertEqual(len(posts),1);self.assertEqual(posts[0]["method"],"public_publisher_embed")
    def test_late_cutoff(self):
        t=datetime(2026,12,18,17,tzinfo=timezone.utc);self.assertFalse(pretip(t.isoformat(),t))
        row=dict(game_id="1",team_id="2",team="team",side="h",tip=t.isoformat(),receipt_sha="0"*64,source_urls=["https://school.test/"])
        self.assertEqual(crawl_team(row,lambda:t)["status"],"already_tipped")
    def test_missing_source(self):
        t=datetime(2026,12,18,17,tzinfo=timezone.utc);row=dict(game_id="1",team_id="2",team="team",side="h",tip="2026-12-18T18:00:00Z",receipt_sha="0"*64,source_urls=[])
        self.assertEqual(crawl_team(row,lambda:t)["status"],"no_verified_school_source")
    def test_status_recent(self):
        at=datetime(2026,12,18,17,tzinfo=timezone.utc)
        self.assertTrue(recent_status("2133369656824279223",at))
        self.assertFalse(recent_status("1234567890123456789",at))
        self.assertFalse(recent_status("9999999999999999999",at))
    def test_host(self):
        self.assertTrue(safe_site("https://www.school.test/path",ALLOWED));self.assertFalse(safe_site("https://school.test.evil.test/",ALLOWED))
    def test_manifest(self):
        m=json.loads(Path("CBB_X_DISCOVERY_MANIFEST_20261218.json").read_text())["teams"]
        self.assertEqual(len(m),38);self.assertEqual(len({(r["game_id"],r["side"]) for r in m}),38)
        self.assertEqual(sum(bool(r["source_urls"]) for r in m),37)
if __name__=="__main__":unittest.main()
