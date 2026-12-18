import unittest
from cbb_human_x_research import parse_status,extract_embeds,parse_oembed,normalized_text
URL="https://x.com/HPUMBB/status/2133369656824279223"
HTML=f'<blockquote class="twitter-tweet"><p>Example post</p> — @HPUMBB <a href="{URL}">December 17, 2026</a></blockquote>'
PAYLOAD=dict(type="rich",provider_name="Twitter",author_url="https://twitter.com/HPUMBB",html=HTML)
class TestX(unittest.TestCase):
    def test_status(self): self.assertEqual(parse_status(URL),("hpumbb","2133369656824279223"))
    def test_profile_rejected(self): self.assertIsNone(parse_status("https://x.com/HPUMBB"))
    def test_host_rejected(self): self.assertIsNone(parse_status(URL.replace("x.com","notx.com")))
    def test_no_post_by_plain_link(self): self.assertEqual(extract_embeds(f'<a href="{URL}">link</a>'),[])
    def test_embed(self): self.assertEqual(len(extract_embeds(HTML,"hpumbb")),1)
    def test_wrong_account(self): self.assertEqual(extract_embeds(HTML,"other"),[])
    def test_dedup(self): self.assertEqual(len(extract_embeds(HTML+HTML)),1)
    def test_normalize_media_urls(self):
        self.assertEqual(normalized_text("Team update https://t.co/abc"),normalized_text("Team update pic.twitter.com/xyz"))
    def test_normalize_preserves_claim(self):
        self.assertNotEqual(normalized_text("Player out"),normalized_text("Player in"))
    def test_oembed(self): self.assertEqual(parse_oembed(PAYLOAD,URL)["status"],"x_oembed_text_candidate_unreviewed")
    def test_oembed_different_author(self):
        with self.assertRaises(ValueError): parse_oembed(dict(PAYLOAD,author_url="https://x.com/wrong"),URL)
    def test_wrong_post_id(self):
        with self.assertRaises(ValueError): parse_oembed(PAYLOAD,URL.replace("233","234").replace("9223","9224"))
    def test_empty_embed(self):
        with self.assertRaises(ValueError): parse_oembed(dict(PAYLOAD,html="<html>Sign in</html>"),URL)
if __name__=="__main__": unittest.main()
