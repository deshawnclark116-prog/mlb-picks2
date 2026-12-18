"""Public X embed discovery for research. No credentials, no paid API, no bypass.
Candidate extraction is not verification or a numerical forecast. Do not store
full copyrighted posts in public artifacts; record hashes, IDs and access status.
"""
import argparse, hashlib, json, re, unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
import requests
from lxml import html as lxml_html

X_HOSTS={"x.com","www.x.com","twitter.com","www.twitter.com","mobile.twitter.com","mobile.x.com"}
ENDPOINT="https://publish.x.com/oembed"
def now(): return datetime.now(timezone.utc).isoformat()
def parse_status(url):
    p=urlsplit(url)
    m=re.fullmatch(r"/([A-Za-z0-9_]{1,15})/status/([0-9]{10,22})/?",p.path)
    if p.scheme!="https" or p.netloc.lower() not in X_HOSTS or not m: return None
    return m.group(1).lower(),m.group(2)
def digest(text): return hashlib.sha256(text.encode()).hexdigest()
def normalized_text(text):
    # Different embeds may render t.co or media links differently. Preserve all
    # words, numbers, hashtags, emojis and punctuation; normalize only URLs,
    # Unicode representation, whitespace and nonprinting variation characters.
    text=unicodedata.normalize("NFC",text)
    text=re.sub(r"(?:https?://|pic\.twitter\.com/|t\.co/)\S+"," ",text)
    return " ".join(text.replace("\u200b","").replace("\ufe0f","").split())
def extract_embeds(html, account=None):
    soup=lxml_html.fromstring(html or "<html/>"); out={}
    for el in soup.xpath("//blockquote[contains(concat(' ',normalize-space(@class),' '),' twitter-tweet ') or contains(concat(' ',normalize-space(@class),' '),' x-post ') or @data-twitter-extracted-i]"):
        p=el.find("p")
        if p is None: continue
        body=" ".join(p.text_content().split())
        if not body: continue
        for link in el.xpath(".//a[@href]"):
            identity=parse_status(link.get("href"))
            if not identity or (account and identity[0]!=account.lower()): continue
            handle,id=identity
            out[id]={"post_id":id,"account":handle,"url":f"https://x.com/{handle}/status/{id}","text_sha256":digest(body),"normalized_text_sha256":digest(normalized_text(body)),
                     "rendered_date_label":" ".join(link.text_content().split()),"status":"embedded_text_candidate_unreviewed"}
    return list(out.values())
def parse_oembed(payload,expected_url):
    ident=parse_status(expected_url)
    if not ident: raise ValueError("Specific public post required")
    if not isinstance(payload,dict) or not isinstance(payload.get("html"),str):
        raise ValueError("No embed HTML")
    author=urlsplit(payload.get("author_url",""))
    if author.netloc.lower() not in X_HOSTS or author.path.strip("/").lower()!=ident[0]:
        raise ValueError("Author mismatch or missing author metadata")
    if (payload.get("type")!="rich" or not payload.get("provider_name")):
        raise ValueError("Invalid response envelope")
    matches=[x for x in extract_embeds(payload["html"],ident[0]) if x["post_id"]==ident[1]]
    if len(matches)!=1: raise ValueError("Exact post or text missing")
    return {**matches[0],"status":"x_oembed_text_candidate_unreviewed"}
def oembed_probe(row):
    result={"url":row["url"],"checked_at":now(),"method":"official_public_oembed"}
    try:
        r=requests.get(ENDPOINT,params={"url":row["url"],"omit_script":"true"},timeout=(6,12),allow_redirects=False)
        result["http_status"]=r.status_code
        if r.status_code!=200: result["status"]="unavailable";return result
        result.update(parse_oembed(r.json(),row["url"]))
    except Exception as e:
        result.update(status="unavailable_or_unverified",error=type(e).__name__+":"+str(e)[:160])
    return result
def publisher_probe(row):
    result={"url":row["publisher_url"],"account":row["account"],"checked_at":now(),"method":"public_publisher_html"}
    try:
        r=requests.get(row["publisher_url"],timeout=(6,12),headers={"User-Agent":"CBB public-source research/1.0"})
        result["http_status"]=r.status_code
        if not r.ok: result["status"]="unavailable";return result
        if len(r.content)>3_000_000: result["status"]="too_large";return result
        result["candidates"]=extract_embeds(r.text,row["account"])
        result["status"]="candidates" if result["candidates"] else "no_embedded_text_extracted"
    except Exception as e:
        result.update(status="unavailable",error=type(e).__name__+":"+str(e)[:160])
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    seed=json.loads(args.seed.read_text())
    posts=seed["posts"]
    pubs={(r["publisher_url"],r["account"]):r for r in posts}
    with ThreadPoolExecutor(max_workers=4) as e:
        publisher=list(e.map(publisher_probe,pubs.values()))
        # A bounded probe of known post URLs, not a timeline scraper.
        direct=list(e.map(oembed_probe,posts))
    published={c["post_id"]:c for row in publisher for c in row.get("candidates",[])}
    comparisons=[]
    for r in direct:
        c=published.get(r.get("post_id"))
        if not c or r.get("status")!="x_oembed_text_candidate_unreviewed": continue
        exact=c["text_sha256"]==r["text_sha256"]
        normalized=c["normalized_text_sha256"]==r["normalized_text_sha256"]
        comparisons.append(dict(post_id=r["post_id"],exact_text_match=exact,normalized_text_match=normalized,
                                rendered_date_match=c["rendered_date_label"]==r["rendered_date_label"]))
    report={"purpose":"access test, NOT pregame evidence or verified prediction signals",
            "reviewed_publisher_posts_in_seed":len(posts),
            "public_publishers_probed":len(publisher),"official_embed_urls_probed":len(direct),
            "publisher_candidates":sum(len(r.get("candidates",[])) for r in publisher),
            "official_embed_text_candidates":sum(r.get("status")=="x_oembed_text_candidate_unreviewed" for r in direct),
            "cross_source_pairs":len(comparisons),
            "exact_text_matches":sum(c["exact_text_match"] for c in comparisons),
            "normalized_text_matches":sum(c["normalized_text_match"] for c in comparisons),
            "matching_date_labels":sum(c["rendered_date_match"] for c in comparisons),
            "comparisons":comparisons,"publisher":publisher,"direct":direct}
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("publisher","direct","comparisons")},indent=2))
