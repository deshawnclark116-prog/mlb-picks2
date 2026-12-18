"""Probe public news sources for accessibility and linked public social accounts/posts.
A later retrieval is not historical pregame evidence; never adds model features.
No login, account impersonation, or paywall bypass.
"""
import argparse,json,hashlib
from datetime import datetime,timezone
from urllib.parse import urljoin,urlsplit
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from bs4 import BeautifulSoup

def probe(item):
    u=item["url"]; row={"url":u,"checked_at":datetime.now(timezone.utc).isoformat()}
    try:
        with requests.get(u,timeout=(7,12),headers={"User-Agent":"CBB Research Source Availability Check/1.0"},stream=True) as r:
            row.update(status_code=r.status_code,final_url=r.url)
            if not r.ok: return row
            data=bytearray()
            for chunk in r.iter_content(65536):
                data.extend(chunk)
                if len(data)>2_000_000:
                    row["too_large"]=True; return row
            soup=BeautifulSoup(data,"html.parser")
            row["sha256"]=hashlib.sha256(data).hexdigest()
            row["title"]=soup.title.get_text(" ",strip=True)[:250] if soup.title else None
            row["publication_metadata"]={m.get("property",m.get("name")):m.get("content") for m in soup.find_all("meta") if m.get("property",m.get("name")) in ("article:published_time","datePublished","pubdate")}
            links=set()
            for a in soup.select("a[href]"):
                l=urljoin(r.url,a["href"]); p=urlsplit(l); host=p.netloc.lower().removeprefix("www.")
                if host in {"x.com","twitter.com","instagram.com","facebook.com","youtube.com","youtu.be","tiktok.com"} and p.path not in ("","/") and p.scheme=="https":
                    if any(s in p.path.lower() for s in ("/share","/intent","/sharer")): continue
                    links.add(l)
            row["public_social_links_unreviewed"]=sorted(links)[:40]
    except Exception as e:
        row["error"]=type(e).__name__+": "+str(e)[:250]
    return row

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path); p.add_argument("output",type=Path)
    args=p.parse_args()
    sources={i["url"]:i for g in json.loads(args.snapshot.read_text())["games"] for i in g["sources"]}
    with ThreadPoolExecutor(max_workers=5) as e: rows=list(e.map(probe,sources.values()))
    out={"purpose":"post-capture source-access probe only; not a pregame evidence archive","source_count":len(rows),"successful_http":sum(200<=r.get("status_code",0)<300 for r in rows),"pages_with_social_links":sum(bool(r.get("public_social_links_unreviewed")) for r in rows),"rows":rows}
    args.output.write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!="rows"})
