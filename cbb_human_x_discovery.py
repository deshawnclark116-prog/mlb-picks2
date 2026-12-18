"""Discover known-post URLs from official men's basketball websites.
This is a bounded, credential-free research crawl, not X timeline scraping.
All outputs are unreviewed candidates, never predictive facts. Fetch-time cutoff
is strict; after tipoff it is impossible to create a prospective record.
"""
import argparse,json,re
from datetime import datetime,timezone,timedelta,date
from pathlib import Path
from urllib.parse import urljoin,urlsplit,urlunsplit
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from urllib.robotparser import RobotFileParser
from lxml import html
import requests
from cbb_human_x_research import X_HOSTS,extract_embeds,oembed_probe,parse_status

UA="CBBResearchBot/1.0"
MEN=re.compile(r"\bmen(?:['’]s|s|[- ]s) basketball\b",re.I)
WOMEN=re.compile(r"\bwomen(?:['’]s|s|[- ]s) basketball\b",re.I)
ARTICLE=re.compile(r"/news/(\d{4})/(\d{1,2})/(\d{1,2})/([^/?]+)",re.I)
def dt(s): return datetime.fromisoformat(s.replace("Z","+00:00"))
def now(): return datetime.now(timezone.utc)
def safe_site(url,allowed):
    p=urlsplit(url)
    return p.scheme=="https" and p.netloc.lower().removeprefix("www.") in allowed and not p.username and not p.password
def sitekey(u): return urlsplit(u).netloc.lower().removeprefix("www.")
def account_from_url(u):
    p=urlsplit(u); m=re.fullmatch(r"/([A-Za-z0-9_]{1,15})/?",p.path)
    if p.scheme=="https" and p.netloc.lower() in X_HOSTS and m and m.group(1).lower() not in {"home","search","intent","share","explore","i","login"}:
        return m.group(1).lower()
def page_links(page,source,allowed,today):
    tree=html.fromstring(page or "<html/>")
    verified={}; recaps=set()
    for a in tree.xpath("//a[@href]"):
        u=urljoin(source,a.get("href")); account=account_from_url(u)
        label=" ".join([a.get("aria-label",""),a.get("title","")," ".join(a.text_content().split())])
        # Do not confuse men's/women's links or generic athletics nav labels.
        if account and MEN.search(label) and not WOMEN.search(label):
            verified[account]={"handle":account,"verification_url":source,"label":label[:200],"method":"explicit_mens_basketball_link"}
        if not safe_site(u,allowed): continue
        p=urlsplit(u); m=ARTICLE.search(p.path)
        if not m: continue
        try: d=date(int(m[1]),int(m[2]),int(m[3]))
        except ValueError: continue
        slug=m[4].lower()
        if not re.match(r"mens-basketball(?:-|$)|men-s-basketball(?:-|$)",slug): continue
        if today-timedelta(days=14)<=d<=today:
            recaps.add((d,urlunsplit((p.scheme,p.netloc,p.path,"",""))))
    return verified,[u for d,u in sorted(recaps,reverse=True)]

def page_post_links(page,source,known_accounts):
    """A specific status link is discovery, not evidence of actual post contents."""
    tree=html.fromstring(page or "<html/>"); found={}
    for a in tree.xpath("//a[@href]"):
        identity=parse_status(urljoin(source,a.get("href")))
        if not identity or identity[0] not in known_accounts: continue
        handle,id=identity
        found[id]=dict(account=handle,post_id=id,url=f"https://x.com/{handle}/status/{id}",source_url=source,method="public_status_link")
    for c in extract_embeds(page):
        if c["account"] in known_accounts:
            found[c["post_id"]]={**c,"source_url":source,"method":"public_publisher_embed"}
    return list(found.values())

def pretip(tip,at): return at<dt(tip)
def recent_status(id,at):
    # X snowflake ID contains an approximate creation time; use only as a
    # conservative filter, never as an independently verified publication date.
    try: t=datetime.fromtimestamp(((int(id)>>22)+1288834974657)/1000,tz=timezone.utc)
    except (ValueError,OverflowError,OSError): return False
    return at-timedelta(days=14)<=t<=at

def get_robots(url,session,allowed):
    p=urlsplit(url)
    robots=f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        r=session.get(robots,timeout=(4,8),allow_redirects=False)
        if r.status_code==404: return None # No published robots rules.
        if r.status_code!=200: return False # conservative for denied/uncertain
        rp=RobotFileParser(robots); rp.parse(r.text.splitlines()); return rp
    except requests.RequestException: return False

def crawl_team(row,clock=now,page_analyzer=None,probe_social=True):
    result={k:row[k] for k in ("game_id","team_id","team","side","tip","receipt_sha")}
    result["started_at"]=clock().isoformat(); result["pages"]=[]; result["candidates"]=[]
    if page_analyzer: result["news_candidates"]=[]
    if not pretip(row["tip"],clock()): result["status"]="already_tipped"; return result
    if not row["source_urls"]: result["status"]="no_verified_school_source"; return result
    allowed={sitekey(u) for u in row["source_urls"]}
    verified={r["handle"].lower():{**r,"method":"manually_verified_school_link"} for r in row.get("verified_accounts",[])}
    session=requests.Session(); session.headers["User-Agent"]=UA
    cache={}; pages={}; recaps=set()
    def get(u):
        if u in pages or len(result["pages"])>=7 or not pretip(row["tip"],clock()) or not safe_site(u,allowed): return
        p=urlsplit(u); host=p.netloc.lower()
        if host not in cache: cache[host]=get_robots(u,session,allowed)
        rob=cache[host]
        if rob is False or (rob is not None and not rob.can_fetch(UA,u)):
            result["pages"].append(dict(url=u,status="robots_unavailable_or_disallowed"));return
        try:
            # Do not follow unapproved external redirects.
            r=session.get(u,timeout=(4,8),allow_redirects=False)
            if r.is_redirect:
                redirect=urljoin(u,r.headers.get("Location",""))
                if safe_site(redirect,allowed) and redirect!=u:
                    # Recheck new URL's robots before requesting.
                    result["pages"].append(dict(url=u,status="redirect",target=redirect))
                    get(redirect)
                return
            at=clock()
            rec=dict(url=u,http_status=r.status_code,observed_at=at.isoformat())
            if not pretip(row["tip"],at): rec["status"]="late_excluded"; result["pages"].append(rec);return
            if r.status_code!=200 or len(r.content)>3_000_000:
                rec["status"]="unavailable";result["pages"].append(rec);return
            try: a,b=page_links(r.text,u,allowed,at.date())
            except (ValueError,TypeError): rec["status"]="invalid_html";result["pages"].append(rec);return
            verified.update(a);recaps.update(b);pages[u]=(r.text,at)
            rec.update(status="read",article_links=len(b),verified_account_links=len(a))
            result["pages"].append(rec)
            if page_analyzer: result["news_candidates"].extend(page_analyzer(r.text,u,at,row))
        except requests.RequestException as e: result["pages"].append(dict(url=u,status="network_error",error=type(e).__name__))
    for u in row["source_urls"][:3]: get(u)
    base=urlsplit(row["source_urls"][0]); origin=base.scheme+"://"+base.netloc
    get(origin+"/sports/mens-basketball")
    get(origin+"/sports/mens-basketball/news")
    for u in sorted(recaps,key=lambda u: tuple(map(int,ARTICLE.search(urlsplit(u).path).groups()[:3])),reverse=True)[:4]: get(u)
    result["verified_accounts"]=list(verified.values())
    unique={}
    for u,(page,at) in pages.items() if probe_social else []:
        for c in page_post_links(page,u,verified):
            if not recent_status(c["post_id"],at): continue
            c.update(discovered_at=at.isoformat(),account_verification=verified[c["account"]])
            if c["post_id"] not in unique or c["method"]=="public_publisher_embed": unique[c["post_id"]]=c
    # Limit probes and reject records fetched after tip. Raw content is not logged.
    for c in list(unique.values())[:8]:
        if not pretip(row["tip"],clock()): break
        o=oembed_probe(c); observed=clock()
        if not pretip(row["tip"],observed): continue
        c.update(oembed=o,observed_at=observed.isoformat(),status="unreviewed_candidate")
        result["candidates"].append(c)
    result["status"]="searched" if pages else "no_readable_pages"
    result["finished_at"]=clock().isoformat()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("output",type=Path);p.add_argument("--workers",type=int,default=6)
    a=p.parse_args();rows=json.loads(a.manifest.read_text())["teams"]
    with ThreadPoolExecutor(max_workers=min(8,max(a.workers,1))) as e: out=list(e.map(crawl_team,rows))
    counts=Counter(r["status"] for r in out)
    summary=dict(teams=len(rows),status_counts=dict(counts),source_pages_read=sum(p["status"]=="read" for r in out for p in r["pages"]),
        teams_with_verified_accounts=sum(bool(r.get("verified_accounts")) for r in out),
        verified_accounts=len({a["handle"] for r in out for a in r.get("verified_accounts",[])}),
        teams_with_post_candidates=sum(bool(r["candidates"]) for r in out),
        candidate_posts=len({c["post_id"] for r in out for c in r["candidates"]}),
        direct_embed_text_candidates=len({c["post_id"] for r in out for c in r["candidates"] if c["oembed"].get("status")=="x_oembed_text_candidate_unreviewed"}))
    a.output.write_text(json.dumps(dict(scope="pregame source discovery, unreviewed candidates only",summary=summary,teams=out),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
