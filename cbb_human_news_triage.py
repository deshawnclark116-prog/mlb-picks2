"""Bounded pregame article triage. Cues are retrieval hints, not assertions or predictions."""
import argparse, hashlib, json, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from lxml import html
from cbb_human_x_discovery import ARTICLE, crawl_team, pretip, safe_site, sitekey

PATTERNS = {
    "absence_current_candidate": r"\b(?:will miss|will not play|won.t play|ruled out|unavailable for|out for (?:the|tonight.s|Friday.s|Saturday.s|Sunday.s|Monday.s) game)\b",
    "availability_uncertain": r"\b(?:questionable|game[- ]time decision|status (?:is |remains )?unclear|day[- ]to[- ]day|could miss|might miss|doubtful)\b",
    "availability_historical_or_unspecified": r"\b(?:injur(?:y|ies|ed)|sidelined|missed .*game|concussion|illness|recover(?:ing|y))\b",
    "return_or_clearance": r"\b(?:cleared to play|returned to (?:practice|action|the lineup)|will return|back in the lineup)\b",
    "rotation_role": r"\b(?:starting (?:five|lineup|point guard)|minutes (?:restriction|limit|go up)|(?:limited|shortened|expanded) rotation|off the bench|new position|new role|more minutes|moved .* (?:rotation|lineup)|\d+[- ](?:to[- ]\d+[- ])?minute niche)\b",
    "preparation": r"\b(?:practice|practiced|practicing|film session|work(?:ed|ing) on|emphasiz(?:ed|ing)|preparation|rest days|final exams|finals break)\b",
    "matchup_or_execution": r"\b(?:defensive breakdown|defending the middle|middle penetration|ball[- ]screen|pick[- ]and[- ]roll|full[- ]court press|zone defense|transition defense|defensive assignments|turnover problem|defensive communication|rebounding effort|defensive end|on[- ]ball defend)\b",
}
PATTERNS={k:re.compile(v,re.I) for k,v in PATTERNS.items()}
PROMO=re.compile(r"\b(?:buy tickets|purchase tickets|ticket giveaway|promo code|tickets are|season tickets|follow us|giveaway|shop now|watch live|live stats|subscribe|sponsored by)\b",re.I)
BLOCKED={"nav","aside","footer","header","script","style","noscript","form"}
BAD_CLASS=re.compile(r"(?:related[-_ ]|social[-_ ]|twitter-tweet|share[-_ ]|sidebar|boxscore|ticket[-_ ]|footer|navigation)",re.I)
BODY=re.compile(r"(?:article[-_ ]body|story[-_ ]body|story[-_ ]content|article[-_ ]content|news[-_ ]body|storybody|articlebody|rich[-_ ]?text|story[-_ ]text)",re.I)
COACH=re.compile(r"\b(?:coach|head coach)\b.{0,150}\b(?:said|explained|noted|added|stressed|emphasized)\b|\b(?:said|explained|noted|added)\b.{0,80}\bcoach\b",re.I)

def excluded(p):
    return any(a.tag in BLOCKED or BAD_CLASS.search(a.get("class","")) for a in [p,*p.iterancestors()] if isinstance(a.tag,str))

def triage(page,url,at,row,diagnostic=None):
    if not pretip(row["tip"],at) or not safe_site(url,{sitekey(s) for s in row["source_urls"]}): return []
    m=ARTICLE.search(urlsplit(url).path)
    if not m or not re.match(r"mens-basketball(?:-|$)|men-s-basketball(?:-|$)",m[4],re.I): return []
    try:
        published=date(*map(int,m.groups()[:3]))
        if not at.date()-timedelta(days=14)<=published<=at.date(): return []
        doc=html.fromstring(page)
    except (ValueError,TypeError): return []
    bodies=doc.xpath('//*[@itemprop="articleBody"]')+[a for a in doc.xpath('//*[@class]') if BODY.search(a.get("class",""))]
    if not bodies: bodies=[a for a in doc.xpath("//article") if not re.search(r"events|related|stats-leader",a.get("class",""),re.I)]
    bodies=[a for a in bodies if not excluded(a)]
    if diagnostic is not None:
        diagnostic.update(article_url=True,body_nodes=len(bodies),paragraphs=len(doc.xpath("//p")),
            page_cue_categories=[k for k,v in PATTERNS.items() if v.search(doc.text_content())],
            body_text_chars=sum(len(a.text_content()) for a in bodies),
            body_classes=sorted({a.get("class","")[:100] for a in bodies})[:10])
    # Many Sidearm articles are direct text plus BR elements rather than P tags.
    # A bounded, explicit article body permits these; never use all-page text.
    if bodies:
        for body in bodies:
            if body.xpath(".//p|.//li|.//blockquote"): continue
            runs=re.split(r"[\r\n]+",body.text_content())
            # Extract text nodes and preserve explicit BR splits.
            if body.xpath(".//br"):
                for br in body.xpath(".//br"): br.tail="\n"+(br.tail or "")
                runs=re.split(r"[\r\n]+",body.text_content())
            for idx,t in enumerate(runs):
                if len(t.strip())<30: continue
                elem=html.Element("p");elem.text=t;body.append(elem)
    # Refuse unstructured whole-page text: menu, recirculation and other sports can leak in.
    if not bodies:
        for raw in doc.xpath('//script[@type="application/ld+json"]/text()'):
            try: parsed=json.loads(raw)
            except (ValueError,TypeError): continue
            nodes=parsed if isinstance(parsed,list) else [parsed]
            nodes=[n for n in nodes if isinstance(n,dict)]
            nodes += [v for n in nodes for v in n.get("@graph",[]) if isinstance(v,dict)]
            for n in nodes:
                if n.get("@type") not in ("NewsArticle","Article","SportsArticle"): continue
                body=n.get("articleBody")
                if not isinstance(body,str) or len(body)>40000: continue
                section=html.Element("article")
                for seg in re.split(r"\n+|(?<=[.!?])\s+",body):
                    p=html.Element("p");p.text=seg;section.append(p)
                doc.append(section);bodies.append(section)
        if not bodies: return page_context_candidates(doc,url,at,row,published)
    result=[]; seen=set()
    # Iterate paragraphs in document order; nested selectors cannot duplicate candidates.
    for idx,p in enumerate(doc.xpath("//p|//li|//blockquote[not(.//p)]")):
        if not any(a in bodies for a in p.iterancestors()) or excluded(p): continue
        if p.tag=="li" and p.xpath(".//p"): continue
        t=" ".join(p.text_content().split())
        if len(t)<30 or len(t)>3000 or PROMO.search(t): continue
        categories=[k for k,v in PATTERNS.items() if v.search(t)]
        if not categories: continue
        # Attribution is a retrieval cue only; never assume quote is verified or about this team.
        if COACH.search(t): categories.append("coach_attribution")
        digest=hashlib.sha256(t.encode()).hexdigest()
        if digest in seen: continue
        seen.add(digest)
        result.append(dict(game_id=row["game_id"],team_id=row["team_id"],side=row["side"],receipt_sha=row["receipt_sha"],
            source_url=url,source_date_from_url=published.isoformat(),observed_at=at.isoformat(),paragraph_index=idx,
            paragraph_sha256=digest,categories=categories,status="unreviewed_candidate",scope="structured_article_candidate",facts={}))
    # Publisher layouts can hide article copy in unlabelled DIVs. Retain a
    # distinct, lower-trust page candidate rather than pretending we located
    # its article body. No automatic fact or team attribution is permitted.
    if not result:
        result.extend(page_context_candidates(doc,url,at,row,published))
    return result

def page_context_candidates(doc,url,at,row,published):
    result=[];seen=set()
    for idx,p in enumerate(doc.xpath("//p|//li|//div[not(.//div) and not(.//p)]|//section[not(.//div) and not(.//p)]")):
        if excluded(p) or p.xpath(".//a") and len(p.xpath(".//a"))>=4: continue
        raw=" ".join(p.text_content().split())
        if len(raw)<30 or len(raw)>4000 or PROMO.search(raw): continue
        cats=[k for k,v in PATTERNS.items() if v.search(raw)]
        if not cats: continue
        digest=hashlib.sha256(raw.encode()).hexdigest()
        if digest in seen: continue
        seen.add(digest)
        result.append(dict(game_id=row["game_id"],team_id=row["team_id"],side=row["side"],receipt_sha=row["receipt_sha"],
            source_url=url,source_date_from_url=published.isoformat(),observed_at=at.isoformat(),paragraph_index=idx,
            paragraph_sha256=digest,categories=cats,status="unreviewed_candidate",scope="page_context_unverified",facts={}))
    return result

def scan(row):
    diagnostics=[]
    def analyzer(page,url,at,row):
        d={"url":url}
        result=triage(page,url,at,row,d)
        if d.get("article_url"): d["candidates"]=len(result);diagnostics.append(d)
        return result
    result=crawl_team(row,page_analyzer=analyzer,probe_social=False)
    result["news_diagnostics"]=diagnostics
    return result

def run(manifest, workers=6):
    with ThreadPoolExecutor(max_workers=min(8,max(workers,1))) as ex:
        rows=list(ex.map(scan,manifest["teams"]))
    unique={}
    for row in rows:
        for c in row.get("news_candidates",[]):
            key=(c["game_id"],c["team_id"],c["paragraph_sha256"])
            unique.setdefault(key,c)
    # Keep candidate identities and categories, not copyrighted full paragraphs.
    summary=dict(teams=len(rows),status_counts=dict(Counter(r["status"] for r in rows)),
        pages_read=sum(p["status"]=="read" for r in rows for p in r["pages"]),
        teams_with_candidates=len({(c["game_id"],c["team_id"]) for c in unique.values()}),
        games_with_candidates=len({c["game_id"] for c in unique.values()}),
        unique_candidates=len(unique),category_counts=dict(Counter(k for c in unique.values() for k in c["categories"])),
        article_diagnostic_counts=dict(Counter(
            "structured_body" if d["body_nodes"] else "no_structured_body"
            for r in rows for d in r.get("news_diagnostics",[]))),
        articles_with_page_cues=sum(bool(d["page_cue_categories"]) for r in rows for d in r.get("news_diagnostics",[])),
        candidate_scope_counts=dict(Counter(c["scope"] for c in unique.values())),verified_facts=0)
    return dict(scope="pregame unreviewed article retrieval only",summary=summary,teams=rows,candidates=list(unique.values()))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("output",type=Path);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    out=run(json.loads(a.manifest.read_text()),a.workers)
    a.output.write_text(json.dumps(out,indent=2))
    print(json.dumps(out["summary"],indent=2))
