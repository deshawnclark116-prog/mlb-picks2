"""Retrospective documentation/probe of official ESPN event odds.
No sportsbook odds into prediction inputs; explicit archived opening/closing
lines only, never treat 'current' or live odds as historical pregame prices.
"""
import argparse,json,hashlib,time,math,re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from cbb_competitive_research import load
def odds_url(gid):return f"https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events/{gid}/competitions/{gid}/odds"
def moneyline(v):
    if isinstance(v,dict):
        # ESPN can represent an American line in explicit display/value fields.
        for k in ("american","americanOdds","displayValue","value"):
            if k in v:
                x=moneyline(v[k])
                if x is not None:return x
        return None
    try:
        if str(v).upper() in ("EVEN","EV","EVS"):return 100
        n=float(v)
    except (TypeError,ValueError):return None
    if math.isfinite(n) and n.is_integer() and 100<=abs(n)<=1000000:return int(n)
    return None
def phase_line(item,side,phase):
    team=item.get(side+"TeamOdds") or {}
    # Known alternative nesting; never use unphased moneyLine or current.
    v=team.get(phase)
    if isinstance(v,dict):
        for k in ("moneyLine","moneyline","moneyLineOdds"):
            line=moneyline(v.get(k))
            if line is not None:return line
    v=item.get(phase)
    if isinstance(v,dict):
        for k in (side+"TeamOdds",side):
            if isinstance(v.get(k),dict):
                for z in ("moneyLine","moneyline","moneyLineOdds"):
                    line=moneyline(v[k].get(z))
                    if line is not None:return line
    # ESPN core newer format may nest open/close under moneyLine object.
    for name in ("moneyLine","moneyline"):
        v=team.get(name)
        if isinstance(v,dict):
            line=moneyline(v.get(phase))
            if line is not None:return line
    return None
def parse(payload,receipt):
    items=payload.get("items") or [];out=[]
    for item in items:
        provider=item.get("provider") or {};name=str(provider.get("name",""));pid=str(provider.get("id",""))
        if re.sub(r"[^a-z]","",name.lower())!="draftkings":continue
        # Verify explicit team identifiers if supplied; event path already
        # uses the immutable ESPN competition ID. No fuzzy matching.
        mismatch=False
        for side,key in (("home","h"),("away","a")):
            team=(item.get(side+"TeamOdds") or {}).get("team") or {}
            tid=team.get("id") if isinstance(team,dict) else None
            if not tid and isinstance(team,dict):
                m=re.search(r"/teams/(\d+)(?:[/?]|$)",str(team.get("$ref","")));tid=m.group(1) if m else None
            if not tid or str(tid)!=receipt[key]:mismatch=True
        if mismatch:continue
        phases={}
        for phase in ("open","close"):
            h,a=phase_line(item,"home",phase),phase_line(item,"away",phase)
            if h is not None and a is not None:phases[phase]=dict(home=h,away=a)
        if phases:out.append(dict(provider=name,provider_id=pid,phases=phases))
    # multiple inconsistent entries not safe to grade
    if len(out)>1 and any(x["phases"]!=out[0]["phases"] for x in out[1:]):return None
    return out[0] if out else None
def fetch(r):
    import requests
    url=odds_url(r["id"])
    try:
        x=requests.get(url,timeout=12,headers={"User-Agent":"CBB archival research (public ESPN API)"})
        if x.status_code!=200:return dict(id=r["id"],status=str(x.status_code))
        d=x.json();p=parse(d,r)
        # Keep limited sample field diagnostics, not all raw source response.
        items=d.get("items") or []
        diag=[dict(provider=(v.get("provider") or {}).get("name"),keys=list(v.keys()),home_keys=list((v.get("homeTeamOdds") or {}).keys()),home=v.get("homeTeamOdds"),open=v.get("open"),close=v.get("close")) for v in items[:2]]
        return dict(id=r["id"],status="matched" if p else "no_explicit_price",price=p,observed_at=datetime.now(timezone.utc).isoformat(),schema=diag)
    except (requests.RequestException,ValueError,TypeError) as e:return dict(id=r["id"],status=type(e).__name__)
def implied(odds):return -odds/(-odds+100) if odds<0 else 100/(odds+100)
def result(odds,win):return (100/(-odds) if odds<0 else odds/100) if win else -1.
def stats(rows):
    if not rows:return {"n":0}
    n=len(rows);wins=sum(x["win"] for x in rows);profit=sum(result(x["odds"],x["win"]) for x in rows)
    return dict(n=n,wins=wins,hit_rate=wins/n,flat_unit_profit=profit,roi=profit/n,mean_break_even=sum(implied(x["odds"]) for x in rows)/n,
        model_mean=sum(x["p"] for x in rows)/n,model_brier=sum((x["p"]-x["win"])**2 for x in rows)/n,market_no_vig_brier=sum((x["fair"]-x["win"])**2 for x in rows)/n)
def grade(receipts,quotes,phase):
    byid={r["id"]:r for r in receipts};rows=[]
    for q in quotes:
        p=(q.get("price") or {}).get("phases",{}).get(phase);r=byid[q["id"]]
        if not p or not r["g"]:continue
        side="home" if r["p"]>=.5 else "away";other="away" if side=="home" else "home";od=p[side];oo=p[other]
        rows.append(dict(id=r["id"],odds=od,p=max(r["p"],1-r["p"]),fair=implied(od)/(implied(od)+implied(oo)),win=(r["g"][1]>r["g"][2])==(side=="home")))
    groups={"all":rows,"target_-300_to_+300":[v for v in rows if -300<=v["odds"]<=300],"moderate_favorite":[v for v in rows if -300<=v["odds"]<=-100],"underdog":[v for v in rows if 100<=v["odds"]<=300],"heavy_favorite":[v for v in rows if v["odds"]<-500],"target_under80":[v for v in rows if -300<=v["odds"]<=300 and v["p"]<.8]}
    return {k:stats(v) for k,v in groups.items()}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--quotes-out",type=Path,required=True);p.add_argument("--limit",type=int,default=120);p.add_argument("--resume",type=Path);a=p.parse_args()
    r=[v for v in load(a.archive) if v["g"]]
    # Deterministic selection by immutable ID hash, not by outcome or price.
    sample=sorted(r,key=lambda v:hashlib.sha256(("CBB-price-probe-v1:"+v["id"]).encode()).hexdigest())[:a.limit]
    previous=json.loads(a.resume.read_text()) if a.resume else []
    allowed={v["id"] for v in sample};cached={q["id"]:q for q in previous if q["id"] in allowed and q["status"] in ("matched","no_explicit_price")}
    quotes=list(cached.values());sample_remaining=[v for v in sample if v["id"] not in cached]
    # Four requests in a batch, then pause. Stop rather than hammer rate limit.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(sample_remaining),4):
            batch=list(pool.map(fetch,sample_remaining[i:i+4]));quotes+=batch
            if any(v["status"] in ("429","403") for v in batch):break
            time.sleep(1.)
    d=dict(scope="historical explicitly labeled opening/closing quote benchmark, source lacks established quote availability at receipt time; not realized bets or performance proof",archive_n=len(r),sample_requested=len(sample),queried=len(quotes),reused_cached=len(cached),status=dict(Counter(x["status"] for x in quotes)),open=grade(r,quotes,"open"),close=grade(r,quotes,"close"),schema_samples=[dict(id=v["id"],schema=v.get("schema")) for v in quotes if v.get("schema")][:2])
    a.out.write_text(json.dumps(d,indent=2)+"\n");a.quotes_out.write_text(json.dumps([{k:v for k,v in q.items() if k!="schema"} for q in quotes],indent=2)+"\n")
