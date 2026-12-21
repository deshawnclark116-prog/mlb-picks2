"""Read-only official team pages and native-pool sidecars; never model inputs."""
import collections,datetime as d,hashlib,html,json,re,time,urllib.request,urllib.error
from pathlib import Path
from urllib.parse import urlparse
GAME="2026_15_NE_KC"
HOSTS={"www.patriots.com","www.chiefs.com"}
# Inactive paths are candidate probes, not claims that articles exist.
URLS={
"NE_injury_report":"https://www.patriots.com/news/week-15-injury-report-patriots-at-chiefs",
"KC_injury_report":"https://www.chiefs.com/news/week-15-injury-report-patriots-vs-chiefs-2026",
"NE_inactives":"https://www.patriots.com/news/week-15-inactives-patriots-at-chiefs",
"KC_inactives":"https://www.chiefs.com/news/week-15-inactive-players-chiefs-vs-patriots"}
def now():return d.datetime.now(d.timezone.utc)
def counts(rows,model):
    def category(r):
        p=str(r.get("pick") or "")
        return "PROJECTION_ONLY" if p.startswith("Projected ") else "OVER" if p.startswith("OVER ") or "OVER 0.5" in p else "UNDER" if p.startswith("UNDER ") else "OTHER"
    return {"n_rows":len(rows),"unique_player_ids":len({r.get("player_id") for r in rows if r.get("player_id")}),"markets":dict(collections.Counter(r.get("market") or r.get("outcome") or "UNKNOWN" for r in rows)),"direction_counts":dict(collections.Counter(category(r) for r in rows)) if model=="serving" else None,"rows_with_numeric_line":sum(isinstance(r.get("line"),(int,float)) for r in rows),"rows_with_model_prob":sum(isinstance(r.get("model_prob"),(int,float)) for r in rows)}
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as f:json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")
def pool_sidecar(root,horizon,runid,pools):
    write_json(Path(root)/"pool_evidence"/GAME/horizon/(runid+".json"),{"game_id":GAME,"horizon":horizon,"run_id":runid,"observed_at":now().isoformat(),"pools":pools,"qualification_warning":"Serving API board includes projection-only rows. V2 outcome distributions are not line-qualified selections."})
def validate_page(raw,url,kind):
    if urlparse(url).hostname not in HOSTS:return False,"NON_OFFICIAL_HOST"
    src=raw.decode("utf-8","replace")
    title=re.search(r"<title[^>]*>(.*?)</title>",src,re.I|re.S)
    name=html.unescape(title.group(1)) if title else ""
    name=name.lower()
    if not all(x in name for x in ("week 15","patriots","chiefs")):return False,"TITLE_NOT_GAME_SPECIFIC"
    if kind.endswith("inactives"):
        if "inactive" not in name:return False,"TITLE_NOT_INACTIVES"
        # Require the article body to show both teams' inactive sections.
        plain=html.unescape(re.sub(r"<[^>]+>"," ",re.sub(r"<(script|style)\b.*?</\1>"," ",src,flags=re.I|re.S)))
        plain=" ".join(plain.lower().split())
        teams=[re.search(rf"(?:{team}(?:'s|s')?\s+inactives?|inactives?\s*[-:]?\s*(?:for\s+)?(?:the\s+)?{team})",plain) for team in ("patriots","chiefs")]
        if not all(teams):return False,"BOTH_TEAM_SECTIONS_NOT_VERIFIED"
    elif "injury report" not in name:return False,"TITLE_NOT_INJURY_REPORT"
    return True,"GAME_SPECIFIC_OFFICIAL_PAGE"
def capture_page(folder,label,url,attempt):
    begin=now();status=None;final=url;raw=b"";error=None
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 NFLPhase0Audit/1.0"}),timeout=12) as res:
            status=res.status;final=res.geturl();raw=res.read(4_000_001)
    except urllib.error.HTTPError as e:status=e.code;final=e.geturl();error=type(e).__name__
    except Exception as e:error=type(e).__name__
    end=now()
    ok,reason=validate_page(raw,final,label) if status==200 and len(raw)<=4_000_000 else (False,"HTTP_OR_SIZE_FAILURE")
    rec={"label":label,"requested_url":url,"final_url":final,"http_status":status,"request_started_at":begin.isoformat(),"captured_at":end.isoformat(),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"status":reason,"official_game_page_verified":ok,"error":error,"source_publication_timestamp_verified":False,"model_starter_verification":False}
    # Persist exact source bytes compressed for independent review.
    if raw and len(raw)<=4_000_000:
        import gzip
        name=f"{attempt}_{label}.html.gz";rec["body_path"]=name
        with (folder/name).open("xb") as f:f.write(gzip.compress(raw,mtime=0))
    write_json(folder/f"{attempt}_{label}.json",rec)
    return ok
def official_capture(root,horizon,runid,cutoff):
    folder=Path(root)/"official_source_evidence"/GAME/horizon/runid;folder.mkdir(parents=True,exist_ok=False)
    # Do not delay the forecast observer. Inactives are expected around T90.
    if horizon=="T90":
        time.sleep(max(0,min(90,(cutoff-now()).total_seconds())))
    found=set()
    for attempt in (1,2):
        if attempt==2:
            if horizon!="T90" or all(x in found for x in ("NE_inactives","KC_inactives")):break
            time.sleep(60)
        for label,url in URLS.items():
            if attempt>1 and (not label.endswith("inactives") or label in found):continue
            if capture_page(folder,label,url,attempt):found.add(label)
    write_json(folder/"summary.json",{"observed_at":now().isoformat(),"verified_pages":sorted(found),"inactive_lists_verified":sorted(x for x in found if x.endswith("inactives")),"warning":"Candidate URL failures never imply a player is active. Independent evidence only; do not certify old model snapshots."})
