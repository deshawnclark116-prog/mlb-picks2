"""Parse observed SEC 2025-26 archive rows, never certify them as pre-tip evidence."""
import collections
import hashlib
import json
from email.utils import parsedate_to_datetime

FIELDS={"GamedayStatus","InitialStatus","Number","Opponent","Player","Team","Week"}
INITIAL={"Available","Probable","Questionable","Doubtful","Out"}
GAMEDAY={"Available","Game Time Decision","Out"}
MISSING={"-", "", None}
def extract(raw):
    rows=json.loads(raw)
    if not isinstance(rows,list) or not rows:raise ValueError("empty/nonlist archive")
    groups=collections.defaultdict(list);errors=[]
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or not FIELDS.issubset(r):
            errors.append({"index":i,"reason":"schema"});continue
        try:
            date=parsedate_to_datetime(r["Week"]).date().isoformat()
            if not all(isinstance(r[k],str) and r[k].strip() for k in ("Team","Opponent","Player","Number")):
                raise ValueError("missing identity")
            key=(r["Team"],date,r["Opponent"],r["Number"],r["Player"])
            if r["InitialStatus"] not in INITIAL|MISSING or r["GamedayStatus"] not in GAMEDAY|MISSING:
                raise ValueError("unrecognized status token")
        except Exception as e:
            errors.append({"index":i,"reason":str(e)});continue
        groups[key].append((i,r))
    output=[];conflicts=[]
    for k,rs in groups.items():
        init={r["InitialStatus"] for _,r in rs if r["InitialStatus"] not in MISSING}
        game={r["GamedayStatus"] for _,r in rs if r["GamedayStatus"] not in MISSING}
        if len(init)>1 or len(game)>1:
            conflicts.append({"key":k,"source_indices":[i for i,_ in rs],"initial":sorted(init),"gameday":sorted(game)})
            continue
        team,date,opp,jersey,name=k
        output.append({"team_raw":team,"date_raw":rs[0][1]["Week"],"game_calendar_date":date,"opponent_raw":opp,
                       "jersey_raw":jersey,"player_raw":name,
                       "initial_raw":next(iter(init),None),"gameday_raw":next(iter(game),None),
                       "source_indices":[i for i,_ in rs],"game_id":None,"player_id":None,
                       "published_utc":None,"certified_pretip":False,"historical_discovery_only":True})
    return {"raw_sha256":hashlib.sha256(raw).hexdigest(),"raw_n":len(rows),"parsed_keys_n":len(groups),
            "duplicate_key_groups":sum(len(v)>1 for v in groups.values()),"both_stages_n":sum(r["initial_raw"] is not None and r["gameday_raw"] is not None for r in output),
            "errors":errors,"conflicts":conflicts,"rows":output}
if __name__=="__main__":
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("input");p.add_argument("--out",required=True);a=p.parse_args()
    r=extract(Path(a.input).read_bytes());Path(a.out).write_text(json.dumps(r,indent=2,sort_keys=True))
    print(json.dumps({k:v for k,v in r.items() if k!="rows"}))
