#!/usr/bin/env python3
"""Validate public Big East availability archive against official historical boxes.
No pretip publication timestamp in archive, so retrospective coverage diagnostic only.
Do not infer player availability from no row or use current outcome to resolve identity.
"""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import argparse, hashlib, json, re, unicodedata
import pandas as pd
from cbb_game_engine_v0 import box_data, boolean

def norm(s):
    return re.sub(r"[^a-z0-9]+"," ",unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower()).strip()

ALIASES={
"st john s ny":("st john s","st johns"),"uconn":("uconn","connecticut"),"providence":("providence",),
"creighton":("creighton",),"depaul":("depaul","de paul"),"georgetown":("georgetown",),
"xavier":("xavier",),"seton hall":("seton hall",),"butler":("butler",),
"villanova":("villanova",),"marquette":("marquette",)}
def school(value):
    x=norm(value.replace("’","'"))
    for key,aliases in ALIASES.items():
        if x==key or any(x==a or x.startswith(a+" ") for a in aliases):return key
    return None
def reports(path):
    lines=path.read_text().splitlines()
    header="Team\tDate\tOpponent\tNumber\tPlayer\tGame Day Update"
    if header not in lines:raise ValueError("Report table header missing")
    out=[]
    for line in lines[lines.index(header)+1:]:
        if "\t" not in line:continue
        cols=line.split("\t")
        if len(cols)!=6:raise ValueError("Malformed row")
        team,day,opp,number,name,status=cols
        if status not in ("Out","Questionable"):raise ValueError("Unexpected status")
        opp=re.sub(r"^(vs\.|at)\s+","",opp)
        t,o=school(team),school(opp)
        if not t or not o or t==o:raise ValueError("Unresolved conference school")
        out.append(dict(team=t,opp=o,day=datetime.strptime(day,"%a, %b %d, %Y").date(),
                        number=number,name=name,status=status))
    return out

def check(rows,schedule,teams,players,mapped=None):
    schedule=schedule.copy();schedule["tip"]=pd.to_datetime(schedule["game_date_time"],utc=True,errors="coerce")
    schedule=schedule.dropna(subset=["tip","game_id","home_id","away_id"]).sort_values("tip").drop_duplicates("game_id",keep="last")
    schedule["day"]=schedule["tip"].dt.tz_convert("America/New_York").dt.date
    boxes,pbox=box_data(teams,players)
    # Pre-existing, independently observed player IDs with exact normalized names.
    bydate=defaultdict(list);pairmap=defaultdict(list)
    def side(g,k):
        vals=[g.get(k+"_"+v) for v in ("display_name","short_display_name","location","name")]
        ms={school(str(x)) for x in vals if x is not None and str(x)!="nan"}-{None}
        return next(iter(ms)) if len(ms)==1 else None
    for g in schedule.to_dict("records"):
        if not boolean(g.get("status_type_completed")):continue
        gid,h,a=str(g["game_id"]),str(g["home_id"]),str(g["away_id"])
        bydate[g["day"]].append((gid,h,a))
        hs,as_=side(g,"home"),side(g,"away")
        if hs and as_:
            pairmap[(g["day"],hs,as_)].append((gid,h,a))
            pairmap[(g["day"],as_,hs)].append((gid,a,h))
    requestdays=defaultdict(list)
    for r in rows:requestdays[r["day"]].append(r)
    observed=defaultdict(lambda:defaultdict(set)); results=Counter(); status=defaultdict(Counter); game_ids=set(); missed=Counter()
    for day in sorted(set(bydate)|set(requestdays)):
        for r in requestdays.get(day,[]):
            matches=pairmap[(day,r["team"],r["opp"])]
            if len(matches)!=1:
                missed["unmatched_or_ambiguous_game"]+=1;continue
            gid,tid,opp=matches[0];game_ids.add(gid);results["game_matched"]+=1
            ids=observed[tid].get(norm(r["name"]),set())
            if len(ids)!=1:
                missed["no_unique_prior_player_identity"]+=1;continue
            pid=next(iter(ids))
            if mapped is not None:
                mapped.append(dict(game_id=gid,team_id=tid,player_id=pid,status=r["status"],game_day=str(day)))
            own,other=pbox.get((gid,tid),{}),pbox.get((gid,opp),{})
            if (gid,tid) not in boxes or (gid,opp) not in boxes or not (180<=sum(x[0] for x in own.values())<=255 and 180<=sum(x[0] for x in other.values())<=255):
                missed["incomplete_game_box"]+=1;continue
            results["player_graded"]+=1
            st=status[r["status"]];st["graded"]+=1
            played=pid in own and own[pid][0]>0
            st["played" if played else "did_not_play"]+=1
        # Do not use same-day actual names to resolve report identities.
        for gid,h,a in bydate.get(day,[]):
            for t in (h,a):
                for pid,val in pbox.get((gid,t),{}).items():
                    observed[t][norm(val[2])].add(pid)
    return dict(source_rows=len(rows),source_status_counts=dict(Counter(r["status"] for r in rows)),
        source_games_with_status=len({(r["day"],frozenset((r["team"],r["opp"]))) for r in rows}),
        matched_games=len(game_ids),coverage=dict(results),ungraded=dict(missed),
        graded_status={k:dict(v) for k,v in status.items()},
        limitation="Retrospective archive has game date but no original publication timestamp. No missing-player or empty-report inference. No production model use.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("report","schedule","team-box","player-box","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mapped-out",type=Path);a=p.parse_args();r=reports(a.report)
    mapped=[]
    result=check(r,pd.read_parquet(a.schedule),pd.read_parquet(a.team_box),pd.read_parquet(a.player_box),mapped)
    if a.mapped_out:a.mapped_out.write_text(json.dumps(mapped)+"\n")
    result["report_sha256"]=hashlib.sha256(a.report.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print("BIGEAST_AVAILABILITY_DIAGNOSTIC "+json.dumps(result))
