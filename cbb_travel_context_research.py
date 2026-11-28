"""Pregame travel/context research. Venue-to-venue geographic proxies only,
not observed travel, hotel stays, or exact campus locations.
Missing coordinates remain explicit missingness. No future venue in home prior.
"""
import argparse,json,math,re,unicodedata
from collections import defaultdict,Counter,deque
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,reverse,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison

def norm(x):
    return re.sub(r"[^a-z0-9]","",unicodedata.normalize("NFKD",str(x).lower()).encode("ascii","ignore").decode())
def miles(a,b):
    if a is None or b is None:return None
    la,lo,lb,lob=map(math.radians,(*a,*b))
    q=math.sin((lb-la)/2)**2+math.cos(la)*math.cos(lb)*math.sin((lob-lo)/2)**2
    return 3958.76*2*math.asin(min(1.,math.sqrt(q)))
def geonames(path):
    raw=pd.read_csv(path,sep="\t",header=None,names=["country","postal","city","state_name","state","county","county_code","admin3","admin3_code","lat","lon","accuracy"],dtype={"state":str,"postal":str},usecols=["city","state","lat","lon"],encoding="utf-8")
    raw=raw.dropna()
    groups=defaultdict(list)
    for r in raw.itertuples(index=False):
        if -90<=r.lat<=90 and -180<=r.lon<=180:groups[(norm(r.city),norm(r.state))].append((r.lat,r.lon))
    out={}
    for k,v in groups.items():
        center=tuple(np.median(v,axis=0))
        # Exclude geographically ambiguous city/state matches.
        if max(miles(center,p) for p in v)<=35:out[k]=center
    return out
def venue_map(schedule,cities):
    # Source schema is audited; never silently substitute game/team names.
    def pick(options):
        return next((c for c in options if c in schedule.columns),None)
    city=pick(["venue_address_city","venue_city"])
    state=pick(["venue_address_state","venue_state"])
    lat=pick(["venue_latitude","venue_lat","venue_address_latitude"])
    lon=pick(["venue_longitude","venue_lon","venue_address_longitude"])
    vid=pick(["venue_id"])
    if not ((city and state) or (lat and lon)):
        raise ValueError("venue location schema unavailable: "+str([x for x in schedule.columns if "venue" in x]))
    out={};audit=Counter()
    for r in schedule.to_dict("records"):
        gid=str(r["game_id"]);coord=None;key=None
        if city and state:
            key=(norm(r.get(city)),norm(r.get(state)))
            coord=cities.get(key)
        if lat and lon:
            try:
                a,b=float(r[lat]),float(r[lon])
                if np.isfinite(a+b) and -90<=a<=90 and -180<=b<=180:coord=(a,b)
            except (TypeError,ValueError):pass
        venue_id=str(r.get(vid)) if vid and pd.notna(r.get(vid)) else None
        out[gid]=(coord,venue_id)
        audit["games"]+=1;audit["located"]+=int(coord is not None)
    print("VENUE_SCHEMA",json.dumps({"city":city,"state":state,"latitude":lat,"longitude":lon,"venue_id":vid,"counts":dict(audit)}),flush=True)
    return out
def context(rows,base,venues):
    days=defaultdict(list);homes=defaultdict(lambda:deque(maxlen=20));last={};out={};audit=Counter()
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def side(t,season,today,dest,venue):
        prior=[p for sy,p in homes[t] if sy in (season,season-1)]
        # Use the most frequent *previous* home venue; unknown if no observed home.
        loc=Counter(prior).most_common(1)[0][0] if prior else None
        campus=miles(loc,dest)
        prev=last.get(t)
        same_season=bool(prev and prev[0]==season)
        rest=today-prev[1] if same_season else None
        trip=miles(prev[2],dest) if same_season and rest<=7 else None
        same_venue=bool(same_season and rest<=3 and venue and prev[3]==venue)
        lonshift=abs(dest[1]-loc[1])/15 if loc is not None and dest is not None else 0.
        east=(dest[1]-loc[1])/15 if loc is not None and dest is not None else 0.
        audit["sides"]+=1;audit["home_distance_known"]+=int(campus is not None);audit["recent_distance_known"]+=int(trip is not None)
        return np.array([np.log1p(campus or 0.),float(campus is not None),np.log1p(trip or 0.),float(trip is not None),
                lonshift,east,float(same_venue),float(same_season and rest<=2),
                np.log1p(trip or 0.)*float(same_season and rest<=2),float(campus is not None and campus<=75)])
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        for r in group:
            gid=r["game_id"];h=r["home_team_id"];a=r["away_team_id"];sy=r["season"];x=base[gid];half=(len(x)-22)//2
            dest,vid=venues.get(gid,(None,None))
            out[gid]=np.r_[x[:22],x[22:22+half],side(h,sy,today,dest,vid),x[22+half:],side(a,sy,today,dest,vid)]
            if "y" in r:
                pending.append((h,a,sy,dest,vid,bool(r["neutral_site"])))
        for h,a,sy,dest,vid,neutral in pending:
            # Store unknown previous venues too, rather than skipping a trip.
            last[h]=(sy,today,dest,vid);last[a]=(sy,today,dest,vid)
            if not neutral and dest is not None:homes[h].append((sy,dest))
    return out,dict(audit)
def score(p,y):
    return {"n":len(y),"wins":int(((p>=.5)==y).sum()),"accuracy":float(np.mean((p>=.5)==y)),
            "brier":float(np.mean((p-y)**2)),"mean_confidence":float(np.maximum(p,1-p).mean())}
def run(rows,boxes,players,venues):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    travel,audit=context(rows,graph,venues)
    print("TRAVEL_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    out={"promotion_allowed":False,"coverage":audit,"note":"Geographic proxy, not actual itinerary. Historical cohorts previously examined.","cohorts":{}}
    if audit["home_distance_known"]<.3*audit["sides"]:
        out["state"]="BLOCKED_INSUFFICIENT_GEOGRAPHIC_COVERAGE";return out
    elo=elo_predict_all(rows);configs={"graph":graph,"travel":travel}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);p=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ps[k+"_direct"]=p;ps[k+"_blend"]=(p+probabilities(ev,m,sd[k]))/2;ms[k]=m
        ps["incumbent"]=ps["graph_blend"];y=targets(ev)[:,0]>0
        res={"scores":{k:score(p,y) for k,p in ps.items()},"fixed":fixed_comparison(ev,ms["graph"],ps),
             "score_mae":{k:np.mean(abs(m-targets(ev)),axis=0).tolist() for k,m in ms.items()}}
        out["cohorts"][name]=res
        print("TRAVEL_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    assert abs(miles((0,0),(0,1))-69.1)<.1 and miles(None,(0,1)) is None
    rows=[{"game_id":str(i),"tip_utc":f"2026-11-{d:02d}T12:00:00+00:00","season":2027,"home_team_id":"1","away_team_id":"2","neutral_site":i>=2,"y":np.array([1.,140.])} for i,d in enumerate((1,1,3,4))]
    base={r["game_id"]:np.r_[0.,140.,float(r["neutral_site"]),70.,np.zeros(18)] for r in rows}
    venue={"0":((35.,-80.),"a"),"1":((35.,-80.),"a"),"2":((35.,-90.),"b"),"3":((35.,-90.),"b")}
    x,_=context(rows,base,venue)
    assert np.array_equal(x["0"],x["1"]) and x["2"][23]==1 and x["2"][22]>0
    assert x["3"][28]==1
    v=np.stack([x["2"],x["3"]]);assert np.allclose(reverse(reverse(v)),v)
    print("PASS venue distance, past-only home prior, same-day isolation, neutral symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--geonames");p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);sc=read_data(a.schedule)
    rows,_=build_rows(sc,t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps,venue_map(sc,geonames(a.geonames)))
    Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
