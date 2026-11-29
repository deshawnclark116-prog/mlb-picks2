"""Independent event simulator: explicitly model neutral environments.
Geographic distances are venue proxies, not actual travel itineraries.
All inputs and fits are prior-day only. No legacy prediction imports.
"""
import argparse,json,math,re,unicodedata
from collections import defaultdict,Counter,deque
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg,LinearOperator
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,counts,simulate,summarize
from cbb_independent_population_priors import fit,forecast,group
from cbb_independent_event_likelihood import player_offset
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

def context(rs,venues):
    days=defaultdict(list);homes=defaultdict(lambda:deque(maxlen=30));last={};out={};audit=Counter()
    for r in rs:days[r["tip"][:10]].append(r)
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();pending=[]
        for r in rows:
            h,a,sy=r["h"],r["a"],r["season"];dest,vid=venues.get(r["id"],(None,None))
            def side(t):
                prior=[p for s,p in homes[t] if s>=sy-1]
                loc=Counter(prior).most_common(1)[0][0] if prior else None
                dist=miles(loc,dest);prev=last.get(t)
                rest=day-prev[1] if prev and prev[0]==sy else None
                trip=miles(prev[2],dest) if rest is not None and rest<=7 else None
                same=bool(rest is not None and rest<=3 and vid and prev[3]==vid)
                east=(dest[1]-loc[1])/15 if loc is not None and dest is not None else 0.
                audit["sides"]+=1;audit["distance_known"]+=int(dist is not None)
                return np.array([np.log1p((dist or 0)/100),float(dist is not None),np.log1p((trip or 0)/100),float(trip is not None),
                    np.clip((rest or 4)-3,-2,5)/3,float(rest is not None and rest<=2),float(same),east,abs(east),
                    float(dist is not None and dist<75),float(rest is not None and rest<=2)*np.log1p((trip or 0)/100)])
            out[r["id"]]=(side(h),side(a))
            pending.append((h,a,sy,dest,vid,r["neutral"]))
        for h,a,sy,dest,vid,neutral in pending:
            last[h]=(sy,day,dest,vid);last[a]=(sy,day,dest,vid)
            if not neutral and dest is not None:homes[h].append((sy,dest))
    return out,dict(audit)
def vector(r,t,o,own,opp,gh,ga):
    neutral=float(r["neutral"]);diff=own-opp
    # Explicit neutral interactions. Both sides retain their own distances.
    x=np.r_[1.,neutral,own,opp,neutral*diff,neutral*own,neutral*opp]
    z={("global",i):float(v) for i,v in enumerate(x) if v!=0}
    if neutral:
        z.update({("neutral_o",t):1.,("neutral_d",o):1.,("neutral_pop_o",gh):1.,("neutral_pop_d",ga):1.})
    return z
def fit_context(past,sy,day,local):
    rows=[r for r in past if sy-2<=r[0]<=sy and r[1]<day]
    if len(rows)<1000:return {}
    col={};ri=[];ci=[];va=[];nn=[];dd=[];offset=[];w=[]
    for i,(s,d,z,n,den,base) in enumerate(rows):
        for k,v in z.items():
            if not local and k[0]!="global":continue
            if k not in col:col[k]=len(col)
            ri.append(i);ci.append(col[k]);va.append(v)
        nn.append(n);dd.append(den);offset.append(base);w.append(2**(-(day-d)/180.)*.7**(sy-s))
    x=coo_matrix((va,(ri,ci)),shape=(len(rows),len(col))).tocsr()
    n=np.stack(nn);d=np.stack(dd);base=np.stack(offset);w=np.array(w)
    pen=np.array([80. if k[0]=="global" else 180. if "pop" in k[0] else 600. for k in col])
    b=np.zeros((len(col),7))
    for j in range(7):
        v=b[:,j]
        for _ in range(15):
            p=expit(np.clip(base[:,j]+x@v,-8,8));h=w*d[:,j]*p*(1-p)
            grad=x.T@(w*(n[:,j]-d[:,j]*p))-pen*v
            diag=pen+x.power(2).T@h
            op=LinearOperator((len(col),len(col)),matvec=lambda z:x.T@(h*(x@z))+pen*z)
            pre=LinearOperator((len(col),len(col)),matvec=lambda z:z/diag)
            step,info=cg(op,grad,M=pre,rtol=1e-7,maxiter=300)
            if info or not np.isfinite(step).all():raise ValueError("context likelihood solver")
            v+=np.clip(step,-.5,.5)
            if max(abs(step))<1e-5:break
        b[:,j]=v
    return {k:b[i] for k,i in col.items()}
def adjust(f,z,coef):
    delta=np.zeros(7)
    for k,v in z.items():
        if k in coef:delta+=coef[k]*v
    return np.clip(f+np.clip(delta,-.45,.45),-4,4)
def run(rs,ctx):
    days=defaultdict(list);e=Engine();past=[];context_past=[];part=Counter();out={k:[] for k in ("raw","geo","neutral_local")}
    for r in rs:days[r["tip"][:10]].append(r)
    assert days, "empty chronological event input"
    last=None;lastsy=None;clast=None;csy=None;coefs={};audit=Counter()
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();sy=rows[0]["season"]
        ev=sy>=2025 and (sy<2027 or d<"2026-11-27")
        # Train base models on past days in 2024 as well, so the 2025
        # contextual offset has genuine prior-season residual labels.
        train=sy>=2024
        if train and (last is None or day-last>=7 or sy!=lastsy):
            params=fit(past,sy,day);last=day;lastsy=sy
        if ev and (clast is None or day-clast>=14 or sy!=csy):
            coefs={k:fit_context(context_past,sy,day,k=="neutral_local") for k in ("geo","neutral_local")};clast=day;csy=sy
        lp=e.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(part[sy-1,h]);ga=group(part[sy-1,a]);sign=0 if r["neutral"] else 1
            own,opp=ctx[r["id"]]
            z1=vector(r,h,a,own,opp,gh,ga);z2=vector(r,a,h,opp,own,ga,gh)
            if train:
                f=forecast(e,r,day,params,gh,ga)
                if ev:
                    for k in out:
                        ff=f if k=="raw" else (adjust(f[0],z1,coefs[k]),adjust(f[1],z2,coefs[k]),*f[2:])
                        p=simulate(r,ff)
                        out[k].append({"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,"neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p})
                    audit["predicted"]+=1
                for z,b,base in ((z1,r["box"][0],f[0]),(z2,r["box"][1],f[1])):
                    n,den=counts(b);context_past.append((sy,day,z,n,den,base.copy()))
            for t,o,g,og,b,v in ((h,a,gh,ga,r["box"][0],sign),(a,h,ga,gh,r["box"][1],-sign)):
                n,den=counts(b);off,_,_=player_offset(e,t,sy,day,lp);past.append((sy,day,t,o,g,og,n,den,v,off))
        for r in rows:part[sy,r["h"]]+=1;part[sy,r["a"]]+=1
        e.update_day(rows,day)
    assert audit["predicted"]>=1 and all(len(v)==audit["predicted"] for v in out.values()), "empty or mismatched forecasts"
    return out,dict(audit)
def self_test():
    assert abs(miles((0,0),(0,1))-69.1)<.1
    z=vector({"neutral":True},"1","2",np.ones(11),np.zeros(11),3,3)
    assert ("neutral_o","1") in z and ("neutral_d","2") in z
    assert np.allclose(adjust(np.zeros(7),z,{}),0)
    b=np.array([35,18,22,8,18,13,12,9,24],float)
    games=[{"id":str(s),"h":"1","a":"2","season":s,"tip":f"{s-1}-11-01T12:00:00+00:00","neutral":True,"box":[b,b.copy()],"score":[73,70],"pace":69.,"players":[{},{}]} for s in (2023,2024,2025)]
    ctx={r["id"]:(np.zeros(11),np.zeros(11)) for r in games}
    out,audit=run(games,ctx);assert audit["predicted"]==1 and len(out["geo"])==1
    print("PASS geography, neutral adjustment and chronological forecast generation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--geonames");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));sc=read(a.schedule);rs,source=events(sc,t,pl)
    ctx,coverage=context(rs,venue_map(sc,geonames(a.geonames)));assert coverage["distance_known"]>.3*coverage["sides"]
    out,audit=run(rs,ctx)
    for sy in (2025,2026,2027):
        res={}
        for k,v in out.items():
            q=[r for r in v if r["season"]==sy];neu=[r for r in q if r["neutral_site"]]
            res[k]={"all":summarize(q),"neutral":summarize(neu)}
        print("NEUTRAL_CONTEXT_RESULT",sy,json.dumps(res,sort_keys=True),flush=True)
    for k,v in out.items():
        Path(a.out).with_name(Path(a.out).stem+"_"+k+".json").write_text(json.dumps({"architecture":"independent_neutral_"+k,"promotion_allowed":False,"source":source,"coverage":coverage,"audit":audit,"forecasts":v},allow_nan=False)+"\n")
if __name__=="__main__":main()
