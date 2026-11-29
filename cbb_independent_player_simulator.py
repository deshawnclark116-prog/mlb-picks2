"""Independent player-first CBB engine. No legacy features, models, Elo,
score regressors or sportsbook inputs. Learn event probabilities from
raw counts, forecast rotations, then generate scores via basketball events.
Historical reconstruction is development evidence, not prospective proof.
"""
import argparse,hashlib,json,re
from collections import defaultdict,deque,Counter
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
from scipy.special import expit,logit

# Turnover / action, FT trip / non-turnover action, three-point shot share,
# two-point conversion, three-point conversion, FT conversion, offensive
# rebound / missed field goal. FT trips are an approximation from box counts.
PRIOR=np.array([.17,.15,.36,.51,.34,.72,.29])
PLAYER_PRIOR=np.array([.19,.097,.11,.037,.09,.065,.052])
DEN=np.array([80.,65.,55.,35.,20.,20.,25.])
HOME=np.array([-.04,.02,0.,.075,.045,0.,.025])
FIT_SEED=20261128
N=2048
def ident(v):
    m=re.fullmatch(r"(\d+)(?:\.0+)?",str(v))
    return m.group(1) if m else None
def yes(v):return str(v).strip().lower() in ("true","1","1.0")
def read(paths):return pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
def prob(n,d,prior=PRIOR,pseudo=DEN):return np.clip((n+pseudo*prior)/(d+pseudo),.015,.985)
def counts(v):
    # 2PA 2PM 3PA 3PM FTA FTM TO ORB DRB
    a,b,c,d,e,f,g,h,i=v
    trips=.475*e;fga=a+c;miss=fga-b-d
    return np.array([g,trips,c,b,d,f,h]),np.array([fga+trips+g,fga+trips,fga,a,c,e,max(h,miss)])
def parse_team(frame):
    fields=["field_goals_attempted","field_goals_made","three_point_field_goals_attempted","three_point_field_goals_made","free_throws_attempted","free_throws_made","total_turnovers","offensive_rebounds","defensive_rebounds","team_score"]
    assert set(fields)<=set(frame.columns),str(set(fields)-set(frame.columns))
    out={};bad=set()
    for r in frame[["game_id","team_id",*fields]].itertuples(index=False,name=None):
        g,t=map(ident,r[:2]);k=(g,t)
        if not g or not t:continue
        try:a,b,c,d,e,f,to,orb,drb,s=map(float,r[2:])
        except (ValueError,TypeError):continue
        v=np.array([a-c,b-d,c,d,e,f,to,orb,drb])
        if not np.isfinite(v).all() or (v<0).any() or v[1]>v[0] or d>c or f>e or abs(2*b+d+f-s)>.01:continue
        pace=a+to+.475*e-orb
        if not 35<=pace<=140:continue
        if k in out and not np.array_equal(out[k][0],v):bad.add(k)
        out[k]=(v,s,pace)
    return {k:v for k,v in out.items() if k not in bad}
def parse_players(frame):
    to=next((c for c in ("turnovers","total_turnovers") if c in frame.columns),None)
    fields=["minutes","field_goals_attempted","field_goals_made","three_point_field_goals_attempted","three_point_field_goals_made","free_throws_attempted","free_throws_made",to]
    assert None not in fields and set(fields)<=set(frame.columns)
    out=defaultdict(dict);bad=set()
    for r in frame[["game_id","team_id","athlete_id",*fields]].itertuples(index=False,name=None):
        g,t,p=map(ident,r[:3])
        if not g or not t or not p:continue
        try:m,a,b,c,d,e,f,to=map(float,r[3:])
        except (TypeError,ValueError):continue
        v=np.array([a-c,b-d,c,d,e,f,to])
        if not 0<m<=65 or not np.isfinite(v).all() or (v<0).any() or v[1]>v[0] or d>c or f>e:continue
        if p in out[g,t] and not np.array_equal(out[g,t][p][1],v):bad.add((g,t))
        out[g,t][p]=(m,v)
    return {k:v for k,v in out.items() if k not in bad}
def events(schedule,teams,players):
    s=schedule.copy();s["tip"]=pd.to_datetime(s.game_date_time,utc=True,errors="coerce")
    s=s.dropna(subset=["tip"]).sort_values("tip").drop_duplicates("game_id",keep="last")
    out=[];audit=Counter()
    for r in s.to_dict("records"):
        g,h,a=map(ident,(r.get("game_id"),r.get("home_id"),r.get("away_id")))
        if not g or not h or not a or h==a or not yes(r.get("status_type_completed")):continue
        hb,ab=teams.get((g,h)),teams.get((g,a))
        if hb is None or ab is None:audit["missing_box"]+=1;continue
        try:hs,aw=float(r["home_score"]),float(r["away_score"])
        except (ValueError,TypeError):continue
        if (hs,aw)!=(hb[1],ab[1]) or hs==aw:audit["score_mismatch"]+=1;continue
        ps=[]
        for t,b in ((h,hb),(a,ab)):
            pp=players.get((g,t),{})
            # Reject incomplete player shooting records before learning player
            # rates. Team-only data can still update the team process.
            ok=bool(pp) and sum(z[0] for z in pp.values())>=185
            if ok:
                z=sum((v for m,v in pp.values()),np.zeros(7))
                ok=np.array_equal(z[:6],b[0][:6]) and z[6]<=b[0][6]
            ps.append(pp if ok else {})
            audit["player_sides_verified"]+=int(ok)
        out.append({"id":g,"h":h,"a":a,"season":int(r["season"]),"tip":r["tip"].isoformat(),"neutral":yes(r.get("neutral_site")),"box":[hb[0],ab[0]],"score":[hs,aw],"pace":(hb[2]+ab[2])/2,"players":ps})
    audit["games"]=len(out);return out,dict(audit)
class Engine:
    def __init__(self):
        self.teams={};self.player={};self.rotation=defaultdict(lambda:deque(maxlen=8));self.league_n=np.zeros(7);self.league_d=np.zeros(7)
    def league(self):return prob(self.league_n,self.league_d,PRIOR,DEN*20)
    def state(self,t,sy,day):
        if t not in self.teams:return np.zeros((2,7)),np.zeros((2,7)),69.,0.
        v,n,pace,k,old,last=self.teams[t]
        decay=.45**max(0,sy-old)*.993**max(0,day-last)
        return v*decay,n*decay,69+(pace-69)*decay,k*decay
    def player_state(self,p,sy,day):
        if p not in self.player:return np.zeros(7),0.
        v,m,old,last=self.player[p];decay=.60**max(0,sy-old)*.997**max(0,day-last)
        return v*decay,m*decay
    def roster(self,t,sy,day,lp):
        games=[v for s,v in self.rotation[t] if s==sy]
        ids=sorted({p for v in games for p in v})
        w=.78**np.arange(len(games)-1,-1,-1)
        minute={p:float(w@np.array([v.get(p,0.) for v in games])/w.sum()) for p in ids}
        scale=200/max(200,sum(minute.values()));minute={p:min(40,m*scale) for p,m in minute.items()}
        unknown=max(0.,200-sum(minute.values()));total=unknown*PLAYER_PRIOR;known=0.
        for p,m in minute.items():
            v,n=self.player_state(p,sy,day)
            total+=m*(v+80*PLAYER_PRIOR)/(n+80)
            known+=m*min(1.,n/150)
        # Estimate individual event composition without assuming the old
        # team remains intact; remaining minutes use explicitly neutral prior.
        v=np.r_[total,0.,0.];n,d=counts(v)
        q=prob(n,d,lp,DEN*.4);q[-1]=lp[-1]
        return q,known/200,len(games)
    def forecast(self,r,day):
        h,a,sy=r["h"],r["a"],r["season"];lp=self.league();base=logit(lp)
        hv,hn,hpace,hk=self.state(h,sy,day);av,an,apace,ak=self.state(a,sy,day)
        hp,hcov,hgames=self.roster(h,sy,day,lp);ap,acov,agames=self.roster(a,sy,day,lp)
        venue=np.zeros(7) if r["neutral"] else HOME
        def side(v,n,ov,on,p,c,vg):
            own=v[0]/(n[0]+4);opp=ov[1]/(on[1]+4)
            # player aggregate supplies independent offensive prior; exposure
            # sets influence. Offensive rebounding is learned from team data.
            weight=.65*c;player_delta=logit(p)-base;player_delta[-1]=0
            off=(1-weight)*own+weight*player_delta
            z=base+off+opp+vg
            sd=.16+.55/np.sqrt(1+n[0]+on[1])
            return np.clip(z,-4,4),sd
        hlog,hsd=side(hv,hn,av,an,hp,hcov,venue)
        alog,asd=side(av,an,hv,hn,ap,acov,-venue)
        pace=np.clip((hpace+apace)/2,55,90)
        return (hlog,alog,hsd,asd,pace,min(hcov,acov),min(hgames,agames))
    def update_day(self,rs,day):
        lp=self.league();base=logit(lp);updates=defaultdict(list);pupdates=[];league_n=np.zeros(7);league_d=np.zeros(7)
        for r in rs:
            h,a,sy=r["h"],r["a"],r["season"];hv,hn,hpace,hk=self.state(h,sy,day);av,an,apace,ak=self.state(a,sy,day)
            venue=np.zeros(7) if r["neutral"] else HOME
            for t,o,v,n,ov,on,vg,b in ((h,a,hv,hn,av,an,venue,r["box"][0]),(a,h,av,an,hv,hn,-venue,r["box"][1])):
                nn,dd=counts(b);obs=logit(prob(nn,dd,lp,DEN*.35))-base-vg
                exposure=np.minimum(1.,dd/DEN)
                # Infer offensive and defensive contributions jointly through
                # opponent residuals. No game winner or score target is fit.
                updates[t].append((0,obs-ov[1]/(on[1]+4),exposure,sy,r["pace"]))
                updates[o].append((1,obs-v[0]/(n[0]+4),exposure,sy,r["pace"]))
                league_n+=nn;league_d+=dd
            for t,ps in zip((h,a),r["players"]):
                if ps:pupdates.append((t,sy,ps))
        for t,obs in updates.items():
            sy=obs[0][3];v,n,pace,k=self.state(t,sy,day)
            for role,z,w,_,pc in obs:
                v[role]+=w*np.clip(z,-2,2);n[role]+=w
            # Each game contributes once, not twice for offense/defense.
            pv=[pc for role,z,w,s,pc in obs if role==0]
            if pv:
                pace=(pace*(k+3)+sum(pv))/(k+3+len(pv));k+=len(pv)
            self.teams[t]=(v,n,pace,k,sy,day)
        for t,sy,ps in pupdates:
            total=sum(m for m,v in ps.values())
            self.rotation[t].append((sy,{p:m*200/total for p,(m,v) in ps.items()}))
            for p,(m,v) in ps.items():
                old,minutes=self.player_state(p,sy,day);self.player[p]=(old+v,minutes+m,sy,day)
        self.league_n+=league_n;self.league_d+=league_d

def simulate_side(rng,n,logits,sd):
    # Game-level correlated shooting deviations, beyond independent Bernoulli
    # shots. Fixed priors are declared before evaluating historical results.
    z=logits+rng.normal(0,sd,size=(len(n),7))
    p=expit(z);active=n.copy();pts=np.zeros(len(n),int)
    for _ in range(12):
        to=rng.binomial(active,p[:,0]);left=active-to
        ft=rng.binomial(left,p[:,1]);fg=left-ft
        three=rng.binomial(fg,p[:,2]);two=fg-three
        m2=rng.binomial(two,p[:,3]);m3=rng.binomial(three,p[:,4])
        # .475 boxscore factor implies approximately 2.105 FT attempts/trip.
        fta=2*ft+rng.binomial(ft,.1052631579)
        fm=rng.binomial(fta,p[:,5])
        pts+=2*m2+3*m3+fm
        active=rng.binomial(fg-m2-m3,p[:,6])
        if not active.any():break
    return pts
def simulate(r,f,n=N):
    h,a,hs,as_,pace,c,g=f
    # Shared tempo shock; stable team-sorted random streams provide exact
    # symmetry under a neutral-side reversal, including finite simulation.
    seed=int.from_bytes(hashlib.sha256((r["id"]+":"+str(FIT_SEED)).encode()).digest()[:8],"little")
    rng=np.random.default_rng(seed)
    possessions=np.rint(np.clip(rng.normal(pace,4.5,n),40,105)).astype(int)
    streams=[np.random.default_rng(int(v)) for v in rng.integers(0,2**63-1,size=2,dtype=np.int64)]
    i=int(r["h"]>r["a"])
    hp=simulate_side(streams[i],possessions,h,hs);ap=simulate_side(streams[1-i],possessions,a,as_)
    d=hp-ap;t=hp+ap
    # Regulation tie resolved with .5 until overtime process is validated.
    p=float(np.mean(d>0)+.5*np.mean(d==0))
    return {"p_home":p,"margin":float(d.mean()),"total":float(t.mean()),"margin_sd":float(d.std()),"tie":float(np.mean(d==0)),"known_player_share":c,"prior_games":g}
def run(rs):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();out=[]
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal()
        for r in group:
            if r["season"]>=2025 and (r["season"]<2027 or r["tip"]<"2026-11-27"):
                p=simulate(r,engine.forecast(r,today))
                out.append({"game_id":r["id"],"season":r["season"],"tip_utc":r["tip"],"home_team_id":r["h"],"away_team_id":r["a"],"neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p})
        engine.update_day(group,today)
    return out
def summarize(rows):
    p=np.array([r["p_home"] for r in rows]);m=np.array([r["margin"] for r in rows]);a=np.array([r["actual_margin"] for r in rows]);t=np.array([r["total"]-r["actual_total"] for r in rows]);y=a>0;conf=np.maximum(p,1-p)
    out={}
    for k,z in (("all",np.ones(len(rows),bool)),("60plus",conf>=.6),("60to80",(conf>=.6)&(conf<.8)),("neutral",np.array([r["neutral_site"] for r in rows])),("competitive",abs(m)<=10)):
        if z.any():out[k]={"n":int(z.sum()),"wins":int(((p>=.5)==y)[z].sum()),"accuracy":float(((p>=.5)==y)[z].mean()),"brier":float(((p-y)**2)[z].mean()),"margin_mae":float(abs(m-a)[z].mean()),"total_mae":float(abs(t)[z].mean()),"mean_confidence":float(conf[z].mean())}
    return out
def self_test():
    e=Engine();r={"id":"1","h":"1","a":"2","season":2027,"neutral":True}
    f=e.forecast(r,1);q=simulate(r,f,1024)
    rr=dict(r,h="2",a="1");qq=simulate(rr,e.forecast(rr,1),1024)
    assert abs(q["p_home"]+qq["p_home"]-1)<1e-12 and abs(q["margin"]+qq["margin"])<1e-12
    assert q["total"]==qq["total"] and 0<=q["p_home"]<=1
    v=np.array([35,18,22,8,18,13,12,9,24],float);nn,dd=counts(v);assert np.all(nn<=dd)
    print("PASS independent event conservation, neutral-side reversal and simulation symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    teams=parse_team(read(a.team_box));players=parse_players(read(a.player_box));rs,audit=events(read(a.schedule),teams,players)
    print("INDEPENDENT_SOURCE",json.dumps(audit,sort_keys=True),flush=True)
    rows=run(rs)
    for sy in (2025,2026,2027):
        q=[r for r in rows if r["season"]==sy]
        print("INDEPENDENT_RESULT",sy,json.dumps(summarize(q),sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps({"architecture":"independent_player_event_sim_v1","promotion_allowed":False,"source":audit,"simulations_per_game":N,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
