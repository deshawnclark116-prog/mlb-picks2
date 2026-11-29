"""Football event-sequence network: supervised learning directly from ordered plays.
No rolling-statistic features, player usage projections, Elo, analog games, or simulation.
Team offense and opposing defense event sequences interact in a learned encoder;
player queries attend to matchup context. Fixed chronological train/test protocol.
"""
import argparse, json, math, random, hashlib
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

SEED=733
N_PLAY=144
N_PLAYER=48
MAX_PLAYER=40
POSITIONS={"QB":1,"RB":2,"FB":2,"WR":3,"TE":4,"DL":5,"DE":5,"DT":5,"NT":5,"EDGE":5,"LB":6,"ILB":6,"OLB":6,"MLB":6,"DB":7,"CB":7,"S":7,"FS":7,"SS":7}
QUOTAS={1:2,2:4,3:6,4:4,5:8,6:7,7:9}
FIELDS=["down","ydstogo","yardline_100","score_differential","game_seconds_remaining",
        "yards_gained","shotgun","no_huddle","qb_dropback","sack","interception","fumble_lost",
        "touchdown","complete_pass","air_yards","yards_after_catch"]
SCALES=np.array([4,20,100,28,3600,30,1,1,1,1,1,1,1,1,30,20],dtype=np.float32)
TYPE={"run":1,"pass":2,"field_goal":3,"punt":4,"qb_kneel":5,"qb_spike":6}
IDS={"passer_player_id":1,"rusher_player_id":2,"receiver_player_id":3,
     "sack_player_id":4,"half_sack_1_player_id":4,"half_sack_2_player_id":4,
     "interception_player_id":5,"solo_tackle_1_player_id":6,"solo_tackle_2_player_id":6,
     "assist_tackle_1_player_id":7,"assist_tackle_2_player_id":7,"assist_tackle_3_player_id":7,
     "assist_tackle_4_player_id":7,"tackle_for_loss_1_player_id":6,"tackle_for_loss_2_player_id":6}
DIM=2*len(FIELDS)+2
# Quantized distributions; yardage negative bins retained; outer bins are censored tails.
GRIDS={
"rushing_yards":np.r_[np.arange(-20,201,5),250],
"receiving_yards":np.r_[np.arange(-20,251,5),300],
"passing_yards":np.r_[np.arange(-20,501,10),550],
"receptions":np.arange(0,21),
"rushing_tds":np.arange(0,6),
"receiving_tds":np.arange(0,6),
"passing_tds":np.arange(0,8),
"anytime_touchdowns":np.arange(0,6),
"sacks":np.arange(0,6,.5),
"tackles":np.arange(0,26),
"interceptions":np.arange(0,5),
}
MARKETS=list(GRIDS)
TEAM_GRIDS=[np.arange(0,71),np.arange(0,71),np.arange(-60,61,2),np.arange(0,121,2)]
THRESHOLDS={"rushing_yards":[25,50,75,100],"receiving_yards":[25,50,75,100],"passing_yards":[150,200,250,300],"receptions":[2,4,6,8],"rushing_tds":[1],"receiving_tds":[1],"passing_tds":[1,2,3],"anytime_touchdowns":[1],"sacks":[.5,1,2],"tackles":[3,5,7,9],"interceptions":[1]}
def normteam(x):
    return {"OAK":"LV","SD":"LAC","STL":"LA","LAR":"LA","WSH":"WAS","JAC":"JAX"}.get(str(x),str(x))
def finite(x):
    try:return math.isfinite(float(x))
    except (TypeError,ValueError):return False
def validid(x):return isinstance(x,str) and bool(x) and x!="NA"
def binid(x,grid):return int(np.argmin(np.abs(grid-float(x))))
def market_allowed(pos,m):
    if m in {"sacks","tackles","interceptions"}:return pos>=5
    if pos>=5:return False
    if m in {"passing_yards","passing_tds"}:return pos==1
    return True
def read_events(paths):
    games={};audit={"plays":0,"player_events":0,"games":0}
    cols={"game_id","season_type","play_id","posteam","defteam","play_type",*FIELDS,*IDS}
    for path in paths:
        d=pd.read_csv(path,usecols=lambda c:c in cols,low_memory=False)
        essential={"game_id","season_type","play_id","posteam","defteam","play_type","yards_gained","down"}
        if not essential.issubset(d.columns):raise ValueError(f"missing event fields: {essential-set(d.columns)}")
        for c in cols-set(d.columns):d[c]=np.nan
        d=d[d.season_type.eq("REG") & d.play_type.isin(TYPE)&d.posteam.notna()&d.defteam.notna()].sort_values(["game_id","play_id"])
        values=d[FIELDS].apply(pd.to_numeric,errors="coerce").to_numpy(np.float32)
        seen=np.isfinite(values)
        vals=np.where(seen,np.clip(values/SCALES,-5,5),0)
        types=d.play_type.map(TYPE).to_numpy(np.float32)/6
        tokens=np.c_[vals,seen.astype(np.float32),types,np.zeros(len(d),np.float32)].astype(np.float32)
        keys=d[["game_id","posteam","defteam",*IDS]].itertuples(index=False,name=None)
        for row,tok in zip(keys,tokens):
            gid,off,defense,*pids=row;off,defense=normteam(off),normteam(defense)
            if gid not in games:games[gid]={"teams":defaultdict(lambda:[[],[]]),"players":defaultdict(list)}
            g=games[gid];g["teams"][off][0].append(tok);g["teams"][defense][1].append(tok);audit["plays"]+=1
            roles=defaultdict(set)
            for pid,role in zip(pids,IDS.values()):
                if validid(pid):roles[pid].add(role)
            for pid,rr in roles.items():
                for role in rr:
                    p=tok.copy();p[-1]=role/7;g["players"][pid].append(p);audit["player_events"]+=1
    audit["games"]=len(games)
    return games,audit

def read_players(paths):
    result=defaultdict(list);audit={"raw":0,"missing_id":0,"duplicates":0,"excluded_position":0}
    for path in paths:
        d=pd.read_csv(path,low_memory=False,dtype={"player_id":str})
        if "team" not in d:d["team"]=d.recent_team
        d=d[d.season_type.eq("REG")].copy();audit["raw"]+=len(d)
        keep=d.player_id.notna()&d.team.notna()&d.season.notna()&d.week.notna();audit["missing_id"]+=int((~keep).sum());d=d[keep].copy()
        d["team"]=d.team.map(normteam);d["pos"]=d.position.map(POSITIONS);audit["excluded_position"]+=int(d.pos.isna().sum());d=d[d.pos.notna()]
        dup=d.duplicated(["season","week","team","player_id"],keep=False);audit["duplicates"]+=int(dup.sum());d=d[~dup].copy()
        d["sacks"]=d.get("def_sacks",np.nan);d["interceptions"]=d.get("def_interceptions",np.nan)
        d["tackles"]=d.get("def_tackles_solo",np.nan)+d.get("def_tackles_with_assist",np.nan)
        # Offensive/special teams touchdowns only. QB passing TDs are a separate market.
        cols=["rushing_tds","receiving_tds","special_teams_tds"]
        d["anytime_touchdowns"]=d[cols].sum(axis=1,min_count=3) if set(cols).issubset(d.columns) else np.nan
        for m in MARKETS:
            if m not in d:d[m]=np.nan
        for r in d[["season","week","team","player_id","pos","player_display_name",*MARKETS]].to_dict("records"):
            result[(int(r["season"]),int(r["week"]),r["team"])].append(r)
    return result,audit

def load_depth(paths):
    # Use strictly timestamped observations; expected roster is not official active list.
    result=defaultdict(list)
    for path in paths:
        d=pd.read_csv(path,usecols=["dt","team","gsis_id","pos_abb","pos_rank","player_name"],dtype={"gsis_id":str},low_memory=False)
        d["dt"]=pd.to_datetime(d.dt,utc=True,format="mixed",errors="coerce");d["rank"]=pd.to_numeric(d.pos_rank,errors="coerce");d["pos"]=d.pos_abb.map(POSITIONS)
        d=d[d.dt.notna()&d.team.notna()]
        for (tm,t),g in d.groupby(["dt","team"],sort=True):
            keep=g[g.gsis_id.notna()&g.pos.notna()&g["rank"].notna()]
            result[normteam(t)].append((tm,keep[["gsis_id","pos","rank","player_name"]].to_dict("records")))
    for t in result:result[t].sort(key=lambda x:x[0])
    return result

def before(depth,t,g,now):
    import bisect
    if not finite(g.get("season")) or pd.isna(g.get("gametime")):return None
    try:ko=pd.Timestamp(str(g["gameday"])+" "+str(g["gametime"]),tz="America/New_York").tz_convert("UTC")
    except (ValueError,TypeError):return None
    cut=min(ko-pd.Timedelta(minutes=90),now)
    rows=depth.get(t,[]);i=bisect.bisect_left([x[0] for x in rows],cut)-1
    if i<0 or cut-rows[i][0]>pd.Timedelta(days=7):return None
    return rows[i][1]

def pad(seq,n):
    out=np.zeros((n,DIM),dtype=np.float32);mask=np.zeros(n,dtype=bool)
    if len(seq):
        z=np.asarray(list(seq)[-n:],dtype=np.float32);out[-len(z):]=z;mask[-len(z):]=True
    return out,mask

def make_examples(schedule,events,players,depth,now):
    teams=defaultdict(lambda:[deque(maxlen=N_PLAY),deque(maxlen=N_PLAY)])
    ph=defaultdict(lambda:deque(maxlen=N_PLAYER));stats=defaultdict(lambda:deque(maxlen=3));latest={}
    examples=[];audit=defaultdict(int)
    for (season,week),batch in schedule.sort_values(["season","week","gameday","game_id"]).groupby(["season","week"],sort=True):
        season,week=int(season),int(week);pending=[]
        for g in batch.to_dict("records"):
            gid=str(g["game_id"]);home,away=normteam(g["home_team"]),normteam(g["away_team"])
            actual=[{r["player_id"]:r for r in players.get((season,week,t),[])} for t in [home,away]]
            complete=finite(g["home_score"]) and finite(g["away_score"])
            if complete:pending.append((g,home,away,actual))
            if min(len(teams[home][0]),len(teams[away][0]))<60:continue
            # Home offense, away defense, away offense, home defense.
            ts=[pad(teams[home][0],N_PLAY),pad(teams[away][1],N_PLAY),pad(teams[away][0],N_PLAY),pad(teams[home][1],N_PLAY)]
            seq=np.stack([x[0] for x in ts]);sm=np.stack([x[1] for x in ts])
            pp=np.zeros((2,MAX_PLAYER,N_PLAYER,DIM),np.float32);pm=np.zeros((2,MAX_PLAYER,N_PLAYER),bool)
            pos=np.zeros((2,MAX_PLAYER),np.int64);role=np.zeros_like(pos);known=np.zeros_like(pos)
            ys=np.full((2,MAX_PLAYER,len(MARKETS)),np.nan,np.float32);base=np.full_like(ys,np.nan)
            labels=np.full(ys.shape,-100,np.int64);ids=[[],[]];names=[[],[]]
            for side,t in enumerate([home,away]):
                by=defaultdict(list);snap=before(depth,t,g,now)
                if snap is not None:
                    audit["timestamped_team_games"]+=1
                    seen=set()
                    for r in sorted(snap,key=lambda r:(float(r["rank"]),str(r["gsis_id"]))):
                        pid=str(r["gsis_id"]);p=int(r["pos"])
                        if pid in seen:continue
                        seen.add(pid);by[p].append((pid,str(r["player_name"]),min(9,max(1,int(r["rank"]))),1))
                else:
                    audit["historical_roster_team_games"]+=1
                    for pid,r in latest.items():
                        if r["team"]!=t:continue
                        if int(r["season"])==season and week-int(r["week"])>3:continue
                        if int(r["season"])<season and not(int(r["season"])==season-1 and week<=3 and int(r["week"])>=14):continue
                        by[int(r["pos"])].append((pid,str(r["player_display_name"]),0,0))
                    for p in by:
                        # Candidate roster ordering only, not predictive features.
                        by[p].sort(key=lambda x:(-len(ph[x[0]]),x[0]))
                        by[p]=[(pid,name,min(9,j+1),k) for j,(pid,name,_,k) in enumerate(by[p])]
                roster=[(p,*r) for p in sorted(by) for r in by[p][:QUOTAS[p]]][:MAX_PLAYER]
                for ix,(p,pid,name,rnk,k) in enumerate(roster):
                    ids[side].append(pid);names[side].append(name);pos[side,ix]=p;role[side,ix]=rnk;known[side,ix]=k
                    pp[side,ix],pm[side,ix]=pad(ph[pid],N_PLAYER)
                    ar=actual[side].get(pid)
                    for mi,m in enumerate(MARKETS):
                        if not market_allowed(p,m):continue
                        prior=[float(x[m]) for x in stats[pid] if finite(x.get(m))]
                        if prior:base[side,ix,mi]=np.median(prior)
                        if ar and finite(ar.get(m)):
                            v=float(ar[m]);ys[side,ix,mi]=v;labels[side,ix,mi]=binid(v,GRIDS[m])
                        elif complete:audit["unverified_player_market"]+=1
            target=np.full(4,-100,np.int64);raw=np.full(4,np.nan,np.float32);win=np.nan
            if complete:
                h,a=float(g["home_score"]),float(g["away_score"]);raw[:]=[h,a,h-a,h+a];target[:]=[binid(v,grid) for v,grid in zip(raw,TEAM_GRIDS)];win=1. if h>a else 0. if h<a else .5
            # No actual player presence, scores, or same-week plays enter any model inputs.
            ex={"season":season,"week":week,"game_id":gid,"home":home,"away":away,"team":seq,"team_mask":sm,"player":pp,"player_mask":pm,"position":pos,"role":role,"known":known,"target":target,"raw":raw,"win":np.float32(win),"player_target":labels,"player_raw":ys,"baseline":base,"ids":ids,"names":names,"complete":complete}
            examples.append(ex)
        for g,home,away,actual in pending:
            gid=str(g["game_id"]);ev=events.get(gid)
            if ev:
                for t in [home,away]:
                    unit=ev["teams"].get(t)
                    if unit:
                        for i in [0,1]:teams[t][i].extend(unit[i])
                for pid,seq in ev["players"].items():ph[pid].extend(seq)
            for side,t in enumerate([home,away]):
                for pid,r in actual[side].items():stats[pid].append(r);latest[pid]=r
    return examples,dict(audit)

class Games(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        return {k:torch.as_tensor(r[k]) for k in ["team","team_mask","player","player_mask","position","role","known","target","raw","win","player_target","player_raw","baseline"]}|{"index":i}

class EventEncoder(nn.Module):
    def __init__(self,width):
        super().__init__();self.input=nn.Linear(DIM,width);self.conv=nn.Sequential(nn.Conv1d(width,width,5,padding=2),nn.GELU(),nn.Conv1d(width,width,3,padding=1),nn.GELU())
        self.score=nn.Linear(width,1);self.norm=nn.LayerNorm(width);self.empty=nn.Parameter(torch.zeros(width));self.recency=nn.Linear(2,width,bias=False)
    def forward(self,x,mask):
        pos=torch.linspace(-1.,1.,x.shape[1],device=x.device);pos=torch.stack([pos,pos.square()],dim=-1)
        x=(self.input(x)+self.recency(pos)[None])*mask.unsqueeze(-1)
        y=self.conv(x.transpose(1,2)).transpose(1,2);z=self.norm(x+y)
        # learned attention pooling plus recent order, not a box-score average
        weight=self.score(z).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        out=(weight.unsqueeze(-1)*z).sum(1)
        return torch.where(mask.any(-1,keepdim=True),out,self.empty[None])

class Network(nn.Module):
    def __init__(self,width=48):
        super().__init__();self.width=width;self.te=EventEncoder(width);self.pe=EventEncoder(width)
        self.stream=nn.Embedding(4,width);self.position=nn.Embedding(8,width);self.role=nn.Embedding(10,width)
        self.side=nn.Embedding(2,width)
        self.cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.team_norm=nn.LayerNorm(width);self.player_cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.player_norm=nn.LayerNorm(width)
        self.team_head=nn.ModuleList(nn.Sequential(nn.Linear(width*4,width),nn.GELU(),nn.Dropout(.15),nn.Linear(width,len(g))) for g in TEAM_GRIDS)
        self.win=nn.Sequential(nn.Linear(width*4,width),nn.GELU(),nn.Linear(width,1))
        self.player_heads=nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Dropout(.12),nn.Linear(width,len(GRIDS[m]))) for m in MARKETS)
    def forward(self,b):
        B=b["team"].shape[0];w=self.width
        t=self.te(b["team"].reshape(-1,N_PLAY,DIM),b["team_mask"].reshape(-1,N_PLAY)).reshape(B,4,w)
        t=t+self.stream.weight[None];z,_=self.cross(t,t,t,need_weights=False);t=self.team_norm(t+z)
        flat=t.reshape(B,-1)
        P=2*MAX_PLAYER
        x=self.pe(b["player"].reshape(-1,N_PLAYER,DIM),b["player_mask"].reshape(-1,N_PLAYER)).reshape(B,P,w)
        x=x+self.position(b["position"].reshape(B,P))+self.role(b["role"].reshape(B,P))
        side=torch.arange(2,device=x.device).repeat_interleave(MAX_PLAYER)
        x=x+self.side(side)[None]
        y,_=self.player_cross(x,t,t,need_weights=False);x=self.player_norm(x+y).reshape(B,2,MAX_PLAYER,w)
        return [h(flat) for h in self.team_head],self.win(flat).squeeze(-1),[h(x) for h in self.player_heads]

def distribution_loss(logits,target):
    valid=target.ge(0)
    if not valid.any():return logits.sum()*0
    z=logits[valid];y=target[valid];p=z.softmax(-1)
    cdf=p.cumsum(-1);truth=torch.arange(z.shape[-1],device=z.device)[None,:]>=y[:,None]
    # categorical proper log score and ranked probability score
    return F.cross_entropy(z,y)+2*((cdf-truth.float())**2).mean()
def train_epoch(model,loader,opt):
    model.train();s=0
    for b in loader:
        t,w,p=model(b);tl=torch.stack([distribution_loss(z,b["target"][:,i]) for i,z in enumerate(t)]).mean()
        valid=b["win"].isfinite();wl=F.binary_cross_entropy_with_logits(w[valid],b["win"][valid]) if valid.any() else w.sum()*0
        pl=torch.stack([distribution_loss(z,b["player_target"][...,i]) for i,z in enumerate(p)]).mean()
        loss=tl+wl+2*pl;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();s+=float(loss)
    return s/max(1,len(loader))
def median(prob,grid):
    return grid[np.argmax(np.cumsum(prob,axis=-1)>=.5,axis=-1)]
def add(store,k,**vals):
    v=store.setdefault(k,defaultdict(float));v["n"]+=1
    for name,x in vals.items():v[name]+=float(x)
def finish(store):
    return {k:{"n":int(v["n"]),**{a:x/v["n"] for a,x in v.items() if a!="n"}} for k,v in store.items()}
@torch.no_grad()
def evaluate(model,rows,incumbent,emit_forecasts=False):
    model.eval();team={};player={};threshold={};pairs={};predictions=[];cohort={}
    for b in DataLoader(Games(rows),batch_size=8,shuffle=False):
        ts,w,ps=model(b);tp=[x.softmax(-1).cpu().numpy() for x in ts];wp=w.sigmoid().cpu().numpy();pr=[x.softmax(-1).cpu().numpy() for x in ps]
        for i,j in enumerate(b["index"].tolist()):
            r=rows[j];yr=r["season"];fore={"game_id":r["game_id"],"season":yr,"week":r["week"],"home":r["home"],"away":r["away"],"home_win_probability":float(wp[i]),"status":"RESEARCH_EXPECTED_ROSTER_NOT_CONFIRMED","players":[]}
            if r["complete"]:
                y=float(r["win"]);scores=[float(prob[i]@grid) for prob,grid in zip(tp,TEAM_GRIDS)]
                vals={"brier":(float(wp[i])-y)**2,"score_mae":(abs(scores[0]-r["raw"][0])+abs(scores[1]-r["raw"][1]))/2,"margin_mae":abs(scores[2]-r["raw"][2]),"total_mae":abs(scores[3]-r["raw"][3])}
                add(team,str(yr),**vals)
                if y!=.5:
                    correct=float((wp[i]>=.5)==(y==1));conf=max(wp[i],1-wp[i])
                    add(cohort,str(yr)+"|winner",hit=correct)
                    add(cohort,str(yr)+"|"+str(min(90,int(conf*10)*10)),hit=correct,confidence=conf)
            elif emit_forecasts:
                fore["team_distributions"]={k:[[int(v),float(p)] for v,p in zip(grid,prob[i])] for k,grid,prob in zip(["home_points","away_points","margin","total"],TEAM_GRIDS,tp)}
            for side in range(2):
                t=[r["home"],r["away"]][side]
                for k,pid in enumerate(r["ids"][side]):
                    for mi,m in enumerate(MARKETS):
                        if not market_allowed(r["position"][side,k],m):continue
                        prob=pr[mi][i,side,k];grid=GRIDS[m];mid=float(median(prob,grid));a=r["player_raw"][side,k,mi];base=r["baseline"][side,k,mi]
                        if r["complete"]:
                            if not finite(a) or not finite(base):continue
                            add(player,f"{yr}|{m}",mae=abs(mid-a),baseline_mae=abs(base-a))
                            for cut in THRESHOLDS[m]:
                                p=float(prob[grid>=cut].sum());hit=float(a>=cut);bin=min(90,max(0,int(p*10)*10))
                                add(threshold,f"{yr}|{m}|{cut}|{bin}",brier=(p-hit)**2,p=p,hit=hit)
                            old=incumbent.get((yr,r["week"],pid,t,m))
                            if old and finite(old.get("actual")) and float(old["actual"])==float(a) and finite(old.get("median_original")):
                                add(pairs,m,mae=abs(mid-a),incumbent_mae=abs(float(old["median_original"])-a))
                        elif emit_forecasts:
                            fore["players"].append({"id":pid,"name":r["names"][side][k],"team":t,"market":m,"median":mid,"role_evidence":"TIMESTAMPED_DEPTH" if r["known"][side,k] else "HISTORICAL_ROSTER","raw_event_count":int(r["player_mask"][side,k].sum()),"mass":[[float(v),float(p)] for v,p in zip(grid,prob)]})
            if not r["complete"] and emit_forecasts:predictions.append(fore)
    return {"teams":finish(team),"winner_calibration":finish(cohort),"players":finish(player),"threshold_calibration":finish(threshold),"matched_incumbent":finish(pairs),"forecasts":predictions}

def main():
    p=argparse.ArgumentParser();p.add_argument("--schedule",required=True);p.add_argument("--pbp",nargs="+",required=True);p.add_argument("--players",nargs="+",required=True);p.add_argument("--depth",nargs="+",required=True);p.add_argument("--incumbent",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(2)
    g=pd.read_csv(a.schedule,low_memory=False);g=g[g.game_type.eq("REG")&g.season.between(2021,2026)]
    events,ea=read_events(a.pbp);players,pa=read_players(a.players);depth=load_depth(a.depth)
    rows,coverage=make_examples(g,events,players,depth,pd.Timestamp.now(tz="UTC"))
    train=[r for r in rows if r["season"]<=2023 and r["complete"]];test=[r for r in rows if r["season"]>=2024 and r["complete"]]
    upcoming=[r for r in rows if r["season"]==2026 and not r["complete"] and r["week"]==12]
    if len(train)<650 or len(test)<650:raise ValueError(f"insufficient chronological samples {len(train)}/{len(test)}")
    old={}
    for r in json.loads(Path(a.incumbent).read_text())["results"]:
        k=(r["season"],r["week"],r["player_id"],normteam(r["team"]),r["market"]);old[k]=r if k not in old else None
    model=Network();opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    loader=DataLoader(Games(train),batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    losses=[]
    # Architecture and training budget fixed before test inspection. No test-based checkpoint selection.
    for epoch in range(10):
        loss=train_epoch(model,loader,opt);losses.append(loss);print(f"epoch {epoch+1} train_loss {loss:.5f}",flush=True)
    result=evaluate(model,test,old);future=evaluate(model,upcoming,{},True)["forecasts"]
    result.update(status="RESEARCH_ONLY_NOT_PROMOTED",architecture="raw ordered play event CNN + attention, multi-task direct outcome distributions",train_games=len(train),test_games=len(test),losses=losses,event_audit=ea,player_audit=pa,coverage=coverage,forecasts=future,training_seasons=[2021,2022,2023],evaluation_seasons=[2024,2025,2026])
    Path(a.out).write_text(json.dumps(result,allow_nan=False)+"\n")
    torch.save(model.state_dict(),str(Path(a.out).with_suffix(".pt")))
    print("SEQUENCE_RESULT_JSON "+json.dumps({k:result[k] for k in ["status","train_games","test_games","event_audit","coverage","teams","winner_calibration","matched_incumbent","players"]}),flush=True)
if __name__=="__main__":main()
