"""Tennis surface-partially pooled serve/return point model and exact standard scoring.
Research only. TML tournament start dates, not individual match timestamps:
21-day embargo; no claimed seven-day fatigue or within-event ordering.
"""
import argparse,collections,datetime as dt,functools,json,math,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import expit,logit

def game_win(p):
    q=1-p
    return p**4*(1+4*q+10*q*q)+20*p**3*q**3*p*p/(p*p+q*q)

def tiebreak(a,b,first,target=7):
    @functools.lru_cache(None)
    def f(x,y):
        if max(x,y)>=target and abs(x-y)>=2:return float(x>y)
        if x==y and x>=target-1:
            return a*(1-b)/(a*(1-b)+(1-a)*b)
        n=x+y;server=first if n==0 or ((n-1)//2)%2==1 else 1-first
        p=a if server==0 else 1-b
        return p*f(x+1,y)+(1-p)*f(x,y+1)
    return f(0,0)

def match_distribution(a,b,best_of=3,final_tb=7):
    if best_of not in (3,5) or not 0<a<1 or not 0<b<1:raise ValueError("invalid match")
    hold=(game_win(a),game_win(b));need=best_of//2+1
    @functools.lru_cache(None)
    def setdist(x,y,server,target):
        if max(x,y)>=6 and abs(x-y)>=2:return {(int(y>x),x+y,server):1.}
        if x==y==6:
            p=tiebreak(a,b,server,target);return {(0,13,1-server):p,(1,13,1-server):1-p}
        p=hold[0] if server==0 else 1-hold[1];out=collections.defaultdict(float)
        for state,w in (((x+1,y,1-server,target),p),((x,y+1,1-server,target),1-p)):
            for key,v in setdist(*state).items():out[key]+=w*v
        return dict(out)
    @functools.lru_cache(None)
    def f(x,y,first):
        if x==need or y==need:return {(x,y,0):1.}
        out=collections.defaultdict(float);target=final_tb if x==y==need-1 else 7
        for (win,g,next_first),p in setdist(0,0,first,target).items():
            for (sx,sy,rest),q in f(x+int(win==0),y+int(win==1),next_first).items():out[(sx,sy,g+rest)]+=p*q
        return dict(out)
    out=collections.defaultdict(float)
    for first in (0,1):
        for k,p in f(0,0,first).items():out[k]+=.5*p
    if not math.isclose(sum(out.values()),1.,abs_tol=1e-9):raise ValueError("mass")
    return dict(out)

def norm(name):
    return "".join(c for c in unicodedata.normalize("NFKD",name or "").casefold() if c.isascii() and c.isalnum())

class Ratings:
    def __init__(self):
        self.overall=collections.defaultdict(lambda:np.zeros(2));self.surface=collections.defaultdict(lambda:np.zeros(2))
        self.n=collections.Counter();self.surf_n=collections.Counter();self.base=collections.defaultdict(lambda:[0.,0.])
    def prob(self,t,s,p,q):
        prior=.63 if t=="atp" else .568
        won,n=self.base[t,s];base=(won+2000*prior)/(n+2000)
        off=self.overall[t,p][0]+self.surface[t,s,p][0];ret=self.overall[t,q][1]+self.surface[t,s,q][1]
        return float(np.clip(expit(logit(base)+off-ret),.35,.85))
    def update(self,t,s,p,q,a,n,b,m):
        pa=self.prob(t,s,p,q);pb=self.prob(t,s,q,p)
        for server,returner,won,pts,pr in ((p,q,a,n,pa),(q,p,b,m,pb)):
            e=(won/pts-pr)*min(1,pts/60)
            for pid,j,sign in ((server,0,1),(returner,1,-1)):
                o=self.overall[t,pid];d=self.surface[t,s,pid]
                o[j]=.999*o[j]+.12*sign*e
                d[j]=.995*d[j]+.055*sign*e
            self.base[t,s][0]+=won;self.base[t,s][1]+=pts
        self.n[t,p]+=1;self.n[t,q]+=1;self.surf_n[t,s,p]+=1;self.surf_n[t,s,q]+=1

def score(rows):
    y=np.array([r[0] for r in rows]);out={"n":len(y)}
    for i,k in ((1,"incumbent"),(2,"challenger")):
        p=np.clip([r[i] for r in rows],1e-6,1-1e-6)
        out[k]={"logloss":float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),
            "brier":float(np.mean((p-y)**2)),"auc":float(roc_auc_score(y,p)) if len(set(y))>1 else None}
    blocks=collections.defaultdict(list)
    for y,p,q,d,*_ in rows:
        p,q=np.clip([p,q],1e-6,1-1e-6);blocks[d].append(float(-math.log(q if y else 1-q)+math.log(p if y else 1-p)))
    z=np.array([(sum(v),len(v)) for v in blocks.values()]);rng=np.random.default_rng(20261231)
    if len(z)>1:
        bs=z[rng.integers(len(z),size=(2000,len(z)))].sum(axis=1);out["ll_delta_ci"]=np.quantile(bs[:,0]/bs[:,1],[.025,.975]).tolist()
    return out

def run(db,record,ledger):
    con=sqlite3.connect(f"file:{db}?mode=ro",uri=True)
    hist=con.execute("""SELECT m.match_date,m.tour,m.surface,m.winner_id,m.loser_id,m.winner_name,m.loser_name,
      w.first_serve_won+w.second_serve_won,w.serve_points,l.first_serve_won+l.second_serve_won,l.serve_points
      FROM matches m JOIN player_matches w ON m.match_id=w.match_id AND w.is_winner=1
      JOIN player_matches l ON m.match_id=l.match_id AND l.is_winner=0
      WHERE m.is_incomplete=0 ORDER BY m.match_date,m.match_id""").fetchall()
    originals={}
    for line in Path(ledger).read_text().splitlines():
        r=json.loads(line)
        if r.get("market")=="moneyline":originals.setdefault((r["tour"],str(r["competition_id"])),r)
    grades=[r for r in json.loads(Path(record).read_text())["results"] if r["market"]=="moneyline"]
    state=Ratings();names=collections.defaultdict(set);i=0;rows=[];excluded=collections.Counter()
    for g in sorted(grades,key=lambda g:g["logged_at"]):
        o=originals.get((g["tour"],str(g["competition_id"])))
        if o is None or o["logged_at"]!=g["logged_at"] or o["pick"]!=g["pick"]:excluded["ledger_mismatch"]+=1;continue
        d=dt.date.fromisoformat(g["logged_at"][:10]);cutoff=(d-dt.timedelta(days=21)).isoformat()
        while i<len(hist) and hist[i][0]<=cutoff:
            day,t,s,p,q,pn,qn,a,n,b,m=hist[i];i+=1
            if not (p and q and s and n and m and a is not None and b is not None and 0<=a<=n and 0<=b<=m):continue
            names[t,norm(pn)].add(p);names[t,norm(qn)].add(q)
            state.update(t,s,p,q,a,n,b,m)
        t,s=g["tour"],o.get("surface");a,b=names[t,norm(o["player1"])],names[t,norm(o["player2"])]
        if len(a)!=1 or len(b)!=1 or not s:excluded["identity_surface_unavailable"]+=1;continue
        p,q=next(iter(a)),next(iter(b))
        if min(state.n[t,p],state.n[t,q])<5:excluded["insufficient_past_matches"]+=1;continue
        if p==q:excluded["identity_collision"]+=1;continue
        bo=o.get("best_of")
        if bo not in (3,5):excluded["unknown_format"]+=1;continue
        # Only standard match rule assumption; final ten-point tiebreak in major tournaments.
        major=any(k in o.get("tourney","").lower() for k in ("australian open","french open","roland garros","wimbledon","us open"))
        dist=match_distribution(state.prob(t,s,p,q),state.prob(t,s,q,p),bo,10 if major else 7)
        p1=sum(v for (x,y,_),v in dist.items() if x>y)
        if norm(g["pick"].removesuffix(" ML"))==norm(o["player1"]):inc=float(g["model_prob"])
        elif norm(g["pick"].removesuffix(" ML"))==norm(o["player2"]):inc=1-float(g["model_prob"])
        else:excluded["pick_identity"]+=1;continue
        if norm(g["winner"]) not in (norm(o["player1"]),norm(o["player2"])):excluded["winner_identity"]+=1;continue
        win=int(norm(g["winner"])==norm(o["player1"]))
        rows.append((win,inc,p1,g["scheduled_start_original"][:10],t,s,bool(o.get("surface_confirmed"))))
    if not rows:raise ValueError("no matched grades")
    subsets={"all_matched":rows}
    for t in ("atp","wta"):
        subsets[t]=[r for r in rows if r[4]==t]
        subsets[t+"_confirmed_hard"]=[r for r in rows if r[4]==t and r[5]=="Hard" and r[6]]
    return {"source_coverage":[dict(zip(("tour","stats_pairs","last_tournament_date"),row)) for row in con.execute("SELECT m.tour,COUNT(*),MAX(m.match_date) FROM matches m JOIN player_matches w ON m.match_id=w.match_id AND w.is_winner=1 JOIN player_matches l ON m.match_id=l.match_id AND l.is_winner=0 WHERE w.serve_points>0 AND l.serve_points>0 AND w.first_serve_won IS NOT NULL AND w.second_serve_won IS NOT NULL AND l.first_serve_won IS NOT NULL AND l.second_serve_won IS NOT NULL GROUP BY m.tour")],"wta_source":"Jeff Sackmann archive, CC BY-NC-SA, https://github.com/Aneeshers/tennis-sackmann-archive/tree/83733587353df8a41f2fd4f516147d5aa83f5a8d/wta","grades":len(grades),"matched":len(rows),"excluded":dict(excluded),"scores":{k:score(v) for k,v in subsets.items() if v},
            "historical_only":True,"promotion_eligible":False,"embargo_days":21,"fatigue_available":False,
            "source_date_is_tournament_start":True,"surface_assumptions_segregated":True}
def main():
    p=argparse.ArgumentParser();p.add_argument("--db",required=True);p.add_argument("--record",required=True);p.add_argument("--ledger",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();r=run(a.db,a.record,a.ledger);Path(a.out).write_text(json.dumps(r,indent=2));print("TENNIS_MARKOV_REPLAY",json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
