"""Noncommercial same-source TennisMyLife research. No raw data publication.
Elo anchor operates on opposing serve logits so every arm has one coherent
moneyline / total games / set distribution. Fixed shrinkage, not eval fitting.
"""
import argparse,collections,datetime as dt,hashlib,json,math,re,sqlite3
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from tennis_serve_return_markov_research import Ratings,match_distribution

def win(dist):return sum(v for (a,b,_),v in dist.items() if a>b)
def anchor(a,b,p,bo,tb):
    la,lb=logit(a),logit(b)
    def distribution(s):
        return match_distribution(float(expit(la+s)),float(expit(lb-s)),bo,tb)
    shift=brentq(lambda s:win(distribution(s))-np.clip(p,1e-6,1-1e-6),-4,4,xtol=1e-5)
    return {name:distribution(v*shift) for name,v in [('point_markov',0.),('elo_anchor50',.5),('elo_anchor75',.75),('elo_anchor100',1.)]}

def parse_score(score,bo):
    if not score:return None
    tokens=score.split()
    pairs=[]
    for v in tokens:
        m=re.fullmatch(r'(\d+)-(\d+)(?:\(\d+\))?',v)
        if not m:return None
        a,b=map(int,m.groups())
        if (max(a,b),min(a,b)) not in {(6,i) for i in range(5)}|{(7,5),(7,6)}:return None
        pairs.append((a,b))
    w=sum(a>b for a,b in pairs);l=len(pairs)-w
    if w!=bo//2+1 or l>=w:return None
    return w,l,sum(a+b for a,b in pairs),sum({a,b}=={6,7} for a,b in pairs)

def metrics(rs):
    y=np.array([r['y'] for r in rs]);out={};losses={}
    for k in rs[0]['arms']:
        ps=np.clip([r['arms'][k]['p'] for r in rs],1e-6,1-1e-6);loss=-y*np.log(ps)-(1-y)*np.log1p(-ps);losses[k]=loss
        got=dict(ll=float(loss.mean()),brier=float(np.mean((ps-y)**2)),auc=float(roc_auc_score(y,ps)))
        if k!='elo':
            got.update(total_games_CRPS=float(np.mean([r['arms'][k]['crps'] for r in rs])),
                total_games_MAE=float(np.mean([r['arms'][k]['total_error'] for r in rs])),
                exact_set_score_logloss=float(np.mean([r['arms'][k]['set_ll'] for r in rs])))
        out[k]=got
    dates=np.array([r['d'] for r in rs]);unique=sorted(set(dates));rng=np.random.default_rng(9);b=rng.integers(len(unique),size=(2000,len(unique)));ci={}
    for k in losses:
        if k=='elo':continue
        v=losses[k]-losses['elo'];a=np.array([[sum(v[dates==d]),sum(dates==d)] for d in unique]);q=a[b].sum(1)
        ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    return dict(n=len(rs),dates=len(unique),scores=out,ll_delta_vs_elo_tournament_date_ci=ci)

def run(db):
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    rows=con.execute("""SELECT m.match_date,m.tour,m.surface,m.winner_id,m.loser_id,m.best_of,m.tourney_name,m.match_id,
      w.first_serve_won+w.second_serve_won,w.serve_points,l.first_serve_won+l.second_serve_won,l.serve_points,m.score
      FROM matches m JOIN player_matches w ON m.match_id=w.match_id AND w.is_winner=1
      JOIN player_matches l ON m.match_id=l.match_id AND l.is_winner=0
      WHERE m.is_incomplete=0 ORDER BY m.match_date,m.match_id""").fetchall()
    rows=[r for r in rows if r[3] and r[4] and r[2] and r[5] in (3,5) and r[9] and r[11] and r[8] is not None and r[10] is not None and 0<=r[8]<=r[9] and 0<=r[10]<=r[11]]
    latest={t:max((r[0] for r in rows if r[1]==t),default=None) for t in ('atp','wta')};state=Ratings()
    elo=collections.defaultdict(lambda:1500.);surface=collections.defaultdict(lambda:1500.);n=collections.Counter();last={};i=0;out=collections.defaultdict(list);ex=collections.Counter()
    def ep(t,s,p,q):return 1/(1+10**((.65*(elo[t,q]-elo[t,p])+.35*(surface[t,s,q]-surface[t,s,p]))/400))
    for r in rows:
        d,t,s,p,q,bo,name,mid,a,na,b,nb,score=r;co=(dt.date.fromisoformat(d)-dt.timedelta(days=21)).isoformat()
        while i<len(rows) and rows[i][0]<=co:
            u,tt,ss,pp,qq,_,__,___,aa,nn,bb,mm,____=rows[i];i+=1
            state.update(tt,ss,pp,qq,aa,nn,bb,mm)
            delta=24*(1-ep(tt,ss,pp,qq));elo[tt,pp]+=delta;elo[tt,qq]-=delta;surface[tt,ss,pp]+=delta;surface[tt,ss,qq]-=delta
            n[tt,pp]+=1;n[tt,qq]+=1;last[tt]=u
        if d<'2026-08-01':continue
        if min(n[t,p],n[t,q])<5 or t not in last or (dt.date.fromisoformat(d)-dt.date.fromisoformat(last[t])).days>45:ex[t+'_history_or_freshness']+=1;continue
        actual=parse_score(score,bo)
        if actual is None:ex[t+'_nonstandard_score']+=1;continue
        w,l,total,_=actual
        if int(hashlib.sha256(str(mid).encode()).hexdigest(),16)%2:p,q=q,p;w,l=l,w
        e=ep(t,s,p,q);major=any(k in (name or '').lower() for k in ('australian open','roland garros','french open','wimbledon','us open'))
        dist=anchor(state.prob(t,s,p,q),state.prob(t,s,q,p),e,bo,10 if major else 7)
        arms={'elo':{'p':e}}
        for k,v in dist.items():
            pmf=np.zeros(bo*13+1)
            for (aa,bb,g),pr in v.items():pmf[g]+=pr
            cdf=np.cumsum(pmf);g=np.arange(len(pmf));sp=sum(pr for (aa,bb,gg),pr in v.items() if (aa,bb)==(w,l))
            arms[k]=dict(p=win(v),crps=float(np.sum((cdf-(g>=total))**2)),total_error=abs(float(g@pmf)-total),set_ll=-math.log(max(sp,1e-8)))
        if abs(arms['elo_anchor100']['p']-e)>3e-5:raise ValueError('anchor mass parity')
        out[t].append(dict(d=d,y=int(w>l),arms=arms))
    return dict(latest=latest,unavailable_tours=[t for t,v in latest.items() if v is None],tour_scores={t:metrics(rs) for t,rs in out.items() if len(rs)>50},excluded=dict(ex),
                source='TennisMyLife.com personal noncommercial research',fixed_anchor_weights=[.5,.75,1.],no_market_odds=True,not_exact_v2=True,
                source_dates_are_tournaments=True,promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--db',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    r=run(a.db);Path(a.out).write_text(json.dumps(r,indent=2));print('TENNIS_ELO_ANCHOR',json.dumps(r,sort_keys=True))
