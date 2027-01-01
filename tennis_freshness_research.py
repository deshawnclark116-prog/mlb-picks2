"""Fresh same-source Markov-vs-Elo replay. This Elo is not reconstructed V2.
No Markov scoring edits. Tournament dates require a 21-day embargo."""
import argparse,collections,datetime as dt,hashlib,json,sqlite3
from pathlib import Path
import numpy as np
from tennis_serve_return_markov_research import Ratings,match_distribution,score

def day(s):return dt.date.fromisoformat(s)
def cutoff(d):return (day(d)-dt.timedelta(days=21)).isoformat()

def run(db,record,ledger):
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    rows=con.execute("""SELECT m.match_date,m.tour,m.surface,m.winner_id,m.loser_id,m.best_of,m.tourney_name,m.match_id,
      w.first_serve_won+w.second_serve_won,w.serve_points,l.first_serve_won+l.second_serve_won,l.serve_points
      FROM matches m JOIN player_matches w ON m.match_id=w.match_id AND w.is_winner=1
      JOIN player_matches l ON m.match_id=l.match_id AND l.is_winner=0
      WHERE m.is_incomplete=0 ORDER BY m.match_date,m.match_id""").fetchall()
    rows=[r for r in rows if r[3] and r[4] and r[2] and r[5] in (3,5) and r[9] and r[11] and r[8] is not None and r[10] is not None and 0<=r[8]<=r[9] and 0<=r[10]<=r[11]]
    latest={t:max(r[0] for r in rows if r[1]==t) for t in ('atp','wta')};state=Ratings()
    elo=collections.defaultdict(lambda:1500.);surface=collections.defaultdict(lambda:1500.);n=collections.Counter()
    def ep(t,s,p,q):return 1/(1+10**((.65*(elo[t,q]-elo[t,p])+.35*(surface[t,s,q]-surface[t,s,p]))/400))
    last_seen={};i=0;out=collections.defaultdict(list);ex=collections.Counter()
    for r in rows:
        d,t,s,p,q,bo,name,mid,a,na,b,nb=r
        while i<len(rows) and rows[i][0]<=cutoff(d):
            u,tt,ss,pp,qq,_,_,_,aa,nn,bb,mm=rows[i];i+=1
            state.update(tt,ss,pp,qq,aa,nn,bb,mm)
            e=ep(tt,ss,pp,qq);delta=24*(1-e)
            elo[tt,pp]+=delta;elo[tt,qq]-=delta;surface[tt,ss,pp]+=delta;surface[tt,ss,qq]-=delta
            n[tt,pp]+=1;n[tt,qq]+=1;last_seen[tt]=u
        if day(d)<day(latest[t])-dt.timedelta(days=120):continue
        if min(n[t,p],n[t,q])<5:ex[t+'_cold_start']+=1;continue
        if t not in last_seen or (day(d)-day(last_seen[t])).days>45:ex[t+'_stale_prior_window']+=1;continue
        # deterministic orientation, not based on which player won
        winner=p
        if int(hashlib.sha256(str(mid).encode()).hexdigest(),16)%2:p,q=q,p
        major=any(x in (name or '').lower() for x in ('australian open','roland garros','french open','wimbledon','us open'))
        dist=match_distribution(state.prob(t,s,p,q),state.prob(t,s,q,p),bo,10 if major else 7)
        markov=sum(v for (x,y,_),v in dist.items() if x>y)
        out[t].append((int(p==winner),ep(t,s,p,q),markov,d,t,s))
    # Determine whether the actual frozen V2 receipt pool overlaps source freshness.
    orig={}
    for line in Path(ledger).read_text().splitlines():
        r=json.loads(line)
        if r.get('market')=='moneyline':orig.setdefault((r['tour'],str(r['competition_id'])),r)
    coverage=collections.defaultdict(collections.Counter)
    for g in json.loads(Path(record).read_text())['results']:
        if g['market']!='moneyline':continue
        t=g['tour'];o=orig.get((t,str(g['competition_id'])))
        if t not in latest or o is None or o['logged_at']!=g['logged_at']:continue
        d=g['logged_at'][:10];coverage[t]['verified_receipts']+=1
        if day(d)<=day(latest[t])+dt.timedelta(days=45):coverage[t]['within_45d_of_last_source_tournament']+=1
        else:coverage[t]['stale_receipts']+=1
    # Positive return ability must suppress the opposing serve prediction.
    test=Ratings();before=test.prob('atp','Hard','A','B');test.overall['atp','B'][1]=.2
    if not test.prob('atp','Hard','A','B')<before:raise ValueError('return sign')
    results={}
    for t,rs in out.items():
        if not rs:continue
        ss=score(rs);ss['same_source_Elo']=ss.pop('incumbent');ss['Markov']=ss.pop('challenger');results[t]=ss
    return dict(latest_valid_serve_stats=latest,source_fresh_window_days=120,prior_source_age_max_days=45,
                embargo_days=21,results=results,excluded=dict(ex),frozen_V2_coverage={k:dict(v) for k,v in coverage.items()},
                V2_asof_replay_available=False,comparator='same-source surface pooled Elo, not V2',return_sign_pass=True,
                cold_start_excluded=True,tour_specific_base_rate_and_rating_keys=True,tour_specific_shrinkage_not_changed=True,
                model_math_changed=False,promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','record','ledger','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=run(a.db,a.record,a.ledger);Path(a.out).write_text(json.dumps(r,indent=2));print('TENNIS_FRESHNESS',json.dumps(r,sort_keys=True))
