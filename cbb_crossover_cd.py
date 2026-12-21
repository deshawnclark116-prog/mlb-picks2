"""Research-only CBB crossover, no serving changes. Frozen predictions A/B;
retrospectively reconstructed C/D and matched-feature Ridge/HGB controls E/F."""
import argparse,json,hashlib
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr,ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cbb_game_engine_v0 as eng
import cbb_neutral_challenger as ns
import cbb_probability_stress as ps
from cbb_crossover_ab import score,cluster_ci,conf,dt

FIXED_HCA=3.5
SD_NON=13.033721207630029
FIXED_HASHES=['fbb5d286ecbc0aa8e4e79eece799c7ae1bc96b5e86c89af554bf1623bb7d0ee4','89ea626a5cc2ebaabc2e5f2dbe07db68edd144811dfa1c46c2c00b7146a717d1','4fae7efa8d1b406a6d5f2083ae2edfd2e4ab731604c7a308b84a849730af95a6','244bcb7b71f8350e81570e0a311d52e189797184908c6e1c2d7f63316b4fb7f2']

def load_archive():
    rows=[]
    for i,h in enumerate(FIXED_HASHES):
        p=Path('research/cbb_crossover')/f'crossover_rows_{i}.json'
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError(f'invalid cohort {p}')
        data=json.loads(raw);rows.extend(dict(zip(data['columns'],v)) for v in data['rows'])
    assert len(rows)==len({r['id'] for r in rows})==878
    assert sum(conf(r)<.7 for r in rows)==318
    assert sum(not r['neutral'] and conf(r)<.7 for r in rows)==251
    for r in rows:
        r['A_margin'],r['A_prob']=r['margin'],r['ph']
    return rows

def neutral_x(x):
    x=np.array(x,copy=True)
    if not x[2]:x[0]-=FIXED_HCA
    x[2]=1
    return x

def elo_neutral(p,neutral):
    p=np.clip(p,1e-8,1-1e-8)
    return float(1/(1+np.exp(-(np.log(p/(1-p))-(0 if neutral else ps.ELO_HOME_ADVANTAGE)*np.log(10)/400))))

def neutral_margin(model,x,p,sd):
    m=ns.symmetric_predict(model,neutral_x(x))[0,0]
    return float(sd*ndtri(np.clip(.5*ndtr(m/sd)+.5*p,1e-8,1-1e-8)))

def day(row):return dt(row['tip_utc']).date()
def replay_features(completed,boxmap,playerstats,queries):
    # Conservative cutoff: only games strictly before the UTC date preceding
    # the first-seen date. Never assume a result from the same calendar day.
    # Future schedule data are used only to verify identity, not in predictors.
    by_day=defaultdict(list)
    for row in completed:by_day[(day(row),int(row['season']))].append(row)
    groups=sorted(by_day.items());i=0
    hist=defaultdict(list);rating={};season=None
    def season_start(s):
        nonlocal season,rating
        if season!=s:
            if season is not None:
                if s<season:raise ValueError('season reversal')
                rating={k:1500+(v-1500)*(1-ps.ELO_REGRESSION_TO_MEAN)**(s-season) for k,v in rating.items()}
            season=s
    for r in sorted(queries,key=lambda r:(dt(r['first_seen']),r['id'])):
        cutoff=dt(r['first_seen']).date()-timedelta(days=1)
        while i<len(groups) and groups[i][0][0]<cutoff:
            (_,s),g=groups[i];season_start(s);updates=defaultdict(float)
            for row in g:
                h,a,gid=row['home_team_id'],row['away_team_id'],row['game_id']
                diff=rating.get(h,1500)-rating.get(a,1500)+(0 if row['neutral_site'] else ps.ELO_HOME_ADVANTAGE)
                p=1/(1+10**(-diff/400))
                delta=ps.ELO_K*(float(row['y'][0]>0)-p);updates[h]+=delta;updates[a]-=delta
                hb,ab=boxmap[(gid,h)],boxmap[(gid,a)]
                hist[h].append(dict(season=s,stats=eng.game_observation(hb,ab),players=playerstats.get((gid,h),{})))
                hist[a].append(dict(season=s,stats=eng.game_observation(ab,hb),players=playerstats.get((gid,a),{})))
            for t,delta in updates.items():rating[t]=rating.get(t,1500)+delta
            i+=1
        season_start(2027)
        h,a=r['home_id'],r['away_id']
        x,_=eng.vector(eng.profile(hist,h,2027),eng.profile(hist,a,2027),r['neutral'])
        elo=1/(1+10**(-(rating.get(h,1500)-rating.get(a,1500))/400))
        yield r,x,elo

def main(args):
    rows=load_archive()
    folder=Path(args.data)
    schedule=eng.read_data([folder/f'mbb_schedule_{s}.parquet' for s in range(2023,2028)])
    boxes=eng.read_data([folder/f'team_box_{s}.parquet' for s in range(2023,2028)])
    players=eng.read_data([folder/f'player_box_{s}.parquet' for s in range(2023,2028)])
    # Existing engine enforces schedule/boxscore score agreement.
    completed,_=eng.build_rows(schedule,boxes,players)
    boxmap,playerstats=eng.box_data(boxes,players)
    history=[r for r in completed if int(r['season'])<=2026]
    train=[r for r in history if int(r['season'])<=2025]
    hold=[r for r in history if int(r['season'])==2026 and not r['neutral_site']]
    assert len(train)>1000 and len(hold)>500
    historic_elo=ps.elo_predict_all(history)
    specialist_pre=ns.neutral_specialist(train)
    # Out-of-fit margins on the preceding full season, before any 2027 result.
    hold_residuals=[]
    for r in hold:
        ep=elo_neutral(historic_elo[r['game_id']],r['neutral_site'])
        m=neutral_margin(specialist_pre,r['x'],ep,SD_NON)
        hold_residuals.append(float(r['y'][0])-m)
    learned_hca=float(np.mean(hold_residuals))
    specialist=ns.neutral_specialist(history)
    # Controls E/F change estimator ONLY, both using identical 22 base features
    # (not the serving HGB's 34 augmented features), all historic games/labels,
    # no Elo and identical per-game sigma.
    x=np.stack([r['x'] for r in history]);y=np.array([r['y'][0] for r in history])
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=100.0)).fit(x,y)
    hgb=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10,random_state=17).fit(x,y)
    ix={r['game_id']:r for r in completed}
    unmatched=[];matched=[]
    for r in rows:
        g=ix.get(r['id'])
        if not g:reason='missing_valid_source_game'
        elif (g['home_team_id'],g['away_team_id'])!=(r['home_id'],r['away_id']):reason='team_identity'
        elif g['neutral_site']!=r['neutral']:reason='venue_flag'
        elif abs(float(g['y'][0])-r['actual'])>.001:reason='final_margin'
        elif abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())>3600:reason='tip_time_gt_1h'
        else:matched.append(r);continue
        unmatched.append(dict(id=r['id'],reason=reason))
    for r,x,elo in replay_features(completed,boxmap,playerstats,matched):
        m=neutral_margin(specialist,x,elo,r['sd'])
        for k,pred in [('C',m+(0 if r['neutral'] else FIXED_HCA)),('D',m+(0 if r['neutral'] else learned_hca)),('E',float(ridge.predict(x[None,:])[0])),('F',float(hgb.predict(x[None,:])[0]))]:
            r[k+'_margin']=pred;r[k+'_prob']=float(ndtr(pred/r['sd']))
    cohort={
        'all_matched':matched,
        'all_nonneutral':[r for r in matched if not r['neutral']],
        'frozen_318':[r for r in matched if conf(r)<.7],
        'frozen_251':[r for r in matched if not r['neutral'] and conf(r)<.7],
        'market_balanced_nonneutral':[r for r in matched if not r['neutral'] and r['market_ph'] is not None and max(r['market_ph'],1-r['market_ph'])<=.65]}
    metrics={}
    for k,rr in cohort.items():
        met={c:score(rr,c) for c in 'ABCDEF'}
        met['paired_day_bootstrap']={f'{c}_minus_{ref}':cluster_ci(rr,c,ref) for c,ref in [('B','A'),('C','B'),('D','B'),('D','C'),('E','F')]}
        metrics[k]=met
    top20=sorted([r for r in rows if conf(r)<.7 and r['market_ph'] is not None and (r['ph']>=.5)!=(r['market_ph']>=.5)],key=lambda r:-abs(r['ph']-r['market_ph']))[:20]
    missing=set(z['id'] for z in unmatched)
    top20=[dict(id=r['id'],actual=r['actual'],market_ph=r['market_ph'],predictions={c:r.get(c+'_prob') for c in 'ABCDEF'},source_match=r['id'] not in missing) for r in top20]
    result=dict(status='COMPLETED_RECONSTRUCTED_NOT_PROSPECTIVE',source_games=len(completed),history_n=len(history),hca_holdout_n=len(hold),fixed_hca=FIXED_HCA,learned_hca=learned_hca,matched=len(matched),unmatched=unmatched,metrics=metrics,top20=top20,
      limitations=['A/B exact archived receipts; C/D/E/F reconstructed source histories, not contemporaneous feature receipts. Source revisions/publication times cannot be proven.','Evaluation reconstruction uses a full preceding UTC-day embargo. Historical model fit uses existing day-before-update snapshots.','C/D change features/fit pool/Elo jointly relative to A; E/F isolate estimator on the same 22 base features, not the exact serving 34.','D uses 2026 out-of-fit mean home-margin residual; C/D fixed same probability link and per-receipt sigma.','Market cohort uses no-vig closing favorite <=65%, not spreads.','All metrics paired on matched source-verified rows; missing rows reported separately; never promote from this retrospective study alone.'])
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('top20','unmatched')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);main(p.parse_args())
