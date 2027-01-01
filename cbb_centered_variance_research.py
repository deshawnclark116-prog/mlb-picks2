"""Historical reconstructed variance SHAPE only; frozen R4 probability scale.

No absolute reconstructed SD is transferred. A probit-scale multiplier transforms
the frozen R4 win probability; multiplier 1 returns the original probability.
"""
import argparse,collections,datetime as dt,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr,ndtri
from cbb_variance_research import features,fit_variance,report

def feat(hist,h,a,cutoff,neutral):
    start=cutoff-dt.timedelta(days=90)
    h,a=features([r for r in hist[h] if r[0]>=start],cutoff),features([r for r in hist[a] if r[0]>=start],cutoff)
    if min(h[-1],a[-1])<4:return None
    return [(h[j]+a[j])/2 for j in range(6)]+[abs(h[0]-a[0]),float(neutral)]

def mult(x,fit):
    c,s,b,_=fit
    # Center the log variance shape at training mean; never transfer b[0].
    return float(np.exp(.5*np.clip((np.asarray(x)-c)/s,-4,4)@b[1:]))

def adjusted(p,m):
    if not 0<p<1 or not m>0:raise ValueError('probability/scale')
    return float(ndtr(ndtri(p)/m))

def run(receipts,schedule,boxes,players):
    s=pd.concat([pd.read_parquet(v) for v in schedule],ignore_index=True);s['tip']=pd.to_datetime(s['game_date_time'],utc=True,errors='coerce')
    s=s.drop_duplicates('game_id',keep='last')
    games={str(r['game_id']):r for r in s.to_dict('records') if pd.notna(r['tip']) and str(r.get('status_type_completed')).lower()=='true'}
    b=pd.concat([pd.read_parquet(v) for v in boxes],ignore_index=True);p=pd.concat([pd.read_parquet(v) for v in players],ignore_index=True);roster=collections.defaultdict(dict)
    for gid,tid,pid,m in p[['game_id','team_id','athlete_id','minutes']].itertuples(index=False,name=None):
        try:
            if float(m)>0:roster[str(gid),str(tid)][str(pid)]=float(m)
        except (TypeError,ValueError):pass
    hist=collections.defaultdict(list);last={}
    for r in sorted(b.drop_duplicates(['game_id','team_id'],keep='last').to_dict('records'),key=lambda r:games.get(str(r['game_id']),{}).get('tip',pd.Timestamp('1900',tz='UTC'))):
        g=games.get(str(r['game_id']));tid=str(r['team_id'])
        if g is None:continue
        try:
            fga,fta,oreb,to,three=(float(r[k]) for k in ('field_goals_attempted','free_throws_attempted','offensive_rebounds','total_turnovers','three_point_field_goals_attempted'))
            pace=fga-oreb+to+.475*fta
            if not(35<=pace<=140 and 0<=three<=fga and fga>0):continue
        except (ValueError,TypeError,KeyError):continue
        rr=roster[str(r['game_id']),tid];prev=last.get(tid,{})
        continuity=sum(m for pid,m in rr.items() if pid in prev)/sum(rr.values()) if rr else 0.
        hist[tid].append((g['tip'].date(),pace,three/fga,to/pace,continuity));last[tid]=rr
    def parse(g):
        h,a=str(g['home_id']),str(g['away_id'])
        try:y=float(g['home_score'])-float(g['away_score'])
        except (ValueError,TypeError):return None
        if not math.isfinite(y) or y==0:return None
        neu=next((g[k] for k in ('neutral_site','neutral_site_game') if k in g and pd.notna(g[k])),False)
        return h,a,y,str(neu).lower() in ('true','1','1.0')
    # Prior margin strength reconstructed without future outcomes; only used to
    # learn relative residual variance. Do not present as R4 training evidence.
    sorted_games=[(g['tip'].date(),parse(g)) for g in sorted(games.values(),key=lambda z:z['tip'])]
    sorted_games=[(d,r) for d,r in sorted_games if r is not None]
    ratings=collections.defaultdict(float);train=[];idx=0;season=None
    for d,(h,a,y,neu) in sorted_games:
        cutoff=d-dt.timedelta(days=2)
        while idx<len(sorted_games) and sorted_games[idx][0]<=cutoff:
            ud,(hh,aa,yy,nn)=sorted_games[idx];idx+=1
            useason=ud.year+int(ud.month>=7)
            if season!=useason:ratings.clear();season=useason
            err=np.clip(yy-(ratings[hh]-ratings[aa]+(0 if nn else 3)), -30,30)
            ratings[hh]+=.10*err;ratings[aa]-=.10*err
        x=feat(hist,h,a,cutoff,neu)
        if x is not None and season==d.year+int(d.month>=7):train.append((d,x,y-(ratings[h]-ratings[a]+(0 if neu else 3))))
    data=[];ex=collections.Counter();cached={};seen=set()
    for path in sorted(Path(receipts).glob('*.json')):
        r=json.loads(path.read_text());g=r['game'];gid=str(g['game_id']);f=games.get(gid)
        if gid in seen:raise ValueError('duplicate receipt')
        seen.add(gid)
        if f is None:ex['no_final']+=1;continue
        stamp=pd.Timestamp(r['captured_utc']);tip=pd.Timestamp(g['tip_utc'])
        if stamp>=tip or stamp>=f['tip'] or str(f['home_id'])!=str(g['home_team_id']) or str(f['away_id'])!=str(g['away_team_id']):ex['identity_or_time']+=1;continue
        parsed=parse(f)
        if parsed is None:ex['invalid_final']+=1;continue
        h,a,y,neu=parsed;cutoff=stamp.date()-dt.timedelta(days=2)
        x=feat(hist,h,a,cutoff,bool(g.get('neutral_site',False)))
        if x is None:ex['short_history']+=1;continue
        try:p=float(g['models']['graph_margin']['p_home_win']);mu=float(g['score_models']['graph_margin']['home_margin'])
        except (KeyError,ValueError,TypeError):ex['score']+=1;continue
        if not 0<p<1 or not math.isfinite(mu):ex['score']+=1;continue
        if cutoff not in cached:
            tr=[z for z in train if z[0]<=cutoff]
            cached[cutoff]=(fit_variance([z[1] for z in tr],[z[2] for z in tr]),len(tr)) if len(tr)>=500 else (None,len(tr))
        fit,n=cached[cutoff]
        if fit is None:ex['insufficient_reconstructed_training']+=1;continue
        m=mult(x,fit);cf=next((f[k] for k in ('conference_game','conference_competition','is_conference_game') if k in f and pd.notna(f[k])),None)
        data.append(dict(date=f['tip'].date().isoformat(),y=int(y>0),incumbent=p,constant_sigma=p,variance=adjusted(p,m),
                         training_n=n,multiplier=m,margin_probability_direction_agrees=(mu>=0)==(p>=.5),conference=None if cf is None else str(cf).lower() in ('true','1','1.0')))
    if not data:return dict(completed_schedule_games=len(games),historical_variance_training=len(train),matched_R4=0,excluded=dict(ex),training_by_cutoff={str(k):v[1] for k,v in cached.items()},promotion_eligible=False,reason='no eligible causal matched evaluation')
    competitive=[r for r in data if .5<=max(r['incumbent'],1-r['incumbent'])<=.8];conf=[r for r in competitive if r['conference'] is True]
    return dict(completed_schedule_games=len(games),historical_variance_training=len(train),matched_R4=len(data),excluded=dict(ex),
        training_n_min=min(r['training_n'] for r in data),training_n_max=max(r['training_n'] for r in data),
        all=report(data),competitive=report(competitive) if competitive else None,
        competitive_conference=report(conf) if conf else None,
        multiplier_range=[min(r['multiplier'] for r in data),max(r['multiplier'] for r in data)],
        margin_probability_direction_disagreement=sum(not r['margin_probability_direction_agrees'] for r in data),
        baseline_scale='frozen R4 probit latent; at multiplier=1 exact frozen p',historical_training_scale_not_transferred=True,
        no_availability_features=True,promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('receipts','out'):p.add_argument('--'+k,required=True)
    for k in ('schedule','boxes','players'):p.add_argument('--'+k,action='append',required=True)
    a=p.parse_args();r=run(a.receipts,a.schedule,a.boxes,a.players);Path(a.out).write_text(json.dumps(r,indent=2));print('CBB_CENTERED_VARIANCE',json.dumps(r,sort_keys=True))
