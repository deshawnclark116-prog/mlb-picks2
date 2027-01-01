"""Causal historic CFB team-margin research. No current lineup/portal inference.
Source snapshots are retrospective; no production comparator or promotion."""
import argparse,collections,datetime as dt,json,math,hashlib
from pathlib import Path
import pandas as pd,numpy as np,pyarrow.parquet as pq
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def truth(v):return str(v).lower() in ('true','1','1.0')
def key(v):
    try:return str(int(v))
    except (ValueError,TypeError,OverflowError):return str(v)
def read_selected(path,required,optional=()):
    names=pq.ParquetFile(path).schema_arrow.names
    missing=set(required)-set(names)
    if missing:raise ValueError(f'{path} missing {missing}; available {names}')
    return pd.read_parquet(path,columns=list(required)+[v for v in optional if v in names])
def metric(rs):
    if not rs:return None
    days=np.array([r[0] for r in rs]);y=np.array([r[1] for r in rs]);a=np.array([r[2] for r in rs]);out={};losses={}
    for k in rs[0][3]:
        m=np.array([r[3][k] for r in rs]);p=np.clip([r[4][k] for r in rs],1e-6,1-1e-6)
        los=-y*np.log(p)-(1-y)*np.log1p(-p);losses[k]=los
        out[k]=dict(ll=float(los.mean()),brier=float(np.mean((p-y)**2)),margin_MAE=float(np.mean(abs(m-a))))
    u=sorted(set(days));ci={}
    if len(u)>=5:
        b=np.random.default_rng(29).integers(len(u),size=(2000,len(u)))
        for k in losses:
            if k=='margin_baseline':continue
            v=losses[k]-losses['margin_baseline'];z=np.array([[v[days==d].sum(),sum(days==d)] for d in u]);r=z[b].sum(1)
            ci[k]=np.quantile(r[:,0]/r[:,1],[.025,.975]).tolist()
    return dict(n=len(rs),dates=len(u),scores=out,paired_ll_delta_date_ci=ci)
def summarize(p):
    p=p[p['pass_flag']|p['rush_flag']]
    if len(p)<20:return None
    pa=p[p.pass_flag];ru=p[p.rush_flag]
    if len(pa)<3 or len(ru)<3:return None
    r=[p.EPA.mean(),pa.EPA.mean(),ru.EPA.mean(),p.success_n.mean(),(pa.yards_gained>=20).mean(),(ru.yards_gained>=10).mean()]
    if not np.isfinite(r).all():return None
    return np.asarray(r)
def run(schedules,plays):
    sch=pd.concat([pd.read_parquet(x) for x in schedules],ignore_index=True)
    sch['gid']=sch.game_id.map(key);sch['kick']=pd.to_datetime(sch.start_date,utc=True,errors='coerce')
    sch=sch.drop_duplicates('gid',keep='last');games={}
    for r in sch.to_dict('records'):
        if not truth(r.get('completed')) or not truth(r.get('fbs_game')) or pd.isna(r['kick']):continue
        try:y=float(r['home_points'])-float(r['away_points'])
        except (ValueError,TypeError):continue
        if not math.isfinite(y) or y==0:continue
        games[r['gid']]=r
    ex=collections.Counter();contexts={}
    for file in plays:
        p=read_selected(file,('game_id','pos_team','def_pos_team','pos_team_score','def_pos_team_score','period','EPA','yards_gained','pass','rush','success'),('home','away','pos_team_id','def_pos_team_id','scoring_opp','id_drive'))
        p['gid']=p.game_id.map(key);p=p[p.gid.isin(games)].copy()
        for k in ('pos_team_score','def_pos_team_score','period','EPA','yards_gained'):p[k]=pd.to_numeric(p[k],errors='coerce')
        p['pass_flag']=p['pass'].map(truth);p['rush_flag']=p['rush'].map(truth);p['success_n']=p['success'].map(truth).astype(float)
        p=p.dropna(subset=['EPA','yards_gained','period','pos_team_score','def_pos_team_score'])
        p=p[p.period.between(1,4)]
        p['competitive']=(p.pos_team_score-p.def_pos_team_score).abs()<=np.select([p.period<=2,p.period==3],[28,21],default=16)
        for gid,g in p.groupby('gid',sort=False):
            s=games[gid];h,a=key(s['home_id']),key(s['away_id'])
            if 'pos_team_id' in g.columns:
                ids=g.pos_team_id.map(key)
                if not set((h,a)).issubset(set(ids)):
                    ex['pbp_team_id_mismatch']+=1;continue
                sides=[g[ids==h],g[ids==a]]
            else:
                home,away=str(s['home_team']),str(s['away_team'])
                if 'home' in g and 'away' in g:
                    hh,aa=g.home.dropna().unique(),g.away.dropna().unique()
                    if len(hh)==len(aa)==1:home,away=str(hh[0]),str(aa[0])
                sides=[g[g.pos_team.astype(str)==home],g[g.pos_team.astype(str)==away]]
            allv=[summarize(x) for x in sides];comp=[summarize(x[x.competitive]) for x in sides]
            if any(v is None for v in allv+comp):ex['insufficient_valid_plays']+=1;continue
            contexts[gid]=(np.r_[allv[0],allv[1]],np.r_[allv[1],allv[0]],np.r_[comp[0],comp[1]],np.r_[comp[1],comp[0]])
    hist=collections.defaultdict(list);adjusted=collections.defaultdict(list);global_hist=[];rating=collections.defaultdict(float);ready=[];idx=0;rows=[];adj_count=0;adj_fallback=0
    def prior_from(source,t,cut):
        rr=[v for v in source[t] if 0<=(cut-v[0]).days<=450][-14:]
        if len(rr)<4:return None
        w=np.exp(-np.array([(cut-v[0]).days for v in rr])/150)
        return [np.average([v[j] for v in rr],axis=0,weights=w) for j in (1,2)]
    for gid,g in sorted(games.items(),key=lambda kv:kv[1]['kick']):
        d=g['kick'].date();cut=d-dt.timedelta(days=2);h,a=key(g['home_id']),key(g['away_id']);neutral=truth(g.get('neutral_site'))
        season=int(g['season']);target=float(g['home_points'])-float(g['away_points'])
        while idx<len(ready) and ready[idx][0]<=cut:
            dd,ss,hh,aa,yy,neu,ctx=ready[idx];idx+=1
            # Margin ratings carry between seasons with a fixed regression prior.
            rh,ra=rating[hh],rating[aa];err=np.clip(yy-(rh-ra+(0 if neu else 3)),-35,35)
            rating[hh]+=0.09*err;rating[aa]-=0.09*err
            if ctx is not None:
                # Opponent context and league center must themselves predate
                # the underlying historical game, not merely the target game.
                past_cut=dd-dt.timedelta(days=2)
                hp,ap=prior_from(hist,hh,past_cut),prior_from(hist,aa,past_cut)
                eligible=[v for gd,v in global_hist if gd<=past_cut][-500:]
                if hp is not None and ap is not None and len(eligible)>=100:
                    center=np.mean(eligible,axis=0)
                    # Center is estimated only on earlier competitive plays.
                    # Apply fixed 50% shrinkage to historical opponent strength.
                    def adj(v,op):
                        return np.r_[v[:6]-.5*(op[6:]-center[:6]),v[6:]-.5*(op[:6]-center[6:])]
                    ah,ab=adj(ctx[2],ap[1]),adj(ctx[3],hp[1]);adj_count+=1
                else:
                    ah,ab=ctx[2],ctx[3];adj_fallback+=1
                adjusted[hh].append((dd,ah,ah));adjusted[aa].append((dd,ab,ab))
                global_hist.extend([(dd,ctx[2]),(dd,ctx[3])])
                hist[hh].append((dd,ctx[0],ctx[2]));hist[aa].append((dd,ctx[1],ctx[3]))
        ph,pa=prior_from(hist,h,cut),prior_from(hist,a,cut)
        ah,aa=prior_from(adjusted,h,cut),prior_from(adjusted,a,cut)
        base=[rating[h]-rating[a],float(neutral)]
        if ph is not None and pa is not None:
            # Every vector contains prior offense and defense rates; current game
            # EPA is never a feature. Same keys for all ablations.
            ff=[base+list(ph[i][:6]-pa[i][:6])+list(pa[i][6:]-ph[i][6:]) for i in (0,1)]
            adj=base+list(ah[1][:6]-aa[1][:6])+list(aa[1][6:]-ah[1][6:]) if ah is not None and aa is not None else ff[1]
            rows.append((d,gid,base,ff[0],ff[1],target,neutral,str(g.get('season_type','')).lower() in ('postseason','3','3.0'),season,adj))
        ready.append((d,season,h,a,target,neutral,contexts.get(gid)))
    byweek=collections.defaultdict(list)
    for r in rows:
        if r[8]==2026:byweek[r[0]-dt.timedelta(days=r[0].weekday())].append(r)
    out=[];folds={}
    for w,rr in sorted(byweek.items()):
        tr=[x for x in rows if x[0]<=w-dt.timedelta(days=2)]
        if len(tr)<400:continue
        fits={}
        for k,j in [('margin_baseline',2),('all_epa',3),('competitive_epa',4),('opponent_adjusted_competitive_epa',9)]:
            fit=make_pipeline(StandardScaler(),Ridge(alpha=150)).fit([r[j] for r in tr],[r[5] for r in tr])
            sd=max(6.,float(np.std(np.array([r[5] for r in tr])-fit.predict([r[j] for r in tr]))))
            fits[k]=(fit.predict([r[j] for r in rr]),sd)
        folds[w.isoformat()]=dict(train=len(tr),eval=len(rr))
        for i,r in enumerate(rr):
            m={k:float(v[0][i]) for k,v in fits.items()};p={k:float(ndtr(m[k]/v[1])) for k,v in fits.items()}
            out.append((r[0].isoformat(),int(r[5]>0),r[5],m,p,r[6],r[7]))
    if not out:raise ValueError('no matched eval rows')
    comp=[r for r in out if max(r[4]['margin_baseline'],1-r[4]['margin_baseline'])<=.8]
    return dict(schedule_final_fbs_games=len(games),matched_pbp_games=len(contexts),features=len(rows),folds=folds,exclusions=dict(ex),
        all=metric(out),competitive=metric(comp),neutral_competitive=metric([r for r in comp if r[5]]),
        postseason=metric([r for r in out if r[6]]),opponent_adjustment_historical_games=adj_count,opponent_adjustment_fallback_games=adj_fallback,opponent_adjustment='historical-game 48-hour embargo, fixed 50% shrinkage toward prior-only league average',no_verified_portal_or_optouts=True,source='sportsdataverse cfbfastR',
        research_only=True,promotion_eligible=False,market='team win and margin; not existing CFB player props',scoring_drive_feature_not_implemented=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--schedule',action='append',required=True);ap.add_argument('--pbp',action='append',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    r=run(a.schedule,a.pbp);Path(a.out).write_text(json.dumps(r,indent=2));print('CFB_EPA_MARGIN',json.dumps(r,sort_keys=True))
