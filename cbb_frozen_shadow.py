"""Frozen Phase 0 CBB shadow sidecar. Separate immutable receipts, no serving changes.
Reads only the exact source files of already certified champion receipts.
"""
import argparse,hashlib,json,math,os,subprocess,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import ndtr,ndtri
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_opponent_graph_v0 import Graph,RETENTION
from cbb_graph_hygiene import YEARS,SIGMA
from cbb_graph_frozen_prior import freeze_priors,prior_predictions,net_only
from cbb_graph_recency_factorial import replay
from cbb_crossover_ab import dt
import cbb_crossover_cd as cd
import cbb_cell_c_isolation as iso
ROOT=Path(__file__).resolve().parent
FROZEN_SD={'R2':11.783833412166556,'R4':11.780769184225964,'R4_net':11.78033090297267}
UTC=timezone.utc
def now():return datetime.now(UTC)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(j):return hashlib.sha256(json.dumps(j,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def parent_ok(j):
    raw=dict(j);h=raw.pop('receipt_sha256')
    if digest(raw)!=h:raise ValueError('parent checksum mismatch')
    job=j['job'];f=j['forecast'];s=f.get('checkpoint_scope')
    if not s or not s['di_graph_training_edge_eligible']:raise ValueError('not a provider-listed D-I pair')
    t,cap,cut,gen,inp,start=[dt(x) for x in (job['tip_utc'],j['first_seen_utc'],job['cutoff_utc'],j['model_generated_utc'],j['input_retrieved_utc'],job['start_utc'])]
    if not start<=inp<=gen<=cap<=cut<t or cut-cap>timedelta(minutes=5):raise ValueError('parent timing')
    if f['model_version']!='CBB_HYBRID_V1':raise ValueError('parent model')
    if any(str(job[k])!=str(f[k]) for k in ('game_id','home_team_id','away_team_id')) or dt(f['tip_utc'])!=t:raise ValueError('parent identity')
    return j
def parent_query(j):
    f=j['forecast'];return dict(id=str(f['game_id']),home_id=str(f['home_team_id']),away_id=str(f['away_team_id']),neutral=bool(f['neutral_site']),sd=float(f['estimated_margin_sd']),first_seen=j['first_seen_utc'])
def certify_shadow(j,models,generated,captured,research_sha):
    parent_ok(j);cut=dt(j['job']['cutoff_utc']);parent_time=dt(j['first_seen_utc'])
    if not parent_time<=generated<=captured<=cut or cut-captured>timedelta(minutes=5):raise ValueError('shadow missed strict cutoff')
    if generated.date()!=parent_time.date():raise ValueError('UTC day changed since parent cutoff')
    if set(models)!= {'R2','R4','R4_net','G_raw_Elo50'}:raise ValueError('incomplete shadow models')
    for c,m in models.items():
        if not math.isfinite(m['home_margin']) or not 0<=m['p_home_win']<=1:raise ValueError('invalid probability')
    f=j['forecast']
    row=dict(schema='cbb_frozen_graph_shadow_v1',research_only=True,primary_challenger='R4',secondary=['R2','R4_net','G_raw_Elo50'],research_commit_sha=research_sha,job=j['job'],parent_receipt_sha256=j['receipt_sha256'],parent_first_seen_utc=j['first_seen_utc'],input_retrieved_utc=j['input_retrieved_utc'],model_generated_utc=generated.isoformat(),first_seen_utc=captured.isoformat(),scope=f['checkpoint_scope'],source_provenance=f['checkpoint_source_provenance'],models={'Original_Hybrid_V1':dict(home_margin=float(f['projected_home_margin']),p_home_win=float(f['p_home_win']))}|models,odds_status=j['odds_status'],quote=j['quote'],eligible_for_market_evaluation=j['eligible_for_market_evaluation'],training_cutoff_utc_date_exclusive=(parent_time.date()-timedelta(days=1)).isoformat())
    row['receipt_sha256']=digest(row);return row
def append(root,row):
    # Exclusive atomic link, never modify an existing certified receipt.
    import tempfile
    root.mkdir(parents=True,exist_ok=True);p=root/(row['job']['key']+'.json')
    fd,tmp=tempfile.mkstemp(dir=root,prefix='.pending_')
    try:
        with os.fdopen(fd,'w') as f:json.dump(row,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
        try:os.link(tmp,p);return 'created'
        except FileExistsError:
            old=json.loads(p.read_text());h=old.pop('receipt_sha256')
            if digest(old)!=h or old['job']['key']!=row['job']['key']:raise ValueError('invalid existing shadow receipt')
            return 'unchanged'
    finally:os.unlink(tmp)
def compute(folder,parents):
    frozen=json.loads((ROOT/'CBB_PHASE0_RECENCY_FACTORIAL_20261222.json').read_text())
    manifest=iso.read_manifest(ROOT/'cbb_isolation_manifest.json')
    for c,sd in FROZEN_SD.items():assert frozen['config'][c]['sd26']==sd
    # Archived prior seasons cannot silently drift; current data MUST match
    # the corresponding champion receipt's source hash byte for byte.
    for f,h in manifest['previous_data_hashes'].items():
        if not f.endswith('2027.parquet') and sha(folder/f)!=h:raise ValueError('prior historical input changed: '+f)
    cache={}
    for j in parents:
        parent_ok(j)
        for f,info in j['forecast']['checkpoint_source_provenance']['files'].items():
            if f not in cache:cache[f]=sha(folder/f)
            if info['sha256']!=cache[f]:raise ValueError('source snapshot mismatch: '+f)
    members={}
    for s in YEARS:
        f=folder/f'mbb_team_crosswalk_{s}.parquet'
        if not f.exists():
            tmp=f.with_suffix('.tmp')
            subprocess.run(['curl','-fsSL','--retry','1','--max-time','20',f'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/mbb_crosswalk/{f.name}','-o',str(tmp)],check=True);tmp.replace(f)
        expected=frozen['membership'][str(s)]['sha256'] if s<2027 else parents[0]['forecast']['checkpoint_scope']['membership_source']['sha256']
        if sha(f)!=expected:raise ValueError('membership mismatch '+str(s))
        d=pd.read_parquet(f);assert set(d.season.dropna().astype(int))=={s}
        ids=d.espn_team_id.dropna().astype(int).astype(str);assert len(ids)==len(set(ids))
        members[s]=set(ids)
    q=[parent_query(j) for j in parents]
    if len({r['id'] for r in q})!=len(q):raise ValueError('duplicate target game in batch')
    for r in q:assert r['home_id'] in members[2027] and r['away_id'] in members[2027]
    sch=read_data([folder/f'mbb_schedule_{s}.parquet' for s in YEARS])
    box=read_data([folder/f'team_box_{s}.parquet' for s in YEARS])
    pl=read_data([folder/f'player_box_{s}.parquet' for s in YEARS])
    completed,_=build_rows(sch,box,pl,asof=min(dt(j['model_generated_utc']) for j in parents))
    bm,pm=box_data(box,pl);by={s:[g for g in completed if int(g['season'])==s] for s in YEARS}
    clean={s:[g for g in by[s] if g['home_team_id'] in members[s] and g['away_team_id'] in members[s]] for s in YEARS}
    if any(g['game_id'] in {r['id'] for r in q} for g in completed):raise ValueError('completed target present')
    teams=sorted({t for g in completed for t in (g['home_team_id'],g['away_team_id'])}|{r[k] for r in q for k in ('home_id','away_id')})
    gs={s:Graph(teams,clean[s],bm,'raw') for s in YEARS}
    priors,_=freeze_priors(gs,members,teams);p=priors[2027]['graph']
    out={r['id']:{} for r in q}
    for c,mode in [('R2','uniform'),('R4','normalized'),('R4_net','normalized')]:
        vals,_,_=replay(gs[2027],net_only(p) if c=='R4_net' else p,q,'huber',mode)
        for id,m in vals.items():out[id][c]=dict(home_margin=float(m),p_home_win=float(ndtr(m/FROZEN_SD[c])),residual_sd=FROZEN_SD[c])
    allg={s:Graph(teams,by[s],bm,'raw') for s in YEARS};p=np.zeros(2*len(teams))
    for s in range(2023,2027):p=RETENTION*allg[s].fit(.5,p)
    raw=prior_predictions(allg[2027],p,q,0.,.5)
    for r,x,ep in cd.replay_features(completed,bm,pm,q):
        h=0 if r['neutral'] else iso.HCA
        elo=ndtr((iso.as_margin(ep,r['sd'])+h)/r['sd'])
        prob=.5*(ndtr(raw[r['id']]/SIGMA)+elo)
        out[r['id']]['G_raw_Elo50']=dict(home_margin=float(SIGMA*ndtri(np.clip(prob,1e-8,1-1e-8))),p_home_win=float(prob))
    return out
def main(a):
    folder=Path(a.data);parents=[]
    for f in a.parents:
        j=json.loads(Path(f).read_text())
        try:parent_ok(j)
        except ValueError as e:print('SHADOW_SKIP',j['job']['key'],str(e),flush=True);continue
        if now()>=dt(j['job']['cutoff_utc']):print('SHADOW_SKIP',j['job']['key'],'expired',flush=True);continue
        parents.append(j)
    if not parents:return
    out=compute(folder,parents);generated=now()
    for j in parents:
        try:
            row=certify_shadow(j,out[str(j['job']['game_id'])],generated,now(),a.research_sha)
            print('SHADOW_RECEIPT',j['job']['key'],append(Path(a.out),row),flush=True)
        except ValueError as e:print('SHADOW_REJECTED',j['job']['key'],str(e),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--parents',required=True,nargs='+');p.add_argument('--out',required=True);p.add_argument('--research-sha',required=True);main(p.parse_args())
