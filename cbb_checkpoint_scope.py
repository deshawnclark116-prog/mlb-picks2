"""Optional capture metadata only; never changes forecasts or existing receipts."""
import hashlib,subprocess
from collections import Counter
from datetime import datetime,timedelta,timezone
from pathlib import Path
import pandas as pd
from cbb_game_engine_v0 import box_data,boolean,num
from cbb_tipoff_capture import utc

def read_membership(path,season):
    d=pd.read_parquet(path)
    if not {'season','espn_team_id'}.issubset(d.columns) or set(d.season.dropna().astype(int))!={season}:raise ValueError('crosswalk season/schema mismatch')
    ids=d.espn_team_id.dropna().astype(int).astype(str)
    if not 335<=len(set(ids))<=375 or len(set(ids))!=len(ids):raise ValueError('invalid or duplicate D-I crosswalk')
    return set(ids)

def retrieve_membership(folder,season):
    path=Path(folder)/f'mbb_team_crosswalk_{season}.parquet'
    tmp=path.with_suffix('.tmp')
    url=f'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/mbb_crosswalk/{path.name}'
    subprocess.run(['curl','-fsSL','--retry','1','--max-time','20',url,'-o',str(tmp)],check=True)
    tmp.replace(path);members=read_membership(path,season)
    return members,dict(provider='SportsDataverse season-specific D-I crosswalk',season=season,retrieved_utc=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='provider_crosswalk_available')

def count_di_games(schedule,boxes,members,asof):
    if members is None:return None,None
    cut=utc(asof).date()-timedelta(days=1)
    bmap,_=box_data(boxes);counts=Counter();seen=set()
    req={'game_id','game_date_time','home_id','away_id','status_type_completed','home_score','away_score'}
    if not req.issubset(schedule.columns):return None,cut.isoformat()
    for r in schedule.to_dict('records'):
        gid=str(r['game_id']);h,a=str(r['home_id']),str(r['away_id'])
        if gid in seen or h==a or h not in members or a not in members or not boolean(r['status_type_completed']):continue
        try:
            if utc(r['game_date_time']).date()>=cut:continue
        except (ValueError,TypeError):continue
        hb,ab=bmap.get((gid,h)),bmap.get((gid,a))
        if not hb or not ab:continue
        hs,asc=num(r['home_score']),num(r['away_score'])
        if hs is None or asc is None or abs(hs-hb['score'])>.01 or abs(asc-ab['score'])>.01:continue
        seen.add(gid);counts[h]+=1;counts[a]+=1
    return counts,cut.isoformat()

def metadata(job,members,provenance,counts,cut):
    ids=[str(job['home_team_id']),str(job['away_team_id'])]
    listed=[None,None] if members is None else [x in members for x in ids]
    n=[None,None] if counts is None else [int(counts.get(x,0)) for x in ids]
    return dict(schema='cbb_checkpoint_scope_v1',membership_source=provenance,
        home_di_provider_listed=listed[0],away_di_provider_listed=listed[1],
        di_graph_training_edge_eligible=None if members is None else all(listed),
        home_prior_di_di_verified_boxscore_games=n[0],away_prior_di_di_verified_boxscore_games=n[1],
        sparse_team_under_four_di_games=None if counts is None else min(n)<4,
        history_cutoff_utc_date_exclusive=cut,history_rule='prior completed D-I-listed versus D-I-listed games with reconciled boxscores, conservative day embargo',
        exhibition_status='unverified',exhibition_not_inferred_from_membership=True,
        metadata_only_no_serving_exclusion_applied=True)
