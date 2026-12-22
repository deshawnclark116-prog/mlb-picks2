"""Research-sidecar fixture and optional provider-data parity test. NEVER live."""
import argparse,json,tempfile
from datetime import timedelta
from pathlib import Path
import pandas as pd
import cbb_frozen_shadow as s
import cbb_crossover_cd as cd
from cbb_crossover_ab import dt

def parent(folder=None):
    r=next(x for x in cd.load_archive() if x['id']=='401919033')
    cap=dt(r['first_seen']);tip=dt(r['tip']);cut=cap+timedelta(minutes=3)
    files={} if folder is None else {f.name:{'sha256':s.sha(f)} for f in folder.glob('*.parquet') if 'crosswalk' not in f.name}
    member_hash='a'*64 if folder is None else s.sha(folder/'mbb_team_crosswalk_2027.parquet')
    j=dict(schema='TEST_ONLY',job=dict(key='TEST_ONLY',game_id=r['id'],home_team_id=r['home_id'],away_team_id=r['away_id'],tip_utc=tip.isoformat(),cutoff_utc=cut.isoformat(),start_utc=(cap-timedelta(minutes=5)).isoformat()),first_seen_utc=cap.isoformat(),model_generated_utc=(cap-timedelta(seconds=20)).isoformat(),input_retrieved_utc=(cap-timedelta(minutes=1)).isoformat(),forecast=dict(model_version='CBB_HYBRID_V1',game_id=r['id'],home_team_id=r['home_id'],away_team_id=r['away_id'],tip_utc=tip.isoformat(),neutral_site=r['neutral'],estimated_margin_sd=r['sd'],projected_home_margin=r['A_margin'],p_home_win=r['A_prob'],checkpoint_scope=dict(di_graph_training_edge_eligible=True,membership_source=dict(sha256=member_hash)),checkpoint_source_provenance=dict(files=files)),odds_status='missing',quote=None,eligible_for_market_evaluation=False)
    j['receipt_sha256']=s.digest(j)
    return j

def main():
    p=argparse.ArgumentParser();p.add_argument('--data');a=p.parse_args()
    folder=Path(a.data) if a.data else None;j=parent(folder);cap=dt(j['first_seen_utc'])
    dummy={k:dict(home_margin=.1,p_home_win=.503) for k in ('R2','R4','R4_net','G_raw_Elo50')}
    row=s.certify_shadow(j,dummy,cap+timedelta(seconds=1),cap+timedelta(seconds=2),'TEST_ONLY')
    with tempfile.TemporaryDirectory() as d:
        assert s.append(Path(d),row)=='created'
        assert s.append(Path(d),row)=='unchanged'
    try:s.certify_shadow(j,dummy,cap+timedelta(minutes=4),cap+timedelta(minutes=4),'TEST_ONLY')
    except ValueError:pass
    else:raise AssertionError('late receipt certified')
    assert row['parent_receipt_sha256']==j['receipt_sha256'] and not row['eligible_for_market_evaluation']
    if folder:
        vals=s.compute(folder,[j])[j['job']['game_id']]
        expected={'R2':.5080631104204418,'R4':.4995099489185764,'R4_net':.49736213782895594,'G_raw_Elo50':.4634072360188553}
        for k,v in expected.items():assert abs(vals[k]['p_home_win']-v)<1e-8,(k,vals[k],v)
        print('PROVIDER_REPLAY_EXACT_PARITY',json.dumps(vals),flush=True)
    print('PASS: timing, exclusive append, parent integrity, no live receipt')
if __name__=='__main__':main()
