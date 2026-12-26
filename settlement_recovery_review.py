"""Reproduce cross-sport review from local, immutable shadow artifacts.

Input paths follow the prior recovery-artifact layout. Read only, stdout JSON.
No access to models, current outcomes, or production write credentials.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from settlement_quality_gate import accuracy_bounds, probability_metrics, paired_event_metrics, archived_quote_metrics, reliability_bins


def review(root, cfb_report=None):
    sha={}
    def load(path, jsonl=False):
        data=path.read_bytes()
        sha[str(path)]=hashlib.sha256(data).hexdigest()
        return [json.loads(x) for x in data.splitlines() if x.strip()] if jsonl else json.loads(data)
    hist=load(root/'nfl_history.json')['results']
    nfl=load(root/'nfl/nfl-recovery/grades.jsonl',True)
    nhl=load(root/'nhl/grade_events.jsonl',True)
    cbb=load(root/'cbb/cbb-shadow/grade_candidates.json')
    nba=load(root/'nba/candidate_events.json')
    soccer=load(root/'soccer/candidate_events.json')
    tennis=load(root/'tennis/report.json')
    def key(x):
        return tuple(x.get(k) for k in ('season','week','team','opponent','player_id','market','pick','line','model_source'))
    serving=[x for x in nfl if x['model_version'].startswith('SERVING_FIRST_SEEN')]
    a,b=Counter(key(x) for x in hist),Counter(key(x['original_prediction']) for x in serving)
    nfl_report={"history_rows":len(hist),"history_weeks":dict(Counter(str(x['week']) for x in hist)),
                "recovery_rows":len(nfl),"serving_rows":len(serving),"exact_serving_history_overlap":sum((a&b).values()),
                "recovery_status":dict(Counter(x['settlement_status'] for x in nfl)),
                "directional":{}}
    for model in ('classifier_fixed_line','v4_context'):
        rs=[x for x in serving if x['model_version'].endswith(model)]
        vs=[x for x in rs if x['settlement_status']=='VERIFIED_FINAL']
        pv=[x for x in rs if x['settlement_status']=='SINGLE_SOURCE_PROVISIONAL']
        wins=sum(x.get('direction_grade')=='win' for x in vs)
        losses=sum(x.get('direction_grade')=='loss' for x in vs)
        pushes=sum(x.get('direction_grade')=='push' for x in vs)
        if wins+losses+pushes!=len(vs):
            raise ValueError("directional rows missing disposition")
        pairs=[(x['original_prediction']['model_prob'],int(x['direction_grade']=='win')) for x in vs if x['direction_grade']!='push']
        nfl_report['directional'][model]={"verified_bounds":accuracy_bounds(wins,losses,len(rs)-len(vs),pushes),
          "provisional_outcomes":{label:sum(x.get('direction_grade')==label for x in pv) for label in ('win','loss','push')},
          "pending":len(rs)-len(vs)-len(pv),"metrics":probability_metrics(pairs),"reliability":reliability_bins(pairs)}
        if model=='v4_context':
            quotes=[(x['original_prediction']['fanduel_td_odds'],x['original_prediction']['model_prob'],int(x['direction_grade']=='win')) for x in vs if x['direction_grade'] not in ('push',None) and x['original_prediction'].get('fanduel_td_odds') is not None]
            nfl_report['directional'][model]['quote_diagnostics']=archived_quote_metrics(quotes)
    # Directional and count-projection rows never share an accuracy denominator.
    legacy=[x for x in nhl if x['model_version']=='LEGACY_PUBLISHED']
    verified=[x for x in legacy if x['settlement_status']=='VERIFIED_FINAL']
    nhl_report={"directional_bounds":accuracy_bounds(sum(x['direction_grade']=='hit' for x in verified),sum(x['direction_grade']=='miss' for x in verified),len(legacy)-len(verified)),
                "numeric_status":dict(Counter(x['settlement_status'] for x in nhl if x['model_version']!='LEGACY_PUBLISHED'))}
    families=defaultdict(list)
    for x in cbb:
        if x['status']=='SINGLE_SOURCE_PROVISIONAL':
            families[x['family']].append(x)
    names={'v4_fixed_nine':'graph_direct','v5_distinct_score_models':'component_half_blend','v6_independent_event_models':'independent_joint'}
    model_rows={family:[(x['game_id'],x['grades'][model]['p_home_win'],int(x['home_score']>x['away_score'])) for x in families[family]] for family,model in names.items()}
    paired=paired_event_metrics(model_rows)
    champ={r['game_id'] for r in families['champion']}
    paired['champion_recovery_rows']=len(families['champion'])
    paired['champion_unique_games']=len(champ)
    paired['champion_common_games']=len(champ.intersection(paired['common_events']))
    paired['verification']='SINGLE_SOURCE_PROVISIONAL; event identity shared, exact cutoff parity not established'
    paired['closing_odds_comparison']='NOT_COMPUTED: no verified closing quote inputs supplied'
    numeric=[x for x in nba if x['status']=='SINGLE_SOURCE_PROVISIONAL']
    meta={}
    for path in (root/'nba/raw').glob('*.json'):
        x=load(path)
        for t in x.get('boxscore',{}).get('players',[]):
            for g in t.get('statistics',[]):
                labels=g.get('labels',[])
                if 'MIN' not in labels:continue
                for a in g.get('athletes',[]):
                    if not a.get('stats'):continue
                    v=str(a['stats'][labels.index('MIN')])
                    try:
                        m=float(v) if ':' not in v else int(v.split(':')[0])+int(v.split(':')[1])/60
                    except ValueError:continue
                    meta[(path.stem,t['team']['id'],a['athlete']['id'])]=(m,a.get('starter'),a.get('didNotPlay'))
    def k(x):return (x['game_id'],x['team_id'],x['player_id'])
    ids={k(x) for x in numeric}
    nba_report={"status_counts":dict(Counter(x['status'] for x in nba)),
                "numeric_player_games":len(ids),"minutes_matched":sum(i in meta for i in ids),
                "numeric_dnp":sum(meta.get(i,(-1,None,None))[2] is True for i in ids),
                "numeric_zero_minutes":sum(meta.get(i,(-1,None,None))[0]==0 for i in ids),
                "points_by_minutes_role":{}}
    for label,fn in [('starter',lambda m:m[1] is True),('bench',lambda m:m[1] is False),('under15',lambda m:m[0]<15),('28plus',lambda m:m[0]>=28)]:
        rs=[x for x in numeric if x['market']=='points' and k(x) in meta and fn(meta[k(x)])]
        nba_report['points_by_minutes_role'][label]={"n":len(rs),"mae":mean(abs(x['actual_candidate']-x['original_projection']) for x in rs) if rs else None}
    s=[x for x in soccer if x['status']=='SINGLE_SOURCE_PROVISIONAL']
    soc={"status_counts":dict(Counter(x['status'] for x in soccer)),"models":{}}
    for model in ('model','incumbent'):
        g=[x['candidate_grades'][model] for x in s]
        soc['models'][model]={"wins":sum(x['hit'] for x in g),"losses":sum(not x['hit'] for x in g),"three_way_brier":mean(x['brier'] for x in g),"three_way_logloss":mean(x['logloss'] for x in g),"selected_outcome_calibration":reliability_bins([(x['p'],int(x['hit'])) for x in g])}
    soc['paired_outcomes']=dict(Counter(f"{r['candidate_grades']['model']['hit']}/{r['candidate_grades']['incumbent']['hit']}" for r in s))
    cfb=load(cfb_report) if cfb_report else None
    return {"shadow":True,"production_writes":False,"nfl":nfl_report,"nhl":nhl_report,"cbb":paired,
            "nba":nba_report,"soccer":soc,"tennis":tennis,"cfb_raw_diagnostic":cfb,
            "input_sha256":sha}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--audit-dir',type=Path,required=True)
    p.add_argument('--cfb-report',type=Path)
    args=p.parse_args()
    print(json.dumps(review(args.audit_dir,args.cfb_report),indent=2,allow_nan=False))
