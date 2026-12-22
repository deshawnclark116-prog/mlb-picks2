"""Research-only producer-side receipt adapter. Call after the exact batch is
closed, from the producer or already-running supervisor, NOT a postgame cron.
No rebuilding source metadata. A model-timing proof is NOT an odds certificate.
"""
from datetime import datetime,timezone,timedelta
import re,json,argparse
from pathlib import Path
try:
    from .nfl_v3_receipt import parse_observer,write_receipt,dt,valid_sha
except ImportError:
    from nfl_v3_receipt import parse_observer,write_receipt,dt,valid_sha

HORIZONS={'T24':1440,'T90':90,'T30':30,'T10':10}
def cutoff_for(kickoff,horizon):
    k=dt(kickoff)
    if k is None or horizon not in HORIZONS:raise ValueError('invalid kickoff/horizon')
    return (k-timedelta(minutes=HORIZONS[horizon])).astimezone(timezone.utc).isoformat()

def serving_meta(raw,game,kickoff,cutoff,runid,horizon,archive_sha):
    # Do not use legacy parser's hard-coded NE/KC team filter.
    meta=dict(model_name='serving',game_id=game,kickoff=kickoff,cutoff=cutoff,
              horizon_bucket=horizon,run_id=runid,archive_commit_sha=archive_sha,
              model_commit_sha=None,generated_at=None,feature_asof=None,sources=[],observer_flags=[])
    try:
        y,w,away,home=game.split('_')
        doc=json.loads(raw)
        meta.update(generated_at=doc.get('generated_at_utc'),model_commit_sha=doc.get('model_commit_sha'),
                    feature_asof=doc.get('feature_asof'),sources=doc.get('sources') or [])
        scheduled=[g for g in doc.get('scheduled_games',[]) if g.get('away_team')==away and g.get('home_team')==home and dt(g.get('kickoff_utc'))==dt(kickoff)]
        if len(scheduled)!=1:meta['observer_flags'].append('SCHEDULE_MISMATCH');return meta,[]
        rows=[r for r in doc.get('picks',[]) if {r.get('team'),r.get('opponent')}=={away,home} and dt(r.get('kickoff_utc'))==dt(kickoff)]
        return meta,rows
    except (TypeError,ValueError,KeyError,AttributeError):meta['observer_flags'].append('SOURCE_PARSE_FAILED');return meta,[]

def capture(root,raw,model,game,kickoff,horizon,runid,archive_sha=None,*,_test_clock=None):
    if not re.fullmatch(r'20\d{2}_\d{1,2}_[A-Z0-9]+_[A-Z0-9]+',game):raise ValueError('expected official game id')
    cutoff=cutoff_for(kickoff,horizon)
    if model=='serving':meta,rows=serving_meta(raw,game,kickoff,cutoff,runid,horizon,archive_sha)
    elif model=='v2_joint':
        meta,rows=parse_observer(raw,model,game,kickoff,cutoff,runid,horizon,archive_sha)
        if len({r.get('id') for r in rows})!=len(rows) or any(not r.get('id') for r in rows):meta['observer_flags'].append('FORECAST_ID_DUPLICATE_OR_MISSING')
        # Check every row, not just a batch header. Model-asof retrieval is not
        # equivalent to externally verified publication or quote timestamps.
        gen=dt(meta.get('generated_at'));cut=dt(cutoff)
        if any(not dt(r.get('input_snapshots',{}).get('retrieval_ts')) or not gen or dt(r['input_snapshots']['retrieval_ts'])>gen or dt(r['input_snapshots']['retrieval_ts'])>cut or r.get('input_snapshots',{}).get('time_travel') is not False or r.get('horizon')!=horizon or dt(r.get('cutoff'))!=cut for r in rows):
            meta['observer_flags'].append('ROW_CHRONOLOGY_OR_HORIZON_INVALID')
    else:raise ValueError('unknown model stream; do not confuse frozen V2 comparator with joint batch')
    now=_test_clock or datetime.now(timezone.utc)
    gen=dt(meta.get('generated_at'));asof=dt(meta.get('feature_asof'));cut=dt(cutoff)
    meta['producer_capture_timely']=bool(rows and gen and asof and asof<=gen<=now<=cut and not meta['observer_flags'] and valid_sha(meta.get('model_commit_sha')))
    meta['capture_origin']='producer_local_batch_bytes'
    # Existing receipt gates still require actual two-way odds, verified
    # starter, prop status and published source timestamps. No synthetic fill.
    return write_receipt(root,meta,rows,raw,now=now)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('root','source','model','game','kickoff','horizon','run-id'):p.add_argument('--'+f,required=True)
    p.add_argument('--archive-sha')
    a=p.parse_args()
    print(capture(a.root,Path(a.source).read_bytes(),a.model,a.game,a.kickoff,a.horizon,a.run_id,a.archive_sha))
