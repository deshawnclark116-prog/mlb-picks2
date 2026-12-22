"""Best-effort live shadow dispatcher. Bootstrap is scheduled, individual job
execution is event-time driven. Optional capped pregame market metadata only.
"""
import argparse,hashlib,json,os,subprocess,tempfile,time,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
import pandas as pd
from cbb_tipoff_capture import schedule_jobs,certify,append_receipt,utc,ACCEPT_MINUTES
from cbb_game_engine_v0 import boolean
from cbb_checkpoint_scope import retrieve_membership,count_di_games,metadata
from cbb_pregame_odds import fetch_batch,quote_for
UTC=timezone.utc
SOURCES={'mbb_schedule':'espn_mens_college_basketball_schedules','team_box':'espn_mens_college_basketball_team_boxscores','player_box':'espn_mens_college_basketball_player_boxscores'}
def now():return datetime.now(UTC)
def event_rows(frame):
    req={'game_id','game_date_time','home_id','away_id','status_type_completed','status_type_state'}
    if not req.issubset(frame.columns):raise ValueError('incomplete schedule schema: '+str(req-set(frame.columns)))
    out=[]
    for g in frame.to_dict('records'):
        if any(pd.isna(g[k]) for k in ('game_id','game_date_time','home_id','away_id','status_type_state')):continue
        if boolean(g['status_type_completed']) or str(g['status_type_state']).lower()!='pre':continue
        # Exclude postponed, cancelled, TBD and any non-scheduled pregame state.
        name=str(g.get('status_type_name','')).upper()
        if name not in ('STATUS_SCHEDULED','SCHEDULED'):continue
        if any(str(g.get(k,'')).strip().lower() in ('','nan','none','tbd','tba','unknown') for k in ('home_display_name','away_display_name')):continue
        out.append(dict(game_id=str(g['game_id']),tip_utc=utc(g['game_date_time']).isoformat(),status='scheduled',home_team_id=str(g['home_id']),away_team_id=str(g['away_id'])))
    return out
def fetch(folder,stem,season):
    p=folder/f'{stem}_{season}.parquet';tmp=p.with_suffix('.tmp')
    subprocess.run(['curl','-fsSL','--retry','1','--max-time','60',f'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/{SOURCES[stem]}/{p.name}','-o',str(tmp)],check=True)
    if not tmp.stat().st_size:raise ValueError('empty provider file')
    tmp.replace(p)
    return dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),retrieved_utc=now().isoformat())
def pending(events,t,receipts,attempted):
    return [j for j in schedule_jobs(events,t) if j['status']!='missed' and not (receipts/(j['key']+'.json')).is_file() and j['key'] not in attempted]
def checkpoint(state):
    subprocess.run(['git','-C',str(state),'add','cbb_checkpoints'],check=True)
    diff=subprocess.run(['git','-C',str(state),'diff','--cached','--quiet']).returncode
    if diff==0:return
    if diff!=1:raise RuntimeError('git diff failed')
    subprocess.run(['git','-C',str(state),'commit','-m','Append live CBB shadow checkpoint receipts'],check=True)
    subprocess.run(['git','-C',str(state),'push','origin','HEAD:refs/heads/cbb-checkpoint-state'],check=True)
def run(args):
    state=Path(args.state).resolve();receipts=state/'cbb_checkpoints'/'receipts';receipts.mkdir(parents=True,exist_ok=True)
    members=None;membership_meta=None
    inputs={};attempted=set();started=now();end=started+timedelta(minutes=args.duration_min);folder=Path(args.data);folder.mkdir(parents=True,exist_ok=True)
    def f(stem,season):inputs[f'{stem}_{season}.parquet']=fetch(folder,stem,season)
    def schedule():
        f('mbb_schedule',2027)
        return event_rows(pd.read_parquet(folder/'mbb_schedule_2027.parquet'))
    def emit(kind,**kw):print(json.dumps(dict(event=kind,time_utc=now().isoformat(),**kw)),flush=True)
    while now()<end:
        try:
            ev=schedule();jobs=pending(ev,now(),receipts,attempted)
            upcoming=[j for j in jobs if utc(j['start_utc'])<=end]
            if not upcoming:emit('NO_PENDING_JOBS_IN_WINDOW',scheduled_games=len(ev));break
            if membership_meta is None:
                try:members,membership_meta=retrieve_membership(folder,2027)
                except Exception as e:
                    membership_meta=dict(status='crosswalk_unavailable',season=2027,error=type(e).__name__)
                    emit('MEMBERSHIP_UNAVAILABLE',error=type(e).__name__)
            # Cache immutable previous-season inputs before the first due window.
            if not all(f'{s}_2026.parquet' in inputs for s in SOURCES):
                for y in range(2023,2027):
                    for s in SOURCES:f(s,y)
                continue
            due=[j for j in upcoming if j['status']=='due']
            if not due:
                time.sleep(min(45,max(1,(min(utc(j['start_utc']) for j in upcoming)-now()).total_seconds())));continue
            # Fresh current season inputs all start AFTER due start. Earliest
            # current retrieval time is the conservative timestamp of the set.
            f('team_box',2027);f('player_box',2027);ev=schedule()
            retrieved=min(utc(inputs[f'{s}_2027.parquet']['retrieved_utc']) for s in SOURCES)
            jobs=pending(ev,now(),receipts,attempted);due=[j for j in jobs if j['status']=='due' and utc(j['start_utc'])<=retrieved]
            if not due:continue
            odds_due=[j for j in due if members is not None and j['home_team_id'] in members and j['away_team_id'] in members]
            odds_batch,odds_reason=fetch_batch(state,odds_due,emit)
            cmd=['python','cbb_game_engine_v0.py','--days','2','--out',str(folder/'forecast.json')]
            for y in range(2023,2028):
                for src,flag in [('mbb_schedule','--schedule'),('team_box','--team-box'),('player_box','--player-box')]:cmd.extend([flag,str(folder/f'{src}_{y}.parquet')])
            subprocess.run(cmd,check=True,timeout=240)
            generated=now();doc=json.loads((folder/'forecast.json').read_text())
            if doc['primary_model']!='CBB_HYBRID_V1':raise ValueError('wrong champion')
            preds={str(p['game_id']):p for p in doc['game_predictions']}
            try:counts,scope_cut=count_di_games(pd.read_parquet(folder/'mbb_schedule_2027.parquet'),pd.read_parquet(folder/'team_box_2027.parquet'),members,generated)
            except Exception as e:
                counts,scope_cut=None,None;emit('SCOPE_COUNTS_UNAVAILABLE',error=type(e).__name__)
            shadow_parents=[]
            for j in due:
                attempted.add(j['key'])
                capture_at=utc(j['cutoff_utc'])-timedelta(minutes=ACCEPT_MINUTES)
                if now()<capture_at:time.sleep(max(0,(capture_at-now()).total_seconds()))
                try:
                    p=preds[j['game_id']]
                    p=dict(p,checkpoint_scope=metadata(j,members,membership_meta,counts,scope_cut),checkpoint_source_provenance=dict(files=inputs.copy(),model_start_utc=doc['generated_utc'],model_code_sha=os.getenv('GITHUB_SHA'),input_timestamps_are_retrieval_not_publication=True))
                    quote=quote_for(j,p,*odds_batch) if odds_batch and p['checkpoint_scope'].get('di_graph_training_edge_eligible') is True else None
                    reason=('scope_ineligible' if p['checkpoint_scope'].get('di_graph_training_edge_eligible') is not True else 'exact_fresh_market_match' if quote else 'no_exact_fresh_market_match' if odds_batch else odds_reason)
                    row=certify(j,dict(forecast=p,model_generated_utc=generated.isoformat(),input_retrieved_utc=retrieved.isoformat(),quote=quote,odds_capture_reason=reason),now())
                    status=append_receipt(receipts,row);emit('RECEIPT',key=j['key'],status=status,odds_status=row['odds_status'])
                    if status=='created' and p['checkpoint_scope'].get('di_graph_training_edge_eligible') is True:
                        shadow_parents.append(str(receipts/(j['key']+'.json')))
                except (KeyError,ValueError) as e:emit('REJECTED',key=j['key'],error=str(e))
            # Original receipt is certified and pushed BEFORE optional research work.
            if not args.no_push:checkpoint(state)
            if shadow_parents and getattr(args,'shadow_script',None):
                try:
                    cmd=[sys.executable,str(Path(args.shadow_script).resolve()),'--data',str(folder.resolve()),'--out',str(state/'cbb_checkpoints'/'shadow_receipts'),'--research-sha',args.shadow_research_sha,'--parents',*shadow_parents]
                    subprocess.run(cmd,check=True,timeout=125)
                except Exception as e:
                    emit('SHADOW_CAPTURE_FAILED',error=str(e)[:400])
                # Persist any valid separate shadow receipts, even if a later target failed.
                if not args.no_push:checkpoint(state)
        except Exception as e:
            emit('DISPATCH_ERROR',error=str(e)[:400]);raise
    emit('WORKER_FINISHED',attempted=len(attempted))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',required=True);p.add_argument('--data',required=True);p.add_argument('--duration-min',type=int,default=62);p.add_argument('--no-push',action='store_true');p.add_argument('--shadow-script');p.add_argument('--shadow-research-sha');a=p.parse_args()
    if bool(a.shadow_script)!=bool(a.shadow_research_sha):p.error('both frozen shadow arguments required')
    run(a)

