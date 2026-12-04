"""Role-separated NFL forecasting experiment. Retrospective research only.
Candidates derived from prior appearances, not current-game opportunity or outcome.
"""
import argparse, collections as C, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nfl_lineup_lab'))
from lineup_evidence import load_depth,before,kickoff,normalize_roles,qb_expected

ALIAS={'LAR':'LA','STL':'LA','SD':'LAC','OAK':'LV','WSH':'WAS','JAC':'JAX'}
POS={'QB':'QB','RB':'RB','FB':'RB','WR':'WR','TE':'TE'}
MARKETS={'rushing_yards':('carries',('QB','RB','WR','TE')),
 'receiving_yards':('targets',('RB','WR','TE')),
 'receptions':('targets',('RB','WR','TE')),
 'passing_yards':('attempts',('QB',))}
FLOOR={'carries':1,'targets':1,'attempts':5}
FIELDS=['carries','targets','attempts','rushing_yards','receiving_yards','receptions','passing_yards']
def tm(x):return ALIAS.get(str(x),str(x))
def finite(x):
    try:return math.isfinite(float(x))
    except (ValueError,TypeError):return False
def mean(xs):return float(np.mean(xs)) if xs else np.nan
def median(xs):return float(np.median(xs)) if xs else np.nan
def metric(a,k):return float(a[k]) if finite(a.get(k)) else np.nan
def model():
    return HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=110,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
def stats(rows):
    return {'n':len(rows),'mae':float(np.mean([abs(x[0]-x[1]) for x in rows])),'bias':float(np.mean([x[0]-x[1] for x in rows]))} if rows else {'n':0}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--incumbent',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    root=Path(a.root);years=range(2022,2027)
    raw={};coverage=C.Counter()
    for y in years:
        d=pd.read_csv(root/f'player_{y}.csv',low_memory=False,dtype={'player_id':str})
        if 'team' not in d:d['team']=d.recent_team
        d=d[d.season_type.eq('REG')].copy()
        d['team']=d.team.map(tm);d['pos']=d.position.map(POS)
        for k in FIELDS:
            if k not in d:raise ValueError(f'missing {k}')
            d[k]=pd.to_numeric(d[k],errors='coerce')
        if 'player_display_name' not in d:d['player_display_name']=d.get('player_name','')
        d=d[d.player_id.notna()&d.pos.notna()&d.team.ne('nan')]
        dup=d.duplicated(['season','week','team','player_id'],keep=False);coverage['duplicate_raw_rows']+=int(dup.sum());d=d[~dup]
        for (s,w,t),z in d.groupby(['season','week','team']):
            raw[(int(s),int(w),t)]={p['player_id']:p for p in z.to_dict('records')}
    schedule=pd.read_csv(root/'games.csv',low_memory=False)
    schedule=schedule[schedule.season.isin(years)&schedule.game_type.eq('REG')].sort_values(['season','week','gameday','game_id'])
    caller_data=pd.read_csv(root/'callers.csv',low_memory=False)
    required={'season','team','start_week','end_week','offensive_play_caller','verification_status','source_url','source_date'}
    if not required.issubset(caller_data.columns):raise ValueError('caller reference schema mismatch')
    caller_map=C.defaultdict(list)
    for row in caller_data.to_dict('records'):
        if str(row['verification_status']).lower()!='verified' or pd.isna(row['offensive_play_caller']) or pd.isna(row['source_url']):continue
        for w in range(int(row['start_week']),int(row['end_week'])+1):
            caller_map[(int(row['season']),w,tm(row['team']))].append(row)
    def caller(s,w,t):
        z=caller_map[(s,w,t)]
        if len(z)!=1:return None
        return str(z[0]['offensive_play_caller']).strip().casefold()
    needed={'home_coach','away_coach'}
    if not needed.issubset(schedule.columns):raise ValueError('Missing coach columns '+str(needed-set(schedule.columns)))
    def coach(g,t,home):
        v=g.get('home_coach' if t==home else 'away_coach')
        return str(v).strip().casefold() if pd.notna(v) and str(v).strip() else None
    coach_hist=C.defaultdict(list);team_style=C.defaultdict(list);tenure=C.defaultdict(list)
    coach_role=C.defaultdict(list);team_role=C.defaultdict(list);player_coach=C.defaultdict(list)
    last_coach={};coach_audit=C.Counter()
    caller_hist=C.defaultdict(list);caller_tenure=C.defaultdict(list);caller_role=C.defaultdict(list);player_caller=C.defaultdict(list);last_caller={}
    def style(actual,k):
        totals=[sum(metric(v,f) for v in actual.values() if finite(v.get(f))) for f in ['carries','targets','attempts']]
        total=sum(metric(v,k) for v in actual.values() if finite(v.get(k)))
        out=totals+[totals[0]/max(1,totals[0]+totals[2])]
        for pos in ['QB','RB','WR','TE']:
            u=sorted([max(0,metric(v,k)) for v in actual.values() if v['pos']==pos and finite(v.get(k))],reverse=True)
            n=sum(u)
            out.extend([n/max(1,total),u[0]/max(1,n) if u else 0,sum(x*x for x in u)/max(1,n*n),sum(x>0 for x in u)])
        return np.asarray(out,float)
    def profile(rows,n=8,d=20):
        z=rows[-n:]
        if not z:return [np.nan]*d+[0]
        return list(np.mean(z,axis=0))+[len(z)]
    def roleprofile(rows,n=8):
        return profile(rows,n,3)
    # Policy is a conditional action distribution, not unconditional team volume.
    # States: score bucket x down/distance bucket x red-zone indicator.
    K=24; A=5
    # Actions: designed/other rush, short target, intermediate target, deep target, other dropback.
    policy_games={};policy_audit=C.Counter()
    cols={'game_id','season_type','posteam','defteam','score_differential','down','ydstogo','yardline_100','rush_attempt','pass_attempt','qb_dropback','qb_scramble','qb_kneel','qb_spike','rusher_player_id','receiver_player_id','air_yards','shotgun','no_huddle'}
    for year in years:
        if year>2025:continue
        d=pd.read_csv(root/f'pbp_{year}.csv.gz',usecols=lambda x:x in cols,low_memory=False,dtype={'rusher_player_id':str,'receiver_player_id':str})
        if cols-set(d.columns):raise ValueError('PBP missing '+str(cols-set(d.columns)))
        d=d[d.season_type.eq('REG')&d.posteam.notna()&d.defteam.notna()].copy()
        d['posteam']=d.posteam.map(tm);d['defteam']=d.defteam.map(tm)
        for c in cols-{'game_id','season_type','posteam','defteam','rusher_player_id','receiver_player_id'}:d[c]=pd.to_numeric(d[c],errors='coerce')
        d=d[d.down.isin([1,2,3,4])&d.ydstogo.notna()&d.yardline_100.notna()&d.score_differential.notna()&d.qb_kneel.fillna(0).ne(1)&d.qb_spike.fillna(0).ne(1)]
        drop=d.qb_dropback.eq(1)|d.pass_attempt.eq(1)|d.qb_scramble.eq(1)
        d=d[drop|d.rush_attempt.eq(1)].copy()
        drop=d.qb_dropback.eq(1)|d.pass_attempt.eq(1)|d.qb_scramble.eq(1)
        score=np.where(d.score_differential<-7,0,np.where(d.score_differential>7,2,1))
        situation=np.where(d.down<=2,np.where(d.ydstogo<=3,0,1),np.where(d.ydstogo<=3,2,3))
        d['state']=score*8+situation*2+(d.yardline_100<=20).astype(int)
        target=drop&d.receiver_player_id.notna()&d.air_yards.notna()
        d['action']=np.where(~drop,0,np.where(target,np.where(d.air_yards<5,1,np.where(d.air_yards<15,2,3)),4))
        d['pid']=np.where(d.action.eq(0),d.rusher_player_id,d.receiver_player_id)
        for (gid,t),z in d.groupby(['game_id','posteam']):
            n=np.zeros((K,A));np.add.at(n,(z.state,z.action),1)
            by={}
            for pid,q in z[z.pid.notna()].groupby('pid'):
                v=np.zeros((K,A));np.add.at(v,(q.state,q.action),1);by[str(pid)]=v
            policy_games[(str(gid),t)]=(n,by)
        policy_audit[str(year)]=len(d)
    team_policy=C.defaultdict(list);opp_policy=C.defaultdict(list);caller_policy=C.defaultdict(list);individual_policy=C.defaultdict(list);caller_individual=C.defaultdict(list)
    league_policy=np.zeros((K,A))
    def recent_sum(hist,n=8):
        return np.sum(hist[-n:],axis=0) if hist else np.zeros((K,A))
    def prior_prob():
        return (league_policy+1)/(league_policy.sum(axis=1,keepdims=True)+A)
    def decision_profile(h):
        n=recent_sum(h);prob=(n+20*prior_prob())/(n.sum(axis=1,keepdims=True)+20)
        return list(prob.flatten())+[len(h),float(n.sum())]
    def share_profile(h,market):
        if not h:return [np.nan]*A+[0,0]
        n=recent_sum([x[0] for x in h]);den=recent_sum([x[1] for x in h])
        # Global action-specific role share, then context-specific shrinkage.
        share=(n.sum(axis=0)+.5)/(den.sum(axis=0)+2)
        cond=(n+10*share)/(den+10)
        return list(share)+[len(h),float(n.sum())]
    def structural(t,o,pc,pid,m):
        own=team_policy[t];opp=opp_policy[o];ch=caller_policy[pc]
        n=recent_sum(own);dn=recent_sum(opp);cn=recent_sum(ch)
        lp=prior_prob()
        tp=(n+20*lp)/(n.sum(axis=1,keepdims=True)+20)
        dp=(dn+20*lp)/(dn.sum(axis=1,keepdims=True)+20)
        cp=(cn+40*tp)/(cn.sum(axis=1,keepdims=True)+40)
        # Fixed pooled context frequency forecast. Compare policy identities using identical volume.
        env=.5*(n.sum(axis=1)/max(1,len(own[-8:]))+dn.sum(axis=1)/max(1,len(opp[-8:])))
        h=individual_policy[(t,pid)]
        pn=recent_sum([x[0] for x in h]);pdn=recent_sum([x[1] for x in h])
        share=(pn.sum(axis=0)+.5)/(pdn.sum(axis=0)+2)
        sp=(pn+10*share)/(pdn+10)
        aa=[0] if m=='rushing_yards' else [1,2,3]
        a=float(np.sum((env[:,None]*.5*(tp+dp)*sp)[:,aa]))
        b=float(np.sum((env[:,None]*.5*(cp+dp)*sp)[:,aa]))
        return [a,b,len(h),float(env.sum())]
    identities=pd.read_csv(root/'players.csv',dtype=str,low_memory=False)
    ids=identities[['gsis_id','pfr_id']].dropna().drop_duplicates()
    ids=ids[~ids.duplicated('pfr_id',keep=False)&~ids.duplicated('gsis_id',keep=False)]
    idmap=dict(zip(ids.pfr_id,ids.gsis_id))
    snap_index=C.defaultdict(list);snap_exact={}
    for year in years:
        q=pd.read_csv(root/f'snaps_{year}.csv',low_memory=False,dtype={'pfr_player_id':str})
        q=q[q.game_type.eq('REG')].copy()
        q['pid']=q.pfr_player_id.map(idmap);q['team']=q.team.map(tm)
        q=q[q.pid.notna()]
        for c in ['offense_snaps','offense_pct']:q[c]=pd.to_numeric(q[c],errors='coerce')
        q=q[~q.duplicated(['season','week','team','pid'],keep=False)]
        for v in q.to_dict('records'):
            if not(finite(v['offense_snaps']) and finite(v['offense_pct'])):continue
            k=(int(v['season']),int(v['week']),v['team'],v['pid'])
            snap_exact[k]=v;snap_index[(v['team'],v['pid'])].append(v)
    for vv in snap_index.values():vv.sort(key=lambda x:(x['season'],x['week']))
    coverage['unique_snap_identities']=len(idmap);coverage['matched_snap_rows']=len(snap_exact)
    def past_snaps(t,pid,s,w):
        return [v for v in snap_index[(t,pid)] if (v['season'],v['week'])<(s,w)]
    def snap_features(t,pid,s,w,oppkey,h,candidates):
        old=past_snaps(t,pid,s,w); sf=[]
        if not old:return None
        for n in [1,2,4,8]:
            z=old[-n:]
            for k in ['offense_snaps','offense_pct']:
                sf.extend([mean([v[k] for v in z]),median([v[k] for v in z])])
            joined=[(v,snap_exact.get((v['season'],v['week'],t,pid))) for v in h[-n:]]
            joined=[(v,q) for v,q in joined if q is not None and q['offense_snaps']>0 and finite(v.get(oppkey))]
            sf.extend([sum(v[oppkey] for v,q in joined)/max(1,sum(q['offense_snaps'] for v,q in joined)),len(joined)])
        last=old[-1]
        sf.extend([float(last['season']==s),w-last['week'] if last['season']==s else np.nan,len(old)])
        peers=[]
        for q,r,hist,op in candidates:
            if q==pid or r['pos']!=h[-1]['pos']:continue
            zz=past_snaps(t,q,s,w)
            if zz:peers.append(mean([v['offense_pct'] for v in zz[-3:]]))
        sf.extend([len(peers),sum(peers),max(peers) if peers else 0])
        return sf
    depth=load_depth([root/'depth_2025.csv.gz',root/'depth_2026.csv.gz'])
    hist=C.defaultdict(list);latest={};team_hist=C.defaultdict(list);def_hist=C.defaultdict(list);rows=C.defaultdict(list)
    for (s,w),batch in schedule.groupby(['season','week'],sort=True):
        s,w=int(s),int(w);pending=[]
        for g in batch.to_dict('records'):
            if not(finite(g.get('home_score')) and finite(g.get('away_score'))):continue
            home,away=tm(g['home_team']),tm(g['away_team'])
            for t,o in [(home,away),(away,home)]:
                actual=raw.get((s,w,t))
                if not actual:coverage['missing_team_boxes']+=1;continue
                cid=coach(g,t,home);ocid=coach(g,o,home)
                pc=caller(s,w,t);opc=caller(s,w,o)
                caller_change=pc is not None and t in last_caller and last_caller[t]!=pc
                coach_audit[f'caller_covered_{s}']+=int(pc is not None)
                coach_audit[f'caller_distinct_from_hc_{s}']+=int(pc is not None and pc!=cid)
                coach_audit[f'caller_change_{s}']+=int(caller_change)
                coach_audit['team_games']+=1;coach_audit['coach_present']+=int(cid is not None)
                change=cid is not None and t in last_coach and last_coach[t]!=cid
                coach_audit['coach_change_games']+=int(change)
                role_updates=[]
                pending.append((t,o,actual,cid,pc,role_updates,str(g['game_id'])))
                ko=kickoff(g); snap=before(depth,t,ko-pd.Timedelta(minutes=90)) if ko is not None and s>=2025 else None
                roles=normalize_roles(snap); qb,_=qb_expected(snap)
                opponent_snap=before(depth,o,ko-pd.Timedelta(minutes=90)) if ko is not None and s>=2025 else None
                opponent_roles=normalize_roles(opponent_snap)
                for m,(oppkey,poses) in MARKETS.items():
                    if m not in ('rushing_yards','receiving_yards'):continue
                    candidates=[]
                    for pid,last in latest.items():
                        if last['team']!=t or last['pos'] not in poses:continue
                        if not ((last['season']==s and 0<w-last['week']<=3) or (last['season']==s-1 and w<=3 and last['week']>=14)):continue
                        h=[p for p in hist[pid] if p['team']==t]
                        if len(h)<2:continue
                        opportunities=[metric(p,oppkey) for p in h[-3:]]
                        if not all(finite(x) for x in opportunities):continue
                        op=mean(opportunities)
                        if op<FLOOR[oppkey]:continue
                        candidates.append((pid,last,h,op))
                    candidates.sort(key=lambda x:(-x[3],x[0]))
                    posrank=C.Counter()
                    for rank,(pid,last,h,op) in enumerate(candidates,1):
                        pos=last['pos'];posrank[pos]+=1;pr=min(posrank[pos],4)
                        coverage[m+'_eligible']+=1
                        y=metric(actual.get(pid,{}),m)
                        if not finite(y):coverage[m+'_unresolved']+=1
                        actual_op=metric(actual.get(pid,{}),oppkey)
                        total=sum(metric(v,oppkey) for v in actual.values() if finite(v.get(oppkey)))
                        # Only prior history; distinct market exposure and within-team competition.
                        feat=[float(t==home),rank,op,len(h),*[float(last['pos']==p) for p in ('QB','RB','WR','TE')]]
                        for n in [2,3,6,12]:
                            z=h[-n:]
                            for k in FIELDS:
                                v=[metric(p,k) for p in z if finite(p.get(k))]
                                feat.extend([mean(v),median(v)])
                            valid=[p for p in z if finite(p.get(oppkey)) and finite(p.get(m))]
                            exposure=sum(metric(p,oppkey) for p in valid)
                            feat.extend([sum(metric(p,m) for p in valid)/(exposure+1),exposure/max(1,len(valid)),mean([float(metric(p,oppkey)==0) for p in valid])])
                        for pool in [team_hist[(t,oppkey)],def_hist[(o,m,last['pos'])]]:
                            for n in [3,8]:feat.extend([mean(pool[-n:]),median(pool[-n:])])
                        denom=sum(x[3] for x in candidates)
                        feat.extend([op/max(denom,1),denom,rank/max(1,len(candidates))])
                        vals=[metric(p,m) for p in h[-3:] if finite(p.get(m))]
                        if not vals:continue
                        tf=[float(t==home)]
                        for pool in [team_hist[(t,'carries')],team_hist[(t,'targets')],team_hist[(t,'attempts')],team_hist[(o,'carries')],team_hist[(o,'targets')],team_hist[(o,'attempts')],def_hist[(o,oppkey,'ALL')]]:
                            for n in [3,8]:tf.extend([mean(pool[-n:]),median(pool[-n:])])
                        info=roles.get(pid,{}); pos=last['pos']; pos_candidates=[x for x in candidates if x[1]['pos']==pos]
                        ranks=[roles.get(x[0],{}).get('rank',np.nan) for x in pos_candidates]
                        qh=[v for v in hist[qb] if finite(v.get('attempts'))] if qb else []
                        qb_prev=[(mean([metric(z,'attempts') for z in hist[k][-3:] if finite(z.get('attempts'))]),k) for k,v in latest.items() if v['team']==t and v['pos']=='QB' and hist[k]]
                        qb_prev=[x for x in qb_prev if finite(x[0])]
                        dx=[info.get('rank',np.nan),float(pid in roles),float(qb is not None),float(qb==max(qb_prev)[1]) if qb and qb_prev else np.nan,mean([metric(z,'attempts') for z in qh[-3:]]),sum(float(finite(v) and v==1) for v in ranks),sum(float(x[0] in roles) for x in candidates),float(pid==qb),len(opponent_roles)]
                        sf=snap_features(t,pid,s,w,oppkey,h,candidates)
                        acsnap=snap_exact.get((s,w,t,pid),{})
                        past=[v for v in h[-8:] if finite(v.get(m)) and finite(v.get(oppkey))]
                        yy=np.array([metric(v,m) for v in past]);ee=np.array([metric(v,oppkey) for v in past])
                        ww=np.exp(np.linspace(-1.4,0,len(past)))
                        rate=float((ww@yy)/(max(1.,ww@ee)))
                        # Exposure-normalized baseline, with shrinkage toward a stable position prior.
                        position_rate=4.2 if m=='rushing_yards' else 7.0
                        denom_rate=float(ww@ee)
                        rate=(denom_rate*rate+12*position_rate)/(denom_rate+12)
                        anchor=float(.5*median(vals)+.5*op*rate)
                        scale=float(10+max(0.,anchor))
                        # Matched team-history control; role bins are defined by PRIOR usage, not outcome rank.
                        role_key=(m,pos,pr)
                        team_extra=profile(team_style[(t,m)])+profile(team_style[(t,m)],3)+profile(team_style[(o,m)])+roleprofile(team_role[(t,*role_key)])
                        coach_extra=profile(coach_hist[(cid,m)])+profile(coach_hist[(cid,m)],3)+profile(tenure[(t,cid,m)])+profile(coach_hist[(ocid,m)])+roleprofile(coach_role[(cid,*role_key)])+roleprofile(player_coach[(pid,cid,m)])+[float(change),float(cid is not None),float(last_coach.get(t)==cid),pr]
                        # All updates delayed until the entire week is forecast.
                        if finite(y) and finite(actual_op) and total>0:
                            role_updates.append((m,pos,pr,pid,np.array([actual_op,actual_op/total,y])))
                        caller_extra=profile(caller_hist[(pc,m)])+profile(caller_hist[(pc,m)],3)+profile(caller_tenure[(t,pc,m)])+profile(caller_hist[(opc,m)])+roleprofile(caller_role[(pc,*role_key)])+roleprofile(player_caller[(pid,pc,m)])+[float(caller_change),float(pc is not None),float(last_caller.get(t)==pc),pr]
                        pfeatures=decision_profile(team_policy[t])+decision_profile(opp_policy[o])+share_profile(individual_policy[(t,pid)],m)
                        cfeatures=decision_profile(caller_policy[pc])+share_profile(caller_individual[(pc,pid)],m)
                        struct=structural(t,o,pc,pid,m)
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'coach_present':cid is not None,'caller_present':pc is not None,'caller_change':caller_change,'caller_distinct':pc is not None and pc!=cid,'caller_extra':caller_extra,'policy_team':pfeatures,'policy_caller':cfeatures,'policy_struct_team':[struct[0],struct[2],struct[3]],'policy_struct_caller':[struct[1]],'coach_change':change,'team_extra':team_extra,'coach_extra':coach_extra,'snap_features':sf,'actual_snaps':metric(acsnap,'offense_snaps'),'anchor':anchor,'scale':scale,'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
        # Freeze all histories throughout week.
        for t,o,actual,cid,pc,role_updates,gid in pending:
            entry=policy_games.get((gid,t))
            if entry is not None:
                n,by=entry;team_policy[t].append(n);opp_policy[o].append(n);league_policy+=n
                if pc is not None:caller_policy[pc].append(n)
                for pid in actual:
                    if metric(snap_exact.get((s,w,t,pid),{}),'offense_snaps')>0:
                        v=by.get(pid,np.zeros((K,A)));individual_policy[(t,pid)].append((v,n))
                        if pc is not None:caller_individual[(pc,pid)].append((v,n))
            for m,k in [('rushing_yards','carries'),('receiving_yards','targets')]:
                v=style(actual,k);team_style[(t,m)].append(v)
                if cid is not None:coach_hist[(cid,m)].append(v);tenure[(t,cid,m)].append(v)
                if pc is not None:caller_hist[(pc,m)].append(v);caller_tenure[(t,pc,m)].append(v)
            for m,pos,pr,pid,v in role_updates:
                team_role[(t,m,pos,pr)].append(v)
                if cid is not None:coach_role[(cid,m,pos,pr)].append(v);player_coach[(pid,cid,m)].append(v)
                if pc is not None:caller_role[(pc,m,pos,pr)].append(v);player_caller[(pid,pc,m)].append(v)
            if cid is not None:last_coach[t]=cid
            if pc is not None:last_caller[t]=pc
            for k in ['carries','targets','attempts']:
                total=sum(metric(p,k) for p in actual.values() if finite(p.get(k)))
                team_hist[(t,k)].append(total)
                def_hist[(o,k,'ALL')].append(total)
            for m,(k,poses) in MARKETS.items():
                for pos in poses:
                    def_hist[(o,m,pos)].append(sum(metric(p,m) for p in actual.values() if p['pos']==pos and finite(p.get(m))))
            for pid,p in actual.items():
                p=dict(p);p['season']=s;p['week']=w;hist[pid].append(p);latest[pid]=p
    out={'schema':'NFL_CONDITIONAL_DECISION_POLICY_V1','production_effect':'NONE','coverage':dict(coverage),'coach_audit':dict(coach_audit),'markets':{},'play_audit':dict(policy_audit),'source':{'repo':'mklim6/nfl-coaching-decision-lab','commit':'c8fee1762e7c354b6bfa133ceb55f0ac849ce5b5','path':'data/reference/offensive_play_caller_tenures.csv','license':'MIT repository; third-party evidence links retained in upstream'},'limitations':['Retrospective curated caller assignments, not independently verified as-of publication','Source ends 2025; no imputed 2026 caller identities','Verified nonoverlapping week-level tenure records only','Prior-week statistics only; no current-game results used for features','2025 consulted evaluation, not new prospective holdout','No production head-to-head on 2025 because original timestamped grade unavailable','PBP actions omit kneels/spikes and classify scrambles as dropbacks; structural opportunities are not official counts','Policy histograms conditioned on score, down/distance and red zone; fixed prior-only shrinkage','No reduced targets or betting claims']}
    def count():
        return HistGradientBoostingRegressor(loss='poisson',max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    for m,rs in rows.items():
        valid=lambda p:p['snap_features'] is not None and p['coach_present'] and p['caller_present'] and finite(p['actual']) and finite(p['actual_op']) and p['actual_op']>=0
        tr=[p for p in rs if p['season']<=2024 and valid(p)];te=[p for p in rs if p['season']==2025 and valid(p)]
        if len(tr)<500 or len(te)<200:raise ValueError('insufficient covered cohorts')
        def mat(rr,fields):return np.array([sum([p[f] for f in fields],[]) for p in rr])
        core=['features','snap_features','team_extra'];Y=np.array([p['actual'] for p in tr]);Z=np.array([p['actual'] for p in te]);E=np.array([p['actual_op'] for p in tr]);F=np.array([p['actual_op'] for p in te])
        yard={};op={}
        for k,ff in [('team',core),('aggregate_caller',core+['caller_extra']),('conditional_team',core+['policy_team','policy_struct_team']),('conditional_caller',core+['policy_team','policy_struct_team','policy_struct_caller','policy_caller','caller_extra'])]:
            X=mat(tr,ff);T=mat(te,ff);yard[k]=model().fit(X,Y).predict(T);op[k]=count().fit(X,E).predict(T)
        def score(p,y):
            e=p-y
            return {'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e)),'within10':float(np.mean(abs(e)<=10)),'error40plus':float(np.mean(abs(e)>=40))}
        def report(ii):
            ii=np.array(ii,dtype=int)
            if not len(ii):return {'n':0}
            return {'n':len(ii),'yardage':{k:score(v[ii],Z[ii]) for k,v in yard.items()},'opportunity_mae':{k:float(np.mean(abs(v[ii]-F[ii]))) for k,v in op.items()}}
        result={'train':len(tr),'test':len(te),'all':report(range(len(te))),'caller_not_head_coach':report([i for i,p in enumerate(te) if p['caller_distinct']]),'caller_change':report([i for i,p in enumerate(te) if p['caller_change']]),'high_usage':report([i for i,p in enumerate(te) if p['op']>=(8 if m=='rushing_yards' else 5)])}
        out['markets'][m]=result
        print('CALLER_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
