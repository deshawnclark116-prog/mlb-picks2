"""Noncommercial same-source TennisMyLife research. No raw data publication.
Elo anchor operates on opposing serve logits so every arm has one coherent
moneyline / total games / set distribution. Fixed shrinkage, not eval fitting.
"""
import argparse,collections,datetime as dt,hashlib,json,math,re,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from tennis_serve_return_markov_research import Ratings,match_distribution

def win(dist):return sum(v for (a,b,_),v in dist.items() if a>b)
def anchor(a,b,p,bo,tb):
    la,lb=logit(a),logit(b)
    def distribution(s):
        return match_distribution(float(expit(la+s)),float(expit(lb-s)),bo,tb)
    shift=brentq(lambda s:win(distribution(s))-np.clip(p,1e-6,1-1e-6),-4,4,xtol=1e-5)
    return {name:distribution(v*shift) for name,v in [('point_markov',0.),('elo_anchor50',.5),('elo_anchor75',.75),('elo_anchor100',1.)]}

def latent_form(a,b,bo,tb,prior):
    # Symmetric point-rate residuals from earlier, out-of-time predictions.
    # Subtract approximate finite-point binomial variance before estimating
    # match-level latent form. Fixed prior shrinkage, not a tuned eval grid.
    if len(prior)<100:
        return None
    errors=np.array([r[0] for r in prior]);noise=np.array([r[1] for r in prior])
    errors=np.clip(errors,-1.5,1.5)
    one=np.r_[errors[:,0],errors[:,1]]
    mu=float(np.clip(one.sum()/(len(one)+400),-.15,.15))
    diag=float(np.mean((one-mu)**2)-np.mean(noise))
    cov=float(np.mean((errors[:,0]-mu)*(errors[:,1]-mu)))
    # Admit both common serve environment and differential player form.
    weight=len(prior)/(len(prior)+400)
    vals=np.clip(weight*np.array([diag+cov,diag-cov]),0,.16)
    center=np.array([logit(a)+mu,logit(b)+mu])
    def d(x):return match_distribution(*map(float,expit(x)),bo,tb)
    location=d(center)
    mixed=collections.defaultdict(float)
    for key,v in location.items():mixed[key]+=v/3.
    for direction,var in zip((np.array([1.,1.])/np.sqrt(2),np.array([1.,-1.])/np.sqrt(2)),vals):
        step=direction*np.sqrt(3*var)
        for sign in (-1,1):
            for key,v in d(center+sign*step).items():mixed[key]+=v/6.
    if not math.isclose(sum(mixed.values()),1.,abs_tol=1e-9):raise ValueError('latent distribution mass')
    return location,dict(mixed),dict(n=len(prior),location_logit=mu,common_variance=float(vals[0]),differential_variance=float(vals[1]))

def parse_score(score,bo):
    if not score:return None
    tokens=score.split()
    pairs=[]
    for v in tokens:
        m=re.fullmatch(r'(\d+)-(\d+)(?:\(\d+\))?',v)
        if not m:return None
        a,b=map(int,m.groups())
        if (max(a,b),min(a,b)) not in {(6,i) for i in range(5)}|{(7,5),(7,6)}:return None
        pairs.append((a,b))
    w=sum(a>b for a,b in pairs);l=len(pairs)-w
    if w!=bo//2+1 or l>=w:return None
    return w,l,sum(a+b for a,b in pairs),sum({a,b}=={6,7} for a,b in pairs)

def metrics(rs):
    y=np.array([r['y'] for r in rs]);out={};losses={}
    for k in rs[0]['arms']:
        ps=np.clip([r['arms'][k]['p'] for r in rs],1e-6,1-1e-6);loss=-y*np.log(ps)-(1-y)*np.log1p(-ps);losses[k]=loss
        got=dict(ll=float(loss.mean()),brier=float(np.mean((ps-y)**2)),auc=float(roc_auc_score(y,ps)))
        if k!='elo':
            got.update(total_games_CRPS=float(np.mean([r['arms'][k]['crps'] for r in rs])),
                total_games_MAE=float(np.mean([r['arms'][k]['total_error'] for r in rs])),
                exact_set_score_logloss=float(np.mean([r['arms'][k]['set_ll'] for r in rs])))
        out[k]=got
    dates=np.array([r['d'] for r in rs]);unique=sorted(set(dates));rng=np.random.default_rng(9);b=rng.integers(len(unique),size=(2000,len(unique)));ci={}
    for k in losses:
        if k=='elo':continue
        v=losses[k]-losses['elo'];a=np.array([[sum(v[dates==d]),sum(dates==d)] for d in unique]);q=a[b].sum(1)
        ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    derived_ci={}
    for k in ('point_location','point_form_mixture'):
        if k not in out:continue
        derived_ci[k]={}
        for metric in ('crps','set_ll'):
            v=np.array([r['arms'][k][metric]-r['arms']['point_markov'][metric] for r in rs])
            a=np.array([[sum(v[dates==d]),sum(dates==d)] for d in unique]);q=a[b].sum(1)
            derived_ci[k][metric]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    return dict(n=len(rs),dates=len(unique),scores=out,ll_delta_vs_elo_tournament_date_ci=ci,derived_delta_vs_point_markov_date_ci=derived_ci)

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(s)).casefold() if c.isalnum())
def utc(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(dt.timezone.utc)
def binary_metrics(rs):
    y=np.array([r['y'] for r in rs]);out={};loss={}
    for k in rs[0]['p']:
        p=np.clip([r['p'][k] for r in rs],1e-8,1-1e-8)
        loss[k]=-y*np.log(p)-(1-y)*np.log1p(-p)
        out[k]=dict(ll=float(loss[k].mean()),brier=float(np.mean((p-y)**2)))
    dates=np.array([r['day'] for r in rs]);u=sorted(set(dates));ci={}
    if len(u)>=5:
        ix=np.random.default_rng(17).integers(len(u),size=(2000,len(u)))
        for k in loss:
            if k=='V2':continue
            z=loss[k]-loss['V2'];a=np.array([[z[dates==d].sum(),sum(dates==d)] for d in u]);q=a[ix].sum(1)
            ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    markov_ci={}
    if len(u)>=5:
        for k in ('point_location','point_form_mixture'):
            if k not in loss:continue
            z=loss[k]-loss['point_markov'];a=np.array([[z[dates==d].sum(),sum(dates==d)] for d in u]);q=a[ix].sum(1)
            markov_ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    # Fixed probability bins, exact decomposition including within-bin residual.
    decomp={}
    for name in loss:
        p=np.clip([r['p'][name] for r in rs],1e-8,1-1e-8);base=float(y.mean())
        rel=res=0.;bins=[]
        for j in range(5):
            use=(np.minimum((p*5).astype(int),4)==j);n=int(use.sum())
            if not n:continue
            avg=float(p[use].mean());obs=float(y[use].mean())
            rel+=n/len(y)*(avg-obs)**2;res+=n/len(y)*(obs-base)**2
            bins.append(dict(bin=j,n=n,p=avg,y=obs))
        unc=base*(1-base);brier=float(np.mean((p-y)**2))
        decomp[name]=dict(reliability=rel,resolution=res,uncertainty=unc,within_bin_residual=brier-(rel-res+unc),bins=bins,auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None)
    # Honest time-forward incumbent calibration control with fixed ridge.
    # Tournament dates are coarse, so retain a 21-day embargo. Evaluate
    # all arms on identical later rows, never fit on the 140 evaluated outcomes.
    v2=np.clip([r['p']['V2'] for r in rs],1e-8,1-1e-8);x=logit(v2);cal=np.full(len(rs),np.nan)
    for day in u:
        cutoff=(dt.date.fromisoformat(day)-dt.timedelta(days=21)).isoformat()
        train=dates<=cutoff;test=dates==day
        if train.sum()<30 or min(y[train].sum(),sum(train)-y[train].sum())<8:continue
        model=LogisticRegression(C=.5,max_iter=1000).fit(x[train,None],y[train])
        cal[test]=model.predict_proba(x[test,None])[:,1]
    good=np.isfinite(cal);control={'n':int(good.sum()),'warmup':int((~good).sum()),'days':len(set(dates[good]))}
    if good.any():
        p=np.clip(cal[good],1e-8,1-1e-8);lc=-y[good]*np.log(p)-(1-y[good])*np.log1p(-p)
        control.update(V2_cal_ll=float(lc.mean()),V2_raw_ll=float(loss['V2'][good].mean()),point_markov_ll=float(loss['point_markov'][good].mean()),point_form_mixture_ll=float(loss['point_form_mixture'][good].mean()))
        dd=sorted(set(dates[good]))
        if len(dd)>=5:
            z=loss['point_form_mixture'][good]-lc;dg=dates[good];a=np.array([[sum(z[dg==day]),sum(dg==day)] for day in dd]);b=a[np.random.default_rng(42).integers(len(dd),size=(2000,len(dd)))].sum(1)
            control['form_delta_vs_cal_date_ci']=np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist()
    # Diagnostic only: inspect event polarity and format without changing
    # original model probabilities, cohorts, or any fitted parameters.
    def slice_metrics(rows):
        labels=np.array([r['y'] for r in rows]);metrics={}
        for name in rows[0]['p']:
            p=np.clip([r['p'][name] for r in rows],1e-8,1-1e-8)
            metrics[name]={'mean_p':float(p.mean()),'ll':float((-labels*np.log(p)-(1-labels)*np.log1p(-p)).mean()),'auc':float(roc_auc_score(labels,p)) if len(set(labels))>1 else None}
        auc=metrics['V2']['auc']
        return dict(n=len(rows),hit_rate=float(labels.mean()),scores=metrics,V2_complement_auc_diagnostic=(1-auc if auc is not None else None))
    by_side_format=collections.defaultdict(list)
    for r in rs:
        by_side_format[str(r['best_of'])+'_'+r['side']].append(r)
    orientation=dict(overall=slice_metrics(rs),by_format_and_side={k:slice_metrics(v) for k,v in by_side_format.items()},market_odds_available=False,complement_is_not_a_challenger=True)
    # AUC complement identity holds only on identical match-line observations.
    # The chosen-side samples are not a paired complement test.
    totals=[r for r in rs if r['side'] in ('OVER','UNDER')]
    if totals:
        keys=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in totals:keys[(r['match_id'],r['line'])][r['side']].append(r)
        overlap=[(a['OVER'][0],a['UNDER'][0]) for a in keys.values() if len(a['OVER'])==len(a['UNDER'])==1]
        n_both=sum(bool(x['OVER'] and x['UNDER']) for x in keys.values())
        normalized=[]
        for r in totals:
            normalized.append(dict(y=r['y'] if r['side']=='OVER' else 1-r['y'],p={k:v if r['side']=='OVER' else 1-v for k,v in r['p'].items()}))
        norm_metrics=slice_metrics(normalized)
        pair_error={k:max((abs(a['p'][k]+b['p'][k]-1) for a,b in overlap),default=None) for k in totals[0]['p']}
        orientation['same_match_line_overlap']=dict(n_total_rows=len(totals),n_unique_match_lines=len(keys),n_distinct_matches=len({r['match_id'] for r in totals}),
            over_match_lines=sum(bool(x['OVER']) for x in keys.values()),under_match_lines=sum(bool(x['UNDER']) for x in keys.values()),
            both_sides_match_lines=n_both,unique_one_each_pairs=len(overlap),duplicates_same_side=sum(max(0,len(z)-1) for x in keys.values() for z in x.values()),
            paired_outcome_complement_errors=sum(a['y']+b['y']!=1 for a,b in overlap),max_paired_probability_sum_error=pair_error,
            half_integer_lines_only=all(r['line']%1==.5 for r in totals),observed_material_pushes=0,
            selection_conditioned_all_rows_reoriented_to_over=norm_metrics)
    return dict(orientation_diagnostic=orientation,n=len(rs),dates=len(u),scores=out,paired_ll_delta_vs_V2_cluster_ci=ci,paired_ll_delta_vs_point_markov_cluster_ci=markov_ci,murphy=decomp,past_only_v2_calibration_control=control)
def run(db,v2_path=None):
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    rows=con.execute("""SELECT m.match_date,m.tour,m.surface,m.winner_id,m.loser_id,m.best_of,m.tourney_name,m.match_id,
      w.first_serve_won+w.second_serve_won,w.serve_points,l.first_serve_won+l.second_serve_won,l.serve_points,m.score,m.winner_name,m.loser_name
      FROM matches m JOIN player_matches w ON m.match_id=w.match_id AND w.is_winner=1
      JOIN player_matches l ON m.match_id=l.match_id AND l.is_winner=0
      WHERE m.is_incomplete=0 ORDER BY m.match_date,m.match_id""").fetchall()
    rows=[r for r in rows if r[3] and r[4] and r[2] and r[5] in (3,5) and r[9] and r[11] and r[8] is not None and r[10] is not None and 0<=r[8]<=r[9] and 0<=r[10]<=r[11]]
    v2_ex=collections.Counter();v2_rows=collections.defaultdict(list);v2_match=collections.defaultdict(list)
    if v2_path:
        rec=json.loads(Path(v2_path).read_text())
        lookup=collections.defaultdict(list)
        for r in rows:lookup[(r[1],tuple(sorted([norm(r[-2]),norm(r[-1])])) )].append(r)
        for g in rec['results']:
            if g['market'] not in ('total_games','set_betting'):continue
            try:cap=utc(g['logged_at']);tip=utc(g['provider_start_now']);oldtip=utc(g['scheduled_start_original'])
            except (KeyError,ValueError):v2_ex['timestamp']+=1;continue
            if cap>=min(tip,oldtip):v2_ex['post_start_receipt']+=1;continue
            candidates=[r for r in lookup[(g['tour'],tuple(sorted([norm(g['player1']),norm(g['player2'])])))] if 0<=(tip.date()-dt.date.fromisoformat(r[0])).days<=21]
            if len(candidates)!=1:v2_ex['no_unique_same_players_tournament_window']+=1;continue
            match=candidates[0]
            # The source date is tournament start, not match time. A receipt
            # can precede it, as long as the forecast's 21-day history cutoff
            # is at least two days before the actual archived capture.
            source_cutoff=dt.date.fromisoformat(match[0])-dt.timedelta(days=21)
            if source_cutoff>cap.date()-dt.timedelta(days=2):v2_ex['history_cutoff_after_receipt_embargo']+=1;continue
            if norm(g.get('surface',''))!=norm(match[2]):v2_ex['surface_mismatch']+=1;continue
            actual=parse_score(match[12],match[5])
            if actual is None or norm(g['winner'])!=norm(match[-2]) or float(g['actual_games'])!=actual[2]:
                v2_ex['outcome_disagreement']+=1;continue
            v2_match[match[7]].append(g)
    latest={t:max((r[0] for r in rows if r[1]==t),default=None) for t in ('atp','wta')};state=Ratings()
    past_form=collections.defaultdict(list);form_summary=collections.defaultdict(list);elo=collections.defaultdict(lambda:1500.);surface=collections.defaultdict(lambda:1500.);n=collections.Counter();last={};i=0;out=collections.defaultdict(list);ex=collections.Counter()
    def ep(t,s,p,q):return 1/(1+10**((.65*(elo[t,q]-elo[t,p])+.35*(surface[t,s,q]-surface[t,s,p]))/400))
    for r in rows:
        d,t,s,p,q,bo,name,mid,a,na,b,nb,score,wname,lname=r;co=(dt.date.fromisoformat(d)-dt.timedelta(days=21)).isoformat()
        while i<len(rows) and rows[i][0]<=co:
            u,tt,ss,pp,qq,_,__,___,aa,nn,bb,mm,____,_____,______=rows[i];i+=1
            state.update(tt,ss,pp,qq,aa,nn,bb,mm)
            delta=24*(1-ep(tt,ss,pp,qq));elo[tt,pp]+=delta;elo[tt,qq]-=delta;surface[tt,ss,pp]+=delta;surface[tt,ss,qq]-=delta
            n[tt,pp]+=1;n[tt,qq]+=1;last[tt]=u
        # Generate causal point predictions for historical residual calibration
        # before any current result enters Ratings through the 21-day queue.
        if min(n[t,p],n[t,q])>=5 and t in last:
            pa,pb=state.prob(t,s,p,q),state.prob(t,s,q,p)
            err=np.array([(a/na-pa)/(pa*(1-pa)),(b/nb-pb)/(pb*(1-pb))])
            var=np.array([1/(na*pa*(1-pa)),1/(nb*pb*(1-pb))])
            past_form[t].append((d,s,err,var))
        if d<'2026-08-01':continue
        if min(n[t,p],n[t,q])<5 or t not in last or (dt.date.fromisoformat(d)-dt.date.fromisoformat(last[t])).days>45:ex[t+'_history_or_freshness']+=1;continue
        actual=parse_score(score,bo)
        if actual is None:ex[t+'_nonstandard_score']+=1;continue
        w,l,total,_=actual
        flipped=int(hashlib.sha256(str(mid).encode()).hexdigest(),16)%2
        if flipped:p,q=q,p;w,l=l,w
        e=ep(t,s,p,q);major=any(k in (name or '').lower() for k in ('australian open','roland garros','french open','wimbledon','us open'))
        ap,bp=state.prob(t,s,p,q),state.prob(t,s,q,p);tb=10 if major else 7
        dist=anchor(ap,bp,e,bo,tb)
        prior=[(err,var) for day,ss,err,var in past_form[t] if day<=co and ss==s][-1000:]
        if len(prior)<100:prior=[(err,var) for day,ss,err,var in past_form[t] if day<=co][-2000:]
        form=latent_form(ap,bp,bo,tb,prior)
        if form is None:
            dist['point_location']=dist['point_markov'];dist['point_form_mixture']=dist['point_markov']
            ex[t+'_form_fallback']+=1
        else:
            dist['point_location'],dist['point_form_mixture'],stats=form
            form_summary[t].append(stats)
        arms={'elo':{'p':e}}
        for k,v in dist.items():
            pmf=np.zeros(bo*13+1)
            for (aa,bb,g),pr in v.items():pmf[g]+=pr
            cdf=np.cumsum(pmf);g=np.arange(len(pmf));sp=sum(pr for (aa,bb,gg),pr in v.items() if (aa,bb)==(w,l))
            arms[k]=dict(p=win(v),crps=float(np.sum((cdf-(g>=total))**2)),total_error=abs(float(g@pmf)-total),set_ll=-math.log(max(sp,1e-8)))
        if abs(arms['elo_anchor100']['p']-e)>3e-5:raise ValueError('anchor mass parity')
        out[t].append(dict(d=d,y=int(w>l),arms=arms))
        for g in v2_match.get(mid,[]):
            try:p0=float(g['model_prob'])
            except (KeyError,ValueError,TypeError):v2_ex['invalid_probability']+=1;continue
            if not 0<=p0<=1:v2_ex['invalid_probability']+=1;continue
            if g['market']=='total_games':
                try:line=float(g['line']);side=g['side'].upper()
                except (KeyError,ValueError,TypeError):v2_ex['unsupported_total']+=1;continue
                if side not in ('OVER','UNDER') or line%1!=.5:v2_ex['unsupported_total']+=1;continue
                def event(aa,bb,gg):return gg>line if side=='OVER' else gg<line
                result=int(event(w,l,total))
            else:
                m=re.fullmatch(r'(.+) (\d+)-(\d+)',g['pick'])
                if not m:v2_ex['unsupported_set_pick']+=1;continue
                who,sa,sb=norm(m[1]),int(m[2]),int(m[3])
                a_name,b_name=(lname,wname) if flipped else (wname,lname)
                if who not in (norm(a_name),norm(b_name)) or sa!=bo//2+1 or sb>=sa:
                    v2_ex['unsupported_set_pick']+=1;continue
                expected=(sa,sb) if who==norm(a_name) else (sb,sa)
                def event(aa,bb,gg):return (aa,bb)==expected
                result=int(event(w,l,total))
            if result!=int(g['result']=='hit'):v2_ex['grade_event_disagreement']+=1;continue
            probs={'V2':p0,**{k:sum(pr for (aa,bb,gg),pr in v.items() if event(aa,bb,gg)) for k,v in dist.items()}}
            v2_rows[t+'_'+g['market']].append(dict(day=d,y=result,p=probs,best_of=bo,side=(side if g['market']=='total_games' else 'SET_PICK'),match_id=str(mid),line=(line if g['market']=='total_games' else None)))
    if v2_path and sum(map(len,v2_rows.values()))!=279:raise ValueError('frozen 279 derived-row cohort changed')
    return dict(form_fit_summary={t:{k:float(np.mean([r[k] for r in v])) for k in v[0]} for t,v in form_summary.items()},latest=latest,unavailable_tours=[t for t,v in latest.items() if v is None],tour_scores={t:metrics(rs) for t,rs in out.items() if len(rs)>50},excluded=dict(ex),
                v2_derived_market_match={k:binary_metrics(v) for k,v in v2_rows.items() if v},v2_derived_exclusions=dict(v2_ex),v2_derived_matched_before_feature_filter=sum(map(len,v2_match.values())),v2_derived_evaluated=sum(map(len,v2_rows.values())),source='TennisMyLife.com personal noncommercial research',fixed_anchor_weights=[.5,.75,1.],no_market_odds=True,not_exact_v2=True,
                source_dates_are_tournaments=True,promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--db',required=True);p.add_argument('--out',required=True);p.add_argument('--v2-record');a=p.parse_args()
    r=run(a.db,a.v2_record);Path(a.out).write_text(json.dumps(r,indent=2));print('TENNIS_ELO_ANCHOR',json.dumps(r,sort_keys=True))

