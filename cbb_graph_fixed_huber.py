"""Fixed-alpha fixed-sigma Huber variant before broader tuning."""
import argparse,json
from pathlib import Path
from scipy.special import ndtr
import cbb_cell_c_isolation as iso
from cbb_graph_hygiene import load,metric,graph_forecasts,LAMBDA,SIGMA
from cbb_graph_regularization import RobustGraph
from cbb_component_margin_audit import cohorts,deciles
from cbb_opponent_graph_v0 import Graph
from cbb_crossover_ab import cluster_ci
def main(a):
    rr,completed,bm,pm,by,clean,teams,membership,audit,changes=load(a)
    for source,tag in [(by,'all'),(clean,'clean')]:
        for cls,loss in [(Graph,'R'),(RobustGraph,'H')]:
            forecast=graph_forecasts(source,teams,bm,rr,fit_class=cls)
            for r in rr:iso.assign(r,loss+'_'+tag,forecast[r['id']],ndtr(forecast[r['id']]/SIGMA))
    assert abs(metric(rr,'R_all')['brier']-.13841046673473723)<1e-8
    assert abs(metric(rr,'R_clean')['brier']-.19503570577273274)<1e-8
    cs=cohorts(rr);cs|={'listed_all':[r for r in rr if r['home_id'] in membership[2027] and r['away_id'] in membership[2027]],'unlisted_targets':[r for r in rr if r['home_id'] not in membership[2027] or r['away_id'] not in membership[2027]]}
    cells=['A','R_all','H_all','R_clean','H_clean']
    out=dict(status='EXPLORATORY_FIXED_ALPHA_FIXED_PROBABILITY_SCALE',metrics={k:{c:metric(rows,c) for c in cells} for k,rows in cs.items()},paired={k:{s:cluster_ci(rows,'H_'+s,'R_'+s) for s in ('all','clean')} for k,rows in cs.items()},deciles={c:deciles(rr,c) for c in cells},scope='Huber delta 15 points applied to adjusted individual team-score residuals, not final margins or actual leverage. Same alpha .5, prior 75%, fixed historical sigma and 3.0 HCA; no new calibration or serving changes.',membership=audit,source_changes=changes)
    Path(a.out).write_text(json.dumps(out,indent=2)+'\n');print('RESULT '+json.dumps(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
