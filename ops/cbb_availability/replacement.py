"""Research-only role redistribution LP, no player-impact or point priors."""
import math
import numpy as np
from scipy.optimize import linprog

def allocate(players,roles,low_exposure_threshold=None):
    """Fixture-ready diagnostic. Baseline minutes must sum to 200.
    Status must be explicit available/out (scenario or independently certified).
    Caps and role compatibility are supplied, not estimated here.
    Role mismatch is compatibility-weighted coverage loss, not literal missing
    clock minutes. No automatic assumption for GTD, unknown, or missing reports.
    """
    if not roles or len(set(roles))!=len(roles) or len({p["id"] for p in players})!=len(players):
        raise ValueError("invalid roles or duplicate player")
    if any(p["status"] not in ("available","out") for p in players):
        raise ValueError("unresolved availability")
    for p in players:
        b=p["baseline"]
        if not math.isfinite(b) or not 0<=b<=40:raise ValueError("invalid baseline")
        if set(p["weights"])!=set(roles) or any(not math.isfinite(v) or not 0<=v<=1 for v in p["weights"].values()) or abs(sum(p["weights"].values())-1)>1e-6:
            raise ValueError("invalid role simplex")
        if p["status"]=="available":
            cap=p["cap"]
            if not math.isfinite(cap) or not b<=cap<=40:raise ValueError("invalid cap")
            if set(p["fit"])!=set(roles) or any(not math.isfinite(v) or not 0<=v<=1 for v in p["fit"].values()):
                raise ValueError("invalid role compatibility")
    if abs(sum(p["baseline"] for p in players)-200)>1e-6:
        raise ValueError("baseline not regulation 200 minutes")
    available=[p for p in players if p["status"]=="available"]
    out=[p for p in players if p["status"]=="out"]
    demand=np.array([sum(p["baseline"]*p["weights"][r] for p in out) for r in roles])
    cap=np.array([p["cap"]-p["baseline"] for p in available])
    if sum(cap)+1e-7<sum(demand):
        return {"status":"INFEASIBLE_MINUTES_CAP","shortfall":float(sum(demand)-sum(cap)),
                "vacated_role_minutes":dict(zip(roles,map(float,demand)))}
    nr=len(roles);n=len(available)
    if sum(demand)<1e-8:
        return {"status":"NO_VACATED_MINUTES","total_minutes":200.0,
                "vacated_role_minutes":dict(zip(roles,map(float,demand)))}
    C=np.array([[1-p["fit"][r] for r in roles] for p in available])
    # Each backup has one shared capacity across all roles.
    ub=np.zeros((n,n*nr));eq=np.zeros((nr,n*nr))
    for j in range(n):
        for k in range(nr):ub[j,j*nr+k]=1;eq[k,j*nr+k]=1
    res=linprog(C.ravel(),A_ub=ub,b_ub=cap,A_eq=eq,b_eq=demand,bounds=(0,None),method="highs")
    if not res.success:return {"status":"SOLVER_INFEASIBLE","message":res.message}
    x=res.x.reshape(n,nr);new=np.array([p["baseline"] for p in available])+x.sum(axis=1)
    if abs(new.sum()-200)>1e-5 or any(new[j]>p["cap"]+1e-6 for j,p in enumerate(available)):
        raise ArithmeticError("conservation breach")
    result={"status":"SCENARIO_ALLOCATION","total_minutes":float(new.sum()),
            "vacated_role_minutes":dict(zip(roles,map(float,demand))),
            "compatibility_weighted_deficit_minutes":dict(zip(roles,map(float,(C*x).sum(axis=0)))),
            "players":{p["id"]:{"new_minutes":float(new[j]),"added_minutes":float(x[j].sum()),"add_by_role":dict(zip(roles,map(float,x[j])))} for j,p in enumerate(available)},
            "out_players":[p["id"] for p in out],
            "no_point_adjustment":True}
    if low_exposure_threshold is not None:
        if not 0<=low_exposure_threshold<=40:raise ValueError("invalid diagnostic threshold")
        result["low_exposure_added_share"]=float(sum(x[j].sum() for j,p in enumerate(available) if p["baseline"]<low_exposure_threshold)/200)
        result["low_exposure_threshold"]=low_exposure_threshold
    return result
