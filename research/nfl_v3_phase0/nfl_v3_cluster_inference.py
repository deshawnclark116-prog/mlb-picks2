"""Finite-sample CR2 for the paired intercept-only model."""
import math, statistics, collections
from scipy.stats import t

def group(rows, fn):
    d=collections.defaultdict(list)
    for r in rows: d[fn(r)].append(r)
    return d

def cr2_intercept(values,clusters):
    """CR2 for paired intercept-only mean; Satterthwaite df under working IID errors.
    A_g corrects cluster leverage; explicit trace formula avoids large matrices.
    """
    n=len(values); groups=group(list(zip(values,clusters)),lambda x:x[1]); G=len(groups)
    if n<2 or G<2:return {"n":n,"clusters":G,"status":"INSUFFICIENT_CLUSTERS"}
    mu=statistics.mean(values)
    ns=[len(a) for a in groups.values()]
    scores=[sum(x-mu for x,k in a)/math.sqrt(1-len(a)/n) for a in groups.values()]
    se=math.sqrt(sum(s*s for s in scores))/n
    # q_g=M 1_g/(n sqrt(1-h_g)); tr B = sum ||q_g||².
    trace=sum(k/n**2 for k in ns)
    tr2=sum((k/n**2)**2 for k in ns)
    for i,a in enumerate(ns):
        for b in ns[i+1:]:
            dot=-a*b/(n**3*math.sqrt((1-a/n)*(1-b/n)))
            tr2+=2*dot*dot
    df=trace*trace/tr2
    crit=float(t.ppf(.975,df))
    return {"method":"CR2 intercept-only paired loss, Satterthwaite t (IID working covariance)","n":n,"clusters":G,"delta":mu,"se":se,"df":df,"ci95":[mu-crit*se,mu+crit*se],
            "p_two_sided":float(2*t.sf(abs(mu/se),df)) if se>0 else None}

