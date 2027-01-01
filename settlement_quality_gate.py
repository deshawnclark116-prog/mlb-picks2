"""Shadow-only settlement review: market-specific bounds, paired metrics, fault alerts.

No forecasting, no production credentials, and no write access to existing
ledgers. All grades remain at their input verification level.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import math


def accuracy_bounds(wins, losses, unknown, pushes=0, voids=0):
    """Unknown means potentially decisive rows; do not include numeric or future rows.

    Provisional wins AND losses are unknown for verified-final accuracy.
    Known pushes and voids are disclosed and removed from the decision denominator.
    """
    counts = [wins, losses, unknown, pushes, voids]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("counts must be nonnegative integers")
    settled = wins + losses
    eligible = settled + unknown
    ratio = unknown / eligible if eligible else None
    return dict(wins=wins, losses=losses, unresolved=unknown, pushes=pushes,
                voids=voids, eligible_possible_decisions=eligible,
                verified_hit_rate=wins / settled if settled else None,
                unresolved_ratio=ratio, bounds_required=ratio is not None and ratio > .01,
                worst_case=wins / eligible if eligible else None,
                best_case=(wins + unknown) / eligible if eligible else None)


def probability_metrics(p_outcome):
    """Binary selected-outcome or home-win metrics, not an odds/ROI claim."""
    rows = list(p_outcome)
    for p, y in rows:
        if not math.isfinite(p) or not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("invalid probability or binary outcome")
    if not rows:
        return {"n": 0, "brier": None, "log_loss": None, "mean_p": None, "actual_rate": None}
    n = len(rows)
    eps = 1e-15
    return {"n": n, "brier": sum((p-y)**2 for p,y in rows)/n,
            "log_loss": -sum(y*math.log(max(eps,p))+(1-y)*math.log(max(eps,1-p)) for p,y in rows)/n,
            "mean_p": sum(p for p,_ in rows)/n, "actual_rate": sum(y for _,y in rows)/n}


def paired_event_metrics(models):
    """Require unique canonical event keys in each model; callers must align cutoff,
    market, outcome orientation and evidence status BEFORE supplying rows.
    """
    if not models:
        raise ValueError("no model populations")
    indexes = {}
    for model, rows in models.items():
        index = {}
        for event, p_home, won_home in rows:
            if event in index:
                raise ValueError(f"duplicate event in {model}: {event}")
            index[event] = (p_home, won_home)
        indexes[model] = index
    common = sorted(set.intersection(*(set(i) for i in indexes.values())))
    if any(len({i[e][1] for i in indexes.values()}) != 1 for e in common):
        raise ValueError("outcome disagreement in paired cohort")
    output = {}
    for model, index in indexes.items():
        rows = [index[e] for e in common]
        wins = sum((p >= .5) == bool(y) for p,y in rows)
        output[model] = {**probability_metrics(rows), "wins": wins,
                         "losses": len(rows)-wins, "native_events": len(index)}
    return {"common_events": common, "metrics": output}


def utc(s):
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("timezone required")
    return d.astimezone(timezone.utc)


TERMINAL = {"VERIFIED_FINAL", "VOID_UNPLAYED", "CANCELED", "LEGACY_UNRESOLVABLE"}
PROVISIONAL_OR_SETTLED = TERMINAL | {"SINGLE_SOURCE_PROVISIONAL"}
PERMANENT_HTTP = {400, 401, 403, 404, 422}


def watchdog_alerts(events, providers, now):
    """Pure evaluation; caller supplies a UTC clock and transports alert events.

    A second contract failure trips the breaker; source disagreement and identity
    mismatch independently alert. Alerting is not contingent on training integrity.
    """
    t = utc(now)
    alerts = []
    for provider in providers:
        scope = provider["provider"]
        if (provider.get("http_status") in PERMANENT_HTTP or provider.get("schema_invalid")) and provider.get("consecutive_contract_failures", 0) >= 2:
            alerts.append({"code": "PROVIDER_CONTRACT_FAILURE", "scope": scope, "circuit_open": True})
        if provider.get("training_integrity_failed"):
            alerts.append({"code": "TRAINING_INTEGRITY_FAILED", "scope": scope})
        stamp = provider.get("last_successful_fetch_utc")
        if stamp and t-utc(stamp) > timedelta(hours=provider.get("fetch_sla_hours", 12)):
            alerts.append({"code": "GRADING_FETCH_STALE", "scope": scope})
    for event in events:
        scope = event["prediction_id"]
        status = event["status"]
        if status == "IDENTITY_UNRESOLVED" or event.get("canonical_event_mismatch"):
            alerts.append({"code": "IDENTITY_MISMATCH", "scope": scope})
        if status == "SOURCE_DISAGREEMENT":
            alerts.append({"code": "SOURCE_DISAGREEMENT", "scope": scope})
        final = event.get("event_final_utc")
        if final and status not in PROVISIONAL_OR_SETTLED and t-utc(final) > timedelta(hours=6):
            alerts.append({"code": "UNGRADED_PAST_GRACE", "scope": scope})
    return alerts


def coverage_alerts(rows):
    """Input consists ONLY of eligible closed forecasts in the rolling window."""
    groups = defaultdict(Counter)
    for r in rows:
        groups[(r["sport"], r["model_version"])][r["status"]] += 1
    out = []
    for (sport, model), counts in sorted(groups.items()):
        total = sum(counts.values())
        verified = counts["VERIFIED_FINAL"]
        eligible = total - counts["VOID_UNPLAYED"] - counts["CANCELED"]
        if eligible and verified / eligible < .99:
            out.append({"code": "COVERAGE_BELOW_SLO", "scope": f"{sport}:{model}",
                        "verified_final": verified, "eligible_closed": eligible,
                        "coverage_ratio": verified/eligible, "status_counts": dict(counts)})
    return out


def reliability_bins(rows, boundaries=(0,.5,.6,.65,.7,.8,.9,1)):
    """Fixed bins, explicit counts, include p=1 in final bin."""
    rows=list(rows)
    probability_metrics(rows)
    if (len(boundaries)<2 or boundaries[0]!=0 or boundaries[-1]!=1
        or any(a>=b for a,b in zip(boundaries,boundaries[1:]))):
        raise ValueError("invalid bin boundaries")
    result=[]
    for a,b in zip(boundaries,boundaries[1:]):
        selected=[(p,y) for p,y in rows if a<=p and (p<b or b==1 and p==1)]
        result.append({"lower":a,"upper":b,**probability_metrics(selected)})
    return result


def archived_quote_metrics(rows):
    """Diagnostics only; no guarantee quote was executable or at closing.

    Each item is (recorded American quote, model probability, observed outcome).
    Caller must filter to exact directional market/line and verified outcome.
    A one-sided quote is raw implied probability, NOT no-vig market probability.
    """
    rows=list(rows)
    probability_metrics([(p,y) for _,p,y in rows])
    if not rows:
        return {"n":0,"mean_raw_implied":None,"mean_model_expected_unit_return":None,
                "equal_unit_counterfactual_net":None}
    implied=[]; ev=[]; net=[]
    for price,p,y in rows:
        if not isinstance(price,(int,float)) or not math.isfinite(price) or abs(price)<100:
            raise ValueError("invalid American quote")
        decimal=1+(price/100 if price>0 else 100/abs(price))
        implied.append(1/decimal);ev.append(p*decimal-1);net.append(y*decimal-1)
    n=len(rows)
    return {"n":n,"mean_raw_implied":sum(implied)/n,"mean_model_expected_unit_return":sum(ev)/n,
            "equal_unit_counterfactual_net":sum(net), "equal_unit_counterfactual_return":sum(net)/n,
            "clv":None,"no_vig_implied":None}
