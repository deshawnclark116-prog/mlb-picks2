"""Compare immutable model with sportsbook favorite on same quote-covered games.
Only prices from a validated source probe; all results hypothetical."""
import argparse,json
from pathlib import Path
from cbb_competitive_research import load
from cbb_market_price_probe import implied,result,stats

def compare(receipts,quotes,phase):
    byid={r["id"]:r for r in receipts};out=[]
    for q in quotes:
        r=byid.get(q["id"]);v=(q.get("price") or {}).get("phases",{}).get(phase)
        if not r or not r["g"] or not v:continue
        h,a=v["home"],v["away"];ph,pa=implied(h),implied(a);fair=ph/(ph+pa)
        mod=r["p"]>=.5;truth=r["g"][1]>r["g"][2];market=ph>=pa
        p=max(r["p"],1-r["p"]);odds=h if mod else a
        out.append(dict(id=r["id"],p=p,odds=odds,win=mod==truth,fair=fair if mod else 1-fair,
            model_market_agree=mod==market,market_win=market==truth,market_odds=h if market else a,model_favorite=odds<0,
            model_positive_edge=p>implied(odds),both_in_range=all(-300<=x<=300 for x in (h,a))))
    def detail(rows):
        z=stats(rows)
        if not rows:return z
        z.update(market_favorite_wins=sum(v["market_win"] for v in rows),market_favorite_roi=sum(result(v["market_odds"],v["market_win"]) for v in rows)/len(rows),
            market_agreement=sum(v["model_market_agree"] for v in rows),model_only_wins=sum(v["win"] and not v["market_win"] for v in rows),market_only_wins=sum(v["market_win"] and not v["win"] for v in rows))
        return z
    target=[v for v in out if -300<=v["odds"]<=300]
    return dict(all=detail(out),both_sides_in_range=detail([v for v in out if v["both_in_range"]]),target=detail(target),target_model_agrees=detail([v for v in target if v["model_market_agree"]]),
        target_model_disagrees=detail([v for v in target if not v["model_market_agree"]]),target_positive_edge=detail([v for v in target if v["model_positive_edge"]]),
        target_no_edge=detail([v for v in target if not v["model_positive_edge"]]),target_50_60=detail([v for v in target if v["p"]<.6]),
        target_60_70=detail([v for v in target if .6<=v["p"]<.7]),target_70_80=detail([v for v in target if .7<=v["p"]<.8]),target_80plus=detail([v for v in target if v["p"]>=.8]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=load(a.archive);q=json.loads(a.quotes.read_text());a.out.write_text(json.dumps({k:compare(r,q,k) for k in ("open","close")},indent=2)+"\n")
