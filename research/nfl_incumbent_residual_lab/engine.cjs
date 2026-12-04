function audit(rows){
 const med=x=>{const a=x.slice().sort((a,b)=>a-b),n=a.length;return n?(a[(n-1)>>1]+a[n>>1])/2:0};
 const avg=x=>x.reduce((s,v)=>s+v,0)/Math.max(1,x.length);
 const band=p=>p<10?0:p<25?1:p<50?2:p<75?3:4;
 const valid=rows.filter(x=>x.original_snapshot_immutable&&x.first_seen_has_no_actual&&Number.isFinite(x.actual)&&Number.isFinite(x.median_original)&&Date.parse(x.first_seen_at_utc)<Date.parse(x.kickoff_utc));
 const results={schema:'NFL_INCUMBENT_RESIDUAL_TRANSFER_V1',source:'74ac4a4ce028441ba021450031cf430e7ff71ab0',production_effect:'NONE',rules:'Fixed additive median residual with 30 zero pseudo observations; market band residual shrunk toward market residual with 30 observations; player residual shrunk toward market-band correction with 6 observations. Only earlier weeks with kickoff+24h before original forecast publication; require 30 eligible market observations. No clipping yardage or changed targets.',markets:{}};
 for(const m of ['rushing_yards','receiving_yards']){
  let all=valid.filter(x=>x.market===m),test=[];
  for(const q of all){
   const h=all.filter(x=>x.week<q.week&&Date.parse(x.kickoff_utc)+86400000<=Date.parse(q.first_seen_at_utc));
   if(h.length<30)continue;
   const resid=x=>x.actual-x.median_original;
   const gm=med(h.map(resid))*h.length/(h.length+30);
   const b=h.filter(x=>band(x.median_original)===band(q.median_original));
   const bm=(b.length*med(b.map(resid))+30*gm)/(b.length+30);
   const ph=h.filter(x=>x.player_id===q.player_id&&x.team===q.team).sort((a,b)=>a.week-b.week).slice(-6);
   const pm=(ph.length*med(ph.map(resid))+6*bm)/(ph.length+6);
   test.push({...q,n_prior:h.length,n_band:b.length,n_player:ph.length,pred:{original:q.median_original,original_mean:q.mean_original,market:q.median_original+gm,band:q.median_original+bm,player:q.median_original+pm}});
  }
  const score=(z,k)=>{const e=z.map(x=>x.pred[k]-x.actual);return {n:e.length,mae:avg(e.map(Math.abs)),rmse:Math.sqrt(avg(e.map(x=>x*x))),bias:avg(e),within10:avg(e.map(x=>+(Math.abs(x)<=10))),error40plus:avg(e.map(x=>+(Math.abs(x)>=40))),error60plus:avg(e.map(x=>+(Math.abs(x)>=60)))}};
  const report=z=>z.length?Object.fromEntries(Object.keys(z[0].pred).map(k=>[k,score(z,k)])):{n:0};
  results.markets[m]={total:all.length,matched:report(test),exact:report(test.filter(x=>x.match_basis==='EXACT_GSIS_ID')),high_projection:report(test.filter(x=>x.median_original>=50)),player_history:report(test.filter(x=>x.n_player>=2)),weekly:Object.fromEntries([...new Set(test.map(x=>x.week))].map(w=>[w,report(test.filter(x=>x.week===w))]))};
 }
 return results;
}
if(require.main===module){const fs=require('fs');const d=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));fs.writeFileSync(process.argv[3],JSON.stringify(audit(d.results),null,2));}
module.exports={audit};
