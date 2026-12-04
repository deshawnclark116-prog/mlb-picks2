function audit(rows){
 const avg=a=>a.reduce((s,x)=>s+x,0)/Math.max(1,a.length);
 const good=rows.filter(x=>x.original_snapshot_immutable&&x.first_seen_has_no_actual&&Number.isFinite(x.actual)&&Number.isFinite(x.median_original)&&Date.parse(x.first_seen_at_utc)<Date.parse(x.kickoff_utc));
 const out={schema:'NFL_COVERED_TEAM_ALLOCATION_DIAGNOSTIC_V1',production_effect:'NONE',source:'74ac4a4ce028441ba021450031cf430e7ff71ab0',interpretation:'Observed covered-player subtotal and allocation are outcome-informed counterfactuals, NOT forecasts. Partial player cohort, not full team yardage. Centered error decomposition retains negative yards. Share oracle restricted to nonnegative, positive-total groups.',markets:{}};
 for(const m of ['rushing_yards','receiving_yards']){
  const all=good.filter(x=>x.market===m);const groups=new Map();
  for(const q of all){const k=[q.season,q.week,q.team,q.opponent,q.kickoff_utc].join('|');if(!groups.has(k))groups.set(k,[]);groups.get(k).push(q);}
  const evalSet=gs=>{
   let n=0,ss=0,common=0,within=0,base=[],centered=[],large=0,opposite=0,pairs=0,rankcorrect=0,rankties=0,topcorrect=0,topgroups=0,overgroups=0,undergroups=0,shareRows=[],subgroups=0;
   for(const g of gs){
    const e=g.map(q=>q.median_original-q.actual),mu=avg(e);n+=g.length;ss+=e.reduce((s,x)=>s+x*x,0);common+=g.length*mu*mu;within+=e.reduce((s,x)=>s+(x-mu)**2,0);base.push(...e);centered.push(...e.map(x=>x-mu));
    if(e.every(x=>x>=0))overgroups++;else if(e.every(x=>x<=0))undergroups++;
    for(let i=0;i<g.length;i++)for(let j=i+1;j<g.length;j++){
     if(Math.abs(e[i])>=20&&Math.abs(e[j])>=20){large++;if(e[i]*e[j]<0)opposite++;}
     const a=g[i].actual-g[j].actual,p=g[i].median_original-g[j].median_original;
     if(a===0||p===0){rankties++;continue;}pairs++;rankcorrect+=+(a*p>0);
    }
    const pm=Math.max(...g.map(q=>q.median_original)),am=Math.max(...g.map(q=>q.actual));
    const pp=g.filter(q=>q.median_original===pm),aa=g.filter(q=>q.actual===am);
    if(pp.length===1&&aa.length===1){topgroups++;topcorrect+=+(pp[0].player_id===aa[0].player_id);}
    const P=g.reduce((s,q)=>s+q.median_original,0),Y=g.reduce((s,q)=>s+q.actual,0);
    if(P>0&&Y>0&&g.every(q=>q.actual>=0&&q.median_original>=0)){
      subgroups++;
      for(const q of g)shareRows.push({base:q.median_original-q.actual,actual_subtotal:Y*q.median_original/P-q.actual,actual_allocation:P*q.actual/Y-q.actual});
    }
   }
   const score=e=>({n:e.length,mae:avg(e.map(Math.abs)),rmse:Math.sqrt(avg(e.map(x=>x*x))),bias:avg(e),error40plus:avg(e.map(x=>+(Math.abs(x)>=40)))});
   return {groups:gs.length,n,base:score(base),actual_subtotal_additive_oracle:score(centered),common_squared_error_fraction:ss?common/ss:null,within_group_squared_error_fraction:ss?within/ss:null,all_over_groups:overgroups,all_under_groups:undergroups,large_error_pairs:large,opposite_large_error_pairs:opposite,ordered_pairs:pairs,rank_accuracy:pairs?rankcorrect/pairs:null,rank_ties:rankties,unique_top_groups:topgroups,top_accuracy:topgroups?topcorrect/topgroups:null,share_oracle:{groups:subgroups,n:shareRows.length,base:score(shareRows.map(x=>x.base)),actual_subtotal:score(shareRows.map(x=>x.actual_subtotal)),actual_allocation:score(shareRows.map(x=>x.actual_allocation))}};
  };
  const gs=[...groups.values()].filter(g=>g.length>=2);
  const exact=[...groups.values()].map(g=>g.filter(q=>q.match_basis==='EXACT_GSIS_ID')).filter(g=>g.length>=2);
  out.markets[m]={all:all.length,matched:evalSet(gs),exact:evalSet(exact),high_cohort:evalSet(gs.filter(g=>g.some(q=>q.median_original>=50))),same_publication:evalSet(gs.filter(g=>new Set(g.map(q=>q.first_seen_at_utc)).size===1))};
 }
 return out;
}
if(require.main===module){const fs=require('fs');fs.writeFileSync(process.argv[3],JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2],'utf8')).results),null,2));}
module.exports={audit};
