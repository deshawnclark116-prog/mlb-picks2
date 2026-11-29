// Clean-sheet model: no imports from Prop Edge, no sportsbook inputs to predictions.
function engine(csv){
 const lines=csv.trim().split(/\r?\n/),parse=l=>(l.match(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)||[]).filter((x,i,a)=>x!==""||i!==a.length-1).map(x=>x.replace(/,$/,"").replace(/^"|"$/g,"").replace(/""/g,'"'));
 const cols=parse(lines[0]);const rows=lines.slice(1).map(l=>Object.fromEntries(parse(l).map((v,i)=>[cols[i],v]))).filter(g=>g.game_type==="REG"&&+g.season>=2002&&g.gameday&&g.home_team&&g.away_team).sort((a,b)=>a.gameday.localeCompare(b.gameday)||a.game_id.localeCompare(b.game_id));
 if(rows.length<5000||!cols.includes("home_score"))throw Error("invalid raw schedule");
 const completed=g=>g.home_score!==""&&g.away_score!==""&&Number.isFinite(+g.home_score)&&Number.isFinite(+g.away_score);
 const configs=[{id:"state-fast",k:.16,shrink:.56,home:2,rest:.16,elo:0},{id:"state-slow",k:.09,shrink:.68,home:2,rest:.16,elo:0},{id:"state-elo",k:.12,shrink:.62,home:2,rest:.16,elo:.45},{id:"state-neutral",k:.12,shrink:.62,home:1,rest:0,elo:.35},{id:"elo",k:.12,shrink:.62,home:2,rest:0,elo:1},{id:"last-five",baseline:true,k:.12,shrink:.62,home:2,rest:0,elo:0}];
 const logistic=x=>1/(1+Math.exp(-x)),clip=(x,l,h)=>Math.max(l,Math.min(h,x)),avg=a=>a.reduce((s,x)=>s+x,0)/a.length,mean=(a,d)=>a.length?avg(a):d;
 const evals={};let outputs={};
 for(const c of configs){
  let teams=new Map(),mu=21.5,residual=[],season=0,preds=[];
  function team(t){t=({OAK:"LV",SD:"LAC",STL:"LA",JAC:"JAX"})[t]||t;if(!teams.has(t))teams.set(t,{o:0,d:0,e:1500,hist:[]});return teams.get(t)}
  let i=0;
  while(i<rows.length){
   let date=rows[i].gameday, batch=[];while(i<rows.length&&rows[i].gameday===date)batch.push(rows[i++]);
   let s=+batch[0].season;if(s!==season){for(const t of teams.values()){t.o*=c.shrink;t.d*=c.shrink;t.e=1500+c.shrink*(t.e-1500);t.hist=t.hist.slice(-3)}season=s}
   let pending=[];
   for(const g of batch){
    const h=team(g.home_team),a=team(g.away_team),adv=g.location==="Neutral"?0:c.home,rest=g.home_rest!==""&&g.away_rest!==""?clip(+g.home_rest-+g.away_rest,-7,7)*c.rest:0;
    let hp=mu+h.o+a.d+adv/2+rest/2,ap=mu+a.o+h.d-adv/2-rest/2;
    if(c.baseline){hp=(mean(h.hist.map(x=>x[0]),mu)+mean(a.hist.map(x=>x[1]),mu))/2+adv/2;ap=(mean(a.hist.map(x=>x[0]),mu)+mean(h.hist.map(x=>x[1]),mu))/2-adv/2}
    const em=(h.e-a.e)/25+adv+rest, m=(1-c.elo)*(hp-ap)+c.elo*em,tot=clip(hp+ap,24,70);
    hp=clip((tot+m)/2,3,48);ap=clip((tot-m)/2,3,48);
    // Preserve joint score uncertainty and common game environment by resampling paired errors from prior games only.
    const pool=residual.slice(-1200);let win=0,draw=0,lose=0,overs=0,covers=0;let margins=[],totals=[];
    if(pool.length>=100){for(const r of pool){let hs=Math.max(0,Math.round(hp+r[0])),as=Math.max(0,Math.round(ap+r[1]));let diff=hs-as,total=hs+as; margins.push(diff);totals.push(total);if(diff>0)win++;else if(diff<0)lose++;else draw++;if(g.total_line!==""&&total>+g.total_line)overs++;if(g.spread_line!==""&&diff>+g.spread_line)covers++}}
    let n=pool.length>=100?pool.length:0, ph=n?(win+.5*draw+1)/(n+2):logistic((hp-ap)/7.5);
    let p={game_id:g.game_id,season:s,week:+g.week,date,home:g.home_team,away:g.away_team,home_points:hp,away_points:ap,home_win:ph,away_win:1-ph,tie_probability:n?draw/n:null,home_regulation_or_final_win:n?win/n:null,away_regulation_or_final_win:n?lose/n:null,expected_margin:hp-ap,expected_total:hp+ap,over_probability:n&&g.total_line!==""?overs/n:null,cover_probability:n&&g.spread_line!==""?covers/n:null};
    if(n){margins.sort((x,y)=>x-y);totals.sort((x,y)=>x-y);p.margin_interval=[margins[Math.floor(.1*n)],margins[Math.floor(.9*n)]];p.total_interval=[totals[Math.floor(.1*n)],totals[Math.floor(.9*n)]]}
    if(completed(g)){let hs=+g.home_score,as=+g.away_score;p.actual_home=hs;p.actual_away=as;pending.push({h,a,hs,as,hp,ap,adv,rest,g});}
    preds.push(p);
   }
   // All forecasts for the date are calculated before ingesting any final result from that date.
   for(const q of pending){const {h,a,hs,as,hp,ap,adv,rest}=q;residual.push([hs-hp,as-ap]);const eh=clip(hs-(mu+h.o+a.d+adv/2+rest/2),-28,28),ea=clip(as-(mu+a.o+h.d-adv/2-rest/2),-28,28);h.o+=c.k*eh/2;a.d+=c.k*eh/2;a.o+=c.k*ea/2;h.d+=c.k*ea/2;let e=1/(1+10**(-(h.e-a.e+25*adv)/400)),y=hs>as?1:hs<as?0:.5,delta=22*(y-e)*Math.min(1.7,Math.log1p(Math.abs(hs-as))/2);h.e+=delta;a.e-=delta;mu+=.004*((hs+as)/2-mu);h.hist.push([hs,as]);a.hist.push([as,hs]);h.hist=h.hist.slice(-5);a.hist=a.hist.slice(-5)}
  }
  function metrics(r){r=r.filter(x=>x.actual_home!==undefined);let n=r.length;if(!n)return null;let p=r.filter(x=>x.actual_home!==x.actual_away);let prob=x=>clip(x.home_win,.001,.999);return{n,non_ties:p.length,accuracy:mean(p.map(x=>Number((x.home_win>=.5)===(x.actual_home>x.actual_away))),0),brier:avg(r.map(x=>(prob(x)-(x.actual_home>x.actual_away?1:x.actual_home<x.actual_away?0:.5))**2)),logloss:avg(r.map(x=>{let y=x.actual_home>x.actual_away?1:x.actual_home<x.actual_away?0:.5;return-y*Math.log(prob(x))-(1-y)*Math.log(1-prob(x))})),score_mae:avg(r.map(x=>(Math.abs(x.home_points-x.actual_home)+Math.abs(x.away_points-x.actual_away))/2)),margin_mae:avg(r.map(x=>Math.abs(x.expected_margin-(x.actual_home-x.actual_away)))),total_mae:avg(r.map(x=>Math.abs(x.expected_total-(x.actual_home+x.actual_away)))),margin_80_coverage:avg(r.map(x=>Number(x.actual_home-x.actual_away>=x.margin_interval[0]&&x.actual_home-x.actual_away<=x.margin_interval[1]))),confidence:Object.fromEntries([50,60,70,80,90].map(lo=>{let t=p.filter(x=>Math.max(x.home_win,1-x.home_win)*100>=lo&&Math.max(x.home_win,1-x.home_win)*100<lo+10);return[lo,{n:t.length,wins:t.filter(x=>(x.home_win>=.5)===(x.actual_home>x.actual_away)).length,average_probability:mean(t.map(x=>Math.max(x.home_win,1-x.home_win)),null)}]}))}}
  evals[c.id]={validation:metrics(preds.filter(p=>p.season>=2019&&p.season<=2023)),test_2024:metrics(preds.filter(p=>p.season===2024)),test_2025:metrics(preds.filter(p=>p.season===2025)),test_2026:metrics(preds.filter(p=>p.season===2026))};outputs[c.id]=preds.filter(p=>p.actual_home===undefined&&p.season===2026);
 }
 const chosen=configs.filter(c=>!c.baseline&&c.id!=="elo").sort((a,b)=>evals[a.id].validation.brier-evals[b.id].validation.brier)[0].id;
 return{design:"Independent opponent-adjusted online scoring state, Elo comparison and paired empirical joint score distribution",data_rows:rows.length,selection:"minimum 2019-2023 Brier; no test results used to select",chosen,evals,upcoming:outputs[chosen].filter(x=>x.date==="2026-11-29").map(x=>({...x,home_win:+x.home_win.toFixed(4),away_win:+x.away_win.toFixed(4)}))};
}
if(require.main===module){const fs=require('node:fs');const input=process.argv[2];if(!input)throw Error('usage: node team_engine.cjs games.csv');console.log(JSON.stringify(engine(fs.readFileSync(input,'utf8')),null,2));}module.exports={engine};
