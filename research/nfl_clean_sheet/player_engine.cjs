// Independent NFL analog forecasting engine. All model updates occur after the forecast week.
function playerEngine(rows,schedule=[]){
 const markets={rushing_yards:"carries",receiving_yards:"targets",passing_yards:"attempts",receptions:"targets",rushing_tds:"carries",receiving_tds:"targets",passing_tds:"attempts",anytime_touchdowns:null,sacks:null,tackles:null,interceptions:null};
 const yard=new Set(["rushing_yards","receiving_yards","passing_yards"]),med=a=>{let b=a.slice().sort((x,y)=>x-y);return b.length?(b[Math.floor((b.length-1)/2)]+b[Math.floor(b.length/2)])/2:null},mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null,valid=x=>typeof x==="number"&&Number.isFinite(x),clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
 const hist=new Map(),pool=new Map(),opp=new Map(),teamUse=new Map(),pred=[],future=[];
 const key=r=>r.player_id+"|"+r.team,pk=(m,r)=>m+"|"+(r.position||"UNKNOWN"),block=r=>r.season*100+r.week;
 const grouped=new Map();let forecastCount=0,unverifiedCount=0;for(const r of rows){if(!r.player_id||!r.team||!Number.isInteger(r.week)||!Number.isInteger(r.season))throw Error("invalid player identity or week");let b=block(r);if(!grouped.has(b))grouped.set(b,[]);grouped.get(b).push(r)}
 const ids=new Set();for(const r of rows){const k=block(r)+"|"+key(r);if(ids.has(k))throw Error("duplicate weekly player row: "+k);ids.add(k)}
 for(const g of schedule){let b=block(g);if(!grouped.has(b))grouped.set(b,[])}
 const get=(map,k)=>map.get(k)||[],push=(map,k,x,max)=>{let v=get(map,k);v.push(x);if(v.length>max)v.splice(0,v.length-max);map.set(k,v)};
 function context(r,m,b){
  let h=get(hist,key(r)).filter(x=>block(x)<b&&block(x)>=b-120&&valid(x[m]));if(h.length<3)return null;let last=h.slice(-3),recent=last.map(x=>x[m]),all=h.slice(-8).map(x=>x[m]),u=markets[m];let ur=u?last.map(x=>x[u]).filter(valid):[],ul=u?h.slice(-8).map(x=>x[u]).filter(valid):[];
  let o=get(opp,m+"|"+(r.opponent||"")).slice(-6),t=u?get(teamUse,u+"|"+r.team).slice(-5):[];
  let seasonPrior=h[h.length-1].season===r.season?1:0;
  return {f:[med(recent),med(all),mean(recent),Math.max(...recent)-Math.min(...recent),mean(ur),mean(ul),mean(t),mean(o),seasonPrior],base:med(recent),mean:mean(recent),history_n:h.length,lastWeek:h[h.length-1].week};
 }
 function distribution(r,m,c){
  let store=get(pool,pk(m,r)), scale=yard.has(m)?(m==="passing_yards"?60:22):m==="receptions"?3:m==="tackles"?4:1;
  let scales=[scale,scale,scale,scale*2,m==="passing_yards"?12:5,m==="passing_yards"?12:5,m==="passing_yards"?12:8,scale*3,1],weights=[2,1,1,.5,2,1,.5,.65,.2];
  let candidates=store.slice(-1800).map(a=>{let d=0,n=0;for(let i=0;i<c.f.length;i++)if(valid(c.f[i])&&valid(a.f[i])){d+=weights[i]*Math.min(16,((c.f[i]-a.f[i])/scales[i])**2);n+=weights[i]}return {d:n?d/n:Infinity,y:a.y,id:a.id}}).filter(a=>Number.isFinite(a.d)).sort((a,b)=>a.d-b.d);
  if(candidates.length<60)return null;
  let nearest=candidates.slice(0,64),w=nearest.map(x=>Math.exp(-Math.min(x.d,12)/.8)),sum=w.reduce((a,x)=>a+x,0);if(!sum)return null;
  let points=nearest.map((x,i)=>({y:x.y,w:w[i]/sum})).sort((a,b)=>a.y-b.y);
  const q=p=>{let s=0;for(const x of points){s+=x.w;if(s>=p)return x.y}return points[points.length-1].y};
  let out={median:q(.5),mean:points.reduce((s,x)=>s+x.w*x.y,0),p10:q(.1),p90:q(.9),p_positive:points.reduce((s,x)=>s+(x.y>0?x.w:0),0),p_at_least_one:points.reduce((s,x)=>s+(x.y>=1?x.w:0),0),sample_n:nearest.length,effective_n:1/points.reduce((s,x)=>s+x.w*x.w,0),cdf:points.reduce((a,x)=>{let z=a[a.length-1];if(z&&z[0]===x.y)z[1]+=x.w;else a.push([x.y,x.w]);return a},[])};
  return out;
 }
 for(const [b,batch] of [...grouped.entries()].sort((a,z)=>a[0]-z[0])){
  // Determine candidate roster using past data ONLY. Historical actuals are joined after forecasts.
  let games=schedule.filter(g=>block(g)===b),fixtures=new Map();
  for(const g of games){fixtures.set(g.home,{opponent:g.away,game:g});fixtures.set(g.away,{opponent:g.home,game:g})}
  if(!games.length){ // diagnostic mode: matchup membership from outcome file is NOT prospectively verified
   for(const r of batch)if(!fixtures.has(r.team))fixtures.set(r.team,{opponent:r.opponent||null,game:null});
  }
  let candidates=[],latestPlayer=new Map();for(const h of hist.values()){const r=h[h.length-1];if(!r)continue;let old=latestPlayer.get(r.player_id);if(!old||block(old)<block(r))latestPlayer.set(r.player_id,r)}
  for(const r of latestPlayer.values()){let fx=fixtures.get(r.team);if(!fx||((Math.floor(b/100)===r.season)?b-block(r)>4:(r.season!==Math.floor(b/100)-1||b%100>3||r.week<14)))continue;candidates.push({...r,season:Math.floor(b/100),week:b%100,opponent:fx.opponent})}
  const actual=new Map(batch.map(r=>[key(r),r]));
  const newExamples=[];
  // In sparse ledger diagnostics, use the recorded cohort only for scoring. The outcome is never a feature.
  for(const r of candidates){const a=actual.get(key(r));for(const m of Object.keys(markets)){let c=context(r,m,b);if(!c)continue;const pos=r.position||"UNKNOWN",prior=get(hist,key(r)).slice(-8);if(pos!=="UNKNOWN"){const offense=/^(QB|RB|FB|WR|TE)$/i.test(pos);const defense=/^(DL|DE|DT|NT|LB|OLB|ILB|MLB|DB|CB|S|FS|SS|EDGE)$/i.test(pos);if(["sacks","tackles","interceptions"].includes(m)){if(!defense)continue;}else{if(!offense)continue;if(["passing_yards","passing_tds"].includes(m)&&pos!=="QB")continue;const usage=markets[m];if(usage&&!prior.some(x=>valid(x[usage])&&x[usage]>0))continue;}}let d=distribution(r,m,c);if(d){let out={season:r.season,week:r.week,player_id:r.player_id,player:r.player,team:r.team,opponent:r.opponent,position:r.position,market:m,baseline_median:c.base,baseline_mean:c.mean,...d,availability:"UNKNOWN_NOT_CONFIRMED",actual:a&&valid(a[m])?a[m]:null};forecastCount++;if(a&&valid(a[m]))pred.push(out);else {unverifiedCount++;if(fixtures.get(r.team)?.game?.completed===false||!batch.length)future.push(out)}}if(a&&valid(a[m]))newExamples.push({m,r,c,y:a[m]})}}
  // Learn from current block only after every forecast has been made.
  for(const x of newExamples)push(pool,pk(x.m,x.r),{f:x.c.f,y:x.y,id:x.r.player_id},6000);
  const sums=new Map();for(const r of batch){push(hist,key(r),r,12);for(const m of [...Object.keys(markets),"carries","targets","attempts"]){if(!valid(r[m]))continue;let k=r.team+"|"+(r.opponent||"")+"|"+m;let z=sums.get(k)||{team:r.team,opp:r.opponent,m,v:0};z.v+=r[m];sums.set(k,z)}}
  for(const z of sums.values()){if(z.opp)push(opp,z.m+"|"+z.opp,z.v,12);if(["carries","targets","attempts"].includes(z.m))push(teamUse,z.m+"|"+z.team,z.v,12)}
 }
 function metrics(list){let n=list.length;if(!n)return null;const mae=(key)=>mean(list.map(r=>Math.abs(r[key]-r.actual)));return{n,model_mae:mae("median"),recent_median_mae:mae("baseline_median"),recent_mean_mae:mae("baseline_mean"),model_closer:list.filter(r=>Math.abs(r.median-r.actual)<Math.abs(r.baseline_median-r.actual)).length,baseline_closer:list.filter(r=>Math.abs(r.median-r.actual)>Math.abs(r.baseline_median-r.actual)).length,coverage_80:mean(list.map(r=>Number(r.actual>=r.p10&&r.actual<=r.p90))),positive_brier:mean(list.map(r=>(r.p_positive-Number(r.actual>0))**2)),within10:mean(list.map(r=>Number(Math.abs(r.median-r.actual)<=10))),baseline_within10:mean(list.map(r=>Number(Math.abs(r.baseline_median-r.actual)<=10)))}}
 let report={};for(const y of [...new Set(pred.map(r=>r.season))]){report[y]={};for(const m of Object.keys(markets)){let s=metrics(pred.filter(r=>r.season===y&&r.market===m));if(s)report[y][m]=s}}
 return {status:"RESEARCH_ONLY_AVAILABILITY_UNVERIFIED",design:"Nonparametric cross-player role-context analog distribution, trained preweek only; no incumbent forecasts",report,graded:pred.length,forecast_count:forecastCount,unverified_actual_count:unverifiedCount,forecast_unconfirmed:future};
}
function readCSV(csv){let records=[],fields=[],field="",quoted=false;for(let i=0;i<csv.length;i++){let ch=csv[i];if(quoted){if(ch==='"'&&csv[i+1]==='"'){field+='"';i++}else if(ch==='"')quoted=false;else field+=ch}else if(ch==='"'&&field==="")quoted=true;else if(ch===","){fields.push(field);field=""}else if(ch==="\n"){fields.push(field.replace(/\r$/,""));records.push(fields);fields=[];field=""}else field+=ch}if(field||fields.length){fields.push(field.replace(/\r$/,""));records.push(fields)}let header=records.shift();return records.filter(x=>x.length===header.length).map(x=>Object.fromEntries(x.map((v,i)=>[header[i],v])))}
function normalizePlayer(r){
 const num=(...names)=>{for(const name of names){const x=r[name];if(x!==undefined&&x!==""&&x!=="NA"&&Number.isFinite(+x))return+x}return null},sum=(...xs)=>xs.every(x=>x!==null)?xs.reduce((a,b)=>a+b,0):null;
 return{season:+r.season,week:+r.week,player_id:r.player_id,player:r.player_display_name||r.player_name||r.player_id,team:r.team||r.recent_team,opponent:r.opponent_team,position:r.position_group||r.position||"UNKNOWN",carries:num("carries"),targets:num("targets"),attempts:num("attempts"),rushing_yards:num("rushing_yards"),receiving_yards:num("receiving_yards"),passing_yards:num("passing_yards"),receptions:num("receptions"),rushing_tds:num("rushing_tds"),receiving_tds:num("receiving_tds"),passing_tds:num("passing_tds"),anytime_touchdowns:sum(num("rushing_tds"),num("receiving_tds"),num("special_teams_tds")),sacks:num("def_sacks","sacks"),tackles:sum(num("def_tackles_solo"),num("def_tackles_with_assist")),interceptions:num("def_interceptions")};
}
function normalizeSchedule(r){return{season:+r.season,week:+r.week,home:r.home_team,away:r.away_team,date:r.gameday,game_id:r.game_id,completed:r.home_score!==""&&r.away_score!==""&&Number.isFinite(+r.home_score)&&Number.isFinite(+r.away_score)}}
if(require.main===module){const fs=require('node:fs');const [schedule,...paths]=process.argv.slice(2);if(!schedule||!paths.length)throw Error('usage: node player_engine.cjs games.csv stats_player_week_*.csv');const rows=paths.flatMap(p=>readCSV(fs.readFileSync(p,'utf8')).filter(r=>(r.season_type||r.game_type)==='REG').map(normalizePlayer));const years=rows.map(r=>r.season),games=readCSV(fs.readFileSync(schedule,'utf8')).filter(r=>r.game_type==='REG'&&+r.season>=Math.min(...new Set(years))&&+r.season<=Math.max(...new Set(years))).map(normalizeSchedule);console.log(JSON.stringify(playerEngine(rows,games),null,2));}module.exports={playerEngine,readCSV,normalizePlayer,normalizeSchedule};
