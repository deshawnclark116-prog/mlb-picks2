"""Audit historical publication timing and numerical revisions, no new predictions.
GitHub commit receipts plus embedded source timestamps; no official-active claim.
"""
import os,json,base64,urllib.request,urllib.parse,datetime as dt,collections as C,statistics as S
from pathlib import Path
ROOT='https://api.github.com/repos/'+os.environ['GITHUB_REPOSITORY']
TOKEN=os.environ['GH_TOKEN']
def get(path):
    req=urllib.request.Request(ROOT+path,headers={'Authorization':'Bearer '+TOKEN,'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
    with urllib.request.urlopen(req,timeout=45) as res:return json.load(res)
def ts(x):
    return dt.datetime.fromisoformat(x.replace('Z','+00:00'))
def history(path,limit):
    found=[]
    for page in range(1,limit+1):
        v=get('/commits?sha=main&per_page=100&page='+str(page)+'&path='+urllib.parse.quote(path,safe=''))
        found.extend(v)
        if len(v)<100:break
    return found
def read(path,sha):
    v=get('/contents/'+path+'?ref='+sha)
    return json.loads(base64.b64decode(v['content']))
def load(path,limit,datekey):
    records=[];bad=C.Counter()
    for x in history(path,limit):
        ct=ts(x['commit']['committer']['date'])
        if ct<ts('2026-10-01T00:00:00Z'):continue
        try:
            d=read(path,x['sha']);t=ts(d[datekey])
            if t>ct:bad['source_after_commit']+=1;continue
            records.append((ct,t,d))
        except Exception as e:bad[type(e).__name__]+=1
    return records,dict(bad)
def team(t):return {'LAR':'LA','JAC':'JAX','WSH':'WAS'}.get(t,t)
def key(p):return (int(p['season']),int(p['week']),team(p['team']),str(p['player_id']),p['market'])
def score(rr):
    if not rr:return {'n':0}
    return {'n':len(rr),'first_mae':S.mean(abs(x['original']-x['actual']) for x in rr),'latest_mae':S.mean(abs(x['latest']-x['actual']) for x in rr),'mean_revision':S.mean(x['latest']-x['original'] for x in rr),'changed':sum(abs(x['latest']-x['original'])>1e-6 for x in rr),'latest_improved':sum(abs(x['latest']-x['actual'])<abs(x['original']-x['actual']) for x in rr),'latest_worse':sum(abs(x['latest']-x['actual'])>abs(x['original']-x['actual']) for x in rr),'first_bias':S.mean(x['original']-x['actual'] for x in rr),'latest_bias':S.mean(x['latest']-x['actual'] for x in rr)}
grade=json.loads(Path('/tmp/incumbent.json').read_text())['results']
published,bad=load('docs/nfl_predictions.json',2,'generated_at_utc')
inj,inj_bad=load('docs/nfl_sleeper_injury_snapshot.json',1,'captured_at_utc')
index=C.defaultdict(list)
for ct,generated,doc in published:
    for p in doc.get('picks',[]):
        try:
            ko=ts(p['kickoff_utc']);v=float(p['projected_median'])
            if generated>=ko or ct>=ko:continue
            index[key(p)].append((ct,generated,ko,v,p.get('starter_verified') is True))
        except (KeyError,ValueError,TypeError):continue
rows=[];missing=0
for p in grade:
    ko=ts(p['kickoff_utc'])
    found=[z for z in index[key(p)] if z[2]==ko and z[1]>=ts(p['first_seen_at_utc'])-dt.timedelta(minutes=5)]
    if not found:missing+=1;continue
    ct,g,_,v,starter=max(found,key=lambda z:(z[1],z[0]))
    rows.append({'market':p['market'],'week':p['week'],'original':p['median_original'],'latest':v,'actual':p['actual'],'lead_hours':(ko-g).total_seconds()/3600,'starter_verified':starter})
games={}
for p in grade:games[(p['season'],p['week'],p['team'],p['kickoff_utc'])]=None
ig=[]
for season,week,t,k in games:
    ko=ts(k);cut=ko-dt.timedelta(minutes=90)
    eligible=[z for z in inj if z[0]<=cut and z[1]<=cut and cut-z[1]<=dt.timedelta(hours=20)]
    if not eligible:continue
    ct,g,d=max(eligible,key=lambda z:z[1])
    statuses=C.Counter(str(x['injury_status']).lower() for x in d['players'] if team(x['team'])==team(t) and (x.get('gsis_id') or x.get('espn_id')))
    ig.append({'week':week,'status_counts':dict(statuses)})
out={'schema':'NFL_PUBLICATION_REVISION_AUDIT_V1','production_effect':'NONE','publication_commits':len(published),'publication_errors':bad,'injury_commits':len(inj),'injury_errors':inj_bad,'graded_rows':len(grade),'missing_latest_match':missing,'markets':{},'injury_team_game_coverage':{'total':len(games),'covered_at_T90':len(ig),'weeks':dict(C.Counter(x['week'] for x in ig))},'limitations':['No new forecast records, aggregate diagnostics only','Last available GitHub publication before kickoff is not necessarily final active-confirmed prediction','Only exact source player id, team, season/week/market and kickoff matches','First seen timing may differ from source generation; latest source must not precede first-seen by more than five minutes','Two pages of historical production commits, not necessarily exhaustive','Injury records are actual observation receipts, not official inactive lists or historical issuance dates','No causal injury effect estimate or tuning']}
for m in ['rushing_yards','receiving_yards']:
    rr=[x for x in rows if x['market']==m]
    out['markets'][m]={'all_matched':score(rr),'last_90_minutes':score([x for x in rr if x['lead_hours']<=1.5]),'last_6_hours':score([x for x in rr if x['lead_hours']<=6]),'verified_starter':score([x for x in rr if x['starter_verified']]),'weekly':{str(w):score([x for x in rr if x['week']==w]) for w in sorted({x['week'] for x in rr})}}
Path('/tmp/publication-audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
