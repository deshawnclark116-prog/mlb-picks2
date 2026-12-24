"""One-time public archive discovery. No login, secrets, odds, or production changes."""
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
from hashlib import sha256
from datetime import datetime, timezone
import asyncio
import json
import re
from playwright.async_api import async_playwright

ARCHIVES={
 "ACC":("https://theacc.com/sports/2025/12/29/availability-reporting-mbb-archive.aspx","https://app.hdintelligence.com/?conf=ACC&source=ACC&sport=Men%27s+Basketball&type=archive"),
 "BIG12":("https://big12sports.com/sports/2026/1/1/MBBreportarchive.aspx","https://app.hdintelligence.com/?conf=B12&source=B12&sport=Men%27s+Basketball&type=archive"),
 "SEC":("https://www.secsports.com/mbbreports-archive","https://par.hdintelligence-app.com/?source=SECarchiveMBB"),
}
SENSITIVE=re.compile(r"authorization|cookie|password|secret|token|api.?key|signature|credential",re.I)
ANALYTICS=re.compile(r"google-analytics|doubleclick|googletag|facebook|segment\.io|sentry|hotjar|scorecardresearch|clarity|analytics",re.I)
TARGET="2026-02-14"

def now():return datetime.now(timezone.utc).isoformat()
def safe_url(url):
    u=urlsplit(url)
    return not u.username and not u.password and not any(SENSITIVE.search(k) for k,_ in parse_qsl(u.query))
def shape(o,depth=0):
    if depth>2:return type(o).__name__
    if isinstance(o,list):return {"type":"list","n":len(o),"first":shape(o[0],depth+1) if o else None}
    if isinstance(o,dict):return {"type":"dict","keys":list(o)[:30],"children":{k:shape(v,depth+1) for k,v in list(o.items())[:12] if isinstance(v,(dict,list))}}
    return type(o).__name__

async def inspect(conf, context, out, public_request):
    referer,url=ARCHIVES[conf]
    page=await context.new_page()
    events=[];tasks=[];candidates=[];errors=[]
    async def response(r):
        q=r.request
        if q.resource_type not in ("xhr","fetch") or ANALYTICS.search(r.url):
            return
        rec={"url":r.url if safe_url(r.url) else "[redacted sensitive query]","method":q.method,"status":r.status,"observed_utc":now(),"type":q.resource_type}
        try:
            headers=await r.all_headers()
            rec["content_type"]=headers.get("content-type","")
            # Do not retain authorization, cookies, client tokens, or query secrets.
            reqh=await q.all_headers()
            rec["public_origin"]=reqh.get("origin")
            rec["public_referer"]=reqh.get("referer") if safe_url(reqh.get("referer","")) else None
            rec["has_authorization"]=bool(reqh.get("authorization"))
            rec["has_cookie"]=bool(reqh.get("cookie"))
            if q.method=="POST":
                try:
                    obj=q.post_data_json
                    rec["post_shape"]=shape(obj)
                    # No POST replay (could be a mutation).
                except Exception:pass
            if r.ok and safe_url(r.url) and "json" in rec["content_type"].lower():
                body=await r.body()
                if len(body)<=4_000_000:
                    parsed=json.loads(body)
                    rec["bytes"]=len(body);rec["sha256"]=sha256(body).hexdigest()
                    rec["shape"]=shape(parsed)
                    # Only publicly accessed non-authenticated data responses; no secret-bearing headers.
                    if not rec["has_authorization"] and (not rec["has_cookie"] or any(k in r.url.lower() for k in ("/get-archive-public","/archiveaccmbb","/archiveb12mbb","/archivebig12mbb"))):
                        n=len(candidates)
                        p=out/f"{conf}_xhr_{n}.json"
                        p.write_bytes(body)
                        rec["artifact"]=p.name
                        if q.method=="GET" and not rec["has_cookie"]:
                            candidates.append((rec,parsed))
                        else:
                            candidates.append((None,parsed))
        except Exception as exc:rec["capture_error"]=type(exc).__name__
        events.append(rec)
    def on_response(r):tasks.append(asyncio.create_task(response(r)))
    page.on("response",on_response)
    context.on("page",lambda p:p.on("response",on_response))
    page.on("pageerror",lambda e:errors.append(str(e)[:200]))
    log={}
    try:
        await page.goto(url,referer=referer,wait_until="domcontentloaded",timeout=30000)
        await page.wait_for_timeout(4500)
        async def snapshot(label):
            controls=await page.locator("select,input,button,[role=combobox]").evaluate_all("""els=>els.slice(0,45).map(e=>({tag:e.tagName,type:e.type||null,label:e.getAttribute('aria-label'),placeholder:e.getAttribute('placeholder'),text:(e.innerText||'').slice(0,180),value:e.value||null,options:e.tagName==='SELECT'?[...e.options].slice(0,220).map(o=>({v:o.value,t:o.text})):null}))""")
            body=await page.locator("body").inner_text(timeout=4000)
            log[label]={"controls":controls,"body_excerpt":body[:1600],"body_chars":len(body)}
            (out/f"{conf}_{label}.txt").write_text(body)
            await page.screenshot(path=str(out/f"{conf}_{label}.png"),full_page=False)
        await snapshot("initial")
        # First choose 2025-26 season if explicitly exposed in a native select.
        selects=page.locator("select")
        for i in range(min(await selects.count(),8)):
            s=selects.nth(i)
            options=await s.locator("option").evaluate_all("els=>els.map(o=>({v:o.value,t:o.text}))")
            opt=next((o for o in options if re.search(r"2025\s*[-–/]\s*26(?:26)?|2025\s*[-–/]\s*2026",o["t"]) and o["v"]),None)
            if opt:
                await s.select_option(value=opt["v"]);await page.wait_for_timeout(1800);log["season_choice"]=opt;break
        selected=False
        for i in range(min(await selects.count(),10)):
            s=selects.nth(i)
            options=await s.locator("option").evaluate_all("els=>els.map(o=>({v:o.value,t:o.text}))")
            opt=next((o for o in options if re.search(r"2026-02-14|02/14/2026|2/14/26|Feb(?:ruary)?\s+14(?:,?\s+2026)?",o["t"]+" "+o["v"],re.I) and o["v"]),None)
            if opt:
                await s.select_option(value=opt["v"]);await page.wait_for_timeout(2000);log["date_choice"]=opt;selected=True;break
        if not selected:
            date_input=page.locator("input[type=date]")
            if await date_input.count()==1:
                await date_input.fill(TARGET);await page.wait_for_timeout(2000);log["date_choice"]=TARGET;selected=True
        # Custom comboboxes: only click an exposed exact archive date option.
        if not selected:
            cb=page.get_by_role("combobox")
            if await cb.count()==1:
                await cb.click(timeout=3000);await page.wait_for_timeout(500)
                opts=page.get_by_role("option")
                log["combobox_options"]=(await opts.all_text_contents())[:220]
                for k,t in enumerate(log["combobox_options"]):
                    if re.search(r"2026-02-14|02/14/2026|2/14/26|Feb(?:ruary)?\s+14",t,re.I):
                        await opts.nth(k).click();await page.wait_for_timeout(1600);log["date_choice"]=t;selected=True;break
        # If there is a visible "Search" or "Apply" button only after setting date, submit archive filter.
        if selected:
            btn=page.get_by_role("button",name=re.compile(r"^(apply|search|show reports|view reports)$",re.I))
            if await btn.count()==1:
                await btn.click(timeout=3000);await page.wait_for_timeout(1800)
        await snapshot("after_selection")
        earlier=page.get_by_role("button",name="View Seasons Prior to 2026",exact=True)
        if await earlier.count()==1 and await earlier.is_visible():
            await earlier.click(timeout=6000)
            await page.wait_for_timeout(3500)
            if len(context.pages)>1:
                page=context.pages[-1]
                await page.wait_for_load_state("domcontentloaded",timeout=15000)
                await page.wait_for_timeout(3000)
            log["older_archive_url"]=page.url if safe_url(page.url) else "[redacted]"
            await snapshot("older_archive")
            # Old archive may expose a season or date dropdown. Prefer the
            # exact date if available; never invent a selector or endpoint.
            for i in range(min(await page.locator("select").count(),8)):
                loc=page.locator("select").nth(i)
                opts=await loc.locator("option").evaluate_all("els=>els.map(o=>({v:o.value,t:o.text}))")
                opt=next((o for o in opts if re.search(r"2026-02-14|02/14/2026|2/14/26|Feb(?:ruary)?\s+14|14\s+Feb",o["t"]+" "+o["v"],re.I) and o["v"]),None)
                if opt:
                    await loc.select_option(value=opt["v"]);await page.wait_for_timeout(1500);log["older_date_choice"]=opt;break
            await snapshot("older_after_selection")
    except Exception as e:log["error"]=repr(e)[:400]
    finally:
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        await page.close()
    # Replay exactly observed public GET endpoints with no authenticated session.
    replay=[];seen=set()
    for rec,parsed in candidates:
        if not rec or rec["url"] in seen or len(seen)>=6 or rec["url"].endswith("/api/archivesecmbb"):continue
        seen.add(rec["url"])
        # Referrer/Origin are public browser context headers, never credentials.
        hdr={k:v for k,v in {"Referer":rec["public_referer"],"Origin":rec["public_origin"],"Accept":"application/json"}.items() if v}
        try:
            rr=await public_request.get(rec["url"],headers=hdr,timeout=12000,max_redirects=0)
            b=await rr.body()
            result={"url":rec["url"],"status":rr.status,"content_type":rr.headers.get("content-type",""),"retrieved_utc":now(),"bytes":len(b),"sha256":sha256(b).hexdigest(),"same_sha":sha256(b).hexdigest()==rec["sha256"]}
            if rr.ok and "json" in result["content_type"].lower() and len(b)<=4_000_000:
                parsed2=json.loads(b);result["shape"]=shape(parsed2)
                p=out/f"{conf}_replay_{len(replay)}.json";p.write_bytes(b);result["artifact"]=p.name
            replay.append(result)
        except Exception as exc:replay.append({"url":rec["url"],"error":type(exc).__name__})
    return {"conference":conf,"observed_utc":now(),"archive_url":referer,"embed_url":url,"view":log,"network":events,"replay":replay,"page_errors":errors[:8],"certification":"HISTORICAL_DISCOVERY_ONLY"}

async def main():
    out=Path("cbb_archive_trace");out.mkdir(exist_ok=False)
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(headless=True)
        async def one(conf):
            async with await browser.new_context(viewport={"width":1280,"height":900},accept_downloads=False) as ctx:
                public_request=await pw.request.new_context()
                try:result=await inspect(conf,ctx,out,public_request)
                finally:await public_request.dispose()
                (out/f"{conf}_manifest.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
                print("CBB_ARCHIVE_TRACE",json.dumps(result,ensure_ascii=False))
        await asyncio.gather(*(one(conf) for conf in ARCHIVES))
        await browser.close()
if __name__=="__main__":asyncio.run(main())
