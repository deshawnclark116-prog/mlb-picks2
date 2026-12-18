#!/usr/bin/env python3
"""Research-only discovery of public CBB player-availability reports.
No scraping private APIs; ordinary public rendered pages and their report frames.
A missing/empty page NEVER means available. No model probabilities are changed.
"""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import argparse, json, hashlib, re

SOURCES = {
    "ACC_current": "https://theacc.com/sports/2025/12/29/availability-reporting-mbb.aspx",
    "ACC_archive": "https://theacc.com/sports/2025/12/29/availability-reporting-mbb-archive.aspx",
    "B12_current": "https://big12sports.com/sports/2026/1/1/MBBreporting.aspx",
    "B12_archive": "https://big12sports.com/sports/2026/1/1/MBBreportarchive.aspx",
    "SEC_current": "https://www.secsports.com/mbbreports",
    "MW_current": "https://themw.com/sports/2026/6/8/mbb-reports.aspx",
    "BIGEAST_2025_26_archive": "https://www.bigeast.com/sports/2025/11/26/2526_mbb_availability_reports.aspx",
}
REPORT_HOSTS={"app.hdintelligence.com","par.hdintelligence-app.com"}
def allowed(url, source):
    host=urlparse(url).hostname
    return host in REPORT_HOSTS or host==urlparse(source).hostname
def snapshot(page, name, url, out):
    result={"source":name,"url":url,"captured_utc":datetime.now(timezone.utc).isoformat(),"status":"UNKNOWN","frames":[]}
    try:
        response=page.goto(url,wait_until="domcontentloaded",timeout=25000)
        result["http_status"]=response.status if response else None
        # Wait for ordinary public report UI and frames; no authentication or challenge bypass.
        page.wait_for_timeout(5000)
        for n,frame in enumerate(page.frames):
            if not allowed(frame.url,url):continue
            try:
                raw=frame.locator("body").inner_text(timeout=6000).strip()
                if not raw:continue
                # Report pages often have policy text, empty reports or archived results;
                # these are NOT verified availability rows. Preserve provenance for human inspection.
                payload=raw.encode("utf-8")
                filename=f"{name}_{n}.txt";(out/filename).write_bytes(payload)
                result["frames"].append({"url":frame.url,"text_file":filename,"sha256":hashlib.sha256(payload).hexdigest(),"characters":len(raw),"status_mentions":len(re.findall(r"\b(out|questionable|doubtful|game.time decision)\b",raw,re.I))})
            except Exception as ex:result.setdefault("frame_errors",[]).append(str(ex)[:400])
        if result["http_status"]==200 and result["frames"]:result["status"]="PAGE_CAPTURED_UNVERIFIED"
    except Exception as ex:result["error"]=str(ex)[:400]
    result["finished_utc"]=datetime.now(timezone.utc).isoformat()
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        results=[]
        for name,url in SOURCES.items():
            page=b.new_page()
            results.append(snapshot(page,name,url,a.out));page.close()
        b.close()
    (a.out/"source_probe.json").write_text(json.dumps(results,indent=2)+"\n")
    print("CONFERENCE_SOURCE_PROBE "+json.dumps(results))
if __name__=="__main__":main()
