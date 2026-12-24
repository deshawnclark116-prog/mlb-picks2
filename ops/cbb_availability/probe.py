"""Bounded read-only public source discovery; no parser or certified availability."""
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
from hashlib import sha256
from datetime import datetime,timezone
from pathlib import Path
import json
from html.parser import HTMLParser
from contract import SOURCES

MAX_BYTES=4_000_000
HOSTS={"theacc.com","big12sports.com","www.secsports.com","app.hdintelligence.com","par.hdintelligence-app.com"}
class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.iframes=[];self.scripts=0;self.in_title=False;self.title=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if tag=="iframe" and d.get("src"):
            u=urlsplit(d["src"])
            if u.hostname in HOSTS:
                self.iframes.append(d["src"])
        if tag=="script":self.scripts+=1
        if tag=="title":self.in_title=True
    def handle_endtag(self,tag):
        if tag=="title":self.in_title=False
    def handle_data(self,data):
        if self.in_title:self.title.append(data)

def fetch(label,url,out):
    result={"label":label,"url":url,"certification":"RAW_DOCUMENT_ONLY_NO_STATUS_PARSE"}
    try:
        if urlsplit(url).scheme!="https" or urlsplit(url).hostname not in HOSTS:
            raise ValueError("source outside allowlist")
        with urlopen(Request(url,headers={"User-Agent":"CBBAvailabilityResearch/1.0","Accept":"text/html,application/xhtml+xml"}),timeout=12) as r:
            final=r.geturl()
            if urlsplit(final).hostname not in HOSTS:raise ValueError("unexpected redirect")
            data=r.read(MAX_BYTES+1)
            if len(data)>MAX_BYTES:raise ValueError("document too large")
            status=r.status
            ctype=r.headers.get("Content-Type","")
        result.update(retrieved_utc=datetime.now(timezone.utc).isoformat(),http_status=status,
                      final_url=final,content_type=ctype,byte_count=len(data),sha256=sha256(data).hexdigest())
        p=out/(label+".html")
        with p.open("xb") as f:f.write(data)
        parser=Inspect();parser.feed(data.decode("utf-8",errors="replace"))
        result.update(title=" ".join(parser.title).strip()[:200],embedded_public_urls=parser.iframes,scripts=parser.scripts)
    except Exception as e:
        result.update(error=type(e).__name__,error_detail=str(e)[:200])
    return result
if __name__=="__main__":
    out=Path("cbb_availability_probe");out.mkdir(exist_ok=False)
    result=[fetch(conf+"_"+kind,details[kind],out) for conf,details in SOURCES.items() for kind in ("page","embed")]
    (out/"manifest.json").write_text(json.dumps(result,indent=2,sort_keys=True))
    print("CBB_PUBLIC_SOURCE_PROBE",json.dumps(result,sort_keys=True))
