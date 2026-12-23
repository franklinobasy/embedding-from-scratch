"""Download arXiv titles and abstracts as (query, document) pairs."""
import json, re, time, urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
CATEGORIES = ["cs.CL", "cs.IR", "cs.LG", "cs.DB", "physics.chem-ph", "eess.SY"]
PER_CALL = 2000          # arXiv allows up to 2,000 results per request
CALLS_PER_CATEGORY = 2   # 4,000 papers per category

def clean(text):
    return re.sub(r"\s+", " ", text).strip()

def fetch(category, start):
    query = urllib.parse.urlencode({
        "search_query": f"cat:{category}", "start": start,
        "max_results": PER_CALL, "sortBy": "submittedDate", "sortOrder": "descending",
    })
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=120) as resp:
                root = ET.fromstring(resp.read())
            break
        except urllib.error.HTTPError as err:
            if err.code not in (429, 503):
                raise
            time.sleep(30 * (attempt + 1))  # back off when rate-limited
    else:
        raise RuntimeError(f"arXiv kept refusing {category} at {start}")
    for entry in root.findall("a:entry", NS):
        yield {
            "id": entry.findtext("a:id", namespaces=NS).rsplit("/", 1)[-1],
            "category": category,
            "title": clean(entry.findtext("a:title", namespaces=NS)),
            "abstract": clean(entry.findtext("a:summary", namespaces=NS)),
        }

seen = set()
with open("../data/arxiv.jsonl", "w") as out:
    for category in CATEGORIES:
        for call in range(CALLS_PER_CATEGORY):
            for paper in fetch(category, call * PER_CALL):
                key = paper["id"].split("v")[0]
                if key in seen or len(paper["abstract"]) < 200:
                    continue
                seen.add(key)
                out.write(json.dumps(paper) + "\n")
            time.sleep(3)  # arXiv asks for a 3-second pause between calls
print(f"kept {len(seen)} unique papers")
