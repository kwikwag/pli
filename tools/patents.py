#!/usr/bin/env python3
"""Small Google Patents helper.

  gp.py search "<query>" [pages]   -> one line per hit: number | priority | assignee | title
  gp.py claims <PUBNUM> [...]      -> status, expiry, and independent claims of each patent
"""
import html, json, os, re, sys, time, urllib.parse, urllib.request

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
os.makedirs(CACHE, exist_ok=True)


def fetch(url, name):
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            data = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")
            open(path, "w", encoding="utf-8").write(data)
            time.sleep(0.7)
            return data
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"fetch failed {url}: {err}")


def search(q, pages=1):
    out = []
    for p in range(pages):
        inner = f"q={q}&num=100&page={p}"
        url = "https://patents.google.com/xhr/query?url=" + urllib.parse.quote(inner, safe="") + "&exp="
        name = "q_" + re.sub(r"[^A-Za-z0-9]+", "_", inner)[:180] + ".json"
        try:
            js = json.loads(fetch(url, name))
        except Exception as e:  # noqa: BLE001
            print("search error", e, file=sys.stderr)
            break
        for cl in js["results"].get("cluster", []):
            for r in cl.get("result", []):
                pt = r["patent"]
                out.append((pt.get("publication_number"), pt.get("priority_date"), (pt.get("assignee") or "")[:28],
                            html.unescape(re.sub("<[^>]+>", "", pt.get("title", ""))).strip()))
        if p + 1 >= js["results"].get("total_num_pages", 0):
            break
    return out


def strip(s):
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def patent(num):
    page = fetch(f"https://patents.google.com/patent/{num}/en", f"p_{num}.html")
    title = strip(re.search(r"<title>(.*?)</title>", page, re.S).group(1))
    info = {}
    for key in ("priorityDate", "filingDate", "publicationDate"):
        m = re.search(rf'itemprop="{key}"[^>]*>([^<]+)', page)
        info[key] = m.group(1).strip() if m else ""
    m = re.search(r'itemprop="legalStatusIfi"[^>]*>\s*<span[^>]*itemprop="status"[^>]*>([^<]+)', page)
    if not m:
        m = re.search(r'itemprop="status"[^>]*>([^<]+)', page)
    info["status"] = m.group(1).strip() if m else ""
    evs = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))) for m in re.finditer(r'<dd itemprop="events"(.*?)</dd>', page, re.S)]
    info["expiry"] = ""
    keep = []
    for e in evs:
        mm = re.search(r"(\d{4}-\d{2}-\d{2}) (Anticipated expiration|Adjusted expiration)", e)
        if mm:
            info["expiry"] = mm.group(1) + (" (adj)" if "Adjusted" in e else "")
        if re.search(r"Expired|Lapse|lapsed|Abandon|Withdrawn|Ceased|Status (Active|Expired)|litigation", e):
            keep.append(e.replace("itemscope repeat>", "").strip()[:90])
    m = re.search(r'itemprop="assigneeCurrent"[^>]*>([^<]+)', page) or re.search(r'itemprop="assigneeOriginal"[^>]*>([^<]+)', page)
    info["assignee"] = m.group(1).strip() if m else ""
    info["events"] = " || ".join(dict.fromkeys(keep))[:400]
    claims_sec = re.search(r'<section itemprop="claims".*?</section>', page, re.S)
    indep = []
    if claims_sec:
        for c in re.findall(r'<div[^>]*class="claim"[^>]*>(.*?)</div>\s*</div>', claims_sec.group(0), re.S):
            if "claim-ref" in c:
                continue
            t = strip(c)
            if t:
                indep.append(t)
        if not indep:  # fallback: plain text claims
            indep = [strip(claims_sec.group(0))[:4000]]
    return title, info, indep


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "search":
        for row in search(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1):
            print(" | ".join(str(x) for x in row))
    elif cmd == "claims":
        maxlen = int(os.environ.get("MAXLEN", "1800"))
        for num in sys.argv[2:]:
            try:
                title, info, indep = patent(num)
            except Exception as e:  # noqa: BLE001
                print(f"=== {num}: ERROR {e}\n")
                continue
            print(f"=== {title}")
            print(f"    assignee={info['assignee']} priority={info['priorityDate']} status={info['status']} expiry={info['expiry']}")
            if info["events"]:
                print(f"    events: {info['events']}")
            for i, c in enumerate(indep):
                print(f"  [indep {i+1}] {c[:maxlen]}")
            print()
