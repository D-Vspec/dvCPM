#!/usr/bin/env python3
"""Daily Feed for Trilium: Hacker News, Lobsters, SRE Weekly, company blogs (Cloudflare, Meta, NVIDIA, Google Research,
Discord), Hugging Face Daily Papers. Stdlib only.

Trilium layout (found by label, created if missing):
  Daily Feed (#dailyFeedRoot)
    (template) Feed Item (#feedTemplate, at the bottom): promoted boolean "Keep" checkbox
    2026-12-08 Tue (#feedDay=2026-12-08, book view)
      one small note per item (#feedItem #kind=postmortem|blog|paper #pageUrl, ~template)
Tick Keep on an item -> within 5 min it moves to Knowledge Base/Blogs (blogs, postmortems) or
Knowledge Base/Papers (papers), upgraded to full article text / abstract + PDF. Days older than 14 days are deleted.

  python3 digest.py --daily   service loop: keeps every 5 min, today's feed once it's past 07:00
  python3 digest.py --once    build today's feed now (if missing) and process keeps
  python3 digest.py --test    self-check
"""
import concurrent.futures as cf, datetime as dt, email.utils, html, json, os, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import saver  # etapi(), fetch(), build(), attach_pdf(), label()
import websearch_mcp as w

# Curated sources instead of a company list: small companies surface through HN/Lobsters votes.
FEEDS = {
    "Lobsters": "https://lobste.rs/t/devops,distributed,scaling,databases,networking.rss",
    "SRE Weekly": "https://sreweekly.com/feed/",  # hand-picked incident writeups, weekly
    "Cloudflare": "https://blog.cloudflare.com/rss/",  # always: best public outage writeups
    "Meta Engineering": "https://engineering.fb.com/feed/",
    "NVIDIA": "https://developer.nvidia.com/blog/feed",
    "Google Research": "https://research.google/blog/rss/",  # Google Developers' feed has no dates, so it's left out
    "Discord": "https://discord.com/blog/rss.xml",
}
CAP = {"Lobsters": 8, "SRE Weekly": 1, "Cloudflare": 3, "Hacker News": 12, "Meta Engineering": 2, "NVIDIA": 2,
       "Google Research": 2, "Discord": 1}  # non-postmortem posts per source per day
# company blogs post every few days, so the 3-day window missed most of them; seen.json stops repeats
SLOW, SLOW_DAYS = {"Cloudflare", "Meta Engineering", "NVIDIA", "Google Research", "Discord"}, 10
HN_POINTS = 150
# ponytail: domain blocklist for HN news/social noise; swap for a MiniCPM relevance check if it still lets junk in
HN_SKIP = re.compile(r"(^|\.)(twitter|x|nytimes|wsj|bloomberg|reuters|theguardian|bbc|cnn|washingtonpost|newrepublic|apnews|"
                     r"ft|economist|theverge|politico|axios|cnbc|youtube|reddit|tldrdailynews|nbcnews|foxnews|npr|"
                     r"theatlantic|vox|businessinsider|forbes)\.(com|co\.uk|org|net)$")
# ponytail: keyword heuristic; a title like "Incident.io integration" counts as a postmortem
POSTMORTEM = re.compile(r"post-?mortem|incident|outage|root cause|disruption|degradation|what we learn|"
                        r"lessons learned|went wrong", re.I)
N_PAPERS, WINDOW_DAYS, KEEP_DAYS, HOUR = 10, 3, 14, 7
STATE = os.environ.get("DIGEST_STATE", "/state/seen.json")
KB = os.environ.get("TRILIUM_PARENT", "yXG361TkEjtn")  # Knowledge Base
A = "{http://www.w3.org/2005/Atom}"
etapi, label, find_own = saver.etapi, saver.label, saver.own_label_note


def log(*a):
    print(dt.datetime.now().strftime("%F %T"), *a, flush=True)


# ---------- sources ----------
def lede(s, n=300):
    s = re.sub(r"\s+", " ", w.strip_tags(re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", s or ""))).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


def parse_date(s):
    s = (s or "").strip()
    try:
        d = email.utils.parsedate_to_datetime(s) if s[:1].isalpha() else dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def parse_feed(data, source):
    """RSS 2.0 or Atom bytes -> [{source, title, url, date, lede}]"""
    root, out = ET.fromstring(data), []
    for it in root.iter("item"):
        out.append({"title": it.findtext("title"), "url": it.findtext("link"), "date": parse_date(it.findtext("pubDate")),
                    "lede": lede(it.findtext("description") or it.findtext("{http://purl.org/rss/1.0/modules/content/}encoded"))})
    for e in root.iter(A + "entry"):
        links = e.findall(A + "link")
        href = next((l.get("href") for l in links if l.get("rel", "alternate") == "alternate"), links[0].get("href") if links else "")
        out.append({"title": e.findtext(A + "title"), "url": href,
                    "date": parse_date(e.findtext(A + "published") or e.findtext(A + "updated")),
                    "lede": lede(e.findtext(A + "summary") or e.findtext(A + "content"))})
    return [dict(i, source=source, title=re.sub(r"\s+", " ", i["title"] or "").strip(), url=(i["url"] or "").strip())
            for i in out if i["url"] and re.match(r"https?://", i["url"].strip())]


def fetch_posts():
    def one(kv):
        try:
            return parse_feed(saver.fetch(kv[1])[0], kv[0])
        except Exception as e:
            log(f"feed {kv[0]} failed: {e}")
            return []
    with cf.ThreadPoolExecutor(8) as ex:
        return [i for items in ex.map(one, FEEDS.items()) for i in items]


def pick_posts(posts, seen, now):
    """Unseen posts from the last WINDOW_DAYS: postmortems first, then at most CAP[source] per source."""
    window = lambda p: dt.timedelta(SLOW_DAYS if p["source"] in SLOW else WINDOW_DAYS)
    fresh = sorted((p for p in posts if p["url"] not in seen and p["date"] and now - p["date"] < window(p)),
                   key=lambda p: p["date"], reverse=True)
    for p in fresh:
        p["kind"] = "postmortem" if p["source"] == "SRE Weekly" or POSTMORTEM.search(p["title"] + " " + p["lede"]) else "blog"
    blogs, count = [], {}
    for p in fresh:
        if p["kind"] == "blog" and count.get(p["source"], 0) < CAP.get(p["source"], 3):
            count[p["source"]] = count.get(p["source"], 0) + 1
            blogs.append(p)
    return [p for p in fresh if p["kind"] == "postmortem"] + blogs


def hn_stories(now):
    """HN stories over HN_POINTS from the last 24 h, minus news/social domains."""
    since = int((now - dt.timedelta(1)).timestamp())
    q = urllib.parse.urlencode({"tags": "story", "hitsPerPage": 100,
                                "numericFilters": f"points>{HN_POINTS},created_at_i>{since}"})
    out = []
    for h in sorted(json.loads(saver.fetch("https://hn.algolia.com/api/v1/search?" + q)[0])["hits"], key=lambda h: -h["points"]):
        item = hn_item(h)
        if not HN_SKIP.search(urllib.parse.urlparse(item["url"]).hostname or ""):
            out.append(item)
    return out


def hn_item(h):
    """Algolia hit -> feed item. Text posts (Ask HN etc.) carry their body as "text", so the summary never reads
    the thread page, where the 1B model mixed commenters' words into the post."""
    thread = f"https://news.ycombinator.com/item?id={h['objectID']}"
    post = lede(re.sub(r"(?i)<p>", " ", h.get("story_text") or ""), 4000)
    return {"source": "Hacker News", "title": h["title"], "url": h.get("url") or thread,
            "date": dt.datetime.fromtimestamp(h["created_at_i"], dt.timezone.utc), "thread": thread,
            "lede": f"{h['points']} points, {h.get('num_comments') or 0} comments", "text": "" if h.get("url") else post}


def hf_papers(day, seen):
    for back in range(1, 5):  # most recent day with papers (HF skips weekends)
        d = day - dt.timedelta(back)
        papers = json.loads(saver.fetch(f"https://huggingface.co/api/daily_papers?date={d}&limit=100")[0])
        if papers:
            break
    out = []
    for p in sorted(papers, key=lambda p: -p["paper"].get("upvotes", 0)):
        url = f"https://arxiv.org/abs/{p['paper']['id']}"
        if url in seen:
            continue
        org = (p.get("organization") or {}).get("fullname", "")
        out.append({"kind": "paper", "source": org or "Hugging Face Daily Papers", "url": url,
                    "title": re.sub(r"\s+", " ", p["title"]).strip() + (f" [{org}]" if org else ""),
                    "lede": lede(p["paper"].get("ai_summary") or p["paper"].get("summary"), 400),
                    "text": p["paper"].get("summary") or "",
                    "upvotes": p["paper"].get("upvotes", 0), "github": p["paper"].get("githubRepo") or ""})
        if len(out) == N_PAPERS:
            break
    return out


# ---------- PDFs of kept blogs ----------
GOTENBERG = os.environ.get("GOTENBERG_URL", "http://gotenberg:3000")


def pdf_html(title, content):
    """the cleaned article (saver.build's content) as a printable page"""
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>"
            "body{font:11pt/1.55 Georgia,serif;max-width:42em;margin:2em auto;color:#111}"
            "img{max-width:100%;height:auto}pre{white-space:pre-wrap;font-size:9pt}a{color:#124}"
            f"</style></head><body><h1>{html.escape(title)}</h1>{content}</body></html>")


def render_pdf(title, content):
    """HTML -> PDF bytes via Gotenberg's Chromium route (multipart upload of index.html)"""
    boundary = "pifiles" + os.urandom(8).hex()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"index.html\"\r\n"
            f"Content-Type: text/html\r\n\r\n").encode() + pdf_html(title, content).encode() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(GOTENBERG + "/forms/chromium/convert/html", body,
                                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        pdf = r.read()
    if not pdf.startswith(b"%PDF"):
        raise ValueError("gotenberg returned no PDF")
    return pdf


# ---------- Trilium ----------
def find(search, ancestor=None, limit=50):
    q = {"search": search, "limit": limit, "includeArchivedNotes": "true"}  # the template is archived
    if ancestor:
        q["ancestorNoteId"] = ancestor
    return etapi("GET", "/notes?" + urllib.parse.urlencode(q))["results"]


def create(parent, title, content="", type="text", labels=(), pos=None):
    body = {"parentNoteId": parent, "title": title[:200], "type": type, "content": content}
    if pos is not None:
        body["notePosition"] = pos
    note = etapi("POST", "/create-note", body)["note"]
    for k, v in labels:
        label(note["noteId"], k, v)
    return note["noteId"]


def ensure_layout():
    """-> (feed root id, template id, papers folder id, blogs folder id)"""
    root = find_own("dailyFeedRoot") or create(
        "root", "Daily Feed", "<p>New posts and papers every morning. Tick <strong>Keep</strong> on an item to move it "
        "into Knowledge Base (blogs → Blogs, papers → Papers). Days are deleted after 14 days.</p>",
        labels=[("dailyFeedRoot", ""), ("sorted", ""), ("sortDirection", "desc"), ("iconClass", "bx bx-news")])
    tpl = find_own("feedTemplate")
    if not tpl:
        # no #archived to hide it: items inherit all the template's labels, so they'd be hidden too.
        # "(" sorts after the date titles in the desc-sorted feed, so it sits at the bottom.
        tpl = create(root, "(template) Feed Item", labels=[("feedTemplate", ""), ("template", ""),
                                                         ("label:keep", "promoted,alias=Keep,single,boolean")])
    papers = find_own("kbPapers") or create(
        KB, "Papers", labels=[("kbPapers", ""), ("kbCategory", "3"), ("iconClass", "bx bx-file")])
    blogs = find_own("clipperInbox")
    return root, tpl, papers, blogs


def item_html(i):
    a = lambda u: f'<a href="{html.escape(u)}">{html.escape(u)}</a>' if re.match(r"https?://", u or "") else ""
    meta = [html.escape(i["source"])] + ([i["date"].astimezone().strftime("%d %b")] if i.get("date") else [])
    meta += [f"{i['upvotes']} upvotes"] if "upvotes" in i else []
    body = f"<p><em>{' · '.join(meta)}</em></p>"
    body += f"<p><strong>Summary (MiniCPM):</strong> {html.escape(i['summary'])}</p>" if i.get("summary") else ""
    body += f"<p>{html.escape(i['lede'])}</p><p>{a(i['url'])}</p>"
    body += f"<p>Discussion: {a(i['thread'])}</p>" if i.get("thread") and i["thread"] != i["url"] else ""
    return body + (f"<p>Code: {a(i['github'])}</p>" if i.get("github") else "")


LLM = os.environ.get("MINICPM_URL", "http://minicpm:8080/v1/chat/completions")
PROMPT = ("You summarize articles for a busy software engineer. In 2-3 plain sentences say what the article is "
          "about and the key takeaway (for an incident: what broke and why). No preamble, no lists.")


def article_text(i):
    """Text to summarize: the abstract for papers, else the page's text; the feed lede if the page can't be read."""
    if i.get("text"):
        return i["text"]
    try:
        data, ctype = saver.fetch(i["url"])
        if ctype in ("text/html", "application/xhtml+xml"):
            return w.page_text(data.decode("utf-8", "replace"))[:4000]
    except Exception:
        pass
    return i["lede"]


def summary_lora():
    """per-request adapter scales: only the summary adapter on, if the server has one loaded; None = server default"""
    req = urllib.request.Request(LLM.replace("/v1/chat/completions", "/lora-adapters"),
                                 headers={"Authorization": "Bearer " + os.environ.get("LLAMA_API_KEY", "")})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            ads = json.load(r)
    except Exception:
        return None
    lora = [{"id": a["id"], "scale": float("summary" in os.path.basename(a["path"]))} for a in ads]
    return lora if any(a["scale"] for a in lora) else None


def summarize(i, lora=None):
    """2-3 sentence MiniCPM summary, or "" (model busy/down, or nothing to read)."""
    text = article_text(i)
    if len(text) < 200:
        return ""
    body = {"messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": f"Title: {i['title']}\n\n{text}"}],
            "max_tokens": 150, "temperature": 0}  # 0: same article, same summary (0.3 flipped facts run to run)
    if lora:
        body["lora"] = lora
    req = urllib.request.Request(LLM, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("LLAMA_API_KEY", "")})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)["choices"][0]["message"]["content"] or ""
    except Exception as e:
        log(f"summary failed for {i['url']}: {e}")
        return ""
    out = re.sub(r"^\s*(\*\*)?summary(\*\*)?:?\s*", "", re.sub(r"\s+", " ", out), flags=re.I).strip()
    return "" if out.upper().startswith("SKIP") else out  # summary adapter: the page wasn't the article


ICON = {"postmortem": "bx bx-error-alt", "blog": "bx bx-globe", "paper": "bx bx-file"}
MARK = {"postmortem": "🔥 ", "blog": "", "paper": "📄 "}


def run_daily(today=None):
    today = today or dt.date.today()
    root, tpl, _, _ = ensure_layout()
    cutoff = str(today - dt.timedelta(KEEP_DAYS))
    for old in find(f'#feedDay<"{cutoff}"', root):
        etapi("DELETE", f"/notes/{old['noteId']}")  # kept items were moved out already
        log(f"deleted old feed day {old['title']}")
    if find(f'#feedDay="{today}"', root):
        return  # already built today
    seen = json.load(open(STATE)) if os.path.exists(STATE) else []
    seen_set, now = set(seen), dt.datetime.now(dt.timezone.utc)
    try:
        hn = hn_stories(now)
    except Exception as e:
        hn = log(f"hacker news failed: {e}") or []
    items = pick_posts(fetch_posts() + hn, seen_set, now) + hf_papers(today, seen_set)
    day = create(root, today.strftime("%Y-%m-%d %a"), type="book",
                 labels=[("feedDay", str(today)), ("iconClass", "bx bx-calendar")])
    for n, i in enumerate(items):
        title = MARK[i["kind"]] + (i["title"] if i["kind"] == "paper" else f"{i['source']}: {i['title']}")
        i["nid"] = nid = create(day, title, item_html(i), pos=10 * (n + 1), labels=[
            ("feedItem", ""), ("kind", i["kind"]), ("pageUrl", i["url"]), ("iconClass", ICON[i["kind"]])])
        etapi("POST", "/attributes", {"noteId": nid, "type": "relation", "name": "template", "value": tpl})
    json.dump((seen + [i["url"] for i in items])[-5000:], open(STATE, "w"))
    log(f"feed {today}: {sum(i['kind'] == 'postmortem' for i in items)} postmortems, "
        f"{sum(i['kind'] == 'blog' for i in items)} posts, {sum(i['kind'] == 'paper' for i in items)} papers")
    done, lora = 0, summary_lora()
    log(f"summary adapter: {'on' if lora else 'none loaded, server default'}")
    for i in items:  # notes are already visible; summaries fill in at ~25 s each (-np 1: chat waits meanwhile)
        i["summary"] = summarize(i, lora)
        if i["summary"]:
            etapi("PUT", f"/notes/{i['nid']}/content", item_html(i).encode(), "text/plain")
            done += 1
    log(f"summaries: {done}/{len(items)}")


def process_keeps():
    hits = [n for n in find("#feedItem #keep=true") if any(a["name"] == "keep" and a["value"] == "true" for a in n["attributes"])]
    if not hits:
        return
    _, _, papers, blogs = ensure_layout()
    for n in hits:
        nid, attrs = n["noteId"], {a["name"]: a for a in n["attributes"] if a["noteId"] == n["noteId"]}
        kind, url = attrs.get("kind", {}).get("value", "blog"), attrs.get("pageUrl", {}).get("value", "")
        target = papers if kind == "paper" else blogs
        try:  # upgrade to the full article / abstract + PDF; on failure keep the short version
            b = saver.build(url)
            card = etapi("GET", f"/notes/{nid}/content").decode()  # keeps the summary
            etapi("PUT", f"/notes/{nid}/content", (card + f"<hr><p><em>Kept from Daily Feed on {dt.date.today()}</em></p>"
                                                    + b["content"]).encode(), "text/plain")
            title = re.sub(r"^\W+", "", n["title"])  # drop the 📄/🔥 marker
            if b["pdf"]:  # arXiv paper or a link to a PDF
                saver.store_pdf(nid, b["pdf"], title, "papers", url)
            else:
                try:
                    saver.store_pdf(nid, render_pdf(title, b["content"]), title, "blogs", url)
                except Exception as e:  # the note itself is fine; only the PDF copy is missing
                    label(nid, "keepError", f"pdf: {e}"[:200])
        except Exception as e:
            label(nid, "keepError", str(e)[:200])
        etapi("POST", "/branches", {"noteId": nid, "parentNoteId": target})
        for bid in n["parentBranchIds"]:
            if not bid.startswith(target + "_"):
                etapi("DELETE", f"/branches/{bid}")
        for name in ("feedItem", "keep", "template"):
            if name in attrs:
                etapi("DELETE", f"/attributes/{attrs[name]['attributeId']}")
        label(nid, "clipType", "page")
        label(nid, "savedBy", "digest")
        log(f"kept {n['title']} -> {'Papers' if target == papers else 'Blogs'}")


def main():
    if "--test" in sys.argv:
        return test()
    if "--once" in sys.argv:
        run_daily()
        return process_keeps()
    while True:  # ponytail: one loop, 5-min polling; Trilium has no outbound webhooks for label changes
        try:
            process_keeps()
            if dt.datetime.now().hour >= HOUR:
                run_daily()  # no-op once today's note exists; a late start (reboot) still builds it
        except Exception as e:
            log(f"error: {e!r}")
        time.sleep(300)


def test():
    rss = b"""<rss><channel><item><title>Oct 3 outage: root cause</title><link>https://ex.com/a</link>
      <pubDate>Mon, 07 Dec 2026 01:00:00 GMT</pubDate><description>&lt;p&gt;We broke &lt;b&gt;DNS&lt;/b&gt;.&lt;/p&gt;</description></item>
      <item><title>x</title><link>javascript:alert(1)</link></item></channel></rss>"""
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>New  thing</title><link rel="alternate" href="https://ex.com/b"/>
      <published>2026-12-06T10:00:00Z</published><summary>Hi</summary></entry></feed>"""
    r, a = parse_feed(rss, "Ex"), parse_feed(atom, "Ex")
    assert [i["url"] for i in r] == ["https://ex.com/a"] and r[0]["lede"] == "We broke DNS.", r
    assert a[0]["title"] == "New thing" and a[0]["date"].day == 6, a
    now = dt.datetime(2026, 12, 7, 12, tzinfo=dt.timezone.utc)
    blogs = [dict(a[0], url=f"https://ex.com/{k}") for k in range(5)]
    picked = pick_posts(blogs + r + [dict(a[0], url="https://ex.com/old", date=now - dt.timedelta(9))], {"https://ex.com/0"}, now)
    assert picked[0]["kind"] == "postmortem" and len(picked) == 1 + 3, [p["url"] for p in picked]  # default cap 3
    meta = dict(a[0], source="Meta Engineering", url="https://ex.com/meta", date=now - dt.timedelta(6))
    assert pick_posts([meta], set(), now) == [meta] and not pick_posts([dict(meta, source="Lobsters")], set(), now)
    assert HN_SKIP.search("x.com") and HN_SKIP.search("www.nytimes.com") and not HN_SKIP.search("dropbox.com") \
        and not HN_SKIP.search("ft.dev")
    assert "<i>" not in item_html({"source": "s", "lede": "", "url": "", "summary": "<i>x"})
    h = item_html({"source": "<b>", "lede": "<script>", "url": "javascript:x", "github": "https://g.com/r"})
    assert "<script>" not in h and "<b>" not in h and "javascript" not in h and 'href="https://g.com/r"' in h, h
    assert lede("word " * 100, 20).endswith(" …")
    page = pdf_html("A <b>post</b>", "<p>Body</p>")
    assert "<h1>A &lt;b&gt;post&lt;/b&gt;</h1><p>Body</p>" in page and "<meta charset='utf-8'>" in page
    ask = hn_item({"objectID": "1", "title": "Ask HN: x", "story_text": "First.<p>Second &amp; more", "points": 9,
                   "created_at_i": 0})
    assert ask["url"].endswith("id=1") and ask["text"] == "First. Second & more", ask
    assert hn_item({"objectID": "2", "title": "t", "url": "https://ex.com", "story_text": "", "points": 9,
                    "created_at_i": 0})["text"] == ""  # link posts: summarize the linked page
    print("ok")


if __name__ == "__main__":
    main()
