#!/usr/bin/env python3
"""Dataset for the summary adapter (digest.py's Daily Feed summaries). Stdlib only.

  python3 train/gen_summ.py --collect       # 1. fetch real articles -> train/data/summ_articles.jsonl
  python3 train/gen_summ.py [--max-calls N]  # 2. teacher summaries -> summ_examples.jsonl (+ summ_eval.jsonl held out)

Articles are public pages from the digest's own sources (HF Daily Papers abstracts, HN stories over 100 points,
the digest feeds), turned into model input by digest.py's own code (hn_item, article_text), so training sees
exactly what the Pi sees. Only public article text goes to the teacher. Filter: every number in a summary must
appear in the article; first/second person, preambles and over-long summaries are dropped.
Resumable: both steps skip what's already on disk; kill it any time and rerun the same command to continue
(e.g. python3 train/gen_summ.py --style long --max-calls 2300 in the next off-peak window).
"""
import argparse, datetime as dt, hashlib, json, os, random, re, sys, threading, urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import digest as D  # noqa: E402
import saver  # noqa: E402
from gen import Teacher, numbers_ok  # noqa: E402

DATA = os.path.join(HERE, "data")
ARTICLES, EXAMPLES, EVAL, RAW = (os.path.join(DATA, f) for f in
                                 ("summ_articles.jsonl", "summ_examples.jsonl", "summ_eval.jsonl", "summ_raw.jsonl"))
N_PAPERS, N_HN_DAYS, N_EVAL = 600, 45, 40

SHORT = """- 2 plain sentences, at most 45 words: what it is about, then the single most important result or takeaway.
  At most two numbers. A small model learns from this: fewer facts means fewer facts it can mix up."""
# --style long: same coverage, lower density (one simple fact per sentence), for comparison with SHORT
LONG = """- Up to 100 words in short, simple sentences, one fact per sentence: first what it is and who made it, then
  how it works or what happened, then the key result or takeaway. Plain words; no sentence packs two claims.
  A small model learns from this: simple sentences keep each fact attached to the right subject."""
STYLE = {"short": (SHORT, 55, 3), "long": (LONG, 110, 9)}  # rules, max words, max sentences
LENGTH, MAX_WORDS, MAX_SENT = STYLE["short"]

RULES = """You write the summary a small on-device model will learn to imitate. Follow the format exactly.

Task (the same prompt the small model gets): "{prompt}"

Rules:
{length}
- No preamble ("Summary:", "This article"), no lists, no markdown.
- Use only facts stated in the text. Never add background, opinions or details from your own knowledge.
- Numbers, names and versions copied exactly as written. Leave a number out rather than round or combine it.
- Say who did what: the authors' method vs. the baselines they beat; a vendor's feature vs. what regulators asked.
- A question post (Ask HN and similar): say what the author asks and why. Don't answer it or present it as an argument.
- Third person ("the author", "the team", the company name). Never "I", "we" or "you".
- Ignore site navigation, cookie banners, ads, sign-up prompts and comment sections.
- If the text is not the article (paywall, error page, mostly navigation, under three sentences of content), reply
  exactly: SKIP"""

BAD = re.compile(r"^(summary|this article|the article (is|discusses))\b|\b(I|I'm|I've|my|we|we're|our|you|your)\b|[*#]|^- ", re.I | re.M)


def sid(url):
    return hashlib.sha1(url.encode()).hexdigest()[:12]


# ---- 1. collect -------------------------------------------------------------------------------

def papers(today):
    out, d = [], today
    while len(out) < N_PAPERS and d > today - dt.timedelta(365):
        d -= dt.timedelta(1)
        try:
            day = json.loads(saver.fetch(f"https://huggingface.co/api/daily_papers?date={d}&limit=100")[0])
        except Exception as e:
            print("papers", d, e)
            continue
        for p in day:
            org = (p.get("organization") or {}).get("fullname", "")
            out.append({"kind": "paper", "url": f"https://arxiv.org/abs/{p['paper']['id']}",
                        "title": re.sub(r"\s+", " ", p["title"]).strip() + (f" [{org}]" if org else ""),
                        "text": p["paper"].get("summary") or ""})
    return out[:N_PAPERS]


def hn(today):
    out = []
    for back in range(1, N_HN_DAYS + 1):
        end = int(dt.datetime.combine(today - dt.timedelta(back - 1), dt.time(), dt.timezone.utc).timestamp())
        q = urllib.parse.urlencode({"tags": "story", "hitsPerPage": 100,
                                    "numericFilters": f"points>100,created_at_i>{end - 86400},created_at_i<{end}"})
        try:
            hits = json.loads(saver.fetch("https://hn.algolia.com/api/v1/search?" + q)[0])["hits"]
        except Exception as e:
            print("hn", back, e)
            continue
        for h in hits:
            i = D.hn_item(h)
            if i["url"] == i["thread"] and not i["text"]:
                continue  # title-only post: the page would be all comments
            if not D.HN_SKIP.search(urllib.parse.urlparse(i["url"]).hostname or ""):
                out.append({"kind": "hn-text" if i["text"] else "hn-link", "url": i["url"],
                            "title": i["title"], "text": i["text"], "lede": ""})
    return out


def collect():
    today = dt.date.today()
    have = {json.loads(l)["url"] for l in open(ARTICLES)} if os.path.exists(ARTICLES) else set()
    feeds = [{"kind": "feed", "url": p["url"], "title": f"{p['title']}", "text": "", "lede": p["lede"]}
             for p in D.fetch_posts()]
    items = [i for i in {i["url"]: i for i in papers(today) + hn(today) + feeds}.values() if i["url"] not in have]
    print(f"{len(items)} new articles to read ({len(have)} on disk)")

    def read(i):
        try:
            i["text"] = D.article_text(i)  # the abstract / HN post body if set, else the page (<= 4000 chars)
        except Exception:
            i["text"] = ""
        return i

    n = 0
    with open(ARTICLES, "a") as f, ThreadPoolExecutor(8) as ex:
        for i in ex.map(read, items):
            if len(i["text"]) >= 200:  # digest.summarize skips shorter input too
                i.pop("lede", None)
                f.write(json.dumps(i, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} articles")


# ---- 2. summaries -----------------------------------------------------------------------------

def user_msg(a):
    return f"Title: {a['title']}\n\n{a['text']}"  # digest.summarize's exact user message


def good(s, a):
    s = s.strip()
    return (60 <= len(s) and len(s.split()) <= MAX_WORDS and len(re.findall(r"[.!?](\s|$)", s)) <= MAX_SENT and not BAD.search(s)
            and numbers_ok(s, a["title"], a["text"]))


def split(arts):
    """held-out eval: the N_EVAL articles with the lowest hash, spread over kinds"""
    by = sorted(arts, key=lambda a: sid(a["url"]))
    ev = []
    for kind, n in (("paper", 14), ("hn-link", 16), ("hn-text", 6), ("feed", 4)):
        ev += [a for a in by if a["kind"] == kind][:n]
    ev_urls = {a["url"] for a in ev}
    return [a for a in arts if a["url"] not in ev_urls], ev


def load_raw():
    """id -> summary for finished articles. Resuming after a kill: a half-written last line is ignored, and empty
    replies (reasoning ran out of tokens) aren't kept, so both get asked again."""
    raw = {}
    for line in open(RAW) if os.path.exists(RAW) else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["out"]:
            raw[r["id"]] = r["out"]
    return raw


def generate(max_calls):
    arts = [json.loads(l) for l in open(ARTICLES)]
    train, ev = split(arts)
    with open(EVAL, "w") as f:
        for a in ev:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    raw = load_raw()
    todo = [a for a in train if f"summ:{sid(a['url'])}" not in raw]
    print(f"{len(arts)} articles: {len(ev)} eval, {len(train)} train, {len(todo)} to summarize")
    teach, lock = Teacher(max_calls), threading.Lock()
    if not teach.key:
        sys.exit("no DEEPSEEK_API_KEY in train/deepseek.env")
    with open(RAW, "a") as f:
        def one(a):
            try:  # max_tokens covers the teacher's hidden reasoning too: at 200 most replies came back empty, at 1500 one in eight
                s = teach(RULES.format(prompt=D.PROMPT, length=LENGTH), user_msg(a), temperature=0.5, max_tokens=4000).strip()
            except RuntimeError as e:
                return str(e)
            with lock:
                raw[f"summ:{sid(a['url'])}"] = s
                f.write(json.dumps({"id": f"summ:{sid(a['url'])}", "out": s}, ensure_ascii=False) + "\n")
                f.flush()
                if len(raw) % 100 == 0:
                    print(len(raw), teach.status(), flush=True)

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    print("teacher:", teach.status())
    refilter(train, raw)


def refilter(train, raw):
    """raw teacher outputs -> summ_examples.jsonl (rewritten each run, so filter changes cost nothing)"""
    stats = {"ok": 0, "skip": 0, "empty": 0, "filtered": 0}
    with open(EXAMPLES, "w") as f:
        for a in train:
            s = raw.get(f"summ:{sid(a['url'])}")
            if s is None:
                continue
            key = "empty" if not s else "skip" if s.upper().startswith("SKIP") else "ok" if good(s, a) else "filtered"
            stats[key] += 1
            if key in ("ok", "skip"):  # skip: the model learns to answer SKIP on non-articles, not invent
                f.write(json.dumps({"id": f"summ:{sid(a['url'])}", "kind": a["kind"], "tools": False, "messages": [
                    {"role": "system", "content": D.PROMPT}, {"role": "user", "content": user_msg(a)},
                    {"role": "assistant", "content": "SKIP" if key == "skip" else s}]}, ensure_ascii=False) + "\n")
    print("examples:", stats)


def test():
    a = {"title": "X 2.0", "text": "X 2.0 cuts latency by 40% across 12 regions."}
    assert good("X 2.0 cuts latency by 40% across 12 regions, the team says. It ships today.", a)
    assert not good("X 2.0 cuts latency. " + "It is fast. " * 30, a)  # too long
    assert not good("X 2.0 cuts latency by 45% across 12 regions, the team says.", a)  # number not in text
    assert not good("I think X 2.0 cuts latency by 40% across 12 regions and it is great.", a)
    assert not good("Summary: X 2.0 cuts latency by 40% across 12 regions and more.", a)
    arts = [{"kind": k, "url": f"https://e/{k}{n}"} for k in ("paper", "hn-link", "hn-text", "feed") for n in range(30)]
    tr, ev = split(arts)
    global RAW
    RAW, keep = os.path.join(DATA, "_test_raw.jsonl"), RAW
    open(RAW, "w").write('{"id": "a", "out": "x"}\n{"id": "b", "out": ""}\n{"id": "c", "ou')
    assert load_raw() == {"a": "x"}, load_raw()
    os.remove(RAW)
    RAW = keep
    assert len(ev) == N_EVAL and not {a["url"] for a in tr} & {a["url"] for a in ev}
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--max-calls", type=int, default=2000)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--style", choices=STYLE, default="short", help="long: files get a -long suffix")
    a = ap.parse_args()
    LENGTH, MAX_WORDS, MAX_SENT = STYLE[a.style]
    if a.style != "short":
        RAW, EXAMPLES = (p.replace(".jsonl", f"-{a.style}.jsonl") for p in (RAW, EXAMPLES))
    os.makedirs(DATA, exist_ok=True)
    test() if a.test else collect() if a.collect else generate(a.max_calls)
