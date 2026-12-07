#!/usr/bin/env python3
"""Build the LoRA dataset with a teacher model (DeepSeek API, OpenAI-compatible). Stdlib only.

  python3 train/gen.py --dry-run          # plan + one sample prompt, no API calls
  python3 train/gen.py [--max-calls 6000] # generate; resumable (skips ids already in train/data/)

Needs train/deepseek.env: DEEPSEEK_API_KEY=..., optional DEEPSEEK_MODEL, DEEPSEEK_URL.
Only synthetic tool output (fakes.py) is ever sent. Steps per tool:
  1. questions: the teacher writes batches of user messages (+ the argument to call with)
  2. answers:   each question gets a fakes.py tool output; the teacher writes the final reply
  3. filter:    numbers in the reply must appear in the tool output or question; no tool narration;
                nothing close to an eval question
Output: train/data/examples.jsonl, one {"id", "messages"} per line (OpenAI chat format with tool_calls).
"""
import argparse, inspect, json, os, random, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "eval")]
import fakes  # noqa: E402
import cases as EVAL  # noqa: E402

DATA = os.path.join(HERE, "data")
TOOLS = json.load(open(os.path.join(HERE, "..", "eval", "tools.json")))
DESC = {t["function"]["name"]: t["function"]["description"] for t in TOOLS}
ARGKEY = {"stack_containers": "name", "stack_media_library": "title", "stack_music_library": "query",
          "web_lookup": "query", "trilium_save": "url"}
FORCE = {"stack_containers": "name", "stack_media_library": "title", "stack_music_library": "query"}  # fakes kwarg

# examples per tool; arg tools get more (the 1B model must also pull out the title/link)
PLAN = {"stack_system_status": 150, "stack_containers": 200, "stack_media_activity": 120, "stack_media_library": 160,
        "stack_music_library": 190, "stack_service_health": 110, "stack_photo_library": 100, "web_lookup": 320,
        "trilium_save": 190, "file_glob_search": 80, "grep_search": 50, "read_file": 50}
N_NOTOOL, N_MULTI, N_FOLLOW = 40, 200, 250  # tool-only assistant: no-tool is just enough so "thanks" doesn't fire a tool

# what each tool is for, and what it is NOT for (the confusions seen in the baseline eval)
GUIDE = {
    "stack_system_status": "the Pi as a whole: RAM/memory, CPU, load, temperature, uptime, disk space, USB drives mounted, "
                           "which PROCESS uses the most RAM or CPU, and how much RAM/CPU the assistant itself (you, MiniCPM) uses. "
                           "Not per-app/container questions.",
    "stack_containers": "Docker containers / apps / services as containers: is <app> running, which app or container uses the "
                        "most RAM, how much RAM/CPU one app uses (how much ram is immich using -> this tool with name=immich, NOT the "
                        "photo or music tool), is <app> running/up, how many containers, restarts, uptime of one app. "
                        "Include an app name in about half "
                        "(arg = that name, e.g. jellyfin, immich, sonarr, qbittorrent, komga, trilium, vaultwarden, navidrome).",
    "stack_media_activity": "what is happening RIGHT NOW: who is watching Jellyfin, sessions, transcoding, what's playing on a "
                            "device, music being listened to on Navidrome, active torrent downloads, ETA, which torrents are "
                            "seeding and their ratio, seeding count.",
    "stack_media_library": "facts about movies/shows IN the Jellyfin library: episodes, seasons, length, resolution, 4K/HDR, "
                           "subtitles, audio languages, file size, whether a title exists, library totals, recently added. "
                           "Use titles from this list only: {shows} (shows) and {movies} (movies). arg = the title as the "
                           "user wrote it (may be lowercase or partial); about 10% ask for totals/recently added with no title.",
    "stack_music_library": "songs/albums/artists in the Navidrome music library: is a song lossless/FLAC/MP3, bitrate, bit depth, "
                           "sample rate, which album, how many albums by an artist, whether a song exists, totals, new / recently added "
                           "music, songs or albums (any question about music, not movies/shows, goes here). "
                           "Use songs from {songs} and artists from {artists}. arg = the song or artist as written; about 10% "
                           "with no name (totals / recently added).",
    "stack_service_health": "are services up or down, outages, is anything broken/offline, Uptime Kuma, is <service> working.",
    "stack_photo_library": "the Immich photo library: number of photos/videos, storage used, backup size, processing jobs "
                           "(thumbnails, face detection, smart search), per-user counts.",
    "web_lookup": "ANY factual question, even easy ones the assistant might think it knows: people, places, history, "
                  "science, geography, definitions, what an acronym stands for, how a technology works (what is RAID, "
                  "what is a LoRA, what is jellyfin), how-to and command questions (how do I restart a docker container), "
                  "comparisons (is 1080p better than 720p), dates, records, sports, current events; and read / summarize / "
                  "explain / tl;dr a link or arXiv paper the user gives (about a third of messages: include an http(s) link "
                  "or arXiv ID, invent plausible URLs). arg = short search keywords (2-5 words, like a Wikipedia search), or "
                  "exactly the URL / arXiv ID if one is given. "
                  "Not for anything about the user's own server or library.",
    "trilium_save": "save / clip / bookmark / keep / add a link or arXiv paper to Trilium or their notes / knowledge base. "
                    "Always include the link or arXiv ID; arg = exactly that link or ID (often a bare ID like 2409.11111), never a "
                    "title. Invent plausible URLs.",
    "file_glob_search": "find/list files by name or extension under /mnt/data (media drive) or /data (their files). "
                        "Give args as a JSON object with path and include (a glob like *.epub, *.mkv, *.flac, *.pdf: copy the "
                        "extension exactly).",
    "grep_search": "search INSIDE text files in /data for a word. Give args as a JSON object with path, pattern, ignore_case.",
    "read_file": "show/read/open a specific file under /data, e.g. /data/notes/todo.txt. Give args as {{\"path\": ...}}.",
}
STYLE = ("The user is the owner of a small self-hosted home server (Raspberry Pi) chatting with a small assistant on "
         "their phone or laptop. Vary length (2-25 words), phrasing, politeness, casing and the odd typo; mostly "
         "casual and lowercase like real chat. No numbering, no quotes around the whole message.")
ANSWER_RULES = """You are writing the reply of a small home-server assistant after it called a tool.
Rules:
- Answer the user's question directly from the tool output, in 1-3 short sentences (a short list only if they ask for several items).
- Use the exact numbers, names and units from the tool output. Never invent or convert numbers.
- Never mention tools, functions, "the output" or "the system shows". Just state the facts, like a person who checked.
- If the output says something is not available, not found or an error, say so plainly and briefly.
- When the question is about the server's top process or RAM, ignore the "MiniCPM itself" line unless they ask about you.
- Plain text, no headings, no emojis. Match the user's casual tone."""


def load_env():
    env = {}
    p = os.path.join(HERE, "deepseek.env")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v
    return env


class Teacher:
    """DeepSeek chat API with a hard call cap and usage accounting"""

    def __init__(self, max_calls):
        env = load_env()
        self.key = env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = env.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.url = env.get("DEEPSEEK_URL", "https://api.deepseek.com/chat/completions")
        self.max_calls, self.calls, self.tok_in, self.tok_cached, self.tok_out = max_calls, 0, 0, 0, 0
        self.lock = threading.Lock()

    def __call__(self, system, user, temperature=1.0, json_mode=False, max_tokens=1500):
        with self.lock:
            if self.calls >= self.max_calls:
                raise RuntimeError("call cap reached")
            self.calls += 1
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, json.dumps(body).encode(),
                                             {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.load(r)
                u = d.get("usage", {})
                with self.lock:
                    self.tok_in += u.get("prompt_tokens", 0)
                    self.tok_cached += u.get("prompt_cache_hit_tokens", 0)
                    self.tok_out += u.get("completion_tokens", 0)
                return d["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                if e.code in (401, 402, 403):  # bad key / out of credit: stop, don't retry
                    raise RuntimeError(f"API {e.code}: {e.read().decode()[:200]}") from None
                time.sleep(2 ** attempt)
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2 ** attempt)
        raise RuntimeError("API failed 4 times")

    def cost(self):  # list price, peak: $0.30/M input ($0.006 cached), $1.20/M output
        return (self.tok_in - self.tok_cached) * 0.30e-6 + self.tok_cached * 0.006e-6 + self.tok_out * 1.20e-6

    def status(self):
        return (f"{self.calls} calls, {self.tok_in / 1e6:.2f}M in ({self.tok_cached / 1e6:.2f}M cached), "
                f"{self.tok_out / 1e6:.2f}M out, ~${self.cost():.2f}")


# ---- eval overlap filter -----------------------------------------------------------------------

def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


EVAL_Q = [words(c["q"]) for c in EVAL.CASES]


def near_eval(q):
    w = words(q)
    return any(len(w & e) / max(len(w | e), 1) >= 0.7 for e in EVAL_Q)


# ---- answer filter -----------------------------------------------------------------------------

NUM = re.compile(r"\d+(?:[.,]\d+)?")
NARRATE = re.compile(r"\b(tool|function|the output|the system shows|according to the (data|output))\b|\b(stack_|web_lookup|trilium_save)|"
                     r"mismatch|doesn't match|does not match|usually points|heads up|seems (wrong|off|incorrect)", re.I)


def numbers_ok(answer, *sources):
    have = {n.replace(",", "") for s in sources for n in NUM.findall(s)}
    have |= {str(int(float(n))) for n in have if re.fullmatch(r"\d+\.\d+", n)}  # 2.0 -> 2
    return all(n.replace(",", "") in have or n in ("1", "2", "3") for n in NUM.findall(answer))


def good_answer(answer, question, tool_text):
    a = answer.strip()
    return (10 <= len(a) <= 700 and not NARRATE.search(a) and numbers_ok(a, question, tool_text)
            and "<" not in a[:1])


# ---- steps -------------------------------------------------------------------------------------

def parse_json(text):
    """the teacher's JSON, or None if it's malformed (a lost batch, not a crash)"""
    m = re.search(r"\{.*\}|\[.*\]", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def guide_for(tool):
    return GUIDE[tool].format(shows=", ".join(fakes.SHOWS), movies=", ".join(fakes.MOVIES), songs=", ".join(fakes.SONGS),
                              artists=", ".join(fakes.ARTISTS))


def ask_questions(teach, tool, n, rng):
    guide = guide_for(tool)
    argnote = (f'"arg": the {ARGKEY[tool]} to pass (a string, or "" if the message names none)' if tool in ARGKEY else
               '"args": the JSON arguments object' if tool in ("file_glob_search", "grep_search", "read_file") else
               '"arg": ""')
    user = (f"Write {n} different user messages that should be answered by calling this tool:\n{tool}: {DESC[tool]}\n"
            f"It is for: {guide}\n{STYLE}\nReturn JSON: {{\"items\": [{{\"q\": message, {argnote}}}, ...]}}")
    out = parse_json(teach("You write realistic, diverse training data. Output only JSON.", user, 1.1, True, 6000)) or {}
    return [x for x in out.get("items", []) if isinstance(x, dict) and x.get("q")]


def tool_call_args(tool, item):
    if tool in ("file_glob_search", "grep_search", "read_file"):
        a = item.get("args")
        return a if isinstance(a, dict) and a.get("path") else None
    if tool in ARGKEY:
        v = (item.get("arg") or "").strip()
        if not v and tool in ("trilium_save", "web_lookup"):
            return None
        return {ARGKEY[tool]: v} if v else {}
    return {}


sys.path.insert(0, os.path.join(HERE, ".."))
import websearch_mcp as W  # noqa: E402


def web_output(teach, tool, args, q):
    """realistic web tool output written by the teacher (public facts only), in the real tool's format"""
    val = next(iter(args.values()), "")
    kind, arg = W.route(val)
    if kind == "search":
        d = parse_json(teach("You simulate Wikipedia search results. Output only JSON.",
                             f"Search query: {arg}\n(user asked: {q})\nReturn the 4 Wikipedia articles a search would return, "
                             "most relevant first, each with its exact title and the first 2-3 sentences of its intro, with "
                             "accurate facts and dates. Return JSON: {\"hits\": [{\"title\": ..., \"extract\": ...}]}",
                             0.4, True, 3000)) or {}
        hits = [{"title": h["title"], "extract": h.get("extract", "")} for h in d.get("hits", []) if h.get("title")]
        return W.format_hits(hits) + W.NUDGE if hits else None
    if kind == "arxiv":
        d = parse_json(teach("You simulate the arXiv API. Output only JSON.",
                             f"arXiv paper {arg} (user asked: {q}). If you know the real paper with this ID, use its real title, authors, date "
                             "and abstract; otherwise invent a plausible recent ML paper. Return JSON: "
                             "{\"title\": ..., \"authors\": \"A, B, C\", \"published\": \"YYYY-MM-DD\", \"abstract\": 150-250 words}",
                             0.9, True, 3000)) or {}
        if not d.get("abstract"):
            return None
        return (f"{d['title']}\nAuthors: {d.get('authors', '')}\nPublished: {d.get('published', '')}\n"
                f"https://arxiv.org/abs/{arg}\n\nAbstract: {d['abstract']}") + W.NUDGE
    d = parse_json(teach("You simulate the readable text of a web page. Output only JSON.",
                         f"URL: {arg} (user asked: {q}). Write the main text of a plausible page at this URL: a blog post, "
                         "postmortem or article, 250-450 words, plain text, starting with its title on the first line. "
                         "Return JSON: {\"text\": ...}", 0.9, True, 3000)) or {}
    return (re.sub(r"\s+", " ", d["text"]).strip() + W.NUDGE) if d.get("text") else None


def make_output(tool, args, rng):
    gen = fakes.GENERATORS[tool]
    kw = {}
    if tool in FORCE:
        kw[FORCE[tool]] = args.get(ARGKEY[tool]) or None
        if tool == "stack_media_library" and kw["title"]:
            t = kw["title"].lower()
            kind = "show" if any(t in s.lower() for s in fakes.SHOWS) else "movie" if any(t in m.lower() for m in fakes.MOVIES) else "none"
            kw["kind"] = kind
            if kind != "none":  # report the library's real spelling, like Jellyfin search does
                kw["title"] = next(x for x in (fakes.SHOWS if kind == "show" else fakes.MOVIES) if t in x.lower())
        elif tool == "stack_music_library" and kw["query"]:
            q = kw["query"].lower()
            kw["kind"] = "artist" if any(q in a.lower() for a in fakes.ARTISTS) else "song" if any(q in s.lower() for s in fakes.SONGS) else "none"
            if kw["kind"] != "none":
                kw["query"] = next(x for x in (fakes.ARTISTS if kw["kind"] == "artist" else fakes.SONGS) if q in x.lower())
        elif not kw[FORCE[tool]]:
            kw.pop(FORCE[tool])
            if tool != "stack_containers":
                kw["kind"] = "totals"
    params = inspect.signature(gen).parameters
    return gen(rng, **{k: v for k, v in kw.items() if k in params})[1]


def example(eid, q, calls, answer):
    """calls: [(tool, args, output)]"""
    msgs = [{"role": "user", "content": q}]
    if calls:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": t, "arguments": json.dumps(a, ensure_ascii=False)}}
            for i, (t, a, _) in enumerate(calls)]})
        msgs += [{"role": "tool", "tool_call_id": f"call_{i}", "content": out} for i, (_, _, out) in enumerate(calls)]
    msgs.append({"role": "assistant", "content": answer.strip()})
    return {"id": eid, "messages": msgs}


def answer_for(teach, q, calls, history=""):
    outs = "\n\n".join(f"[{t}]\n{o}" for t, _, o in calls)
    return teach(ANSWER_RULES, f"{history}User: {q}\n\nTool output:\n{outs}\n\nWrite the assistant's reply.", 0.7)


def gen_tool(teach, tool, n, done, write, rng):
    have = sum(1 for k in done if k.startswith(tool + ":"))
    tries = 0
    while have < n and tries < 12:
        tries += 1
        items = ask_questions(teach, tool, min(25, n - have + 5), rng)
        jobs = []
        for it in items:
            q = it["q"].strip()
            args = tool_call_args(tool, it)
            eid = f"{tool}:{words(q) and '-'.join(sorted(words(q)))[:120]}"
            if args is None or near_eval(q) or eid in done:
                continue
            done.add(eid)
            jobs.append((eid, q, args))
        with ThreadPoolExecutor(8) as ex:
            for eid, q, args, out, ans in ex.map(lambda j: (*j, *one(teach, tool, j, rng)), jobs):
                if ans and good_answer(ans, q, out):
                    write(example(eid, q, [(tool, args, out)], ans))
                    have += 1
        print(f"  {tool}: {have}/{n} ({teach.status()})", flush=True)


def one(teach, tool, job, rng):
    _, q, args = job
    try:
        out = (web_output(teach, tool, args, q) if tool == "web_lookup"
               else make_output(tool, args, random.Random(rng.random())))
        if out is None:
            return "", None
        return out, answer_for(teach, q, [(tool, args, out)])
    except RuntimeError as e:
        if "cap" in str(e) or "API 4" in str(e):
            raise
        return out, None


def gen_notool(teach, n, done, write):
    have = sum(1 for k in done if k.startswith("none:"))
    # no factual questions here: those are web_lookup examples (user's rule: every factual question gets looked up)
    topics = ["greetings, thanks, goodbyes and acknowledgements (hi, thanks, ok cool, got it, good night)",
              "questions about the assistant itself (who are you, what can you do, what can you check)"]
    i = 0
    while have < n and i < 40:
        topic = topics[i % len(topics)]
        i += 1
        out = parse_json(teach("You write realistic, diverse training data. Output only JSON.",
                               f"Write 20 different user messages for a small home-server assistant that need NO tool and no "
                               f"live data: {topic}. {STYLE}\nThen answer each in 1-4 short sentences (code in a short block if "
                               f"asked), accurate and friendly. Return JSON: {{\"items\": [{{\"q\": ..., \"a\": ...}}]}}",
                               1.0, True, 8000)) or {}
        for it in out.get("items", []):
            q, a = (it.get("q") or "").strip(), (it.get("a") or "").strip()
            eid = f"none:{'-'.join(sorted(words(q)))[:120]}"
            if q and a and eid not in done and not near_eval(q) and not NARRATE.search(a):
                done.add(eid)
                write(example(eid, q, [], a))
                have += 1
        print(f"  no-tool: {have}/{n} ({teach.status()})", flush=True)


PAIRS = [("stack_service_health", "stack_system_status"), ("stack_media_activity", "stack_system_status"),
         ("stack_photo_library", "stack_media_library"), ("stack_containers", "stack_service_health"),
         ("stack_media_activity", "stack_service_health"), ("stack_music_library", "stack_media_activity"),
         ("stack_system_status", "stack_photo_library"), ("stack_media_library", "stack_media_activity")]


def gen_multi(teach, n, done, write, rng):
    have = sum(1 for k in done if k.startswith("multi:"))
    i = 0
    while have < n and i < 40:
        a, b = PAIRS[i % len(PAIRS)]
        i += 1
        out = parse_json(teach("You write realistic, diverse training data. Output only JSON.",
                               f"Write 15 user messages that ask TWO things at once, one answered by {a} ({guide_for(a)}) and one by "
                               f"{b} ({guide_for(b)}). {STYLE}\nReturn JSON: {{\"items\": [{{\"q\": ..., \"arg_a\": ..., \"arg_b\": ...}}]}} "
                               f"where arg_a/arg_b are the title/name/query for that tool or \"\".", 1.1, True, 6000)) or {}
        for it in out.get("items", []):
            q = (it.get("q") or "").strip()
            eid = f"multi:{'-'.join(sorted(words(q)))[:120]}"
            if not q or eid in done or near_eval(q):
                continue
            calls = []
            for t, k in ((a, "arg_a"), (b, "arg_b")):
                args = tool_call_args(t, {"arg": it.get(k) or ""}) or {}
                calls.append((t, args, make_output(t, args, random.Random(rng.random()))))
            ans = answer_for(teach, q, calls)
            done.add(eid)
            if good_answer(ans, q, "\n".join(c[2] for c in calls)):
                write(example(eid, q, calls, ans))
                have += 1
        print(f"  multi: {have}/{n} ({teach.status()})", flush=True)


FOLLOW_TOOLS = [t for t in PLAN if t.startswith("stack_")] + ["web_lookup"]


def gen_followup(teach, n, done, write, rng):
    """second turns: after a finished exchange, a follow-up that needs a FRESH tool call (live data changes, and the
    first answer rarely holds what's asked). Without these the model answers turn 2 from memory and invents things."""
    have = sum(1 for k in done if k.startswith("follow:"))
    path = os.path.join(DATA, "examples.jsonl")
    firsts = [e for e in map(json.loads, open(path)) if len(e["messages"]) == 4 and e["messages"][1].get("tool_calls")
              and e["messages"][1]["tool_calls"][0]["function"]["name"] in FOLLOW_TOOLS]
    tries = 0
    while have < n and tries < 120:
        tries += 1
        first = rng.choice(firsts)
        q1, a1 = first["messages"][0]["content"], first["messages"][-1]["content"]
        t1 = first["messages"][1]["tool_calls"][0]["function"]["name"]
        out = parse_json(teach("You write realistic, diverse training data. Output only JSON.",
            f"A home-server assistant just had this exchange:\nUser: {q1}\nAssistant: {a1}\n\n"
            f"Write 4 different follow-up messages the user might send next. Each must need FRESH data from one tool "
            f"(the same tool {t1} again for more detail or a narrower/different item, or another tool), never something "
            f"answerable from the reply above. Mix short context-dependent ones (\"which ones?\", \"and the movies?\", "
            f"\"what about immich?\") with full questions. Tools:\n"
            + "\n".join(f"- {t}: {guide_for(t)}" for t in FOLLOW_TOOLS)
            + f"\n{STYLE}\nReturn JSON: {{\"items\": [{{\"q\": ..., \"tool\": ..., \"arg\": the title/name/query to pass or \"\"}}]}}",
            1.0, True, 4000)) or {}
        for it in out.get("items", []):
            q, t = (it.get("q") or "").strip(), it.get("tool")
            eid = f"follow:{'-'.join(sorted(words(q1 + ' ' + q)))[:120]}"
            if not q or t not in FOLLOW_TOOLS or eid in done or near_eval(q):
                continue
            args = tool_call_args(t, {"arg": it.get("arg") or ""})
            if args is None:
                continue
            prev = first["messages"][1]["tool_calls"][0]["function"]
            same = t == prev["name"] and args == json.loads(prev["arguments"] or "{}")
            try:  # same call again -> same data, or the "library" changes between turns and answers contradict
                o = first["messages"][2]["content"] if same else (
                    web_output(teach, t, args, q) if t == "web_lookup" else make_output(t, args, random.Random(rng.random())))
            except Exception:
                o = None
            if not o:
                continue
            ans = answer_for(teach, q, [(t, args, o)], history=f"(Earlier: User: {q1} / Assistant: {a1})\n")
            done.add(eid)
            if good_answer(ans, q, o):
                second = example(eid, q, [(t, args, o)], ans)["messages"]
                write({"id": eid, "messages": first["messages"] + second})
                have += 1
        print(f"  follow-up: {have}/{n} ({teach.status()})", flush=True)


def test():
    assert near_eval("how many episodes of Saltmarsh do I have") and not near_eval("is the pi overheating rn")
    out = "Immich: 3799 photos, 632 videos, 41.1 GB used"
    assert good_answer("You have 3,799 photos and 632 videos, using 41.1 GB.", "photos?", out)
    assert not good_answer("You have 3800 photos.", "photos?", out)
    assert not good_answer("The stack_photo_library tool shows 3799 photos.", "photos?", out)
    o = make_output("stack_media_library", {"title": "saltmarsh"}, random.Random(1))
    assert o.startswith("Series: Saltmarsh"), o[:80]
    o = make_output("stack_music_library", {"query": "mira sol"}, random.Random(1))
    assert "Mira Sol" in o, o[:80]
    assert make_output("stack_media_library", {}, random.Random(1)).startswith("Jellyfin library:")
    e = example("x", "q", [("stack_containers", {"name": "jellyfin"}, "out")], "Jellyfin is running.")
    assert [m["role"] for m in e["messages"]] == ["user", "assistant", "tool", "assistant"]
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-calls", type=int, default=6000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="one tool name, 'none' or 'multi'")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        test()
        sys.exit()
    total = sum(PLAN.values()) + N_NOTOOL + N_MULTI + N_FOLLOW
    print(f"plan: {total} examples ({sum(PLAN.values())} tool, {N_NOTOOL} no-tool, {N_MULTI} two-tool), cap {a.max_calls} calls")
    if a.dry_run:
        print(ANSWER_RULES)
        sys.exit()
    teach = Teacher(a.max_calls)
    if not teach.key:
        sys.exit("no DEEPSEEK_API_KEY in train/deepseek.env")
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "examples.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    f, wlock = open(path, "a"), threading.Lock()

    def write(ex):
        with wlock:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            f.flush()

    rng = random.Random(7)
    try:
        for tool, n in PLAN.items():
            if not a.only or a.only == tool:
                gen_tool(teach, tool, n, done, write, rng)
        if not a.only or a.only == "none":
            gen_notool(teach, N_NOTOOL, done, write)
        if not a.only or a.only == "multi":
            gen_multi(teach, N_MULTI, done, write, rng)
        if not a.only or a.only == "follow":
            gen_followup(teach, N_FOLLOW, done, write, rng)
    except RuntimeError as e:
        print(f"stopped: {e}")
    finally:
        f.close()
        print("done:", teach.status())
