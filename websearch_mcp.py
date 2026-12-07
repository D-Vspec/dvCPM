#!/usr/bin/env python3
"""Minimal stdio MCP server: `lookup` tool -> arXiv API, page text, or Wikipedia search; with --trilium, a `save` tool;
with --stack, homelab tools (stack.py sidecar). Stdlib only.

llama-server spawns it per --mcp-servers-config; one JSON-RPC message per line on stdin/stdout.
Self-check: python3 websearch_mcp.py --test
"""
import html, json, re, sys, urllib.error, urllib.parse, urllib.request

UA = "PiClaude-websearch/1.0 (personal home server)"
MAX_CHARS = 6000  # fits MiniCPM's 16k ctx with room for the conversation

TOOLS = [
    # One tool, routed in code. With separate search/fetch tools MiniCPM-1B picked the wrong one for
    # links (arXiv URL 4/6, blog URL 0/6, even after rewording descriptions); now it only has to
    # decide "use the web", and route() makes the URL-vs-search choice deterministically.
    {"name": "lookup", "description": (
        "Look things up on the web. Pass a link (any http/https URL the user gives, e.g. an arxiv.org paper, "
        "a blog post, an article) to read it, or a search query to look up facts about people, rulers, "
        "places, countries, organizations, products, events or definitions. Use this whenever the user "
        "gives a link, asks to summarise a paper or page, or asks you to look up, find or search for something."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "A URL, an arXiv ID, or search keywords"}}, "required": ["query"]}},
    # Same fetch as lookup. MiniCPM refused "summarise <blog link>" 2/6 with "no function for summarizing":
    # a tool named for the job gets picked.
    {"name": "summarize", "description": (
        "Summarize a blog post, article, web page or arXiv paper. Pass its link; returns the text to summarize. "
        "Use this whenever the user asks to summarize or explain a link."),
     "inputSchema": {"type": "object", "properties": {
         "url": {"type": "string", "description": "The link (or arXiv ID) to summarize"}}, "required": ["url"]}},
]

ARXIV_ID = r"(\d{4}\.\d{4,5})(v\d+)?"


def get(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode(r.headers.get_content_charset() or "utf-8", "replace")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


# ponytail: keyword search is Wikipedia only (DuckDuckGo blocks scripted requests). For general web
# search add a search API (e.g. Brave) in wiki_search's place.
N_RESULTS = 4  # fixed: the model asked for max_results=1 and trusted a wrong top hit


def wiki_search(query):
    # article intros instead of keyword snippets: they carry dates ("reigned until 1929") the model needs
    q = urllib.parse.urlencode({"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": N_RESULTS,
                                "prop": "extracts", "exintro": 1, "explaintext": 1, "exsentences": 3,
                                "exlimit": N_RESULTS, "format": "json", "formatversion": 2})
    pages = json.loads(get("https://en.wikipedia.org/w/api.php?" + q)).get("query", {}).get("pages", [])
    return format_hits(sorted(pages, key=lambda p: p["index"]))


def format_hits(pages):
    return "\n\n".join(f"{p['title']}\nhttps://en.wikipedia.org/wiki/{urllib.parse.quote(p['title'].replace(' ', '_'))}\n"
                       f"{p.get('extract', '').strip()}" for p in pages) or "No results."


def page_text(page):
    page = re.sub(r"(?is)<(script|style|noscript|svg|head|nav|header|footer|aside)[^>]*>.*?</\1>", " ", page)
    text = re.sub(r"\s+", " ", strip_tags(re.sub(r"(?i)<(br|p|div|li|h\d)[^>]*>", "\n", page))).strip()
    return text[:MAX_CHARS] + (" …[truncated]" if len(text) > MAX_CHARS else "")


def route(query):
    """-> ("arxiv", id) | ("url", url) | ("search", query)"""
    q = query.strip()
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/" + ARXIV_ID, q) or re.fullmatch(r"(?:arxiv:)?\s*" + ARXIV_ID, q, re.I)
    if m:
        return "arxiv", m.group(1)
    m = re.search(r"https?://\S+", q)
    if m:
        return "url", m.group(0).rstrip(").,;'\"")
    return "search", q


def arxiv_meta(paper_id):
    """-> {title, authors, published, url, abstract} or None"""
    import xml.etree.ElementTree as ET
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.fromstring(get("https://export.arxiv.org/api/query?id_list=" + paper_id)).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    f = lambda tag: re.sub(r"\s+", " ", e.find(tag, ns).text or "").strip()
    return {"title": f("a:title"), "authors": ", ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns)),
            "published": f("a:published")[:10], "url": f"https://arxiv.org/abs/{paper_id}", "abstract": f("a:summary")}


def arxiv(paper_id):
    m = arxiv_meta(paper_id)
    if not m:
        return f"No arXiv paper {paper_id}."
    return f"{m['title']}\nAuthors: {m['authors']}\nPublished: {m['published']}\n{m['url']}\n\nAbstract: {m['abstract']}"


# Without this, MiniCPM-1B often answered "the web_lookup function was used to..." instead of the summary
# (web UI chat; replayed: meta answers 3/5 -> 0/5).
NUDGE = "\n\n(Tool output above. Now answer the user's request directly from it, e.g. write the summary.)"


def call(name, args):
    if name not in ("lookup", "summarize"):
        raise ValueError(f"unknown tool {name}")
    kind, arg = route(args.get("query") or args.get("url") or "")
    if kind == "arxiv":
        return arxiv(arg) + NUDGE
    if kind == "url":
        return page_text(get(arg)) + NUDGE
    return wiki_search(arg) + NUDGE


# --trilium mode: a second MCP server whose one tool forwards the link to the trilium-saver sidecar,
# which holds the Trilium token. The token stays out of this container, where read_file could read it.
SAVE_TOOLS = [
    {"name": "save", "description": (
        "Save a paper or web page into the user's Trilium notes: an arXiv paper is saved with its abstract "
        "and PDF, a blog post or article with its text. Pass the link. Use this only when the user asks to "
        "save, keep, clip or add something to Trilium or their notes."),
     "inputSchema": {"type": "object", "properties": {
         "url": {"type": "string", "description": "The link (or arXiv ID) to save"}}, "required": ["url"]}},
]
SAVER_URL = "http://trilium-saver:8000/save"


def call_save(name, args):
    if name != "save":
        raise ValueError(f"unknown tool {name}")
    body = json.dumps({"url": args.get("url") or args.get("query") or ""}).encode()
    req = urllib.request.Request(SAVER_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=110) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:  # saver puts its error message in the body
        raise RuntimeError(e.read().decode()) from None


# --stack mode: homelab questions, forwarded to the stack-info sidecar (stack.py), which holds the service
# credentials. No-arg tools where possible: the 1B model only has to pick the tool, code does the rest.
_NONE = {"type": "object", "properties": {}}
STACK_TOOLS = [
    {"name": "system_status", "description": (
        "The Pi server's live state: RAM and CPU use, temperature, uptime, disk space and whether the USB drives "
        "are mounted, and the top processes by RAM and CPU. Use for questions about memory, CPU, load, heat, "
        "disks, storage space or which process uses the most resources."), "inputSchema": _NONE},
    {"name": "containers", "description": (
        "Docker containers on the server: running or stopped, healthy or not, uptime, RAM and CPU per container. "
        "Use for questions about a service or container being up, its resource use, or which app uses the most. "
        "Optionally pass a container name."),
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "Optional container name, e.g. jellyfin"}}}},
    {"name": "media_activity", "description": (
        "What's playing and downloading right now: Jellyfin sessions (who is watching what, on which device, "
        "transcoding), Navidrome music being listened to, and qBittorrent downloads with progress and ETA."),
     "inputSchema": _NONE},
    {"name": "media_library", "description": (
        "Details of movies and TV shows in the Jellyfin library: number of seasons and episodes, length, "
        "resolution (1080p, 4K), HDR, audio languages and subtitles. Pass the title. Without a title, returns "
        "library totals and recently added items."),
     "inputSchema": {"type": "object", "properties": {
         "title": {"type": "string", "description": "Movie or show title, e.g. Breaking Bad"}}}},
    {"name": "music_library", "description": (
        "Find songs, albums and artists in the Navidrome music library: which album a song is on, length, "
        "format and whether it's lossless (FLAC) or lossy (MP3), bit depth and sample rate, play count. Pass a song, "
        "album or artist name. Without a query, returns library totals and recently added albums."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Song, album or artist name, e.g. Bohemian Rhapsody"}}}},
    {"name": "service_health", "description": (
        "Whether the self-hosted services are up or down (Uptime Kuma monitors) and any unhealthy or "
        "restarting containers. Use for 'is anything down', 'is X working', outages."), "inputSchema": _NONE},
    {"name": "photo_library", "description": (
        "The Immich photo library: number of photos and videos, storage used, and running jobs such as "
        "thumbnail generation or face detection."), "inputSchema": _NONE},
]
STACK_URL = "http://stack-info:8000/tool"


def call_stack(name, args):
    body = json.dumps({"name": name, "args": args}).encode()
    req = urllib.request.Request(STACK_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode() + NUDGE
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()) from None


def handle(msg, tools=TOOLS, call=call):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None
    if method == "initialize":
        res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
               "capabilities": {"tools": {}}, "serverInfo": {"name": "websearch", "version": "1"}}
    elif method == "tools/list":
        res = {"tools": tools}
    elif method == "tools/call":
        p = msg.get("params", {})
        try:
            res = {"content": [{"type": "text", "text": call(p.get("name"), p.get("arguments") or {})}]}
        except Exception as e:
            res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
    elif method == "ping":
        res = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def test():
    hit = {"index": 1, "title": "Raspberry Pi", "extract": "A single-board computer. "}
    assert format_hits([hit]) == "Raspberry Pi\nhttps://en.wikipedia.org/wiki/Raspberry_Pi\nA single-board computer.", format_hits([hit])
    assert format_hits([]) == "No results."
    assert page_text("<head><title>t</title></head><script>x()</script><p>Hello&nbsp;<b>world</b></p>") == "Hello world"
    assert [t["name"] for t in handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]] == ["lookup", "summarize"]
    assert route("https://arxiv.org/abs/2311.12424") == ("arxiv", "2311.12424")
    assert route("see https://arxiv.org/pdf/2311.12424v2.pdf") == ("arxiv", "2311.12424")
    assert route("2311.12424") == ("arxiv", "2311.12424")
    assert route("Summarise https://simonwillison.net/.") == ("url", "https://simonwillison.net/")
    assert route("ruler of Liechtenstein") == ("search", "ruler of Liechtenstein")
    assert route("population in 2023.5 terms") == ("search", "population in 2023.5 terms")
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, SAVE_TOOLS, call_save)["result"]["tools"][0]["name"] == "save"
    assert [t["name"] for t in handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, STACK_TOOLS, call_stack)["result"]["tools"]] == \
        ["system_status", "containers", "media_activity", "media_library", "music_library", "service_health", "photo_library"]
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    mode = (SAVE_TOOLS, call_save) if "--trilium" in sys.argv else (STACK_TOOLS, call_stack) if "--stack" in sys.argv else (TOOLS, call)
    for line in sys.stdin:
        if line.strip():
            reply = handle(json.loads(line), *mode)
            if reply is not None:
                print(json.dumps(reply), flush=True)
