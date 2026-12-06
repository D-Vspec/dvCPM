#!/usr/bin/env python3
"""Minimal stdio MCP server: `search` (Wikipedia API) and `fetch` (page text). Stdlib only.

llama-server spawns it per --mcp-servers-config; one JSON-RPC message per line on stdin/stdout.
Self-check: python3 websearch_mcp.py --test
"""
import html, json, re, sys, urllib.parse, urllib.request

UA = "PiClaude-websearch/1.0 (personal home server)"
MAX_CHARS = 6000  # fits MiniCPM's 16k ctx with room for the conversation

TOOLS = [
    {"name": "search", "description": (
        # Wikipedia-backed, but described broadly: with "Search Wikipedia" MiniCPM-1B refused lookups
        # like "current ruler of X" as out of scope (0/3); this wording got 5/5.
        "Look up facts on the web: people, rulers, leaders, places, countries, organizations, products, "
        "events, definitions. Use this whenever the user asks to look up, find or search for something, "
        "or asks a factual question. Returns titles, URLs and short article intros; call web_fetch on a URL to read more."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}}, "required": ["query"]}},
    {"name": "fetch", "description": "Fetch a web page and return its readable text.",
     "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
]


def get(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode(r.headers.get_content_charset() or "utf-8", "replace")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


# ponytail: Wikipedia only (DuckDuckGo blocks scripted requests). For general web search add a
# search API (e.g. Brave) behind this same tool.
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


def call(name, args):
    if name == "search":
        return wiki_search(args["query"])
    if name == "fetch":
        url = args["url"]
        if not url.startswith(("http://", "https://")):
            raise ValueError("only http(s) URLs")
        return page_text(get(url))
    raise ValueError(f"unknown tool {name}")


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None
    if method == "initialize":
        res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
               "capabilities": {"tools": {}}, "serverInfo": {"name": "websearch", "version": "1"}}
    elif method == "tools/list":
        res = {"tools": TOOLS}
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
    assert handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]["name"] == "search"
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    for line in sys.stdin:
        if line.strip():
            reply = handle(json.loads(line))
            if reply is not None:
                print(json.dumps(reply), flush=True)
