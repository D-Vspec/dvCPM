#!/usr/bin/env python3
"""trilium-saver sidecar: POST /save {"url": ...} -> a new Trilium note. Stdlib only.

Holds TRILIUM_TOKEN, so the MiniCPM container (whose read_file tool can read any file in it) never sees it.
The model can only ask "save this link": no read, edit or delete of notes.
  arXiv link/ID -> text note (authors, date, abstract) + the PDF as an attachment
  link to a PDF -> text note + the PDF as an attachment
  other link    -> text note with the page's article text (whitelisted tags only)
Notes are filed like the web clipper / Daily Feed: blogs -> Knowledge Base/Blogs (#clipperInbox),
papers and PDFs -> Knowledge Base/Papers (#kbPapers); Knowledge Base (TRILIUM_PARENT) if a folder is missing.
Self-check: python3 saver.py --test
"""
import datetime, html, json, os, re, sys, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import websearch_mcp as w  # route(), arxiv_meta(), UA

API = os.environ.get("TRILIUM_API", "http://trilium:8080/etapi")
TOKEN = os.environ.get("TRILIUM_TOKEN", "")
PARENT = os.environ.get("TRILIUM_PARENT", "")
MAX_BYTES = 50 * 2**20


def etapi(method, path, body=None, ctype=None):
    raw = isinstance(body, bytes)
    data = body if raw else json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data, method=method, headers={
        "Authorization": TOKEN, "Content-Type": ctype or ("application/octet-stream" if raw else "application/json")})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = r.read()
        return json.loads(out) if out and r.headers.get_content_type() == "application/json" else out


def fetch(url):
    """-> (bytes, content type)"""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": w.UA}), timeout=60) as r:
        data = r.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("file over 50 MB")
        return data, r.headers.get_content_type()


KEEP = r"p|h[1-6]|ul|ol|li|blockquote|pre|code|em|strong|b|i|br|a|table|tr|td|th"


def clean_html(page, base):
    """Main content as HTML with only KEEP tags and no attributes except http(s) link targets (no scripts/XSS)."""
    # the <article>/<main> with the most text: pages like the HF blog have many small <article> cards
    text_len = lambda h: len(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h)).strip())
    blocks = re.findall(r"(?is)<article\b.*?</article>|<main\b.*?</main>", page)
    best = max(blocks, key=text_len, default="")
    if text_len(best) < 1000:
        best = (re.findall(r"(?is)<body\b.*?</body>", page) or [page])[0]
    s = best
    s = re.sub(r"(?is)<!--.*?-->|<(script|style|noscript|svg|nav|header|footer|aside|form|iframe|button)\b[^>]*>.*?</\1>", "", s)

    def tag(m):
        close, name, attrs = m.group(1), m.group(2).lower(), m.group(3)
        if not re.fullmatch(KEEP, name):
            return ""
        if name == "a" and not close:
            h = re.search(r"""href\s*=\s*["']([^"'<>]+)""", attrs)
            href = urllib.parse.urljoin(base, html.unescape(h.group(1))) if h else ""
            return f'<a href="{html.escape(href)}">' if re.match(r"https?://", href) else "<a>"
        return f"<{close}{name}>"

    s = re.sub(r"""(?s)<(/?)([a-zA-Z][a-zA-Z0-9]*)\b((?:[^>"']|"[^"]*"|'[^']*')*)>""", tag, s)  # ">" may sit in quotes
    return re.sub(r"\s*\n\s*", "\n", s).strip()[:500_000]


def label(note_id, name, value):
    etapi("POST", "/attributes", {"noteId": note_id, "type": "label", "name": name, "value": value})


def canonical(link):
    """-> (kind, arg, url); url is what #pageUrl stores"""
    kind, arg = w.route(link)
    if kind == "search":
        raise ValueError("pass a link or an arXiv ID")
    return kind, arg, f"https://arxiv.org/abs/{arg}" if kind == "arxiv" else arg


def build(link):
    """Fetch a link -> {url, title, content (HTML), icon, pdf (bytes|None), pdf_name}. Shared with digest.py's Keep."""
    kind, arg, url = canonical(link)
    pdf, pdf_name = None, ""
    if kind == "arxiv":
        m = w.arxiv_meta(arg)
        if not m:
            raise ValueError(f"no arXiv paper {arg}")
        title, icon = m["title"], "bx bx-file"
        content = (f"<p><strong>Authors:</strong> {html.escape(m['authors'])}<br><strong>Published:</strong> "
                   f"{m['published']}<br><a href=\"{url}\">{url}</a></p><h2>Abstract</h2><p>{html.escape(m['abstract'])}</p>")
        pdf, _ = fetch(f"https://arxiv.org/pdf/{arg}")
        pdf_name = f"{arg}.pdf"
    else:
        data, ctype = fetch(url)
        if ctype == "application/pdf":
            pdf, pdf_name = data, urllib.parse.unquote(url.rstrip("/").rsplit("/", 1)[-1]) or "document.pdf"
            title, icon = pdf_name, "bx bx-file"
            content = f'<p><a href="{html.escape(url)}">{html.escape(url)}</a></p>'
        else:
            page = data.decode("utf-8", "replace")
            t = re.search(r"(?is)<title[^>]*>(.*?)</title>", page)
            title, icon = (w.strip_tags(t.group(1)) if t else "") or url, "bx bx-globe"
            content = f'<p>Source: <a href="{html.escape(url)}">{html.escape(url)}</a></p>' + clean_html(page, url)
    if pdf and not pdf.startswith(b"%PDF"):
        raise ValueError(f"{pdf_name} is not a PDF")
    return {"url": url, "title": title[:200], "content": content, "icon": icon, "pdf": pdf, "pdf_name": pdf_name}


def attach_pdf(note_id, pdf, name):
    att = etapi("POST", "/attachments", {"ownerId": note_id, "role": "file", "mime": "application/pdf",
                                         "title": name, "content": ""})
    etapi("PUT", f"/attachments/{att['attachmentId']}/content", pdf)


def own_label_note(name):
    """noteId of the note that itself carries #name (search also returns notes inheriting it), or None"""
    q = urllib.parse.urlencode({"search": f"#{name}", "limit": 2000, "includeArchivedNotes": "true"})
    return next((n["noteId"] for n in etapi("GET", "/notes?" + q)["results"]
                 if any(a["name"] == name and a["noteId"] == n["noteId"] for a in n["attributes"])), None)


def save(link):
    _, _, url = canonical(link)
    found = etapi("GET", "/notes?" + urllib.parse.urlencode({"search": f'#pageUrl="{url}"', "limit": 1}))["results"]
    if found and any(a["name"] == "feedItem" for a in found[0]["attributes"]):  # in Daily Feed: Keep it
        label(found[0]["noteId"], "keep", "true")
        return (f"\"{found[0]['title']}\" is in the Daily Feed; marked it Keep, so it moves into Knowledge Base "
                "(Blogs or Papers) within 5 minutes.")
    if found:
        where = ", ".join(etapi("GET", f"/notes/{pid}")["title"] for pid in found[0]["parentNoteIds"])
        return f"Already in Trilium: \"{found[0]['title']}\", under \"{where}\" (nothing new saved)."
    b = build(link)
    parent = own_label_note("kbPapers" if b["pdf"] else "clipperInbox") or PARENT or \
        etapi("GET", f"/inbox/{datetime.date.today()}")["noteId"]
    note = etapi("POST", "/create-note", {"parentNoteId": parent, "title": b["title"], "type": "text",
                                          "content": b["content"]})["note"]
    for k, v in {"pageUrl": url, "clipType": "page", "iconClass": b["icon"], "savedBy": "minicpm"}.items():
        label(note["noteId"], k, v)
    if b["pdf"]:
        attach_pdf(note["noteId"], b["pdf"], b["pdf_name"])
    where = etapi("GET", f"/notes/{parent}")["title"]
    return f"Saved to Trilium in \"{where}\": \"{b['title']}\"" + (f" with {b['pdf_name']} attached." if b["pdf"] else ".")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            if self.path != "/save":
                raise ValueError("unknown path")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            code, out = 200, save(str(body.get("url", "")))
        except Exception as e:
            code, out = 400, f"error: {e}"
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(out.encode())


def test():
    page = ('<html><head><title>T</title></head><body><nav>menu</nav><article><h1 class="x">Post</h1>'
            '<p onclick="evil()">Hi <a href="/b">link</a> <a href="javascript:alert(1)">bad</a></p>'
            '<script>x()</script><img src=x onerror=alert(1)><navbar-thing>kept</navbar-thing></article></body></html>')
    got = clean_html(page, "https://ex.com/post/")
    assert got == '<h1>Post</h1><p>Hi <a href="https://ex.com/b">link</a> <a>bad</a></p>kept', got
    assert clean_html('<body><h1 class="[&>a]:hidden">T</h1></body>', "https://ex.com/") == "<h1>T</h1>"
    card = "<article><p>Image-Text-to-Text • 28B</p></article>"
    post = "<main><h1>Real post</h1><p>" + "words " * 300 + "</p></main>"
    assert clean_html(f"<body>{card}{post}</body>", "https://ex.com/").startswith("<h1>Real post</h1>")
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    if not TOKEN:
        sys.exit("TRILIUM_TOKEN not set")
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
