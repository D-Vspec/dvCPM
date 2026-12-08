#!/usr/bin/env python3
"""trilium-saver sidecar: POST /save {"url": ...} -> a new Trilium note. Stdlib only.

Holds TRILIUM_TOKEN, so the MiniCPM container (whose read_file tool can read any file in it) never sees it.
The model can only ask "save this link": no read, edit or delete of notes.
  arXiv link/ID -> text note (authors, date, abstract) + the PDF (on pifiles, linked; else an attachment)
  link to a PDF -> text note + the PDF (same)
  other link    -> text note with the page's article text (whitelisted tags only)
Notes are filed like the web clipper / Daily Feed: blogs -> Knowledge Base/Blogs (#clipperInbox),
papers and PDFs -> Knowledge Base/Papers (#kbPapers); Knowledge Base (TRILIUM_PARENT) if a folder is missing.
Self-check: python3 saver.py --test
"""
import datetime, hashlib, html, json, os, re, sys, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import websearch_mcp as w  # route(), arxiv_meta(), UA

API = os.environ.get("TRILIUM_API", "http://trilium:8080/etapi")
TOKEN = os.environ.get("TRILIUM_TOKEN", "")
PARENT = os.environ.get("TRILIUM_PARENT", "")
MAX_BYTES = 50 * 2**20
# pifiles (separate repo/stack): PDFs go there instead of into Trilium's database on the SD card
FILES_URL = os.environ.get("FILES_URL", "")  # http://files:8000 on the internal "pifiles" network
FILES_TOKEN = os.environ.get("FILES_TOKEN", "")
FILES_PUBLIC_URL = os.environ.get("FILES_PUBLIC_URL", "")  # the link in notes: http://dvpi.local (pifiles on port 80, LAN)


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


def img_src(attrs, base):
    """the real image URL of an <img>: lazy-load attributes first, then src, then the first srcset entry"""
    for attr in ("data-src", "data-lazy-src", "data-original", "src", "srcset"):
        m = re.search(attr + r"""\s*=\s*["']([^"'<>]+)""", attrs)
        if m and not m.group(1).startswith("data:"):
            return urllib.parse.urljoin(base, html.unescape(m.group(1)).split(",")[0].split()[0])
    return ""


def clean_html(page, base, images=False):
    """Main content as HTML with only KEEP tags and no attributes except http(s) link targets (no scripts/XSS).
    images=True (PDF copies) also keeps <img src> (http(s) only), <figure> and <figcaption>."""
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
        if images and name == "img":
            src = img_src(attrs, base)
            return f'<img src="{html.escape(src)}">' if re.match(r"https?://", src) else ""
        if not re.fullmatch(KEEP + ("|figure|figcaption" if images else ""), name):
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
    pdf, pdf_name, pdf_content = None, "", ""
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
            source = f'<p>Source: <a href="{html.escape(url)}">{html.escape(url)}</a></p>'
            content, pdf_content = source + clean_html(page, url), source + clean_html(page, url, images=True)
    if pdf and not pdf.startswith(b"%PDF"):
        raise ValueError(f"{pdf_name} is not a PDF")
    return {"url": url, "title": title[:200], "content": content, "icon": icon, "pdf": pdf, "pdf_name": pdf_name,
            "pdf_content": pdf_content or content}  # pdf_content: content plus images, for rendered PDF copies


def attach_pdf(note_id, pdf, name):
    att = etapi("POST", "/attachments", {"ownerId": note_id, "role": "file", "mime": "application/pdf",
                                         "title": name, "content": ""})
    etapi("PUT", f"/attachments/{att['attachmentId']}/content", pdf)


def slug(title, url):
    """file name for pifiles: readable, [a-z0-9-] only (its path whitelist), unique per URL"""
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80].rstrip("-") or "file"
    return f"{s}-{hashlib.sha1(url.encode()).hexdigest()[:6]}"


def pdf_link(public_url):
    return f'<p>PDF: <a href="{html.escape(public_url)}">{html.escape(public_url.rsplit("/", 1)[-1])}</a></p>'


PDF_LINK = re.compile(r'<p>PDF: <a href="[^"]*">[^<]*</a></p>')


def with_pdf_link(content, public_url):
    """note HTML with exactly one PDF link, at the top"""
    return pdf_link(public_url) + PDF_LINK.sub("", content)


def set_pdf_link(note_id, public_url):
    etapi("PUT", f"/notes/{note_id}/content",
          with_pdf_link(etapi("GET", f"/notes/{note_id}/content").decode(), public_url).encode(), "text/plain")
    for a in etapi("GET", f"/notes/{note_id}")["attributes"]:
        if a["name"] == "pdfUrl" and a["noteId"] == note_id:
            etapi("DELETE", f"/attributes/{a['attributeId']}")
    label(note_id, "pdfUrl", public_url)


def store_pdf(note_id, pdf, title, folder, url):
    """PDF -> pifiles at {folder}/{YYYY-MM}/{slug}.pdf, linked from the note (at the top, + #pdfUrl). Falls back to a Trilium
    attachment if pifiles isn't configured or the upload fails, so the PDF is never lost. -> public URL or None"""
    if FILES_URL and FILES_TOKEN:
        path = f"{folder}/{datetime.date.today():%Y-%m}/{slug(title, url)}.pdf"
        try:
            req = urllib.request.Request(f"{FILES_URL}/{path}", pdf, method="PUT", headers={
                "Authorization": f"Bearer {FILES_TOKEN}", "Content-Type": "application/pdf"})
            urllib.request.urlopen(req, timeout=60).close()
            public = f"{FILES_PUBLIC_URL or FILES_URL}/{path}"
            set_pdf_link(note_id, public)
            return public
        except Exception as e:
            print(f"pifiles upload failed ({e}); attaching to Trilium instead", file=sys.stderr, flush=True)
    attach_pdf(note_id, pdf, (slug(title, url) if title else "document") + ".pdf")
    return None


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
    stored = b["pdf"] and store_pdf(note["noteId"], b["pdf"], b["title"], "papers", url)
    where = etapi("GET", f"/notes/{parent}")["title"]
    return f"Saved to Trilium in \"{where}\": \"{b['title']}\"" + (
        " with the PDF linked." if stored else f" with {b['pdf_name']} attached." if b["pdf"] else ".")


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
    imgs = clean_html('<body><p>x</p><img src="data:x" data-src="/a.png"><figure><img srcset="b.jpg 1x, c.jpg 2x">'
                      '<figcaption>Cap</figcaption></figure><img src="javascript:x"></body>', "https://ex.com/p/", images=True)
    assert imgs == ('<p>x</p><img src="https://ex.com/a.png"><figure><img src="https://ex.com/p/b.jpg">'
                    '<figcaption>Cap</figcaption></figure>'), imgs
    assert "<img" not in clean_html('<body><img src="/a.png"></body>', "https://ex.com/")  # notes: no images
    s = slug("📄 Hacker News: Exit Signs — a Deep Dive!", "https://ex.com/a")
    assert re.fullmatch(r"hacker-news-exit-signs-a-deep-dive-[0-9a-f]{6}", s), s
    assert slug("x" * 200, "u").startswith("x" * 80 + "-") and slug("???", "u").startswith("file-")
    assert pdf_link("https://h:8443/papers/2026-12/a.pdf") == '<p>PDF: <a href="https://h:8443/papers/2026-12/a.pdf">a.pdf</a></p>'
    a = "https://h:8443/blogs/2026-12/a.pdf"
    moved = with_pdf_link("<p>Source</p><p>Body</p>" + pdf_link(a), "http://dvpi.local:8095/blogs/2026-12/a.pdf")
    assert moved == pdf_link("http://dvpi.local:8095/blogs/2026-12/a.pdf") + "<p>Source</p><p>Body</p>", moved
    # pifiles down -> the PDF is attached to the note instead
    global FILES_URL, FILES_TOKEN, attach_pdf
    keep, got = (FILES_URL, FILES_TOKEN, attach_pdf), []
    FILES_URL, FILES_TOKEN, attach_pdf = "http://127.0.0.1:9", "t", lambda nid, pdf, name: got.append((nid, name))
    assert store_pdf("n1", b"%PDF", "A paper", "papers", "https://ex.com/p") is None and got[0][0] == "n1", got
    FILES_URL, FILES_TOKEN, attach_pdf = keep
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    if not TOKEN:
        sys.exit("TRILIUM_TOKEN not set")
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
