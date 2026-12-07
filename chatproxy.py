#!/usr/bin/env python3
"""chat-proxy: sits in front of MiniCPM's llama-server (web UI + API) and passes everything through,
except a chat message that is exactly /pi or /stats: that one is answered at once with stack-info's
system_status text and the model never runs (it is unusable when the Pi is pegged at 100%).
Holds no secrets beyond LLAMA_API_KEY, which it uses only to check requests. Self-check: python3 chatproxy.py --test
"""
import hmac, http.client, json, os, sys, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("UPSTREAM", "minicpm:8080")
STACK = os.environ.get("STACK_URL", "http://stack-info:8000/tool")
KEY = os.environ.get("LLAMA_API_KEY", "")
COMMANDS = {"/pi", "/stats"}
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization", "proxy-connection"}


def command(body):
    """the /pi command if the last message is one, else None"""
    msgs = body.get("messages") or []
    if not msgs or msgs[-1].get("role") != "user":
        return None
    c = msgs[-1].get("content")
    if isinstance(c, list):  # [{"type": "text", "text": ...}, ...]
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    c = (c or "").strip().lower()
    return c if c in COMMANDS else None


def pi_stats():
    try:
        req = urllib.request.Request(STACK, json.dumps({"name": "system_status", "args": {}}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode()
    except Exception as e:
        return f"stack-info not available ({type(e).__name__}: {e})"


def completion(text, stream):
    """OpenAI chat.completion (or its SSE stream) carrying text, the shape the web UI renders"""
    base = {"id": f"pi-{int(time.time() * 1000)}", "created": int(time.time()), "model": "pi-stats"}
    if not stream:
        return "application/json", json.dumps(base | {"object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()
    chunk = lambda delta, fin: "data: " + json.dumps(base | {"object": "chat.completion.chunk", "choices": [
        {"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n"
    return "text/event-stream", (chunk({"role": "assistant", "content": text}, None) + chunk({}, "stop")
                                 + "data: [DONE]\n\n").encode()


def authorized(headers):
    if not KEY:
        return True
    got = headers.get("Authorization", "").removeprefix("Bearer ").strip() or headers.get("X-Api-Key", "")
    return hmac.compare_digest(got.encode(), KEY.encode())


class Handler(BaseHTTPRequestHandler):  # HTTP/1.0: one request per connection, so no chunked re-encoding
    def handle_one(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        if self.command == "POST" and self.path.split("?")[0].endswith("/chat/completions"):
            try:
                req = json.loads(body)
                cmd = command(req)
            except (ValueError, AttributeError):
                cmd = None
            if cmd:
                if not authorized(self.headers):
                    return self.reply(401, "application/json", b'{"error": {"message": "Invalid API Key", "code": 401}}')
                return self.reply(200, *completion("```\n" + pi_stats().strip() + "\n```", bool(req.get("stream"))))
        self.forward(body)

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = handle_one

    def reply(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def forward(self, body):
        up = http.client.HTTPConnection(UPSTREAM, timeout=900)
        try:
            up.request(self.command, self.path, body or None,
                       # keep the browser's Host: llama-server 403s requests whose Origin doesn't match it
                       {k: v for k, v in self.headers.items() if k.lower() not in HOP})
            r = up.getresponse()
        except OSError as e:
            return self.reply(502, "text/plain", f"MiniCPM not reachable: {e}".encode())
        self.send_response(r.status, r.reason)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.end_headers()
        try:
            while chunk := r.read1(65536):  # read1: stream tokens as they arrive
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser stopped the generation; closing upstream makes llama-server stop too
        finally:
            up.close()

    def log_message(self, fmt, *args):
        pass  # llama-server logs the traffic already


def test():
    assert command({"messages": [{"role": "user", "content": " /PI "}]}) == "/pi"
    assert command({"messages": [{"role": "user", "content": [{"type": "text", "text": "/stats"}]}]}) == "/stats"
    assert command({"messages": [{"role": "user", "content": "/pi is it busy?"}]}) is None
    assert command({"messages": [{"role": "user", "content": "/pi"}, {"role": "assistant", "content": "x"}]}) is None
    ctype, data = completion("hi", True)
    assert ctype == "text/event-stream" and data.endswith(b"data: [DONE]\n\n") and b'"content": "hi"' in data
    assert json.loads(completion("hi", False)[1])["choices"][0]["message"]["content"] == "hi"
    global KEY
    KEY = "k"
    assert authorized({"Authorization": "Bearer k"}) and not authorized({"Authorization": "Bearer x"}) and not authorized({})
    print("ok")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
        sys.exit()
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
