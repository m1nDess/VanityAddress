"""Local web UI server (stdlib only). Listens on 127.0.0.1 only.

    python server.py [--port 8777] [--no-browser]
"""
import argparse
import json
import mimetypes
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import patterns  # noqa: E402
from search import Searcher, Store  # noqa: E402

WEB = os.path.join(os.path.dirname(HERE), "web")
searcher: Searcher = None
ALLOWED_HOSTS = set()
# The page is served with "nosniff", so its files need the right types whatever the registry of the machine says.
for _ext, _type in ((".js", "text/javascript"), (".css", "text/css"), (".svg", "image/svg+xml"), (".ico", "image/x-icon")):
    mimetypes.add_type(_type, _ext)


class Handler(BaseHTTPRequestHandler):
    server_version = "vanity-address"

    def log_message(self, fmt, *args):  # quiet
        pass

    # Seeds are served by this API, so reject requests whose Host is not ours (DNS rebinding) and
    # state-changing requests from foreign origins (CSRF).
    def _guard(self, write=False):
        if self.headers.get("Host", "") not in ALLOWED_HOSTS:
            self._send(403, {"error": "forbidden host"})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and urlparse(origin).netloc not in ALLOWED_HOSTS:
            self._send(403, {"error": "forbidden origin"})
            return False
        if write and self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self._send(415, {"error": "json only"})
            return False
        return True

    def _send(self, code, obj=None, body=None, ctype="application/json; charset=utf-8"):
        if body is None:
            body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                         "font-src https://fonts.gstatic.com; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1 << 16:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self._guard():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        lang = query.get("lang", [None])[0]     # "ru" / "en": the language of the rule names in the answer
        if url.path == "/api/status":
            return self._send(200, searcher.status(lang))
        if url.path == "/api/results":
            since = int(query.get("since", ["0"])[0])
            return self._send(200, {"since": since, "results": searcher.results_since(since, lang)})
        # static files
        rel = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
        path = os.path.normpath(os.path.join(WEB, rel))
        if not path.startswith(WEB + os.sep) or not os.path.isfile(path):
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        with open(path, "rb") as f:
            self._send(200, body=f.read(), ctype=ctype)

    def do_POST(self):
        if not self._guard(write=True):
            return
        url = urlparse(self.path)
        try:
            body = self._json_body()
            if url.path == "/api/start":
                searcher.start(body)
                return self._send(200, {"ok": True})
            if url.path == "/api/stop":
                searcher.stop()
                return self._send(200, {"ok": True})
            if url.path == "/api/estimate":
                return self._send(200, {"rules": searcher.estimate(body)})
            return self._send(404, {"error": "not found"})
        except (patterns.RuleError, RuntimeError, ValueError) as e:
            return self._send(400, {"error": str(e)})


def main():
    global searcher
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    ALLOWED_HOSTS.update({f"127.0.0.1:{args.port}", f"localhost:{args.port}"})
    searcher = Searcher(Store())
    threading.Thread(target=searcher.init_engine, daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Vanity Address: {url}  (Ctrl+C to quit)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        searcher.stop(shutdown=True)


if __name__ == "__main__":
    main()
