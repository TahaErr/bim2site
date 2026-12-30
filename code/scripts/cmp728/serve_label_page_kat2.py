"""Serve the course Kat_2 label page, and nothing else, on 127.0.0.1 for the app's browser pane (protocol D101 (a)).

A copy of serve_label_page.py (the Kat_1 server, hashed in freeze/user_labels_kat1.sha256 and left unchanged) with
the Kat_2 page and save folder. Only the page itself is served: the same folder also holds the development agent
labels, which the user must not see while labelling blind, so there is no directory listing and every other path
answers 404. Labelling progress lives in the browser's localStorage for this origin (http://localhost:<port>): keep
the same port, or the page starts empty (the answers are still in the old origin's storage).

Saving: POST /save/user_labels_pass1.json or /save/user_labels_pass2.json writes the request body, byte for byte, to
work/out/cmp728/labels/user_kat2/<name>. The body is the text the page's own export button builds. An existing file
is never overwritten (answer 409), and the answer carries the sha256 of the bytes written.

    python -B scripts/cmp728/serve_label_page_kat2.py --port 8783
"""
import argparse
import hashlib
import http.server
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
PAGE = os.path.join(ROOT, "work", "out", "cmp728", "labels", "etiket_sayfasi_kat2.html")
PATHS = {"/", "/etiket_sayfasi_kat2.html"}
SAVE_DIR = os.path.join(ROOT, "work", "out", "cmp728", "labels", "user_kat2")
SAVE_NAMES = {"user_labels_pass1.json", "user_labels_pass2.json"}
MAX_BODY = 1 << 20
RESERVED = {8774, 8780, 8781, 8782}           # other pages' ports (PhD blind page, Kat_1 page, viewers)


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, with_body):
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        if path not in PATHS:
            self.send_error(404)
            return
        with open(PAGE, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if with_body:
            self.wfile.write(body)

    def do_GET(self):
        self._send(True)

    def do_HEAD(self):
        self._send(False)

    def do_POST(self):
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        name = path[len("/save/"):] if path.startswith("/save/") else ""
        if name not in SAVE_NAMES:
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            n = -1
        if n <= 0 or n > MAX_BODY:
            self.send_error(400)
            return
        body = self.rfile.read(n)
        os.makedirs(SAVE_DIR, exist_ok=True)
        dst = os.path.join(SAVE_DIR, name)
        try:
            with open(dst, "xb") as fh:  # exclusive create: never overwrite
                fh.write(body)
        except FileExistsError:
            self.send_error(409)
            return
        out = json.dumps({"saved": dst, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def main():
    ap = argparse.ArgumentParser(description="Serve the course Kat_2 label page, and nothing else, on 127.0.0.1.")
    ap.add_argument("--port", type=int, default=8783)
    args = ap.parse_args()
    if args.port in RESERVED:
        raise SystemExit("port %d belongs to another page; use 8783" % args.port)
    if not os.path.isfile(PAGE):
        raise SystemExit("label page not found: " + PAGE)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("serving %s on http://127.0.0.1:%d/" % (PAGE, args.port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
