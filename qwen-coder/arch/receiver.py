#!/usr/bin/env python3
"""Receives the Kaggle notebook's live events on the Arch box and writes them where gfs-viz reads them, and,
with --brain, answers the notebook's questions with Opus and the Haikus (see brain.py).

  GFS_STREAM_KEY=... python3 receiver.py --port 8787 --out runs/ [--brain]

It listens on 127.0.0.1 only; the Cloudflare tunnel is what reaches it from outside. Every POST must carry the
key in an "Authorization: Bearer" header, or it is refused. Each line must be a JSON event with a run id and a
sequence number; it goes to <out>/<run>/events.jsonl, and a line already written (a retry) is skipped.
The events part uses the standard library only; --brain needs the Claude Agent SDK.
"""
import argparse
import hmac
import http.server
import json
import os
import re
import sys
import threading

MAX_BODY = 8 * 1024 * 1024
RUN_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class Store:
    def __init__(self, out):
        self.out = out
        self.seen = {}
        self.lock = threading.Lock()
        self.count = 0

    def _seen(self, run):
        if run not in self.seen:
            s = set()
            path = os.path.join(self.out, run, "events.jsonl")
            if os.path.exists(path):
                for line in open(path, encoding="utf-8", errors="replace"):
                    try:
                        s.add(int(json.loads(line)["seq"]))
                    except (ValueError, KeyError, TypeError):
                        pass
            self.seen[run] = s
        return self.seen[run]

    def add(self, lines):
        new = bad = 0
        with self.lock:
            files = {}
            try:
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                        run, seq, kind = ev["run"], int(ev["seq"]), ev["kind"]
                        if not (isinstance(run, str) and RUN_RE.match(run) and isinstance(kind, str)):
                            raise ValueError
                    except (ValueError, KeyError, TypeError):
                        bad += 1
                        continue
                    seen = self._seen(run)
                    if seq in seen:
                        continue
                    if run not in files:
                        os.makedirs(os.path.join(self.out, run), exist_ok=True)
                        files[run] = open(os.path.join(self.out, run, "events.jsonl"), "a", encoding="utf-8")
                    files[run].write(json.dumps(ev) + "\n")
                    seen.add(seq)
                    new += 1
            finally:
                for f in files.values():
                    f.close()
            self.count += new
        return new, bad


def make_handler(store, key, brain=None):
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "gfs-receiver"

        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = (json.dumps(body) + "\n").encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/events", "/ask") or (self.path == "/ask" and brain is None):
                return self._send(404, {"error": "not found"})
            auth = self.headers.get("Authorization", "")
            if not hmac.compare_digest(auth.encode(), f"Bearer {key}".encode()):
                return self._send(401, {"error": "wrong or missing key"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._send(413, {"error": "body too large"})
            body = self.rfile.read(n).decode("utf-8", errors="replace")
            if self.path == "/ask":
                return self._ask(body)
            new, bad = store.add(body.split("\n"))
            if new:
                print(f"receiver: +{new} events ({store.count} in all)", flush=True)
            self._send(200, {"new": new, "bad": bad})

        def _ask(self, body):
            from brain import BadQuestion
            try:
                q = json.loads(body)
                run = q.get("run") if isinstance(q, dict) else None
                if not (isinstance(run, str) and RUN_RE.match(run)):
                    raise BadQuestion("a run id is needed")
                ans = brain.ask(run, q)
            except (ValueError, BadQuestion) as e:
                return self._send(400, {"error": str(e)[:300]})
            self._send(200, ans)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--out", default="runs")
    p.add_argument("--brain", action="store_true", help="also answer the notebook's questions with Opus and Haikus")
    p.add_argument("--lead-effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--haiku-effort", default="low", choices=["low", "medium", "high"])
    p.add_argument("--max-usd", type=float, default=None, help="stop calling the models once a run has cost this")
    a = p.parse_args()
    key = os.environ.get("GFS_STREAM_KEY", "")
    if len(key) < 24:
        sys.exit("receiver: set GFS_STREAM_KEY to a random key of at least 24 characters (stream.sh makes one)")
    os.makedirs(a.out, exist_ok=True)
    brain = None
    if a.brain:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from brain import Brain
        from coderlab import team
        print(f"receiver: Opus and the Haikus answer here, signed in with your {team.check_credentials()}", flush=True)
        brain = Brain(a.lead_effort, a.haiku_effort, a.max_usd, log=lambda m: print(m, flush=True))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Store(a.out), key, brain))
    print(f"receiver: listening on 127.0.0.1:{a.port}, writing to {os.path.abspath(a.out)}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
