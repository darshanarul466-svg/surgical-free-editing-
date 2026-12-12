"""The event feed: every event goes to a local .jsonl file (kept with the notebook's output, so a run can always
be replayed) and, when a stream address is set, is sent live to the receiver on the Arch box.

Sending happens on a background thread, in batches, so a slow or broken connection never slows the training.
Each event carries the run id and a sequence number; if the connection drops, unsent events wait and go when it
comes back, and the receiver drops any it already has. The key goes in a header, never in the address.
"""
import json
import queue
import threading
import time
import urllib.request

SEND_EVERY = 1.0
BATCH = 200


class Feed:
    def __init__(self, path, run_id, url=None, key=None, log=print):
        self.f = open(path, "a", buffering=1) if path else None
        self.run_id, self.url, self.key, self.log = run_id, (url or "").rstrip("/"), key or "", log
        self.seq = 0
        self.q = queue.Queue()
        self.sent = self.failed_tries = 0
        self.last_error = ""
        self._stop = threading.Event()
        self.thread = None
        if self.url:
            if not self.url.startswith("https://") and not self.url.startswith("http://127.0.0.1"):
                raise SystemExit("GFS_STREAM_URL must start with https:// (the tunnel address)")
            self.thread = threading.Thread(target=self._sender, daemon=True)
            self.thread.start()

    def emit(self, kind, **fields):
        self.seq += 1
        ev = {"t": round(time.time(), 3), "kind": kind, "run": self.run_id, "seq": self.seq, **fields}
        line = json.dumps(ev, default=float)
        if self.f:
            self.f.write(line + "\n")
        if self.url:
            self.q.put(line)
        return ev

    # ---------------------------------------------------------------- sending
    def _post(self, lines):
        body = ("\n".join(lines) + "\n").encode()
        req = urllib.request.Request(self.url + "/events", data=body, method="POST",
                                     headers={"Content-Type": "application/x-ndjson",
                                              "Authorization": f"Bearer {self.key}",
                                              "User-Agent": "gfs-stream/1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            if r.status != 200:
                raise OSError(f"receiver answered {r.status}")

    def _sender(self):
        pending, wait = [], SEND_EVERY
        while True:
            try:
                while len(pending) < BATCH:
                    pending.append(self.q.get(timeout=wait if not pending else 0.05))
            except queue.Empty:
                pass
            if pending:
                try:
                    self._post(pending)
                    self.sent += len(pending)
                    pending, wait = [], SEND_EVERY
                    if self.failed_tries:
                        self.log(f"stream: connection back, {self.sent} events sent so far")
                    self.failed_tries = 0
                except Exception as e:
                    self.failed_tries += 1
                    self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
                    if self.failed_tries in (1, 5) or self.failed_tries % 30 == 0:
                        self.log(f"stream: could not reach the receiver ({self.last_error}); events wait and "
                                 f"retry, and the local file has them all")
                    wait = min(30.0, 2.0 * self.failed_tries)
                    time.sleep(wait)
            elif self._stop.is_set():
                return

    def close(self, timeout=30):
        if self.thread:
            self._stop.set()
            self.thread.join(timeout)
            if self.thread.is_alive() or not self.q.empty():
                self.log("stream: some events were not sent; they are all in the local events.jsonl")
        if self.f:
            self.f.close()
            self.f = None
