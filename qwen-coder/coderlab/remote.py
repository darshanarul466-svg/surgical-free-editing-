"""The notebook's side of the team: Opus and the Haikus run on the Arch box (arch/brain.py), and this asks them
through the same tunnel the live events use. No Claude token is needed or read here.

RemoteTeam has the same methods as team.Team (plan, haikus, review, notes, ledger), so the experiment does not
know the difference. Each question has an id; if the connection drops, the same question is asked again and the
Arch box answers it once.
"""
import itertools
import json
import time
import urllib.error
import urllib.request

from .team import Ledger


class ArchUnreachable(RuntimeError):
    pass


class RemoteLedger(Ledger):
    """The cost ledger as last reported by the Arch box, where the calls are made and measured."""

    def update(self, rounds):
        if isinstance(rounds, dict):
            self.rounds = {int(k): v for k, v in rounds.items()}


class RemoteTeam:
    def __init__(self, url, key, run_id, fill, log=print, patience=3600):
        if not (url.startswith("https://") or url.startswith("http://127.0.0.1")):
            raise ValueError("the Arch box address must start with https://")
        self.url, self.key, self.run_id, self.log, self.patience = url.rstrip("/"), key, run_id, log, patience
        self.ledger = RemoteLedger()
        self.notes = ""
        self.ids = itertools.count(1)
        ans = self._ask({"op": "start", "fill": fill})
        if "error" in ans:
            raise ArchUnreachable(f"the Arch box would not start the run: {ans['error']}")

    def _post(self, q):
        req = urllib.request.Request(self.url + "/ask", data=json.dumps(q).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self.key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def _ask(self, q):
        q = {**q, "run": self.run_id, "id": f"{q['op']}-{next(self.ids)}"}
        start, last_note, delay = time.time(), time.time(), 2
        while True:
            try:
                ans = self._post(q)
                delay = 2
                if ans.get("state") == "done":
                    self.ledger.update(ans.get("ledger"))
                    self.notes = ans.get("notes", self.notes) or ""
                    return ans
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    raise ArchUnreachable("the Arch box refused the key: GFS_STREAM_KEY does not match qwen-coder/.env")
                if e.code == 400:
                    try:
                        msg = json.loads(e.read().decode()).get("error", "")
                    except ValueError:
                        msg = ""
                    raise ArchUnreachable(f"the Arch box refused the question: {msg}")
                self._wait(f"HTTP {e.code}", start, delay)
                delay = min(delay * 2, 60)
            except (urllib.error.URLError, OSError, ValueError) as e:
                self._wait(type(e).__name__, start, delay)
                delay = min(delay * 2, 60)
            if time.time() - last_note > 120:
                self.log(f"  still waiting for the Arch box ({time.time() - start:.0f}s, {q['op']})")
                last_note = time.time()

    def _wait(self, why, start, delay):
        if time.time() - start > self.patience:
            raise ArchUnreachable(f"no answer from the Arch box for {self.patience // 60} minutes ({why}); "
                                  "is ./arch/stream.sh still running, and is GFS_STREAM_URL current?")
        time.sleep(delay)

    # the same coroutines as team.Team; the waiting happens in a worker thread
    async def plan(self, rnd, report):
        import anyio
        ans = await anyio.to_thread.run_sync(self._ask, {"op": "plan", "round": rnd, "report": report})
        return ans.get("out"), ans.get("err") or ans.get("error")

    async def review(self, rnd, text):
        import anyio
        ans = await anyio.to_thread.run_sync(self._ask, {"op": "review", "round": rnd, "text": text})
        return ans.get("out"), ans.get("err") or ans.get("error")

    async def haikus(self, rnd, jobs):
        import anyio
        ans = await anyio.to_thread.run_sync(self._ask, {"op": "haikus", "round": rnd,
                                                         "jobs": [list(j) for j in jobs]})
        if "error" in ans:
            return {n: (None, ans["error"]) for n, _, _ in jobs}
        return {int(n): (r[0], r[1]) for n, r in (ans.get("results") or {}).items()}
