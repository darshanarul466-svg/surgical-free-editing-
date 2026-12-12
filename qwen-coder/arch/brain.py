"""The team's side of the run, on the Arch box: Opus and the Haikus answer the Kaggle notebook's questions here,
with your own Claude sign-in, so no Claude token ever goes into Kaggle.

The notebook posts a question to /ask (a plan, Haiku jobs, a review) with a run id and a question id. The first
post starts the work; the notebook keeps posting the same question until the answer is ready, so a dropped
connection costs nothing and the same question is never asked of Opus twice. Every answer carries the run's cost
so far, measured here, which the notebook puts in its live events.

What arrives is checked before it reaches a model: only the four questions below, with size limits, and the
prompts themselves come from AGENTS.md on this machine, never from Kaggle.
"""
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coderlab import spec  # noqa: E402

OPS = ("start", "plan", "haikus", "review")
MAX_TEXT = 80_000
FILL_KEYS = {"MODEL": str, "N_LAYERS": int, "N_HAIKU": int, "MAX_CANDIDATES": int}
WAIT = 20  # seconds a post waits for the answer before saying "still running"


class BadQuestion(ValueError):
    pass


def _text(x, name):
    if not isinstance(x, str) or len(x) > MAX_TEXT:
        raise BadQuestion(f"{name} must be text of at most {MAX_TEXT} characters")
    return x


def _int(x, name, lo, hi):
    if not isinstance(x, int) or isinstance(x, bool) or not lo <= x <= hi:
        raise BadQuestion(f"{name} must be a whole number from {lo} to {hi}")
    return x


class Brain:
    def __init__(self, lead_effort="high", haiku_effort="low", max_usd=None, log=print, team_factory=None):
        self.lead_effort, self.haiku_effort, self.max_usd, self.log = lead_effort, haiku_effort, max_usd, log
        self.teams = {}
        self.asks = {}
        self.lock = threading.Lock()
        self.team_factory = team_factory

    # ------------------------------------------------------------------ checks
    def check(self, q):
        op = q.get("op")
        if op not in OPS:
            raise BadQuestion(f"unknown question {op!r}")
        _text(q.get("id"), "id")
        if len(q["id"]) > 64:
            raise BadQuestion("id too long")
        if op == "start":
            fill = q.get("fill")
            if not isinstance(fill, dict) or set(fill) != set(FILL_KEYS):
                raise BadQuestion(f"start needs fill with {sorted(FILL_KEYS)}")
            for k, t in FILL_KEYS.items():
                if not isinstance(fill[k], t) or (t is str and len(fill[k]) > 120):
                    raise BadQuestion(f"fill {k} is not valid")
            _int(fill["N_LAYERS"], "N_LAYERS", 1, 200)
            _int(fill["N_HAIKU"], "N_HAIKU", 1, 8)
            _int(fill["MAX_CANDIDATES"], "MAX_CANDIDATES", 1, spec.MAX_CANDIDATES)
            return
        _int(q.get("round"), "round", 0, 1000)
        if op == "plan":
            _text(q.get("report"), "report")
        elif op == "review":
            _text(q.get("text"), "text")
        elif op == "haikus":
            jobs = q.get("jobs")
            if not isinstance(jobs, list) or not 1 <= len(jobs) <= 8:
                raise BadQuestion("haikus needs 1 to 8 jobs")
            for j in jobs:
                if not (isinstance(j, list) and len(j) == 3):
                    raise BadQuestion("each job is [haiku number, kind, prompt]")
                _int(j[0], "haiku number", 1, 8)
                if j[1] not in ("haiku-data", "haiku-report"):
                    raise BadQuestion(f"unknown Haiku job {j[1]!r}")
                _text(j[2], "prompt")

    # ------------------------------------------------------------------ answering
    def ask(self, run, q):
        """Returns {"state": "running"} or {"state": "done", ...answer}. Raises BadQuestion."""
        self.check(q)
        key = (run, q["id"])
        with self.lock:
            a = self.asks.get(key)
            if a is None:
                if q["op"] != "start" and run not in self.teams:
                    raise BadQuestion("this run has not started here: restart the notebook's run cell")
                a = {"state": "running", "done": threading.Event(), "op": q["op"]}
                self.asks[key] = a
                threading.Thread(target=self._work, args=(run, q, a), daemon=True).start()
                self._prune()
        a["done"].wait(WAIT)
        return a.get("answer") or {"state": "running"}

    def _prune(self):
        if len(self.asks) > 200:
            done = [k for k, a in self.asks.items() if a["done"].is_set()]
            for k in done[: len(self.asks) - 200]:
                del self.asks[k]

    def _team(self, fill):
        if self.team_factory:
            return self.team_factory(fill)
        from coderlab import team
        return team.Team({**fill, "BOUNDS": spec.bounds_text()}, team.Ledger(),
                         lead_effort=self.lead_effort, haiku_effort=self.haiku_effort)

    def _work(self, run, q, a):
        op, t0 = q["op"], time.time()
        try:
            if op == "start":
                self.teams[run] = self._team(q["fill"])
                self.log(f"brain: run {run} started: Opus leads, {q['fill']['N_HAIKU']} Haikus, model "
                         f"{q['fill']['MODEL']}")
                ans = {}
            else:
                import anyio
                t = self.teams[run]
                if self.max_usd is not None and t.ledger.total() >= self.max_usd:
                    ans = {"out": None, "err": f"the Arch box's spending cap of ${self.max_usd:.2f} is reached"}
                    if op == "haikus":
                        ans = {"results": {str(j[0]): [None, ans["err"]] for j in q["jobs"]}}
                elif op == "plan":
                    out, err = anyio.run(t.plan, q["round"], q["report"])
                    ans = {"out": out, "err": err}
                elif op == "review":
                    out, err = anyio.run(t.review, q["round"], q["text"])
                    ans = {"out": out, "err": err}
                else:
                    res = anyio.run(t.haikus, q["round"], [tuple(j) for j in q["jobs"]])
                    ans = {"results": {str(n): [o, e] for n, (o, e) in res.items()}}
                r = t.ledger.round(q["round"])
                self.log(f"brain: round {q['round']} {op} answered in {time.time() - t0:.0f}s, "
                         f"round ${r['round_usd']:.3f}, run ${r['total_usd']:.3f}")
            t = self.teams.get(run)
            if t is not None:
                ans["notes"] = t.notes
                ans["ledger"] = {str(k): v for k, v in t.ledger.rounds.items()}
            a["answer"] = {"state": "done", **ans}
        except Exception as e:  # the notebook gets the error as text and carries on
            self.log(f"brain: {op} failed: {type(e).__name__}: {e}")
            a["answer"] = {"state": "done", "error": f"{type(e).__name__}: {e}"[:500]}
        finally:
            a["done"].set()
