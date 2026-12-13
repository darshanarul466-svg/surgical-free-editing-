"""Fast checks of the parts that need no model: formats, the code runner, the limits on Opus's settings,
the fit verdict, the cost ledger, the prompts in AGENTS.md, the stream with its receiver, and the questions the
notebook asks the Arch box (with a fake team, so no model is called)."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from coderlab import data, execute, spec, team  # noqa: E402
from coderlab.experiment import fit_verdict  # noqa: E402
from coderlab.stream import Feed  # noqa: E402
from fixtures import small_sets  # noqa: E402


def test_references_pass_and_wrong_answers_fail():
    sets = small_sets()
    for name in ("train", "humaneval"):
        ps = sets[name][:6]
        res = execute.run_all(ps, [p.reference for p in ps])
        assert all(r["kind"] == "passed" for r in res), res
    p = sets["train"][0]
    kinds = [execute.run_all([p], [c])[0]["kind"] for c in
             ["def first_repeated_char(s):\n    return 'x'\n", "def first_repeated_char(s)\n  return 1\n",
              "def other(s):\n    return 1\n", "def first_repeated_char(s):\n    while True: pass\n"]]
    assert kinds == ["assertion", "syntax", "name", "timeout"] or kinds[:3] == ["assertion", "syntax", "name"]


def test_cut_at_stops():
    t = "    return x\n\nassert f(1) == 2\nprint(3)"
    assert data.cut_at_stops(t, data.MBPP_STOPS) == "    return x\n"
    assert data.cut_at_stops("    return 1\ndef g():\n", data.HUMANEVAL_STOPS) == "    return 1"


def test_sets_are_disjoint():
    s = small_sets()
    data.check_disjoint(s)
    s["judge"].append(s["train"][0])
    try:
        data.check_disjoint(s)
        assert False, "overlap not caught"
    except ValueError:
        pass


GOOD = {"name": "a", "why": "w", "evidence": "e", "layers": [3, 1, 2], "modules": ["v_proj", "q_proj"], "rank": 8,
        "alpha": 16, "dropout": 0.05, "lr": 2e-4, "steps": 100, "batch_size": 8, "warmup_steps": 10,
        "weight_decay": 0.0, "data": "all", "data_criterion": ""}


def test_spec_limits_drop_not_clip():
    c, err = spec.check(GOOD)
    assert err is None and c["layers"] == [1, 2, 3] and c["modules"] == ["q_proj", "v_proj"]
    for bad in ({"lr": 0.01}, {"rank": 256}, {"steps": 5000}, {"layers": [24]}, {"layers": []}, {"modules": ["lm_head"]},
                {"steps": 10.5}, {"data": "heldout"}, {"data": "haiku", "data_criterion": ""}, {"batch_size": True}):
        c, err = spec.check({**GOOD, **bad})
        assert c is None and err, bad
    assert spec.compact([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"


def test_fit_verdict():
    base = {"train_acc": 40, "heldout_acc": 30, "train_loss": 1.0, "heldout_loss": 1.1}
    assert fit_verdict({"train_acc": 60, "heldout_acc": 30, "train_loss": 0.6, "heldout_loss": 1.2}, base)[0] == "OVERFITTING"
    assert fit_verdict({"train_acc": 41, "heldout_acc": 30, "train_loss": 0.99, "heldout_loss": 1.1}, base)[0] == "UNDERFITTING"
    assert fit_verdict({"train_acc": 46, "heldout_acc": 35, "train_loss": 0.9, "heldout_loss": 1.05}, base)[0] == "GOOD FIT"


def test_ledger():
    L = team.Ledger()
    L.add(1, "opus", 0.5, {"input_tokens": 1000, "output_tokens": 200})
    L.add(1, "haiku", 0.01, {"input_tokens": 300, "output_tokens": 50, "cache_read_input_tokens": 7})
    L.add(2, "opus", 0.25, {})
    r = L.round(1)
    assert r["round_usd"] == 0.51 and r["opus_in"] == 1000 and r["haiku_cache_read"] == 7 and r["total_usd"] == 0.76


def test_prompts_fill():
    p = team.load_prompts({"MODEL": "Qwen", "N_LAYERS": 24, "N_HAIKU": 8, "MAX_CANDIDATES": 4,
                           "BOUNDS": spec.bounds_text()})
    assert set(p) == set(team.PROMPTS)
    for body in p.values():
        assert "{MODEL}" not in body and "{BOUNDS}" not in body and "{N_HAIKU}" not in body
    assert "10 points above" in p["lead-plan"] and "rank: 1 to 128" in p["lead-plan"]
    agents = open(os.path.join(ROOT, "AGENTS.md")).read().lower()
    for word in ("expect", "likely gain", "2 to 5", "should reach"):
        assert word not in agents, f"AGENTS.md should hold no gain estimate ({word})"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_stream_to_receiver():
    with tempfile.TemporaryDirectory() as d:
        port = free_port()
        env = {**os.environ, "GFS_STREAM_KEY": "k" * 32}
        rx = subprocess.Popen([sys.executable, os.path.join(ROOT, "arch", "receiver.py"), "--port", str(port),
                               "--out", d], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for _ in range(50):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.1)
            # a wrong key is refused
            req = urllib.request.Request(f"http://127.0.0.1:{port}/events", data=b'{"kind":"x"}\n', method="POST",
                                         headers={"Authorization": "Bearer wrong"})
            try:
                urllib.request.urlopen(req, timeout=3)
                assert False, "wrong key accepted"
            except urllib.error.HTTPError as e:
                assert e.code == 401
            f = Feed(os.path.join(d, "local.jsonl"), "run-test", f"http://127.0.0.1:{port}", "k" * 32, log=lambda m: None)
            for i in range(250):
                f.emit("status", text=f"step {i}")
            f.emit("lm", round=1, humaneval=31.0)
            f.close()
            # sending the same events again (a retry after a lost answer) must not duplicate them
            lines = open(os.path.join(d, "local.jsonl")).read()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/events", data=lines.encode(), method="POST",
                                         headers={"Authorization": "Bearer " + "k" * 32})
            urllib.request.urlopen(req, timeout=3)
            got = open(os.path.join(d, "run-test", "events.jsonl")).read().splitlines()
            assert len(got) == 251, len(got)
            assert json.loads(got[-1])["kind"] == "lm"
        finally:
            rx.terminate()
            rx.wait(5)


class FakeTeam:
    """Stands in for team.Team on the Arch side: counts calls and records a cost like the real ledger."""
    calls = []

    def __init__(self, fill):
        self.fill, self.ledger, self.notes = fill, team.Ledger(), ""

    async def plan(self, rnd, report):
        FakeTeam.calls.append(("plan", rnd))
        self.ledger.add(rnd, "opus", 0.5, {"input_tokens": 1000, "output_tokens": 200})
        self.notes = "try attention first"
        return {"candidates": [], "notes": self.notes}, None

    async def haikus(self, rnd, jobs):
        FakeTeam.calls.append(("haikus", rnd))
        self.ledger.add(rnd, "haiku", 0.01 * len(jobs), {"input_tokens": 500, "output_tokens": 50})
        return {n: ({"kind": kind}, None) for n, kind, _ in jobs}

    async def review(self, rnd, text):
        FakeTeam.calls.append(("review", rnd))
        return {"send": [], "notes": "none good"}, None


def test_arch_brain_round_trip():
    import threading
    import http.server
    sys.path.insert(0, os.path.join(ROOT, "arch"))
    import brain
    import receiver
    from coderlab.remote import ArchUnreachable, RemoteTeam
    FakeTeam.calls = []
    with tempfile.TemporaryDirectory() as d:
        b = brain.Brain(log=lambda m: None, team_factory=FakeTeam)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), receiver.make_handler(receiver.Store(d), "k" * 32, b))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        fill = {"MODEL": "stand-in", "N_LAYERS": 24, "N_HAIKU": 8, "MAX_CANDIDATES": 4}
        try:
            # a wrong key never reaches the team
            try:
                RemoteTeam(url, "wrong", "r1", fill, log=lambda m: None)
                assert False, "wrong key accepted"
            except ArchUnreachable as e:
                assert "key" in str(e)
            t = RemoteTeam(url, "k" * 32, "r1", fill, log=lambda m: None)
            import anyio
            out, err = anyio.run(t.plan, 1, "report text")
            assert err is None and out["notes"] == "try attention first" and t.notes == "try attention first"
            res = anyio.run(t.haikus, 1, [(1, "haiku-data", "pick"), (2, "haiku-report", "read")])
            assert res[1][0]["kind"] == "haiku-data" and res[2][0]["kind"] == "haiku-report"
            # the cost is measured on the Arch side and comes back with every answer
            r = t.ledger.round(1)
            assert abs(r["opus_usd"] - 0.5) < 1e-9 and abs(r["haiku_usd"] - 0.02) < 1e-9, r
            assert r["opus_in"] == 1000
            # asking the same question again (a retry after a dropped connection) does not call the team again
            q = {"run": "r1", "id": "plan-x", "op": "plan", "round": 2, "report": "r"}
            b.ask("r1", q)
            b.ask("r1", q)
            assert FakeTeam.calls.count(("plan", 2)) == 1, FakeTeam.calls
            # questions outside the four allowed, or a Haiku asked to do something else, are refused
            for bad in ({"op": "shell", "id": "a", "round": 1},
                        {"op": "haikus", "id": "b", "round": 1, "jobs": [[1, "lead-plan", "x"]]},
                        {"op": "plan", "id": "c", "round": 1, "report": "x" * 100_000},
                        {"op": "start", "id": "d", "fill": {**fill, "N_HAIKU": 50}}):
                try:
                    b.ask("r1", bad)
                    assert False, bad
                except brain.BadQuestion:
                    pass
            # a run that never started is refused
            try:
                b.ask("other", {"op": "plan", "id": "e", "round": 1, "report": "x"})
                assert False
            except brain.BadQuestion:
                pass
        finally:
            srv.shutdown()



def test_tester_limits_and_speed():
    import time
    t = execute.Tester(workers=4, timeout=2)
    try:
        cases = {"assert 1 == 1": "passed", "assert 1 == 2": "assertion", "def (:": "syntax", "foo()": "name",
                 "len(1)": "type", "while True: pass": "timeout", "import time; time.sleep(30)": "timeout",
                 "import sys; sys.exit(0)": "passed", "x = bytearray(10 ** 11)": "runtime", "input()": "runtime"}
        got = {k: t.submit(k).result()[0] for k in cases}
        assert got == cases, got
        t0 = time.time()
        fs = [t.submit("def f(x):\n    return x + 1\nassert f(1) == 2") for _ in range(300)]
        assert all(f.result()[0] == "passed" for f in fs)
        assert time.time() - t0 < 10, "300 tiny programs took too long"
    finally:
        t.close()


def test_kodcode_shapes_and_decontamination():
    from coderlab.data import decontaminate, kodcode_problem
    row = {"question_id": "Leetcode_1_I", "subset": "Leetcode", "question": "Return the largest product of two items.",
           "solution": 'import math\ndef best(nums):\n    """old doc"""\n    nums.sort()\n    return nums[-1] * nums[-2]',
           "test": "from solution import best\n\ndef test_a():\n    assert best([1, 5, 3]) == 15\n",
           "test_info": [{"function_name": "best"}]}
    p = kodcode_problem(row)
    assert p.prompt.startswith("import math\ndef best(nums):\n    \"\"\"") and "old doc" not in p.prompt + p.reference
    assert p.reference.startswith("    nums.sort()")
    assert execute.run_all([p], [p.reference])[0]["kind"] == "passed"
    assert execute.run_all([p], ["    return 0\n"])[0]["kind"] == "assertion"
    two = kodcode_problem({**row, "solution": "def helper(x):\n    return x\n\ndef best(nums):\n    return 15"})
    assert two.prompt.startswith('"""') and execute.run_all([two], [two.reference])[0]["kind"] == "passed"
    assert kodcode_problem({**row, "subset": "Docs"}) is None
    sets = small_sets()
    he = sets["humaneval"][0]
    copy = kodcode_problem({**row, "question": he.prompt.split('"""')[1]})
    kept, dropped = decontaminate([p, copy], sets)
    assert dropped == 1 and kept == [p]


def test_new_data_choices():
    for d in ("kodcode", "kodcode+mbpp", "self"):
        c, err = spec.check({**GOOD, "data": d, "lr": 1e-3, "steps": 2000, "batch_size": 32, "rank": 64})
        assert err is None and c["data"] == d
    assert "KodCode" in spec.bounds_text()

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
