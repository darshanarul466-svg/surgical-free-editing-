"""Runs generated programs against their tests, each in its own process with time and memory limits.

The programs are written by the model being trained. Each runs in a forked child of a long-lived runner process
(_runner.py, started as `python3 -I`), in an empty temp folder, in its own session, with a wall-clock timeout, a
CPU-time limit and a memory limit. On Kaggle all of this is also inside Kaggle's own sandbox.

Tester keeps one runner per CPU core and takes programs as they come, so tests can start while the GPU is still
writing the next batch. run_all() is the simple form: run these, wait for all of them.
"""
import json
import os
import queue
import struct
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 5.0      # seconds of wall time per program; a correct MBPP or HumanEval answer takes milliseconds
MEM_MB = 2048      # address-space limit per program
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_runner.py")

KINDS = ("passed", "assertion", "syntax", "name", "type", "timeout", "runtime")


def classify_line(last):
    if last.startswith("AssertionError"):
        return "assertion"
    if last.startswith(("SyntaxError", "IndentationError", "TabError")):
        return "syntax"
    if last.startswith(("NameError", "ImportError", "ModuleNotFoundError", "AttributeError")):
        return "name"
    if last.startswith("TypeError"):
        return "type"
    return "runtime"


def classify(rc, stderr, timed_out):
    """For a finished subprocess (the slow path)."""
    if timed_out:
        return "timeout"
    if rc == 0:
        return "passed"
    return classify_line(stderr.strip().splitlines()[-1] if stderr.strip() else "")


def run_one_subprocess(program, timeout=TIMEOUT):
    """The old way: a fresh `python3 -I` per program. Kept for systems without fork. Returns (kind, error)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
            err = r.stderr[-2000:]
            return classify(r.returncode, err, False), (err.strip().splitlines() or [""])[-1][:200]
        except subprocess.TimeoutExpired:
            return "timeout", f"no result after {timeout:.0f} s"


class _Runner:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-I", RUNNER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)

    def run(self, program, timeout, mem_mb):
        b = json.dumps({"program": program, "timeout": timeout, "mem_mb": mem_mb}).encode()
        self.p.stdin.write(struct.pack(">I", len(b)) + b)
        self.p.stdin.flush()
        head = self.p.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError("test runner stopped")
        r = json.loads(self.p.stdout.read(struct.unpack(">I", head)[0]))
        if r["kind"] == "ok":
            return "passed", ""
        if r["kind"] == "timeout":
            return "timeout", r["msg"]
        if r["kind"] == "crash":
            return "runtime", r["msg"]
        return classify_line(r["msg"]), r["msg"]

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.p.kill()


class Tester:
    """A pool of test runners. submit() returns a Future of (kind, error); it is safe to call from any thread."""

    def __init__(self, workers=None, timeout=TIMEOUT, mem_mb=MEM_MB):
        self.workers = workers or max(2, os.cpu_count() or 2)
        self.timeout, self.mem_mb = timeout, mem_mb
        self.fork = hasattr(os, "fork")
        self.free = queue.Queue()
        self.ex = ThreadPoolExecutor(self.workers, thread_name_prefix="tester")
        self._lock = threading.Lock()
        self._all = []

    def _get(self):
        try:
            return self.free.get_nowait()
        except queue.Empty:
            r = _Runner()
            with self._lock:
                self._all.append(r)
            return r

    def _run(self, program):
        if not self.fork:
            return run_one_subprocess(program, self.timeout)
        r = self._get()
        try:
            out = r.run(program, self.timeout, self.mem_mb)
        except Exception:  # noqa: BLE001  (a runner that broke is dropped; the program is retried once)
            r.close()
            r = _Runner()
            with self._lock:
                self._all.append(r)
            out = r.run(program, self.timeout, self.mem_mb)
        self.free.put(r)
        return out

    def submit(self, program):
        return self.ex.submit(self._run, program)

    def close(self):
        self.ex.shutdown(wait=True)
        for r in self._all:
            r.close()
        self._all = []


_default = None


def default_tester():
    global _default
    if _default is None:
        _default = Tester()
    return _default


def program_for(problem, completion):
    return problem.prompt + completion + "\n\n" + problem.tests + "\n"


def collect(problems, completions, futures):
    """Waits for the futures and returns the result rows, in problem order."""
    res = [f.result() for f in futures]
    return [{"pid": p.pid, "kind": k, "error": e, "completion": c}
            for p, c, (k, e) in zip(problems, completions, res)]


def run_all(problems, completions, tester=None):
    """List of {"pid", "kind", "error", "completion"} in problem order."""
    t = tester or default_tester()
    futs = [t.submit(program_for(p, c)) for p, c in zip(problems, completions)]
    return collect(problems, completions, futs)


def pass_rate(results):
    return 100.0 * sum(r["kind"] == "passed" for r in results) / max(len(results), 1)


def kinds(results):
    out = {k: 0 for k in KINDS}
    for r in results:
        out[r["kind"]] += 1
    return {k: v for k, v in out.items() if v}
