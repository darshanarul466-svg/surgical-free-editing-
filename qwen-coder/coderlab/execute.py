"""Runs generated programs against their tests, each in its own Python process with a time limit.

The programs are written by the model being trained, so they run in a fresh `python3 -I` process in a temporary
folder, with no network use expected and a hard timeout. On Kaggle that process is inside Kaggle's own sandbox.
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 10.0

KINDS = ("passed", "assertion", "syntax", "name", "type", "timeout", "runtime")


def classify(rc, stderr, timed_out):
    if timed_out:
        return "timeout"
    if rc == 0:
        return "passed"
    last = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    if last.startswith("AssertionError"):
        return "assertion"
    if last.startswith(("SyntaxError", "IndentationError", "TabError")):
        return "syntax"
    if last.startswith(("NameError", "ImportError", "ModuleNotFoundError", "AttributeError")):
        return "name"
    if last.startswith("TypeError"):
        return "type"
    return "runtime"


def run_one(program, timeout=TIMEOUT):
    """Returns (kind, last line of stderr)."""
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


def program_for(problem, completion):
    return problem.prompt + completion + "\n\n" + problem.tests + "\n"


def run_all(problems, completions, workers=8, timeout=TIMEOUT):
    """List of {"pid", "kind", "error", "completion"} in problem order."""
    progs = [program_for(p, c) for p, c in zip(problems, completions)]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda s: run_one(s, timeout), progs))
    return [{"pid": p.pid, "kind": k, "error": e, "completion": c}
            for p, c, (k, e) in zip(problems, completions, res)]


def pass_rate(results):
    return 100.0 * sum(r["kind"] == "passed" for r in results) / max(len(results), 1)


def kinds(results):
    out = {k: 0 for k in KINDS}
    for r in results:
        out[r["kind"]] += 1
    return {k: v for k, v in out.items() if v}
