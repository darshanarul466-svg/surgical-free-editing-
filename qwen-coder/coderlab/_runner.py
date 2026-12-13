"""A long-lived test runner process. execute.Tester starts a few of these with `python3 -I` and sends them
programs; each program runs in a forked child with CPU, memory and wall-clock limits, its own session (so a stray
subprocess is killed with it), its own empty temp folder, and stdin/stdout/stderr pointed at /dev/null.

Forking from a process that has already started Python costs about a millisecond, where starting a fresh
`python3` for every program cost tens of milliseconds of CPU each. That start-up cost, times every generated
answer, was what kept the CPU busy while the GPU waited.

Protocol on stdin/stdout: 4-byte big-endian length, then JSON. In: {"program", "timeout", "mem_mb"}.
Out: {"kind": "ok" | "err" | "timeout" | "crash", "msg": last line of the error}.
"""
import json
import os
import resource
import select
import shutil
import signal
import struct
import sys
import tempfile
import time
import traceback


def _child(program, timeout, mem_mb, w):
    try:
        os.setsid()
        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        lim = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        fd = os.open(os.devnull, os.O_RDWR)
        for k in (0, 1, 2):
            os.dup2(fd, k)
        g = {"__name__": "__main__", "__builtins__": __builtins__}
        try:
            exec(compile(program, "prog.py", "exec"), g)
            msg = "ok:"
        except SystemExit as e:
            msg = "ok:" if e.code in (None, 0) else f"err:SystemExit: {e.code}"
        except BaseException as e:  # noqa: BLE001  (the program under test may raise anything)
            lines = [x for x in "".join(traceback.format_exception_only(type(e), e)).splitlines() if x.strip()]
            msg = "err:" + (lines[-1].strip() if lines else type(e).__name__)
    except BaseException as e:  # noqa: BLE001
        msg = "err:RunnerError: " + repr(e)
    try:
        os.write(w, msg.encode("utf-8", "replace")[:2000])
    finally:
        os._exit(0)


def run(program, timeout, mem_mb):
    d = tempfile.mkdtemp(prefix="cl-")
    r, w = os.pipe()
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        os.chdir(d)
        _child(program, timeout, mem_mb, w)
    os.close(w)
    buf, end, timed_out = b"", time.monotonic() + timeout, False
    while True:
        left = end - time.monotonic()
        if left <= 0:
            timed_out = True
            break
        ready, _, _ = select.select([r], [], [], left)
        if not ready:
            continue
        chunk = os.read(r, 4096)
        if not chunk:
            break
        buf += chunk
    os.close(r)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    _, status = os.waitpid(pid, 0)
    shutil.rmtree(d, ignore_errors=True)
    if timed_out:
        return {"kind": "timeout", "msg": f"no result after {timeout:g} s"}
    text = buf.decode("utf-8", "replace")
    if text.startswith("ok:"):
        return {"kind": "ok", "msg": ""}
    if text.startswith("err:"):
        return {"kind": "err", "msg": text[4:][:200]}
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGXCPU:
        return {"kind": "timeout", "msg": "CPU limit reached"}
    return {"kind": "crash", "msg": f"the program died without a result (status {status})"}


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        msg = json.loads(inp.read(struct.unpack(">I", head)[0]))
        res = json.dumps(run(msg["program"], float(msg["timeout"]), int(msg["mem_mb"]))).encode()
        out.write(struct.pack(">I", len(res)) + res)
        out.flush()


if __name__ == "__main__":
    main()
