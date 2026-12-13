"""Both GPUs at once: one worker process per GPU, each with its own copy of the model.

Kaggle's 2 x T4 gives two separate 16 GB cards. A 0.5B model fits on each many times over, so rather than split
one model across them, each card gets a whole copy:
  - scoring (generate) splits the problems between the cards, and each card's batches stream back as they finish
    so the CPU can test them while the cards keep writing;
  - candidates train side by side, one per card;
  - a change the judge looks at is added to every copy, and taken back from every copy if the judge says no,
    so the copies stay identical.

GPUPool has the same methods as HFBackend, so the experiment does not care which it has. Workers are started with
"spawn", so the main process never touches CUDA. Changes travel as low-rank factors, not dense matrices.
"""
import importlib
import multiprocessing as mp
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor


def _build(builder, kwargs):
    mod, fn = builder.split(":")
    return getattr(importlib.import_module(mod), fn)(**kwargs)


def _worker(conn, builder, kwargs):
    try:
        b = _build(builder, kwargs)
        conn.send(("ok", {"name": b.name, "n_layers": b.n_layers}))
    except BaseException:  # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    saved = {}
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        cmd, args = msg
        if cmd == "stop":
            conn.send(("ok", None))
            return
        try:
            if cmd == "generate":
                problems, n, temp = args
                res = b.generate(problems, on_chunk=lambda idx, texts: conn.send(("chunk", (idx, texts))),
                                 n=n, temperature=temp)
                res = None  # already streamed
            elif cmd == "loss_parts":
                res = b.loss_parts(args)
            elif cmd == "candidate":
                from .jobs import run_candidate
                res = run_candidate(b, args, lambda text: conn.send(("event", text)))
            elif cmd == "apply":
                token, deltas = args
                saved[token] = b.apply(deltas)
                res = None
            elif cmd == "restore":
                b.restore(saved.pop(args))
                res = None
            elif cmd == "forget":
                saved.pop(args, None)
                res = None
            elif cmd == "shift_from_start":
                res = b.shift_from_start()
            elif cmd == "save":
                b.save(args)
                res = None
            else:
                raise ValueError(f"unknown command {cmd}")
            conn.send(("ok", res))
        except BaseException:  # noqa: BLE001
            conn.send(("err", traceback.format_exc()))


class WorkerError(RuntimeError):
    pass


class _W:
    def __init__(self, ctx, builder, kwargs):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, builder, kwargs), daemon=True)
        self.proc.start()
        child.close()
        self.lock = threading.Lock()
        self.label = kwargs.get("device", "worker")

    def call(self, cmd, args=None, on_msg=None):
        with self.lock:
            self.conn.send((cmd, args))
            while True:
                kind, payload = self.conn.recv()
                if kind == "ok":
                    return payload
                if kind == "err":
                    raise WorkerError(f"{self.label}: {payload}")
                if on_msg:
                    on_msg(kind, payload)

    def ready(self):
        kind, payload = self.conn.recv()
        if kind != "ok":
            raise WorkerError(f"{self.label} did not start: {payload}")
        return payload


class GPUPool:
    def __init__(self, builder, kwargs_per_worker):
        ctx = mp.get_context("spawn")
        self.workers = [_W(ctx, builder, kw) for kw in kwargs_per_worker]
        info = [w.ready() for w in self.workers]
        self.name, self.n_layers = info[0]["name"], info[0]["n_layers"]
        self.ex = ThreadPoolExecutor(len(self.workers))
        self._token = 0
        self.start = None

    @property
    def size(self):
        return len(self.workers)

    def _each(self, fn):
        futs = [self.ex.submit(fn, w) for w in self.workers]
        return [f.result() for f in futs]

    def _split(self, problems, n):
        """Deals the problems out by prompt length, so each card gets a similar mix of short and long ones."""
        order = sorted(range(len(problems)), key=lambda i: (tuple(problems[i].stops), len(problems[i].prompt)))
        parts = [[] for _ in self.workers]
        for k, i in enumerate(order):
            parts[k % len(parts)].append(i)
        return parts

    def generate(self, problems, on_chunk=None, n=1, temperature=0.0):
        parts = self._split(problems, n)
        out = [""] * (len(problems) * n)
        lock = threading.Lock()

        def one(w, part):
            if not part:
                return

            def got(kind, payload):
                if kind != "chunk":
                    return
                idx, texts = payload
                # idx counts this worker's items: item j is sample j % n of its problem part[j // n]
                glob = [part[j // n] * n + j % n for j in idx]
                with lock:
                    for g, t in zip(glob, texts):
                        out[g] = t
                if on_chunk:
                    on_chunk(glob, texts)
            w.call("generate", ([problems[i] for i in part], n, temperature), got)

        futs = [self.ex.submit(one, w, p) for w, p in zip(self.workers, parts)]
        for f in futs:
            f.result()
        return out

    def loss_parts(self, problems):
        parts = self._split(problems, 1)
        futs = [self.ex.submit(w.call, "loss_parts", [problems[i] for i in p]) for w, p in zip(self.workers, parts)
                if p]
        res = [f.result() for f in futs]
        return sum(r[0] for r in res), sum(r[1] for r in res)

    def loss(self, problems):
        tot, n = self.loss_parts(problems)
        return tot / max(n, 1)

    def candidates(self, jobs, on_event=None, on_result=None):
        """Runs the jobs side by side, one per card at a time. Results come back in job order; on_result(job,
        result) is called as each one finishes, from a worker thread."""
        import queue
        q = queue.Queue()
        for j in jobs:
            q.put(j)
        results = {}

        def drain(w):
            while True:
                try:
                    j = q.get_nowait()
                except queue.Empty:
                    return
                r = w.call("candidate", j, lambda kind, text, j=j: on_event and kind == "event" and
                           on_event(j["n"], f"{text} ({w.label})"))
                results[j["n"]] = r
                if on_result:
                    on_result(j, r)

        self._each(drain)
        return [results[j["n"]] for j in jobs]

    def apply(self, deltas):
        self._token += 1
        t = self._token
        self._each(lambda w: w.call("apply", (t, deltas)))
        return t

    def restore(self, token):
        self._each(lambda w: w.call("restore", token))

    def forget(self, token):
        """The judge kept the change: the copies of the old weights are no longer needed."""
        self._each(lambda w: w.call("forget", token))

    def shift(self, deltas):
        raise NotImplementedError("each candidate's shift is measured inside its worker")

    def shift_from_start(self):
        return self.workers[0].call("shift_from_start")

    def save(self, path):
        self.workers[0].call("save", path)

    def close(self):
        for w in self.workers:
            try:
                w.call("stop")
            except Exception:  # noqa: BLE001
                pass
            w.proc.join(timeout=10)
            if w.proc.is_alive():
                w.proc.kill()
        self.ex.shutdown(wait=False)


def hf_backend(**kwargs):
    """The builder each worker calls: the real model on its own card."""
    from .backend_hf import HFBackend
    return HFBackend(**kwargs)
