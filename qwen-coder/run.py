#!/usr/bin/env python3
"""Runs the Opus-led LoRA experiment on Qwen2.5-Coder: measure the start, then rounds where Opus proposes LoRA
changes, Haikus carry out the work, and the judge keeps or rejects each change. The Kaggle notebook calls this.

This side only trains and scores. Opus and the Haikus run on the Arch box (./arch/stream.sh), which this asks
through the tunnel each round; the same tunnel carries the live events. No Claude token is used here.

  python3 run.py --rounds 8 --out /kaggle/working/run       every GPU it finds (Kaggle: 2 x T4), KodCode pool of 20000
  python3 run.py --standin --rounds 2 --out runs/standin     the plumbing only: no model, small offline sets

Reads GFS_STREAM_URL and GFS_STREAM_KEY from the environment (the values ./arch/stream.sh prints). Neither is
printed.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from coderlab import spec, team  # noqa: E402
from coderlab.experiment import Experiment  # noqa: E402
from coderlab.remote import RemoteTeam  # noqa: E402
from coderlab.stream import Feed  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--out", default="runs/qwen")
    p.add_argument("--model", default=None, help="Hugging Face model id (default Qwen/Qwen2.5-Coder-0.5B)")
    p.add_argument("--cache", default=None, help="where to keep the cut problem sets as JSON")
    p.add_argument("--max-candidates", type=int, default=spec.MAX_CANDIDATES)
    p.add_argument("--save-model", action="store_true", help="save the kept LoRA-merged model at the end")
    p.add_argument("--gpus", type=int, default=None, help="GPUs to use (default: all it finds)")
    p.add_argument("--gen-batch", type=int, default=128, help="answers written at once per GPU")
    p.add_argument("--kodcode", type=int, default=20000, help="size of the KodCode training pool (0: none)")
    p.add_argument("--kodcode-cache", default=None, help="where to keep the KodCode pool as JSON")
    p.add_argument("--standin", action="store_true", help="no model: a stand-in and small offline sets")
    a = p.parse_args()

    url, key = os.environ.get("GFS_STREAM_URL", ""), os.environ.get("GFS_STREAM_KEY", "")
    if not (url and key):
        sys.exit("set GFS_STREAM_URL and GFS_STREAM_KEY: Opus and the Haikus answer from the Arch box "
                 "(./arch/stream.sh prints both)")
    os.makedirs(a.out, exist_ok=True)
    run_id = ("standin-" if a.standin else "qwen-") + time.strftime("%Y%m%d-%H%M%S")
    feed = Feed(os.path.join(a.out, "events.jsonl"), run_id, url, key)
    print(f"run {run_id}: events in {a.out}/events.jsonl, streaming live to the Arch box")

    from coderlab import execute
    tester = execute.Tester()
    pool = []
    if a.standin:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        from coderlab.backend_fake import FakeBackend
        from fixtures import small_pool, small_sets
        backend, sets, model_name = FakeBackend(), small_sets(), "a stand-in (not a model)"
        pool = small_pool() if a.kodcode else []
    else:
        import torch

        from coderlab.backend_hf import MODEL_ID, HFBackend
        from coderlab.data import load_kodcode, load_sets
        sets = load_sets(a.cache)
        print({k: len(v) for k, v in sets.items()}, "problems per set")
        if a.kodcode:
            pool = load_kodcode(a.kodcode, sets, a.kodcode_cache, tester=tester)
        n_gpu = torch.cuda.device_count() if a.gpus is None else min(a.gpus, torch.cuda.device_count())
        kw = dict(model_id=a.model or MODEL_ID, gen_batch=a.gen_batch)
        if n_gpu >= 2:
            from coderlab.pool import GPUPool
            backend = GPUPool("coderlab.pool:hf_backend", [dict(kw, device=f"cuda:{i}") for i in range(n_gpu)])
            print(f"{n_gpu} GPUs: one model copy on each")
        else:
            backend = HFBackend(**kw)
            print(f"one device: {backend.device}")
        model_name = backend.name

    try:
        t = RemoteTeam(url, key, run_id, {"MODEL": model_name, "N_LAYERS": backend.n_layers,
                                          "N_HAIKU": team.N_HAIKU, "MAX_CANDIDATES": a.max_candidates})
        print("the Arch box is ready: Opus and the Haikus answer from there")
        Experiment(backend, sets, feed, t, a.out, rounds=a.rounds, max_candidates=a.max_candidates,
                   save_model=a.save_model, pool=pool, tester=tester).run()
    finally:
        backend.close()
        tester.close()
        feed.close()
        print(f"stream: {feed.sent} events sent" + (f", last error: {feed.last_error}" if feed.last_error else ""))
    print(f"done: {a.out}/results.json")


if __name__ == "__main__":
    main()
