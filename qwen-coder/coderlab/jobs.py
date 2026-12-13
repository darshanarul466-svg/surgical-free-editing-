"""One candidate's GPU work, the same on one GPU or inside a GPUPool worker: train the LoRA, generate answers
for the problems it is scored on with the LoRA attached, measure the losses, take the LoRA off and hand back its
change as low-rank factors. Tests are not run here: the main process runs them on its CPU runners while the GPUs
go on to the next job.
"""
import time


def run_candidate(backend, job, emit=None):
    emit = emit or (lambda text: None)
    cand, n = job["cand"], job["n"]
    t0 = time.time()
    lora, losses = backend.train(cand, job["data"], seed=job["seed"],
                                 on_step=lambda s, total, l: emit(f"candidate {n}: step {s}/{total}, train loss "
                                                                  f"{l:.4f}"))
    train_secs = time.time() - t0
    emit(f"candidate {n}: writing answers for scoring")
    t1 = time.time()
    names = list(job["eval"])
    flat = [p for name in names for p in job["eval"][name]]
    comps = backend.generate(flat)
    out, i = {}, 0
    for name in names:
        out[name] = comps[i:i + len(job["eval"][name])]
        i += len(job["eval"][name])
    loss = {name: backend.loss(ps) for name, ps in job["loss"].items()}
    gen_secs = time.time() - t1
    deltas = lora.deltas()
    lora.detach()
    return {"n": n, "losses": losses, "train_secs": round(train_secs), "gen_secs": round(gen_secs),
            "completions": out, "loss": loss, "deltas": deltas, "shift": backend.shift(deltas)}
