"""A stand-in for the model, for testing the plumbing with no GPU and no download. It is not a model.

It "solves" a problem by returning the reference solution, and fails it by returning a wrong one, with odds set
by a hidden skill number that LoRA candidates nudge up or down by a made-up rule. The real programs still run
through the real executor, so pass rates, fit verdicts, the judge, the stream and the viewer all get exercised.
Every number it produces says nothing about how Qwen or Opus would really do.
"""
import hashlib
import math
import random

from .spec import MODULES


def _h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class FakeLora:
    def __init__(self, cand, gain, overfit, backend=None):
        self.cand, self.gain, self.overfit, self.backend = cand, gain, overfit, backend

    def deltas(self):
        size = self.cand["rank"] * 1e-4 * self.cand["lr"] / 1e-4
        return {(L, m): FakeDelta(size * (1 + (_h(L, m) % 7) / 7), self) for L in self.cand["layers"]
                for m in self.cand["modules"]}

    def detach(self):
        if self.backend and self.backend.active is self:
            self.backend.active = None


class FakeDelta:
    def __init__(self, size, lora):
        self.size, self.lora = size, lora


class FakeBackend:
    name = "stand-in (not a model)"
    n_layers = 24

    def __init__(self, base=0.30, seed=0):
        self.skill = {"train": base + 0.05, "heldout": base + 0.02, "judge": base, "humaneval": base - 0.02}
        self.memorized = 0.0
        self.seed = seed
        self.moved = {}
        self.active = None

    def _set_of(self, p):
        return getattr(p, "_set", None) or ("humaneval" if p.pid.startswith("HumanEval") else "heldout")

    def generate(self, problems, on_chunk=None, n=1, temperature=0.0):
        out = []
        for p in problems:
            for k in range(n):
                s = self._set_of(p)
                sk = self.skill[s] + (self.active.gain if self.active else 0.0)
                if s == "train":
                    sk += self.memorized + (self.active.overfit if self.active else 0.0)
                ok = (_h(self.seed, p.pid, k if temperature > 0 else 0) % 1000) / 1000 < sk
                out.append(p.reference if ok else "    return None  # stand-in wrong answer\n")
        if on_chunk:
            on_chunk(list(range(len(out))), out)
        return out

    def loss_parts(self, problems):
        return self.loss(problems) * len(problems), len(problems)

    def loss(self, problems):
        s = self._set_of(problems[0]) if problems else "heldout"
        base = 1.2 - self.skill[s] - (self.active.gain if self.active else 0)
        if s == "train":
            base -= self.memorized + (self.active.overfit if self.active else 0)
        return round(max(base, 0.05), 4)

    def train(self, cand, problems, seed=0, on_step=None):
        r = random.Random(_h(seed, cand["name"], cand["lr"], cand["rank"], tuple(cand["layers"])))
        work = math.log10(cand["lr"] / 1e-6) * cand["steps"] * cand["batch_size"] / 500
        gain = 0.02 * min(work, 3) - 0.015 * max(work - 5, 0) + r.uniform(-0.03, 0.03)
        overfit = 0.02 * max(work - 2, 0) + 0.002 * cand["rank"] / 8
        lora = FakeLora(cand, gain, overfit, self)
        losses = []
        for st in range(cand["steps"]):
            losses.append(1.0 - 0.3 * st / cand["steps"] + r.uniform(-0.05, 0.05))
            if on_step and (st % 10 == 9 or st == cand["steps"] - 1):
                on_step(st + 1, cand["steps"], losses[-1])
        self.active = lora
        return lora, losses

    def apply(self, deltas):
        lora = next(iter(deltas.values())).lora
        saved = (dict(self.skill), self.memorized, dict(self.moved))
        for s in self.skill:
            self.skill[s] += lora.gain
        self.memorized += lora.overfit
        for k, d in deltas.items():
            self.moved[k] = self.moved.get(k, 0.0) + d.size
        return saved

    def restore(self, saved):
        self.skill, self.memorized, self.moved = dict(saved[0]), saved[1], dict(saved[2])

    def shift(self, deltas):
        return {k: d.size for k, d in deltas.items()}

    def shift_from_start(self):
        return dict(self.moved)

    def forget(self, saved):
        pass

    def candidates(self, jobs, on_event=None, on_result=None):
        from .jobs import run_candidate
        out = []
        for j in jobs:
            r = run_candidate(self, j, lambda text: on_event and on_event(j["n"], text))
            if on_result:
                on_result(j, r)
            out.append(r)
        return out

    def save(self, path):
        pass

    def close(self):
        pass


MODULE_LIST = MODULES
