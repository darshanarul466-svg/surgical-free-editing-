"""The experiment: measure the starting model, then run rounds in which Opus proposes LoRA candidates, Haiku
agents carry out the parts Opus hands them, code trains and measures every candidate, Opus picks which go to
the judge, and code's judge keeps a change only if it solves more of the judge problems.
"""
import json
import os
import random
import time

import anyio

from . import execute, spec
from .spec import MODULES

TRAIN_SAMPLE = 120      # train problems scored for every candidate (the kept model is scored on all 374)
MIN_EXAMPLES = 20       # a candidate needs at least this many training problems
MIN_GAIN = 2            # the judge keeps a change only if it solves at least this many more judge problems
TARGET_POINTS = 10      # Opus's target: this many HumanEval points above the measured start
SHOW_FAILURES = 12      # failing outputs shown to a report Haiku
SELF_SAMPLES = 8        # "self" data: answers sampled per problem from the kept model
SELF_TEMP = 0.8         # ... at this temperature
SELF_KODCODE = 400      # ... on the MBPP train problems and this many KodCode problems
SELF_PER_PROBLEM = 2    # ... keeping at most this many different passing answers per problem


def fit_verdict(m, base):
    """Overfitting, underfitting or a good fit, from accuracy and loss on train vs held-out, compared with the
    starting model. m and base hold train_acc, heldout_acc (in %), train_loss and heldout_loss."""
    gap, base_gap = m["train_acc"] - m["heldout_acc"], base["train_acc"] - base["heldout_acc"]
    if gap - base_gap >= 8 and m["heldout_acc"] <= base["heldout_acc"] + 1:
        return "OVERFITTING", (f"train accuracy {m['train_acc']:.1f}% vs held-out {m['heldout_acc']:.1f}%: the gap grew "
                               f"from {base_gap:.1f} to {gap:.1f} points and held-out did not rise")
    if m["heldout_loss"] > base["heldout_loss"] * 1.05 and m["train_loss"] < base["train_loss"] * 0.85:
        return "OVERFITTING", (f"train loss fell to {m['train_loss']:.3f} (from {base['train_loss']:.3f}) while "
                               f"held-out loss rose to {m['heldout_loss']:.3f} (from {base['heldout_loss']:.3f})")
    if m["train_acc"] - base["train_acc"] < 2 and m["train_loss"] > base["train_loss"] * 0.97:
        return "UNDERFITTING", (f"train accuracy {m['train_acc']:.1f}% (start {base['train_acc']:.1f}%) and train loss "
                                f"{m['train_loss']:.3f} (start {base['train_loss']:.3f}) barely moved")
    return "GOOD FIT", (f"train {m['train_acc']:.1f}%, held-out {m['heldout_acc']:.1f}%, gap {gap:.1f} points "
                        f"(start {base_gap:.1f})")


def tag(sets):
    for name, ps in sets.items():
        for p in ps:
            p._set = name
    return sets


class Experiment:
    def __init__(self, backend, sets, feed, team, out_dir, rounds=8, max_candidates=spec.MAX_CANDIDATES,
                 log=print, seed=0, save_model=False, pool=None, tester=None):
        self.b, self.sets, self.feed, self.team = backend, tag(sets), feed, team
        self.pool = pool or []
        self.tester = tester or execute.Tester()
        self.timing = {}
        self.out_dir, self.rounds, self.log, self.seed = out_dir, rounds, log, seed
        self.max_candidates = min(max_candidates, spec.MAX_CANDIDATES)
        self.save_model = save_model
        self.train_sample = random.Random(seed).sample(sets["train"], min(TRAIN_SAMPLE, len(sets["train"])))
        self.sample_ids = {p.pid for p in self.train_sample}
        self.history, self.rounds_done = [], []
        self.version = 0
        os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------- measuring
    def status(self, text):
        self.feed.emit("status", text=text)
        self.log(text)

    def score_many(self, named):
        """Scores several sets in one pass over the GPU(s): named is a list of (name, problems). Tests start on
        each batch as soon as it is written. Returns {name: (pass rate, results)}."""
        t0 = time.time()
        flat = [p for _, ps in named for p in ps]
        futs = [None] * len(flat)
        done = [0]

        def on_chunk(idx, texts):
            for i, t in zip(idx, texts):
                futs[i] = self.tester.submit(execute.program_for(flat[i], t))
            done[0] += len(idx)
            self.feed.emit("status", text=f"scoring {', '.join(n for n, _ in named)}: {done[0]}/{len(flat)}")
        comps = self.b.generate(flat, on_chunk=on_chunk)
        gen_secs = time.time() - t0
        for i, f in enumerate(futs):
            if f is None:  # a backend that returned without calling on_chunk for some answers
                futs[i] = self.tester.submit(execute.program_for(flat[i], comps[i]))
        res = execute.collect(flat, comps, futs)
        out, i = {}, 0
        for name, ps in named:
            r = res[i:i + len(ps)]
            i += len(ps)
            out[name] = (execute.pass_rate(r), r)
            self.log(f"  {name}: {out[name][0]:.1f}% of {len(ps)}")
        self.timing["score"] = (f"{len(flat)} answers written in {gen_secs:.0f} s, all tested by "
                                f"{time.time() - t0:.0f} s")
        self.log(f"  ({self.timing['score']})")
        return out

    def score(self, name, problems=None):
        problems = problems if problems is not None else self.sets[name]
        return self.score_many([(name, problems)])[name]

    def measure_kept(self, humaneval=True):
        """Everything about the kept model: train (all 374), held-out, losses, and HumanEval."""
        named = [("train", self.sets["train"]), ("heldout", self.sets["heldout"])]
        if humaneval:
            named.append(("humaneval", self.sets["humaneval"]))
        got = self.score_many(named)
        m = {}
        m["train_acc"], m["train_results"] = got["train"]
        m["train_sample_acc"] = execute.pass_rate([r for r in m["train_results"] if r["pid"] in self.sample_ids])
        m["heldout_acc"], m["heldout_results"] = got["heldout"]
        m["train_loss"] = self.b.loss(self.sets["train"])
        m["train_sample_loss"] = self.b.loss(self.train_sample)
        m["heldout_loss"] = self.b.loss(self.sets["heldout"])
        if humaneval:
            m["humaneval"], m["humaneval_results"] = got["humaneval"]
        return m

    def self_data(self, rnd):
        """The kept model's own answers that pass their tests: SELF_SAMPLES answers per problem at SELF_TEMP on
        the MBPP train problems and SELF_KODCODE KodCode problems, at most SELF_PER_PROBLEM different ones each."""
        from .data import Problem
        rng = random.Random(self.seed + rnd)
        probs = list(self.sets["train"]) + rng.sample(self.pool, min(SELF_KODCODE, len(self.pool)))
        self.status(f"round {rnd}: sampling {SELF_SAMPLES} answers each for {len(probs)} problems (\"self\" data)")
        t0 = time.time()
        futs = [None] * (len(probs) * SELF_SAMPLES)

        def on_chunk(idx, texts):
            for j, t in zip(idx, texts):
                futs[j] = self.tester.submit(execute.program_for(probs[j // SELF_SAMPLES], t))
        comps = self.b.generate(probs, on_chunk=on_chunk, n=SELF_SAMPLES, temperature=SELF_TEMP)
        for j, f in enumerate(futs):
            if f is None:
                futs[j] = self.tester.submit(execute.program_for(probs[j // SELF_SAMPLES], comps[j]))
        out, solved = [], 0
        for i, p in enumerate(probs):
            keep = []
            for k in range(SELF_SAMPLES):
                c = comps[i * SELF_SAMPLES + k]
                if futs[i * SELF_SAMPLES + k].result()[0] == "passed" and c.strip() and c not in keep:
                    keep.append(c)
            solved += bool(keep)
            for k, c in enumerate(keep[:SELF_PER_PROBLEM]):
                out.append(Problem(pid=f"{p.pid}#self{k}", prompt=p.prompt, tests=p.tests, stops=p.stops,
                                   reference=c.rstrip() + "\n", text=p.text))
        note = (f"{len(out)} passing answers of its own on {solved} of {len(probs)} problems "
                f"({SELF_SAMPLES} tries each at temperature {SELF_TEMP}, {time.time() - t0:.0f} s)")
        self.log("  self data: " + note)
        return out, note

    # ---------------------------------------------------------------- viewer helpers
    def probe(self):
        """The model as 24 columns of 7 rows (one per module), each row's value how far it has moved."""
        moved = self.b.shift_from_start()
        layers = [{"layer": L, "size": len(MODULES),
                   "top": [[i, round(moved.get((L, m), 0.0) + 1e-6 * (len(MODULES) - i), 6)]
                           for i, m in enumerate(MODULES)]} for L in range(self.b.n_layers)]
        self.feed.emit("probe", model=self.b.name, n_layers=self.b.n_layers, layers=layers, experts=[], carved=[],
                       arm="opus-lora")

    @staticmethod
    def tensors(shift):
        by_layer = {}
        for (L, m), v in shift.items():
            by_layer.setdefault(L, []).append([MODULES.index(m), round(v, 6)])
        return [{"layer": L, "rel": round(sum(v for _, v in ps), 6), "top": sorted(ps, key=lambda x: -x[1])}
                for L, ps in sorted(by_layer.items())]

    def lm_event(self, rnd, m, verdict, why, costs, kept_names):
        he = m.get("humaneval")
        ev = dict(round=rnd, model=self.b.name, train_acc=round(m["train_acc"], 2),
                  heldout_acc=round(m["heldout_acc"], 2), train_loss=round(m["train_loss"], 4),
                  heldout_loss=round(m["heldout_loss"], 4), humaneval=None if he is None else round(he, 2),
                  start_humaneval=round(self.base["humaneval"], 2), target=round(self.target, 2),
                  points=None if he is None else round(he - self.base["humaneval"], 2),
                  heldout_points=round(m["heldout_acc"] - self.base["heldout_acc"], 2),
                  judge_acc=round(self.judge_acc, 2), fit=verdict, fit_why=why, kept=kept_names, cost=costs)
        self.feed.emit("lm", **ev)
        return ev

    # ---------------------------------------------------------------- baseline
    def baseline(self):
        self.feed.emit("round", round=0, status="start", arm="opus-lora", cost_usd=0.0)
        self.probe()
        self.status("measuring the starting model")
        self.kept = self.measure_kept()
        self.base = {k: v for k, v in self.kept.items() if not k.endswith("_results")}
        self.judge_acc, self.judge_results = self.score("judge")
        self.base["judge_acc"] = self.judge_acc
        self.target = self.base["humaneval"] + TARGET_POINTS
        self.feed.emit("version", version="v0", parent=None, edit=None, control=False)
        for s, k in (("HumanEval", "humaneval"), ("held-out MBPP", "heldout_acc"), ("train MBPP", "train_acc")):
            self.feed.emit("score", version="v0", set=s, value=round(self.kept[k], 2), run_id="opus-lora")
        ev = self.lm_event(0, self.kept, "START", "the model before any change", self.team.ledger.round(0), [])
        self.rounds_done.append(ev)
        self.feed.emit("round", round=0, status="done", arm="opus-lora", cost_usd=0.0)
        self.save()
        return ev

    # ---------------------------------------------------------------- the report Opus reads
    def report(self, rnd):
        k, b = self.kept, self.base
        moved = sorted(self.b.shift_from_start().items(), key=lambda kv: -kv[1])[:10]
        verdict, why = fit_verdict(k, b)
        lines = [
            f"Model: {self.b.name}, {self.b.n_layers} decoder layers. Round {rnd} of {self.rounds}.",
            f"Target: {self.target:.1f}% on HumanEval pass@1, {TARGET_POINTS} points above the start "
            f"({b['humaneval']:.1f}%).",
            "",
            "Kept model now (start in brackets):",
            f"- HumanEval pass@1: {k['humaneval']:.1f}% ({b['humaneval']:.1f}%)",
            f"- held-out MBPP pass@1 (200 problems): {k['heldout_acc']:.1f}% ({b['heldout_acc']:.1f}%)",
            f"- train MBPP pass@1 (all 374): {k['train_acc']:.1f}% ({b['train_acc']:.1f}%); on the 120-problem train "
            f"sample every candidate is scored on: {k['train_sample_acc']:.1f}% ({b['train_sample_acc']:.1f}%)",
            f"- loss per token of the reference solutions: train {k['train_loss']:.4f} ({b['train_loss']:.4f}), "
            f"held-out {k['heldout_loss']:.4f} ({b['heldout_loss']:.4f})",
            f"- fit: {verdict}: {why}",
            f"- how held-out problems fail: {execute.kinds(k['heldout_results'])}",
            f"- how train problems fail: {execute.kinds(k['train_results'])}",
            "",
            "Largest weight shifts of the kept model from the start, |W - W0| / |W0|: " +
            (", ".join(f"layer {L} {m} {v:.5f}" for (L, m), v in moved) if moved else "none yet"),
            "",
            "Training data you can choose (code checked the KodCode pool against every held-out, judge and HumanEval "
            "problem and dropped any that shared a 13-word run with one):",
            "- MBPP train: 374 problems",
            f"- KodCode pool: {len(self.pool)} verified problems" + ("" if self.pool else " (none loaded in this run)"),
            f"- self: the kept model's own passing answers, sampled at the start of the round on the 374 MBPP train "
            f"problems and {min(SELF_KODCODE, len(self.pool))} KodCode problems",
            "",
            (f"Hardware: {self.b.size} GPUs; candidates train side by side, one per GPU, so {self.b.size} "
             f"candidates take about as long as one. " if getattr(self.b, "size", 1) > 1 else
             "Hardware: one device; candidates train one after another. ") + "Timing so far: " + ("; ".join(f"{k}: {v}" for k, v in self.timing.items()) or "none yet") + ".",
            "",
            f"Spend so far (SDK estimate): ${self.team.ledger.total():.2f}.",
            "",
            "Every candidate so far and the judge's verdict:" if self.history else "No candidates yet: this is round 1.",
        ]
        for h in self.history[-30:]:
            lines.append(f"- round {h['round']} candidate {h['n']} \"{h['name']}\": {h['summary']}. "
                         f"{h['outcome']}")
        return "\n".join(lines)

    def train_list(self, marks):
        return "\n".join(f"{p.num} [{marks.get(p.pid, '?')}] {p.text.strip()[:160]}" for p in self.sets["train"])

    # ---------------------------------------------------------------- a round
    def run_round(self, rnd):
        ledger = self.team.ledger
        self.feed.emit("round", round=rnd, status="start", arm="opus-lora", cost_usd=round(ledger.total(), 4))
        self.status(f"round {rnd}: Opus is planning")
        plan, err = anyio.run(self.team.plan, rnd, self.report(rnd))
        cands, problems = [], []
        if plan is None:
            problems.append(f"Opus's plan failed: {err}")
        else:
            for raw in (plan.get("candidates") or [])[: self.max_candidates]:
                c, why = spec.check(raw)
                if c is None:
                    problems.append(f"candidate \"{raw.get('name', '?') if isinstance(raw, dict) else '?'}\" dropped "
                                    f"by code: {why}")
                else:
                    cands.append(c)
            if len(plan.get("candidates") or []) > self.max_candidates:
                problems.append(f"only the first {self.max_candidates} candidates were kept")
        self.feed.emit("lead", round=rnd, stage="plan", notes=self.team.notes[:600], problems=problems,
                       candidates=[{"n": i + 1, "name": c["name"], "spec": spec.summary(c), "why": c["why"]}
                                   for i, c in enumerate(cands)])
        for p in problems:
            self.log("  " + p)

        # Haikus: one picks data (when Opus asked for it), one reports on the run, for each candidate
        marks = {r["pid"]: ("pass" if r["kind"] == "passed" else "fail") for r in self.kept["train_results"]}
        jobs = []
        for i, c in enumerate(cands, 1):
            first = c["layers"][0]
            if c["data"] == "haiku":
                n = 2 * i - 1
                self.feed.emit("assign", editor=f"haiku-{n}", hypothesis_id=f"r{rnd}c{i}", layer=first, expert=None,
                               hypothesis=f"pick training problems for \"{c['name']}\": {c['data_criterion'][:120]}")
                jobs.append((n, "haiku-data", f"Opus's criterion for candidate {i} (\"{c['name']}\"): "
                             f"{c['data_criterion']}\n\nThe 374 MBPP train problems (id [pass or fail for the kept "
                             f"model now] task):\n{self.train_list(marks)}"))
            self.feed.emit("assign", editor=f"haiku-{2 * i}", hypothesis_id=f"r{rnd}c{i}", layer=first, expert=None,
                           hypothesis=f"report on \"{c['name']}\" once it is trained")
        picks = {}
        if jobs:
            self.status(f"round {rnd}: {len(jobs)} Haiku(s) picking training problems")
            picks = anyio.run(self.team.haikus, rnd, jobs)

        train_ids = {p.num: p for p in self.sets["train"]}
        results, gpu_jobs = [], []
        self_pool = None
        for i, c in enumerate(cands, 1):
            r = {"n": i, "cand": c, "problem": None}
            results.append(r)
            if c["data"] == "all":
                data, r["data_note"] = list(self.sets["train"]), "all 374 MBPP train problems"
            elif c["data"] == "failed":
                data = [p for p in self.sets["train"] if marks.get(p.pid) == "fail"]
                r["data_note"] = f"the {len(data)} MBPP train problems the kept model fails"
            elif c["data"] in ("kodcode", "kodcode+mbpp"):
                if not self.pool:
                    r["problem"] = "there is no KodCode pool in this run"
                    continue
                data = list(self.pool) + (list(self.sets["train"]) if c["data"] == "kodcode+mbpp" else [])
                r["data_note"] = (f"the KodCode pool ({len(self.pool)})"
                                  + (" and the 374 MBPP train problems" if c["data"] == "kodcode+mbpp" else ""))
            elif c["data"] == "self":
                if self_pool is None:
                    self_pool = self.self_data(rnd)
                data, r["data_note"] = list(self_pool[0]), self_pool[1]
            else:
                out, err = picks.get(2 * i - 1, (None, "no reply"))
                self.feed.emit("submit", editor=f"haiku-{2 * i - 1}")
                if out is None:
                    r["problem"] = f"the data Haiku failed: {err}"
                    continue
                ids = [x for x in dict.fromkeys(out.get("problem_ids") or []) if x in train_ids]
                bad = len(out.get("problem_ids") or []) - len(ids)
                data = [train_ids[x] for x in ids]
                r["data_note"] = (f"{len(data)} train problems picked by Haiku {2 * i - 1}"
                                  + (f" ({bad} ids that are not train problems were dropped by code)" if bad else "")
                                  + f"; its note: {str(out.get('note', ''))[:200]}")
            if len(data) < MIN_EXAMPLES:
                r["problem"] = f"only {len(data)} training problems; at least {MIN_EXAMPLES} are needed"
                continue
            need = c["steps"] * c["batch_size"]
            if len(data) > need:
                data = random.Random(self.seed + 1000 * rnd + i).sample(data, need)
                r["data_note"] += f"; {need} of them drawn (steps x batch)"
            gpu_jobs.append({"n": i, "cand": c, "data": data, "seed": self.seed + 1000 * rnd + i,
                             "eval": {"train sample": self.train_sample, "heldout": self.sets["heldout"]},
                             "loss": {"train sample": self.train_sample, "heldout": self.sets["heldout"]}})

        # train and score the candidates, side by side when there are two GPUs; tests run on the CPU as each
        # candidate's answers come back, while the GPUs go on to the next candidate
        tests = {}

        def on_result(job, res):
            ps = self.train_sample + self.sets["heldout"]
            cs = res["completions"]["train sample"] + res["completions"]["heldout"]
            tests[job["n"]] = (ps, cs, [self.tester.submit(execute.program_for(p, c)) for p, c in zip(ps, cs)])

        if gpu_jobs:
            self.status(f"round {rnd}: training {len(gpu_jobs)} candidate(s)"
                        + (f" on {self.b.size} GPUs side by side" if getattr(self.b, "size", 1) > 1 else ""))
            t0 = time.time()
            outs = self.b.candidates(gpu_jobs, on_event=lambda n, text: self.feed.emit(
                "status", text=f"round {rnd} {text}"), on_result=on_result)
            self.timing["candidates"] = f"{len(gpu_jobs)} candidate(s) trained and scored in {time.time() - t0:.0f} s"
        else:
            outs = []
        for job, out in zip(gpu_jobs, outs):
            r = results[job["n"] - 1]
            c = r["cand"]
            ps, cs, futs = tests[job["n"]]
            res = execute.collect(ps, cs, futs)
            n_tr = len(self.train_sample)
            losses = out["losses"]
            r["train_secs"], r["gen_secs"] = out["train_secs"], out["gen_secs"]
            r["loss_first"], r["loss_last"] = (round(sum(losses[:10]) / len(losses[:10]), 4),
                                               round(sum(losses[-10:]) / len(losses[-10:]), 4))
            r["m"] = {"train_acc": execute.pass_rate(res[:n_tr]), "train_results": res[:n_tr],
                      "heldout_acc": execute.pass_rate(res[n_tr:]), "heldout_results": res[n_tr:],
                      "train_loss": out["loss"]["train sample"], "heldout_loss": out["loss"]["heldout"]}
            r["deltas"], r["shift"] = out["deltas"], out["shift"]
            r["verdict"], r["fit_why"] = fit_verdict(r["m"], {**self.base, "train_acc": self.base["train_sample_acc"],
                                                                "train_loss": self.base["train_sample_loss"]})
            self.log(f"  candidate {r['n']} {c['name']}: train sample {r['m']['train_acc']:.1f}%, held-out "
                     f"{r['m']['heldout_acc']:.1f}% ({r['train_secs']} s training, {c['steps']} steps)")
            self.feed.emit("edit", candidate=f"r{rnd}c{r['n']}", editor="opus", control=False,
                           tensors=self.tensors(r["shift"]), claim=c["why"][:300])
            self.feed.emit("candidate", round=rnd, n=r["n"], name=c["name"], spec=spec.summary(c),
                           train_acc=round(r["m"]["train_acc"], 2), heldout_acc=round(r["m"]["heldout_acc"], 2),
                           train_loss=round(r["m"]["train_loss"], 4), heldout_loss=round(r["m"]["heldout_loss"], 4),
                           fit=r["verdict"], data=r["data_note"], train_secs=r["train_secs"])

        # report Haikus: what went wrong in each trained candidate's failures
        rjobs = []
        for r in results:
            if r["problem"] or "m" not in r:
                continue
            fails = [x for x in r["m"]["heldout_results"] + r["m"]["train_results"] if x["kind"] != "passed"]
            shown = random.Random(rnd * 100 + r["n"]).sample(fails, min(SHOW_FAILURES, len(fails)))
            r["shown"] = {x["pid"] for x in shown}
            by_id = {p.pid: p for ps in self.sets.values() for p in ps}
            body = "\n\n".join(f"### {x['pid']} ({x['kind']}: {x['error']})\nTask:\n{by_id[x['pid']].prompt.strip()[:500]}"
                               f"\nThe model wrote:\n{x['completion'][:700]}" for x in shown)
            rjobs.append((2 * r["n"], "haiku-report",
                          f"Candidate {r['n']} (\"{r['cand']['name']}\"), Opus's settings: {spec.summary(r['cand'])}.\n"
                          f"Measured by code: train sample {r['m']['train_acc']:.1f}%, held-out {r['m']['heldout_acc']:.1f}% "
                          f"(kept model: {self.kept['train_sample_acc']:.1f}% and {self.kept['heldout_acc']:.1f}%).\n"
                          f"How its failures break down (code's count): "
                          f"{execute.kinds(r['m']['heldout_results'] + r['m']['train_results'])}\n\n"
                          f"{len(shown)} of its failing outputs:\n\n{body}"))
        reports = {}
        if rjobs:
            self.status(f"round {rnd}: {len(rjobs)} Haiku(s) reading the failures")
            reports = anyio.run(self.team.haikus, rnd, rjobs)
        for r in results:
            out, err = reports.get(2 * r["n"], (None, None))
            if out is None:
                r["haiku_report"] = f"(no report{': ' + err if err else ''})"
                continue
            self.feed.emit("submit", editor=f"haiku-{2 * r['n']}")
            pats = []
            for p in (out.get("patterns") or [])[:6]:
                ex = [e for e in (p.get("examples") or []) if e in r.get("shown", set())]
                pats.append(f"{str(p.get('pattern', ''))[:200]} (examples: {', '.join(ex[:4]) or 'none valid'})")
            r["haiku_report"] = "; ".join(pats) + f". Summary: {str(out.get('summary', ''))[:300]}"

        # Opus reviews the measured candidates and picks what goes to the judge
        trained = [r for r in results if "m" in r]
        review = None
        if trained:
            self.status(f"round {rnd}: Opus is reviewing {len(trained)} candidate(s)")
            review, err = anyio.run(self.team.review, rnd, self.review_text(rnd, results))
            if review is None:
                problems.append(f"Opus's review failed, nothing goes to the judge: {err}")
        send, reasons = [], {}
        if review:
            for s in review.get("send") or []:
                n = s.get("candidate")
                if any(r["n"] == n and "m" in r for r in trained) and n not in send:
                    send.append(n)
                    reasons[n] = str(s.get("reason", ""))[:300]
            for s in review.get("reject") or []:
                reasons.setdefault(s.get("candidate"), str(s.get("reason", ""))[:300])
        self.feed.emit("lead", round=rnd, stage="review", notes=(review or {}).get("notes", "")[:600],
                       send=[{"candidate": n, "reason": reasons.get(n, "")} for n in send],
                       reject=[{"candidate": r["n"], "reason": reasons.get(r["n"], "not picked by Opus")}
                               for r in trained if r["n"] not in send])

        # the judge: code alone, on problems nobody else ever sees
        kept_names = []
        for r in results:
            if r["problem"]:
                r["outcome"] = f"dropped by code: {r['problem']}"
            elif r["n"] not in send:
                r["outcome"] = f"not sent by Opus ({reasons.get(r['n'], 'no reason given')})"
                self.feed.emit("judge", candidate=f"r{rnd}c{r['n']}", accepted=False, control=False,
                               reason="not sent by Opus", version_after=f"v{self.version}")
        for n in send:
            r = next(x for x in results if x["n"] == n)
            self.status(f"round {rnd}: judging candidate {n}")
            saved = self.b.apply(r["deltas"])
            acc, res = self.score("judge")
            before = sum(x["kind"] == "passed" for x in self.judge_results)
            after = sum(x["kind"] == "passed" for x in res)
            if after - before >= MIN_GAIN:
                self.b.forget(saved)
                self.version += 1
                self.judge_acc, self.judge_results = acc, res
                kept_names.append(r["cand"]["name"])
                r["outcome"] = f"KEPT by the judge: {before} -> {after} of {len(res)} judge problems"
                self.feed.emit("judge", candidate=f"r{rnd}c{n}", accepted=True, control=False,
                               reason=f"judge problems {before} -> {after}", version_after=f"v{self.version}")
                self.feed.emit("version", version=f"v{self.version}", parent=f"v{self.version - 1}",
                               edit=f"r{rnd}c{n}", control=False)
            else:
                self.b.restore(saved)
                r["outcome"] = (f"rejected by the judge: {before} -> {after} of {len(res)} judge problems "
                                f"(needs +{MIN_GAIN})")
                self.feed.emit("judge", candidate=f"r{rnd}c{n}", accepted=False, control=False,
                               reason=f"judge problems {before} -> {after}, needs +{MIN_GAIN}",
                               version_after=f"v{self.version}")
        for r in results:
            m = r.get("m")
            self.history.append({"round": rnd, "n": r["n"], "name": r["cand"]["name"], "summary":
                                 spec.summary(r["cand"]) + (f"; data: {r['data_note'][:160]}; measured train "
                                                            f"sample {m['train_acc']:.1f}%, held-out "
                                                            f"{m['heldout_acc']:.1f}%, {r['verdict']}; trained in "
                                                            f"{r['train_secs']} s" if m else ""),
                                 "outcome": r["outcome"]})
            self.log(f"  candidate {r['n']} {r['cand']['name']}: {r['outcome']}")

        if kept_names:
            self.status(f"round {rnd}: measuring the new kept model, HumanEval included")
            self.kept = self.measure_kept()
            self.probe()
            for s, k in (("HumanEval", "humaneval"), ("held-out MBPP", "heldout_acc"), ("train MBPP", "train_acc")):
                self.feed.emit("score", version=f"v{self.version}", set=s, value=round(self.kept[k], 2),
                               run_id="opus-lora")
        verdict, why = fit_verdict(self.kept, self.base)
        ev = self.lm_event(rnd, self.kept, verdict, why, ledger.round(rnd), kept_names)
        ev["problems"] = problems
        self.rounds_done.append(ev)
        c = ledger.round(rnd)
        self.log(f"round {rnd}: HumanEval {self.kept['humaneval']:.1f}% ({ev['points']:+.1f} points), held-out "
                 f"{self.kept['heldout_acc']:.1f}%, {verdict}; round cost ${c['round_usd']:.2f} (Opus "
                 f"${c['opus_usd']:.2f}, Haiku ${c['haiku_usd']:.2f}), total ${c['total_usd']:.2f}")
        self.feed.emit("round", round=rnd, status="done", arm="opus-lora", cost_usd=round(ledger.total(), 4))
        self.save()
        return ev

    def review_text(self, rnd, results):
        k = self.kept
        lines = [f"Round {rnd}. The kept model now: train sample {k['train_sample_acc']:.1f}%, held-out "
                 f"{k['heldout_acc']:.1f}%, train sample loss {k['train_sample_loss']:.4f}, held-out loss "
                 f"{k['heldout_loss']:.4f}. Target: {self.target:.1f}% on HumanEval (now {k['humaneval']:.1f}%).",
                 "Every number below was measured by code; the Haiku reports are a Haiku's reading of the failures.",
                 ""]
        for r in results:
            c = r["cand"]
            head = f"Candidate {r['n']} \"{c['name']}\": {spec.summary(c)}\n  your reason: {c['why']}"
            if r["problem"]:
                lines.append(head + f"\n  dropped by code: {r['problem']}")
                continue
            m = r["m"]
            top = sorted(r["shift"].items(), key=lambda kv: -kv[1])[:6]
            lines.append(
                head + f"\n  data: {r['data_note']}\n  training loss {r['loss_first']} -> {r['loss_last']} "
                f"({r['train_secs']} s for {c['steps']} steps, {r['train_secs'] / max(c['steps'], 1):.2f} s per "
                f"step at batch {c['batch_size']})\n  measured: train sample {m['train_acc']:.1f}% "
                f"({m['train_acc'] - k['train_sample_acc']:+.1f}), held-out {m['heldout_acc']:.1f}% "
                f"({m['heldout_acc'] - k['heldout_acc']:+.1f}), train loss {m['train_loss']:.4f}, held-out loss "
                f"{m['heldout_loss']:.4f}\n  fit: {r['verdict']}: {r['fit_why']}\n  how it fails: "
                f"{execute.kinds(m['heldout_results'] + m['train_results'])}\n  largest weight shifts |dW|/|W|: "
                + ", ".join(f"layer {L} {mm} {v:.5f}" for (L, mm), v in top)
                + f"\n  Haiku {2 * r['n']}'s report: {r.get('haiku_report', '(none)')}")
        lines.append("\nDecide which candidates go to the judge, in order, and reject the rest.")
        return "\n".join(lines)

    # ---------------------------------------------------------------- saving
    def save(self):
        out = {"model": self.b.name, "start": self.base, "target": self.target, "rounds": self.rounds_done,
               "candidates": self.history, "cost": self.team.ledger.rounds,
               "total_usd": round(self.team.ledger.total(), 4)}
        with open(os.path.join(self.out_dir, "results.json"), "w") as f:
            json.dump(out, f, indent=1, default=str)

    def run(self):
        try:
            self.baseline()
            for rnd in range(1, self.rounds + 1):
                self.run_round(rnd)
            if self.save_model and self.version > 0:
                self.status("saving the kept model")
                self.b.save(os.path.join(self.out_dir, "kept-model"))
            self.status("run finished")
        finally:
            self.tester.close()
