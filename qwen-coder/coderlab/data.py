"""The data: MBPP for training and checking, HumanEval for the score only.

Sets (fixed, so every run and every round uses the same problems):
  train     MBPP "full" train split, 374 problems. The only problems a LoRA candidate may train on.
  heldout   MBPP validation (90) + the first 110 MBPP test problems = 200. Never trained on. Opus sees these
            scores; the fit verdict (overfitting or underfitting) compares them with the train scores.
  judge     the next 300 MBPP test problems. Never trained on, never shown to Opus or a Haiku. Only the judge
            scores them, to decide whether a change is kept.
  humaneval all 164 HumanEval problems. Never trained on, never used to decide anything. It is the score the
            experiment reports, measured on the kept model at the start and after each round.
"""
import json
import os
from dataclasses import dataclass, field

MBPP_STOPS = ["\nclass ", "\nassert ", '\n"""', "\nprint(", "\nif __name__", "\n```", "\n# Test", "\n#Test"]
HUMANEVAL_STOPS = ["\nclass ", "\ndef ", "\n#", "\n@", "\nprint(", "\nif __name__", "\n```"]

HELDOUT_FROM_TEST = 110
JUDGE_FROM_TEST = 300


@dataclass
class Problem:
    pid: str            # "mbpp/601" or "HumanEval/0"
    prompt: str         # what the model is given; it writes the rest
    tests: str          # code appended after prompt + completion; raises if the program is wrong
    stops: list = field(default_factory=list)
    reference: str = ""  # a correct completion (MBPP: the reference code; HumanEval: the canonical body)
    text: str = ""      # the task in words (MBPP), for the Haiku data pickers

    @property
    def num(self):
        return int(self.pid.split("/")[1]) if self.pid.startswith("mbpp/") else None


def mbpp_prompt(text, first_test):
    """The usual zero-shot MBPP format for a base model: the task and one example test in a docstring."""
    return f'"""\n{text.strip()}\n{first_test.strip()}\n"""\n'


def mbpp_problem(row):
    tests = (row.get("test_setup_code") or "").strip()
    tests = (tests + "\n" if tests else "") + "\n".join(row["test_list"])
    return Problem(pid=f"mbpp/{row['task_id']}", prompt=mbpp_prompt(row["text"], row["test_list"][0]), tests=tests,
                   stops=MBPP_STOPS, reference=row["code"].replace("\r\n", "\n").strip() + "\n", text=row["text"])


def humaneval_problem(row):
    tests = row["test"] + f"\ncheck({row['entry_point']})\n"
    return Problem(pid=row["task_id"], prompt=row["prompt"], tests=tests, stops=HUMANEVAL_STOPS,
                   reference=row["canonical_solution"])


def load_sets(cache=None):
    """Download MBPP and HumanEval from the Hugging Face Hub and cut the four sets. Returns a dict of lists."""
    if cache and os.path.exists(cache):
        return load_json(cache)
    from datasets import load_dataset

    mb = load_dataset("google-research-datasets/mbpp", "full")
    he = load_dataset("openai/openai_humaneval")["test"]
    test = [mbpp_problem(r) for r in mb["test"]]
    sets = {
        "train": [mbpp_problem(r) for r in mb["train"]],
        "heldout": [mbpp_problem(r) for r in mb["validation"]] + test[:HELDOUT_FROM_TEST],
        "judge": test[HELDOUT_FROM_TEST:HELDOUT_FROM_TEST + JUDGE_FROM_TEST],
        "humaneval": [humaneval_problem(r) for r in he],
    }
    check_disjoint(sets)
    if cache:
        save_json(sets, cache)
    return sets


def check_disjoint(sets):
    """No problem may be in two sets: training on a checked problem would make its score meaningless."""
    seen = {}
    for name, ps in sets.items():
        for p in ps:
            if p.pid in seen:
                raise ValueError(f"{p.pid} is in both {seen[p.pid]} and {name}")
            seen[p.pid] = name


def save_json(sets, path):
    with open(path, "w") as f:
        json.dump({k: [p.__dict__ for p in v] for k, v in sets.items()}, f)


def load_json(path):
    with open(path) as f:
        raw = json.load(f)
    return {k: [Problem(**d) for d in v] for k, v in raw.items()}


def cut_at_stops(text, stops):
    """Generation ends at the first stop string (the start of the next top-level block)."""
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]
