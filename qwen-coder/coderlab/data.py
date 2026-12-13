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
import ast
import json
import os
import re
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


# ---------------------------------------------------------------- a bigger training pool: KodCode
# KodCode-V1 (arXiv 2503.02951; licence cc-by-nc-4.0, so research use only): about 484k synthetic Python tasks,
# each with a solution that passed its own unit tests. Only training data: never scored, never judged.
KODCODE_ID = "KodCode/KodCode-V1"
KODCODE_COLUMNS = ["question_id", "subset", "style", "question", "solution", "test", "test_info"]
KODCODE_SKIP_SUBSETS = {"Docs", "Package"}   # library-specific (pandas, torch, flask), far from MBPP and HumanEval
NGRAM = 13                                   # the usual contamination check: any shared 13-word run drops a row
SOLUTION_IMPORT = re.compile(r"^\s*(from\s+solution\s+import\b.*|import\s+solution\b.*)$")
TEST_RUNNER = ("\n\nfor _name, _fn in list(globals().items()):\n"
               "    if _name.startswith('test_') and callable(_fn):\n"
               "        _fn()\n")


def kodcode_tests(test_code):
    """KodCode's pytest file as plain code that runs after the answer: the `from solution import` lines go (the
    answer is already defined above), and every test_ function is called. A test that needs a pytest fixture
    fails here, so its row fails the reference check in load_kodcode and is dropped."""
    lines = [ln for ln in test_code.splitlines() if not SOLUTION_IMPORT.match(ln)]
    return "\n".join(lines) + TEST_RUNNER


def kodcode_problem(row):
    """A KodCode row as a Problem, or None if it does not fit. When the solution is one function (plus imports)
    it is shaped like HumanEval: signature and docstring in the prompt, the body as the answer. Otherwise it is
    shaped like MBPP here: the task in a docstring, the whole code as the answer."""
    q, sol = (row.get("question") or "").strip(), (row.get("solution") or "").replace("\r\n", "\n").strip("\n")
    if not q or not sol or '"""' in q or len(q) > 1500 or len(sol) > 1500 or "def " not in sol:
        return None
    if row.get("subset") in KODCODE_SKIP_SUBSETS:
        return None
    info = (row.get("test_info") or [{}])[0] or {}
    name = info.get("function_name") or ""
    tests = kodcode_tests(row.get("test") or "")
    pid = f"kodcode/{row.get('question_id')}"
    try:
        tree = ast.parse(sol)
    except SyntaxError:
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    others = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    lines = sol.split("\n")
    if len(funcs) == 1 and not others and funcs[0].name == name and funcs[0].body:
        fn = funcs[0]
        body = fn.body
        if isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        if body and fn.body[0].lineno > fn.lineno and not fn.decorator_list:
            # the prompt is everything before the function's first statement (imports and the def line or lines);
            # an existing docstring is replaced by the task's own words
            head = "\n".join(lines[:fn.body[0].lineno - 1]).rstrip("\n")
            doc = "\n".join("    " + ln if ln.strip() else "" for ln in q.splitlines())
            ref = "\n".join(lines[body[0].lineno - 1:]).rstrip() + "\n"
            if ref.startswith(("    ", "\t")):
                return Problem(pid=pid, prompt=f'{head}\n    """\n{doc}\n    """\n', tests=tests,
                               stops=HUMANEVAL_STOPS, reference=ref, text=q[:300])
    return Problem(pid=pid, prompt=f'"""\n{q}\n"""\n', tests=tests, stops=MBPP_STOPS, reference=sol + "\n",
                   text=q[:300])


def _grams(text, n=NGRAM):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def decontaminate(pool, sets, names=("heldout", "judge", "humaneval")):
    """Drops every pool problem that shares a 13-word run (text or code) with a problem that is scored, or whose
    function has a HumanEval function's name. Returns (kept, number dropped)."""
    bad = set()
    entry = set()
    for name in names:
        for p in sets.get(name, []):
            bad |= _grams(p.prompt + " " + p.text) | _grams(p.reference)
            if p.pid.startswith("HumanEval"):
                m = re.search(r"def\s+(\w+)\s*\(", p.prompt.split('"""')[0] if '"""' in p.prompt else p.prompt)
                if m:
                    entry.add(m.group(1))
    kept = []
    for p in pool:
        m = re.search(r"def\s+(\w+)\s*\(", p.prompt + p.reference)
        if (m and m.group(1) in entry) or (_grams(p.prompt + " " + p.text) | _grams(p.reference)) & bad:
            continue
        kept.append(p)
    return kept, len(pool) - len(kept)


def load_kodcode(n, sets, cache=None, seed=0, log=print, tester=None):
    """Up to n KodCode problems: shaped as above, checked against the scored sets, and kept only if the reference
    solution passes the converted tests here. Cached as JSON."""
    if cache and os.path.exists(cache):
        with open(cache) as f:
            pool = [Problem(**d) for d in json.load(f)]
        log(f"KodCode pool: {len(pool)} problems from {cache}")
        return pool
    from datasets import load_dataset

    from . import execute

    try:
        ds = load_dataset(KODCODE_ID, split="train", streaming=True, columns=KODCODE_COLUMNS)
    except (TypeError, ValueError):
        ds = load_dataset(KODCODE_ID, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    pool, seen = [], 0
    for row in ds:
        seen += 1
        p = kodcode_problem(row)
        if p is not None:
            pool.append(p)
        if len(pool) >= int(n * 1.6) or seen >= n * 6:
            break
    pool, dropped = decontaminate(pool, sets)
    res = execute.run_all(pool, [p.reference for p in pool], tester)
    ok = [p for p, r in zip(pool, res) if r["kind"] == "passed"]
    pool = ok[:n]
    log(f"KodCode pool: {len(pool)} problems kept from {seen} read ({dropped} dropped as too close to a scored "
        f"problem, {len(res) - len(ok)} whose reference failed the converted tests)")
    if cache:
        with open(cache, "w") as f:
            json.dump([p.__dict__ for p in pool], f)
    return pool
