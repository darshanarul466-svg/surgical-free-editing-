#!/usr/bin/env python3
"""Writes qwen_coder_opus_lora.ipynb next to this file. Edit the cells here, then run it again."""
import json
import os

REPO = "https://github.com/darshanarul466-svg/surgical-free-editing-.git"
BRANCH = "qwen-coder-v2"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [
    md("""
# Opus leads LoRA tuning of Qwen2.5-Coder 0.5B

An experiment in how far Claude Opus can take a small coding model with LoRA. Opus reads each round's results and
proposes the LoRA changes. Eight Haikus carry out the work it hands them (picking training problems, reading
failures) and never decide a change. A judge on problems nobody sees keeps a change only if it really helps.
The whole setup, the roles and the target are in `qwen-coder/AGENTS.md` in the repo.

**Where things run.** This notebook only trains and scores the model. Opus and the Haikus run on your Arch box
with your own Claude sign-in: each round this notebook sends its results there and gets Opus's next change back,
through the same tunnel that carries the live view. No Claude token goes into Kaggle.

**Before you press Run all**

1. On the Arch box, switch the repo to this branch (`git fetch && git checkout qwen-coder-v2`), then start
   `./arch/stream.sh` and leave it running for the whole run. Opus's prompts come from the Arch box's copy of
   `AGENTS.md`, so both sides need the same branch.
2. Settings: Accelerator **GPU T4 x2**, Internet **on**. Both cards are used: one model copy on each.
3. Add-ons > Secrets, attach the two values `stream.sh` printed: `GFS_STREAM_URL` and `GFS_STREAM_KEY`.
   The address changes each time `stream.sh` starts, so update `GFS_STREAM_URL` after a restart.

Everything is also saved in `/kaggle/working/run-v2` (the first run's `/kaggle/working/run` is left alone).
"""),
    md("## 1. GPU check and install"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U "transformers>=4.56" datasets accelerate anyio
"""),
    md("## 2. Get the experiment code"),
    code(f"""
import os, subprocess
REPO_DIR = "/kaggle/working/sfe"
BRANCH = "{BRANCH}"
if os.path.isdir(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "-B", BRANCH, "FETCH_HEAD"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, "{REPO}", REPO_DIR], check=True)
LAB = os.path.join(REPO_DIR, "qwen-coder")
print(subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout)
"""),
    md("## 3. The Arch box's address and key"),
    code("""
from kaggle_secrets import UserSecretsClient

_secrets = UserSecretsClient()
for name in ("GFS_STREAM_URL", "GFS_STREAM_KEY"):
    try:
        value = (_secrets.get_secret(name) or "").strip()
    except Exception:
        value = ""
    if value:
        os.environ[name] = value
    print(f"{name:16} {'set' if value else 'NOT SET'}")
assert os.environ.get("GFS_STREAM_URL") and os.environ.get("GFS_STREAM_KEY"), "add both secrets first (step 3 above)"
"""),
    md("## 4. Is the Arch box ready?"),
    code("""
import json, urllib.error, urllib.request

url = os.environ["GFS_STREAM_URL"].rstrip("/")
req = urllib.request.Request(url + "/ask", data=b'{"op": "check"}', method="POST",
                             headers={"Authorization": "Bearer " + os.environ["GFS_STREAM_KEY"]})
try:
    urllib.request.urlopen(req, timeout=20)
    ready = False
except urllib.error.HTTPError as e:
    ready = e.code == 400          # the key was accepted and Opus is listening; "check" is not a real question
    if e.code == 401:
        print("The Arch box refused the key: copy GFS_STREAM_KEY from qwen-coder/.env again.")
    elif e.code == 404:
        print("The Arch box is receiving, but Opus is not running there: start it with ./arch/stream.sh")
except Exception as e:
    print("Can't reach the Arch box:", type(e).__name__, "- is ./arch/stream.sh running, and is the URL current?")
print("Arch box ready:", ready)
assert ready
"""),
    md("""
## 5. Run

First it builds the KodCode training pool (read, checked against every scored problem, and kept only where the
reference solution passes its tests; a few minutes the first time, then cached). Then it measures the starting model
on HumanEval, held-out MBPP and train MBPP. Then each round: Opus plans up to four LoRA candidates, Haikus do their
jobs, the candidates train two at a time (one per GPU) and are scored here, Opus picks which go to the judge, and
the judge keeps or rejects them. Progress prints here and streams to the Arch box. If the Arch box stops answering,
the run waits up to an hour, then stops with everything so far saved.
"""),
    code("""
ROUNDS = 8              # Opus rounds after the starting measurement
KODCODE = 20000         # size of the KodCode training pool (0: MBPP only, as in the first run)
GEN_BATCH = 128         # answers written at once on each GPU
OUT = "/kaggle/working/run-v2"   # a new folder, so the first run's results stay as they are

!cd {LAB} && python run.py --rounds {ROUNDS} --out {OUT} --cache /kaggle/working/sets.json \\
    --kodcode {KODCODE} --kodcode-cache /kaggle/working/kodcode.json --gen-batch {GEN_BATCH}
"""),
    md("## 6. Results"),
    code("""
res = json.load(open(os.path.join(OUT, "results.json")))
print(f"{'round':>5} {'HumanEval':>9} {'points':>7} {'held-out':>8} {'train':>6}  {'fit':13} {'round $':>8}")
for r in res["rounds"]:
    he = "-" if r.get("humaneval") is None else f"{r['humaneval']:.1f}"
    pts = "-" if r.get("points") is None else f"{r['points']:+.1f}"
    print(f"{r['round']:>5} {he:>9} {pts:>7} {r['heldout_acc']:>8.1f} {r['train_acc']:>6.1f}  {r['fit']:13} "
          f"{r['cost'].get('round_usd', 0):>8.2f}")
print(f"total API cost ${res['total_usd']:.2f} (measured on the Arch box)   ·   files in {OUT}")
"""),
    md("""
To watch this run again later on the Arch box: `./arch/stream.sh replay runs/live-…`, or the `events.jsonl`
downloaded from this notebook's output.
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_coder_opus_lora.ipynb")
with open(path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print("wrote", path)
