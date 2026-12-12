#!/usr/bin/env python3
"""Writes qwen_coder_opus_lora.ipynb next to this file. Edit the cells here, then run it again."""
import json
import os

REPO = "https://github.com/darshanarul466-svg/surgical-free-editing-.git"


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

**Before you press Run all**

1. Settings: Accelerator **GPU T4 x1** (or P100), Internet **on**.
2. Add-ons > Secrets, attach these to this notebook:
   - `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`), or `ANTHROPIC_API_KEY`. Set only one.
   - `GFS_STREAM_URL` and `GFS_STREAM_KEY`: printed by `./arch/stream.sh` on the Arch box. Leave both out to run
     without the live view; everything is still saved in `/kaggle/working/run`.

Secrets are read into this session only and never printed.
"""),
    md("## 1. GPU check and install"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U claude-agent-sdk "transformers>=4.56" datasets accelerate
"""),
    md("## 2. Get the experiment code"),
    code(f"""
import os, subprocess
REPO_DIR = "/kaggle/working/sfe"
if os.path.isdir(REPO_DIR):
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "{REPO}", REPO_DIR], check=True)
LAB = os.path.join(REPO_DIR, "qwen-coder")
print(subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout)
"""),
    md("## 3. Secrets"),
    code("""
from kaggle_secrets import UserSecretsClient

_secrets = UserSecretsClient()
for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "GFS_STREAM_URL", "GFS_STREAM_KEY"):
    try:
        value = (_secrets.get_secret(name) or "").strip()
    except Exception:
        value = ""
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)
    print(f"{name:24} {'set' if value else 'not set'}")

if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and os.environ.get("ANTHROPIC_API_KEY"):
    os.environ.pop("ANTHROPIC_API_KEY")
    print("Both were set: using CLAUDE_CODE_OAUTH_TOKEN, so the API key is not billed.")
if bool(os.environ.get("GFS_STREAM_URL")) != bool(os.environ.get("GFS_STREAM_KEY")):
    os.environ.pop("GFS_STREAM_URL", None)
    os.environ.pop("GFS_STREAM_KEY", None)
    print("Only one of GFS_STREAM_URL and GFS_STREAM_KEY is set: running without the live view.")
assert os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"), "add a Claude secret first"
"""),
    md("## 4. Can Kaggle reach the Arch box?"),
    code("""
import urllib.request

url = os.environ.get("GFS_STREAM_URL", "").rstrip("/")
if not url:
    print("No GFS_STREAM_URL: running without the live view.")
else:
    try:
        with urllib.request.urlopen(url + "/health", timeout=15) as r:
            print("Arch receiver reachable:", r.status == 200)
    except Exception as e:
        print("Arch receiver NOT reachable:", type(e).__name__, "- is ./arch/stream.sh running, and is the URL current?")
"""),
    md("""
## 5. Run

The first step measures the starting model on HumanEval, held-out MBPP and train MBPP. Then each round: Opus plans
up to four LoRA candidates, Haikus do their jobs, each candidate is trained and scored, Opus picks which go to the
judge, and the judge keeps or rejects them. Progress prints here and streams to the Arch box.
"""),
    code("""
ROUNDS = 8              # Opus rounds after the starting measurement
LEAD_EFFORT = "high"    # Opus thinking effort
OUT = "/kaggle/working/run"

!cd {LAB} && python run.py --rounds {ROUNDS} --lead-effort {LEAD_EFFORT} --out {OUT} --cache /kaggle/working/sets.json
"""),
    md("## 6. Results"),
    code("""
import json

res = json.load(open(os.path.join(OUT, "results.json")))
print(f"{'round':>5} {'HumanEval':>9} {'points':>7} {'held-out':>8} {'train':>6}  {'fit':13} {'round $':>8}")
for r in res["rounds"]:
    he = "-" if r.get("humaneval") is None else f"{r['humaneval']:.1f}"
    pts = "-" if r.get("points") is None else f"{r['points']:+.1f}"
    print(f"{r['round']:>5} {he:>9} {pts:>7} {r['heldout_acc']:>8.1f} {r['train_acc']:>6.1f}  {r['fit']:13} "
          f"{r['cost'].get('round_usd', 0):>8.2f}")
print(f"total API cost ${res['total_usd']:.2f}   ·   files in {OUT}: events.jsonl, results.json")
"""),
    md("""
To watch this run again later on the Arch box, download `events.jsonl` from the output and run
`./arch/stream.sh replay <folder with events.jsonl>`.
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
