# Qwen Coder, LoRA rounds led by Opus

An experiment: how far can Claude Opus take Qwen2.5-Coder 0.5B (base) on HumanEval with LoRA, when Opus proposes
every change and eight Haikus only carry out the jobs it hands them? It runs on a free Kaggle GPU and streams
every step live to gfs-viz on the Arch box. The setup, the roles, the target and the prompts are in
[AGENTS.md](AGENTS.md).

## Architecture

```
Kaggle notebook (GPU)                                      Arch box
 run.py                                                     arch/stream.sh
  ├─ Qwen2.5-Coder 0.5B + hand-written LoRA hooks            ├─ arch/receiver.py  (127.0.0.1:8787, checks the key)
  ├─ MBPP / HumanEval programs run in a separate python, timed  ├─ cloudflared quick tunnel  (https://….trycloudflare.com)
  ├─ Claude Agent SDK: Opus plans and reviews,                └─ gfs-viz  (follows runs/live-…/)
  │  Haikus pick data and read failures
  ├─ judge on 300 MBPP problems nobody sees
  └─ events.jsonl ── HTTPS POST, Bearer key ──────────────▶  runs/live-…/<run>/events.jsonl
```

The connection goes out from Kaggle (Internet on), so nothing on the Arch box is open to the internet except
the tunnel, and the receiver refuses any post without the key. If the connection drops, events wait and are sent
when it comes back; the receiver drops repeats. Every event is also saved on Kaggle in `/kaggle/working/run`.

## Data

| set | from | size | used for |
|---|---|---|---|
| train | MBPP train | 374 | LoRA training; train accuracy and loss |
| held-out | MBPP validation + first 110 of MBPP test | 200 | overfitting check; Opus sees these results |
| judge | MBPP test 110 to 409 | 300 | keep or reject each change; only the code sees it |
| HumanEval | openai_humaneval | 164 | the score; measured at the start and after a round keeps a change |

No problem is in two sets (the code checks). Scores are pass@1 with greedy decoding: the generated function runs
against the problem's own tests.

## Run it

On the Arch box, once:

```
cd qwen-coder
./arch/stream.sh setup          # makes the stream key in qwen-coder/.env and builds the viewer
sudo pacman -S cloudflared      # if setup says it is missing
```

Each time:

```
./arch/stream.sh                # starts the receiver, the tunnel and the viewer, prints GFS_STREAM_URL
```

On Kaggle: upload `Kaggle/qwen_coder_opus_lora.ipynb`, set GPU T4 and Internet on, add the secrets
`CLAUDE_CODE_OAUTH_TOKEN` (or `ANTHROPIC_API_KEY`), `GFS_STREAM_URL` and `GFS_STREAM_KEY`, then Run all.
The tunnel address changes every time `stream.sh` starts, so update `GFS_STREAM_URL` after a restart.

Replay a finished run: `./arch/stream.sh replay runs/live-…` (or the `events.jsonl` downloaded from Kaggle).

## What the viewer shows

The 24 layers with their 7 modules, where each candidate's change lands and how far each layer has moved, Opus
and the Haikus at work, and a side panel with HumanEval now, at the start and the target, points gained, train
and held-out accuracy and loss, the fit verdict, each round's API cost for Opus and Haiku with tokens, the total,
and what the notebook is doing right now.

## Testing without a GPU

```
python3 tests/test_parts.py                 # sets, code runner, limits, fit verdict, cost ledger, stream + receiver
python3 tests/test_hf_tiny.py               # LoRA training, apply and restore on a tiny random Qwen2 (needs torch)
python3 tools/standin_server.py 8765 &      # a scripted stand-in for the Claude API
ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=standin \
  python3 run.py --standin --rounds 2 --out runs/standin
```

`--standin` swaps the model for a stand-in that is not a model, so its numbers mean nothing; it only exercises
the loop, the judge, the cost ledger and the stream.
