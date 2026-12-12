# Qwen Coder, LoRA rounds led by Opus

An experiment: how far can Claude Opus take Qwen2.5-Coder 0.5B (base) on HumanEval with LoRA, when Opus proposes
every change and eight Haikus only carry out the jobs it hands them? The model trains on a free Kaggle GPU; Opus
and the Haikus run on the Arch box with your own Claude sign-in, so no Claude token goes into Kaggle. Every step
streams live to gfs-viz on the Arch box. The setup, the roles, the target and the prompts are in
[AGENTS.md](AGENTS.md).

## Architecture

```
Kaggle notebook (GPU): trains and scores only          Arch box: ./arch/stream.sh
 run.py                                                  arch/receiver.py --brain  (127.0.0.1:8787, checks the key)
  ├─ Qwen2.5-Coder 0.5B + hand-written LoRA hooks          ├─ /events  → runs/live-…/<run>/events.jsonl → gfs-viz
  ├─ MBPP / HumanEval programs run in a separate,          └─ /ask     → arch/brain.py: Opus plans and reviews,
  │  timed python                                                        Haikus pick data and read failures,
  ├─ judge on 300 MBPP problems nobody sees                              with your Claude sign-in; cost measured here
  │                                                      cloudflared quick tunnel (https://….trycloudflare.com)
  ├─ events ──────── HTTPS POST /events, Bearer key ───▶
  └─ each round: report ── POST /ask ──▶ Opus's candidates, Haiku picks, Opus's review ◀── answer + cost
```

Kaggle makes every connection outward (Internet on), so nothing on the Arch box is open to the internet except
the tunnel, and the receiver refuses any post without the key. A question to the Arch box carries an id: if the
connection drops, the notebook asks again and gets the same answer, without a second call to Opus. If events
can't be sent they wait and go later; every event is also saved on Kaggle in `/kaggle/working/run`. If the Arch
box stops answering, the notebook waits up to an hour, then stops with everything so far saved.

Keep `./arch/stream.sh` running for the whole run: the tunnel's address changes when it restarts, and the notebook
only reads the address when it starts.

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
./arch/stream.sh setup          # Python venv with the Agent SDK, the stream key in qwen-coder/.env, the viewer
sudo pacman -S cloudflared      # if setup says it is missing
```

Your Claude sign-in stays on the Arch box: `CLAUDE_CODE_OAUTH_TOKEN` in the repo's `.env` (the one tiny-net
already uses), or `claude` signed in on this machine.

Each time:

```
./arch/stream.sh                # receiver with Opus and the Haikus, the tunnel and the viewer; prints the two values
LEAD_EFFORT=high HAIKU_EFFORT=low MAX_USD=20 ./arch/stream.sh    # optional: thinking effort and a spending cap
```

On Kaggle: upload `Kaggle/qwen_coder_opus_lora.ipynb`, set GPU T4 and Internet on, add the two secrets
`GFS_STREAM_URL` and `GFS_STREAM_KEY` that `stream.sh` printed, then Run all. Step 4 of the notebook checks that
the Arch box answers before the model loads.

Replay a finished run: `./arch/stream.sh replay runs/live-…` (or the `events.jsonl` downloaded from Kaggle).

## What the viewer shows

The 24 layers with their 7 modules, where each candidate's change lands and how far each layer has moved, Opus
and the Haikus at work, and a side panel with HumanEval now, at the start and the target, points gained, train
and held-out accuracy and loss, the fit verdict, each round's API cost for Opus and Haiku with tokens, the total,
and what the notebook is doing right now.

## Testing without a GPU

```
python3 tests/test_parts.py                 # sets, code runner, limits, fit verdict, cost ledger, stream,
                                            # and the notebook's questions to the Arch box (fake team)
python3 tests/test_hf_tiny.py               # LoRA training, apply and restore on a tiny random Qwen2 (needs torch)
python3 tools/standin_server.py 8765 &      # a scripted stand-in for the Claude API
GFS_STREAM_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))'); export GFS_STREAM_KEY
ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=standin \
  python3 arch/receiver.py --brain --port 8787 --out runs/standin-rx &
GFS_STREAM_URL=http://127.0.0.1:8787 python3 run.py --standin --rounds 2 --out runs/standin
```

`--standin` swaps the model for a stand-in that is not a model, so its numbers mean nothing; it only exercises
the loop, the judge, the cost ledger and the stream.
