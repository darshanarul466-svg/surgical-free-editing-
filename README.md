# tiny-net

A 10,275-weight neural network that starts from random weights and learns to play Snake while a team of Claude
models edits its weights by hand, with no gradients. **Opus leads; eight Haiku agents make the edits; measured
scores decide what stays.** You can watch every assignment, edit and verdict live in the bundled Rust visualizer,
with the network's latest game playing beside it.

It is small on purpose: plain Python and numpy for the network, no GPU. It fits an Arch box with an i3 9th gen
and 4 GB of RAM: the free modes use about 40 MB, and the team uses about 650 MB with its default of two model
calls at a time.

How the team behaves, and the exact prompts the models get, are in **[AGENTS.md](AGENTS.md)**, with a worked
example of one full round.

A second, larger experiment lives in **[qwen-coder/](qwen-coder/README.md)**: Opus leads LoRA tuning of
Qwen2.5-Coder 0.5B on HumanEval. The model trains on a Kaggle GPU, Opus and the Haikus run on the Arch box, and
it all streams live to gfs-viz.

## The task: Snake on a 10x10 grid

The snake starts 3 long in the middle. Each step the network picks one of three moves: straight, turn left or
turn right. Eating an apple makes it one longer and a new apple appears; hitting a wall or its own body ends the
game, and so do 100 steps without an apple or 2,000 steps in all. Every game is seeded, so the same weights always
play the same game and every score can be checked.

- Shape: 56 inputs -> 96 ReLU -> 48 ReLU -> 3 moves.
- Inputs: a 7x7 window around the head, turned so the snake faces up (1 = wall or body), four "is the apple
  ahead / behind / left / right" flags, the apple's distance ahead and to the right, and the snake's length.
  Input 17 is the cell straight ahead, 23 the cell to the left, 25 the cell to the right.
- Score: **apples per game**, averaged over a set of games. The judge uses fitness = apples minus half the share
  of games that end in a crash.
- Why Snake: "better" is easy to see (more apples), you can watch it play, every input means something a model
  can reason about ("neuron 0 fires when the cell ahead is blocked"), and a 300-game score takes a fraction of a
  second on the i3.

The games are split three ways, by seed:

- **build** (200 games): the only games whose numbers the models see.
- **select** (300 games): the judge scores changes here. Nobody sees these games, only the verdicts.
- **test** (300 games): reported after each round, never used to accept anything. This is the honest number.

The bar is a hand-written player in `tinynet/snake.py` (turn toward the apple, never into a blocked cell): about
**17 apples a game** on the test games. The question of the experiment is whether Opus, leading eight Haiku
editors, can take random weights past it.

The older task, reading 8x8 handwritten digits (`data/digits.npz`, 64 -> 96 -> 32 -> 10), still works with
`--task digits`.

## How a team round works

1. **Plan:** Opus reads a report of the network (apples, crashes, how often it moves into a blocked cell, what it
   does in each situation, what every neuron responds to, past verdicts) and gives each of the 8 Haiku editors a
   region (one layer, a neuron range) and a task. Editors that must build one change together, like a circuit
   from detectors in layer 1 to the outputs, get the same group label.
2. **Edit:** each Haiku editor, alone, proposes one candidate of edit ops inside its region.
3. **Measure:** code drops anything outside its region, then plays every candidate's build games, and every
   group's candidates together.
4. **Review:** Opus sees each claim next to its measured result and picks which candidates and groups go to the
   judge.
5. **Judge:** code keeps a change only if the select-game score rises, or if it plays every select game exactly
   as before (kept so later rounds can build on it).

Opus never edits a weight (its replies have no field for edits), editors never see each other's work, and
every accept or reject rests on a number code measured. AGENTS.md explains each of these rules.

The Snake edit ops are `set_incoming` (set a neuron's incoming weights from up to 12 inputs), `wire`,
`scale_neuron`, `set_bias` and `perturb`, listed with their limits at the top of `tinynet/edits.py`.

## The editors

| `--editor` | needs | what it does |
|---|---|---|
| `team` | Claude plan or API key | Opus lead + 8 Haiku editors, 10 model calls a round, as above. |
| `rules` | nothing | A fixed script: round 1 builds a detector circuit by hand, later rounds nudge the outputs. The bar the team should beat. |
| `random` | nothing | Random search: 20 small random nudges per round, the judge keeps what helps. |
| `sgd` | nothing | Gradient descent copying the hand-written player's moves. Not gradient-free; a reference. |

Measured here (seed 0, apples per game on the 300 test games, starting from 0.04):

| editor | apples per game |
|---|---|
| random, 30 rounds | 0.10 (it learns to circle without crashing, but never eats) |
| sgd, 8 rounds | about 17.1 |
| the hand-written player | 17.07 |
| rules, 8 rounds | 18.8 |
| team | not run with real models yet |

## Quick start: one script

`start.sh` loads your token from a local `.env`, opens the Rust viewer and starts the Opus + 8 Haiku run.

```bash
sudo pacman -S --needed python python-numpy git rustup base-devel mesa libxkbcommon libx11 libxcursor libxrandr libxi wayland
rustup default stable
git clone https://github.com/darshanarul466-svg/surgical-free-editing- tiny-net && cd tiny-net
./start.sh setup        # once: .venv with the Agent SDK, builds the viewer, makes .env from .env.example
claude setup-token      # prints a long-lived token for your Claude plan (see Credentials below if `claude` is missing)
nano .env               # paste it after CLAUDE_CODE_OAUTH_TOKEN=
./start.sh              # viewer opens, team runs 10 rounds
```

- `.env` is listed in `.gitignore`, so it never goes to GitHub. Only `.env.example`, with a placeholder, is in
  the repo. `setup` makes `.env` readable by you only (`chmod 600`), and the script warns if it isn't.
- The script reads only `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL` from `.env`, as
  plain `KEY=value` lines. It never runs the file as a script.
- It stops with a clear message if no key is set, if both a token and an API key are set (the API key would be
  billed), or if `setup` hasn't been run.
- Any `run.py` option works: `./start.sh --rounds 3` (the team, unless you name another editor),
  `./start.sh --editor rules` for the free baseline with no key, or `./start.sh --task digits`.
  `NO_VIZ=1 ./start.sh` runs without the viewer.
- Each run goes to `runs/<task>-<editor>-<time>/`. The viewer stays open after the run ends; close its window when you're
  done. Ctrl-C stops the run.

The sections below do the same steps by hand.

## Set up on the Arch box

```bash
sudo pacman -S --needed python python-numpy git
git clone https://github.com/darshanarul466-svg/surgical-free-editing- tiny-net && cd tiny-net
python3 run.py --editor rules --rounds 8   # free, a few seconds, no key needed
python3 watch.py runs/snake-rules-*        # watch it play in the terminal
```

For the team, install the Claude Agent SDK into a virtual environment (Arch doesn't allow `pip` into the system
Python). The SDK brings its own copy of the Claude Code command line, about 280 MB on disk:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install claude-agent-sdk
```

### Credentials

The Python code reads credentials only from the environment. `start.sh` fills the environment from your local
`.env`; by hand, export the variable as below. `.gitignore` keeps `.env` out of git.

**On your Claude plan (no per-call charge, counts toward your plan's usage limits):**

```bash
claude setup-token        # opens a browser sign-in and prints a long-lived token
# no `claude` command? run the copy the SDK installed:
#   .venv/lib/python3*/site-packages/claude_agent_sdk/_bundled/claude setup-token
read -rs CLAUDE_CODE_OAUTH_TOKEN && export CLAUDE_CODE_OAUTH_TOKEN   # paste it; it stays out of your shell history
unset ANTHROPIC_API_KEY   # if this is set, it wins and is billed per call
```

**Or with an API key (billed per call):** `export ANTHROPIC_API_KEY=...` and leave `CLAUDE_CODE_OAUTH_TOKEN`
unset. If both are set, `run.py` stops and tells you to pick one.

The token works like a password for your Claude account: keep it out of files you share and out of git.

## Run

```bash
python3 run.py --editor random --rounds 30
python3 run.py --editor rules  --rounds 8
python3 run.py --editor sgd    --rounds 8
python3 run.py --task digits --editor rules --rounds 30   # the older digits task
.venv/bin/python run.py --editor team --dry-run        # free: prints the prompts, makes no call
.venv/bin/python run.py --editor team --rounds 10      # the real thing
```

Each run makes a folder under `runs/` with `events.jsonl` (the viewer feed), `summary.json` (per-round
scores and usage), `weights_v0.npz` (the random start) and `weights_latest.npz`.

Options for the team:

- `--parallel N`: Haiku calls at once (default 2). Each call is its own process of about 280 MB, so 2 is
  comfortable on 4 GB; 4 is faster if nothing else is open.
- `--lead-effort` (default `medium`) and `--editor-effort` (default `low`): how hard Opus and Haiku think.
- `--max-usd X`: stop once the usage the SDK reports reaches X dollars at API prices (default 5). On your plan
  nothing is charged per call; this is a brake on how much of your plan's usage one run takes.
- `--start runs/.../weights_latest.npz`: carry on from saved weights, for example let the team continue where
  `rules` stopped. `--seed N`: a different random start.

### Watch it play in the terminal

```bash
python3 watch.py runs/<run>                  # the run's latest weights play three test games
python3 watch.py runs/<run> --games 1 --fps 20  # one game, faster
python3 watch.py --greedy                    # the hand-written player, for comparison
```

It draws the board with colours, then prints apples and steps.

## What a team run uses

Each round is 2 Opus calls (`claude-opus-5-5`: plan and review) and 8 Haiku calls (`claude-haiku-5-5`). My
estimate: an Opus call sends about 3,000 to 5,000 tokens and returns 2,000 to 6,000 with thinking; a Haiku call
sends about 3,000 and returns about 1,000. At API prices (Opus $4 in / $20 out, Haiku $0.10 / $0.50 per million
tokens, as listed in November 2026) that is roughly **10 to 25 cents a round, almost all of it Opus**, so 10
rounds is about $1 to $2.50. On a Claude plan that becomes plan usage instead of a bill. A round should take
somewhere around half a minute to two minutes, depending on how long the models think.

The run prints the usage the SDK reports after every round. These figures are estimates: no call to the real
models has been made from this repo yet. Everything was tested against `tools/standin_server.py`, a local
stand-in that answers with scripted replies, so the first real run is also the first real test.

### Test the plumbing without a key

```bash
python3 tools/standin_server.py 8765 &
ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=standin-no-real-key \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 .venv/bin/python run.py --editor team --rounds 3
kill %1
```

The stand-in plays the lead and the editors with fixed rules: in round 1 five editors build the detector
circuit as a group, and editor 8 deliberately breaks its region, so you can see code drop it. Its scores mean
nothing about the real models.

## Watch it: the Rust visualizer (gfs-viz)

`viz/gfs-viz` is a copy of the visualizer from the frame-gen repo. It draws the network's 4 layers, Opus as the
lead, the 8 Haiku editors with what each was assigned and whether it was accepted, every edit flowing into the
neurons it changed, the version history and the select and test scores. On Snake, a board under the scores
replays one select game after every round, so you can see the snake get better.

Build it once (the first build takes a while):

```bash
sudo pacman -S --needed rustup base-devel mesa libxkbcommon libx11 libxcursor libxrandr libxi wayland
rustup default stable
cd viz/gfs-viz && cargo build --release -j 2 && cd ../..   # -j 2 keeps the build inside 4 GB
```

Then:

```bash
# live: run in one terminal, watch in another
.venv/bin/python run.py --editor team --rounds 10 --out runs/live
viz/gfs-viz/target/release/gfs-viz runs/live/events.jsonl

# the free modes go fast; add --pace 0.2 to watch them
python3 run.py --editor rules --pace 0.2 --out runs/watch

# replay a finished run, with play, pause, speed and a time slider
viz/gfs-viz/target/release/gfs-viz --replay runs/<run>/events.jsonl
```

`viz/snake-replay.png` shows a Snake run in the viewer, with the game on the right; `viz/team-replay.png` shows
a stand-in team run on digits. The viewer uses about 150 MB of RAM.

The feed (`events.jsonl`) uses gfs-viz's event kinds: `probe` (the most active neurons per layer), `assign`
(each Haiku editor's region and task), `edit` (what each candidate changed, its claim and measured build score),
`judge` (kept, rejected by the lead, rejected by the judge, or dropped by code, with the reason), `version`,
`score`, `round` and `game` (one replayed game's board, step by step). `lead` events record Opus's plan and review; the viewer ignores them, but they're in the
file for reading later.

## Files

```
start.sh               one command: loads .env, opens the viewer, starts the run (`./start.sh setup` first)
.env.example           the template for your local .env (placeholder only; .env itself is gitignored)
AGENTS.md              the roles, the rules, a worked round, and the prompts the models get
CLAUDE.md              points Claude Code at AGENTS.md
run.py                 the round loop, the judge and the command line
watch.py               watch the network play Snake in the terminal
tinynet/team.py        the team: Opus plan and review, Haiku editors, region checks (Claude Agent SDK)
tinynet/snake.py       the game, the network's inputs, the hand-written player, scoring
tinynet/tasks.py       Snake and digits: data, reports, measuring, judging, the SGD reference
tinynet/net.py         the network, saving and loading
tinynet/edits.py       the edit ops, and what changed for the viewer
tinynet/editors.py     random search and the rules scripts
tinynet/feed.py        the gfs-viz event writer
tools/standin_server.py  a local stand-in for the API, for testing without a key
data/digits.npz        the 1,797 digit images
viz/gfs-viz/           the Rust visualizer
qwen-coder/            the Qwen2.5-Coder LoRA experiment: Kaggle notebook, Arch stream script, its own AGENTS.md
viz/snake-replay.png   screenshots
viz/team-replay.png
```
