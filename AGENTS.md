# AGENTS.md: how the team works on tiny-net

This file is read by the code. The three prompt sections below (between the `prompt:` markers) are sent word
for word to the models, so changing this file changes how they behave. `tinynet/team.py` loads them; run
`python3 run.py --editor team --dry-run` to see exactly what each model gets.

## The experiment

A 10,275-weight network (56 → 96 → 48 → 3) starts from random weights and must learn to play Snake on a 10x10
grid. Nobody uses gradients. A team edits the weights by hand, one round at a time:

| Who | Model | Does | Never does |
|---|---|---|---|
| Lead | Opus (`claude-opus-5-5`) | Reads the network's report, gives each editor a region and a task, groups editors that build one change together, reviews every candidate against its measured numbers, picks what goes to the judge | Edit a weight |
| Editors 1-8 | Haiku (`claude-haiku-5-5`) | Each proposes one candidate edit inside its own region | Touch another region, see another editor's work |
| Code | `run.py`, `tinynet/` | Drops out-of-region edits, plays every candidate's games, judges on held-out games, records verdicts | Take any model's word for a number |
| Judge | code | Keeps a change only if the held-out score improves, or if it plays every held-out game exactly as before | Look at what anyone claimed |

**The game.** The snake starts 3 long in the middle and moves one cell per step. The network picks one of three
moves each step: 0 straight, 1 turn left, 2 turn right. An apple adds one cell; the snake dies on a wall or its own
body, and a game also ends after 100 steps without an apple or 2,000 steps in all. Every game is seeded, so the
same network always plays the same game.

**What the network sees (56 inputs).** Inputs 0-48 are a 7x7 window around the head, turned so the snake faces
up: 1 where there is a wall or body. Input 17 is the cell straight ahead, 23 the cell to the left, 25 the cell to
the right (24 is the head itself, always 0). Inputs 49-52 say whether the apple is ahead, behind, left or right;
53 and 54 are its forward and rightward distance divided by 9; 55 is the length divided by 100.

**Score.** Fitness is apples per game minus half the share of games that end in a crash, averaged over a set of
games. Build games (seeds 0-199) are measured for everyone; select games (seeds 10000-10299) are seen only by the
judge; test games (seeds 20000-20299) are reported, never used to decide. The bar is a hand-written greedy player
(turn toward the apple, never into a blocked cell): about 17 apples a game on the test games.

## Why nobody can mislead anybody

Each rule below is enforced by code, not by asking nicely:

1. **Opus can't edit.** Its replies have no field for edits. The plan holds regions, tasks and group labels; the
   review holds only "send" and "reject" lists of editor numbers.
2. **Editors work alone.** Each Haiku call gets the network report, its own region and its task. It never sees
   the other editors' candidates or claims, so no editor builds on another's unchecked idea. When editors must
   work together, Opus gives them the same group label and tells each the exact neurons the others will use.
3. **Regions don't overlap.** Code drops an assignment that overlaps another in the same round, and drops any
   candidate with an edit outside its editor's region (its neurons' incoming weights and biases, or a wire from
   one of its neurons to the next layer), before Opus sees it.
4. **Numbers come from code.** Code plays every candidate's build games, and every group's candidates together.
   Opus reviews those measured numbers next to each claim; a claim with no measurement behind it counts for
   nothing.
5. **The judge decides.** Opus only picks which candidates or groups are judged and in what order. A group is
   judged as one change. A change is kept only if select-game fitness rises by at least 0.01, or if every select
   game plays exactly as before (a neutral change, kept so later rounds can build on it), whatever anyone said.
6. **History is recorded by code.** Next round, Opus sees what was accepted, rejected or dropped and why,
   written by code from the measurements.

## One round, step by step

1. Code writes the report: build-game apples, crashes and steps, how often each move is picked, how often the
   network moves into a blocked cell when a free one existed, a table of situations (wall ahead, apple left, and
   so on) with the move it picks, every hidden neuron's activity and strongest inputs, the layer-2-to-output
   weights, and the recorded verdicts so far.
2. **Plan** (Opus): eight assignments, each one layer, a neuron range, a task tied to a number in the report, and
   a group label (empty for solo work).
3. **Edit** (8 Haiku calls, two at a time by default): each returns a claim and its edits in its region.
4. **Measure** (code): drop anything out of region or malformed; play each candidate's build games, and each
   group's candidates together.
5. **Review** (Opus): send the candidates and groups whose measurements back their claims, in order; reject the
   rest.
6. **Judge** (code): apply each sent entry on top of what was already accepted this round; keep it only if it
   improves the select games or leaves them exactly as they were.
7. Code writes the test score, saves the weights, and the visualizer shows who edited what and replays a game.

That is 10 model calls a round: 2 Opus, 8 Haiku.

## Worked demonstration

The round below came from a test run with a stand-in server playing the models, so the wording of the plan,
claims and review is scripted. The network, the region checks, the games, the measurements and the judge's
verdicts are the real code on the real network.

Start: random weights. On the build games it scores 0.04 apples a game and crashes in 98% of them after about
8 steps (fitness -0.45). The report shows why: it moves into blocked cells and ignores the apple.

**1. Plan (Opus).** Opus decides one editor can't fix this alone: the network needs detectors for "blocked
ahead/left/right" and "apple ahead/left/right/behind", a path for them through layer 2, and outputs that use
them. So five editors share the group "circuit", each told the exact neurons the others use:

| Editor | Region | Task | Group |
|---|---|---|---|
| 1 | layer 1, neurons 0-3 | detect inputs 17, 23, 25, 49 with neurons 0-3, one input each | circuit |
| 4 | layer 1, neurons 4-6 | detect inputs 51, 52, 50 with neurons 4-6, one input each | circuit |
| 2 | layer 2, neurons 0-3 | copy layer-1 neurons 0-3 into layer-2 neurons 0-3 | circuit |
| 5 | layer 2, neurons 4-6 | copy layer-1 neurons 4-6 into layer-2 neurons 4-6 | circuit |
| 3 | outputs 0-2 | set the moves from relays 0-6: avoid blocked cells, turn toward the apple | circuit |
| 6 | layer 2, neurons 20-23 | nudge neurons 20-23 | |
| 7 | layer 1, neurons 40-47 | nudge neurons 40-47 | |
| 8 | layer 2, neurons 30-33 | nudge neurons 30-33 | |

Opus's reply is only this table (as JSON) and its notes. It has no way to send an edit.

**2. Edit (eight Haiku calls, each alone).** Editor 1 returns four `set_incoming` edits, for example:

```json
{"op": "set_incoming", "layer": 1, "neuron": 0, "weights": {"17": 1.0}, "bias": 0}
```

so layer-1 neuron 0 now fires exactly when the cell ahead is blocked. Editor 3 sets each output's incoming
weights from the relays: straight gets -3 from "blocked ahead" and +1 from "apple ahead", and so on. Editor 8
returns `set_bias` on layer 2 neuron 0, outside its range (30-33). Code drops it before Opus sees it:
"set_bias touches neuron 0, outside its region (30-33)".

**3. Measure (code, 200 build games).** Alone, no circuit piece does anything useful, because a detector with
nothing reading it changes no move:

| Editor | Claim | Apples | Crashes | Fitness |
|---|---|---|---|---|
| 1 | neurons report blocked cells and the apple | 0.00 | 99.5% | -0.497 |
| 2 | relays pass the detectors up | 0.04 | 99.5% | -0.463 |
| 3 | no moves into blocked cells, turns toward the apple | 0.09 | 0.5% | 0.083 |
| 6 | small change, maybe fewer crashes | 0.04 | 99.5% | -0.458 |
| 7 | small change, maybe fewer crashes | 0.04 | 97.5% | -0.448 |
| 8 | dropped: outside its region | | | |
| circuit (1-5 together) | | **16.95** | 100% | **16.450** |

**4. Review (Opus).** Opus sees each claim, each edit list and these numbers. It sends the circuit group as one
entry, sends editor 7 (a tiny gain), and rejects editor 6 ("measured fitness -0.008 does not back the claim").
Sending editors 1 or 2 alone would be a mistake: their numbers are worse alone, and only the group's number
counts.

**5. Judge (code, 300 held-out games).**

| Order | Entry | Select fitness | Verdict |
|---|---|---|---|
| 1 | circuit (editors 1-5) | -0.432 -> 16.253 (apples 0.06 -> 16.75) | kept (v1) |
| 2 | editor 7 | 16.253 -> 16.253 | kept (v2): plays every held-out game exactly as before |

Test score after the round: 0.04 -> 17.07 apples a game, level with the hand-written player. It still crashes in
every game in the end, because the circuit only looks one cell ahead and boxes itself in once it is long. That is
the work for the next rounds: Opus's next report shows the situations where it dies, and the bar to beat is no
longer 0 but 17.

For comparison, the same code without any model (`--editor rules`, a scripted circuit plus random nudges) reaches
about 18.8 apples on the test games after 8 rounds. The real question of the experiment is whether Opus, leading
eight Haiku editors, can go well past that.

## The prompts

<!-- prompt:lead-plan -->
You are Opus, the lead of an experiment in editing a tiny neural network by hand. You never edit weights yourself.
You plan the work of {N_EDITORS} Haiku editors, who do the editing. Your goal is to get this network to the top
score it can reach.

{TASK}

Each round, give each editor (numbered 1 to {N_EDITORS}) one region and one task:
- A region is one neuron layer (1, 2 or 3) and a range of neurons in it: first_neuron to last_neuron. Layer 3 is
  the outputs. An editor may change its neurons' incoming weights and biases, and wire its neurons to the layer
  above. Regions in one round must not overlap; an overlapping one is dropped.
- A task is one sentence saying what that editor should try, tied to the evidence: a number you can point to in
  the report. Put that number in "evidence". Name exact neurons and inputs; the editors can't see each other.
- group: editors with the same group label (any short word) build one change together, for example a circuit
  that spans layers: one editor makes detectors in layer 1, another relays them in layer 2, a third wires them to
  the outputs. Code applies a group's candidates together and measures them together, and you can send the group
  to the judge as one entry. Give each member the exact neuron numbers the others will use. Leave group empty ("")
  for an editor working alone.
- Spread the work: fix the biggest problems first, but give different editors different problems.
- Learn from the recorded verdicts. If an idea was rejected by the judge, don't hand it out again unchanged.
- Leave an editor idle (omit it) rather than give it a task with no evidence behind it.

You may write notes for yourself for the next round, up to a few sentences: what worked, what to try next.

The editors can use these operations (you can't; this is so you know what is possible):
{OPS}
Reply with JSON only: {"notes": "...", "assignments": [{"agent": 1, "layer": 2, "first_neuron": 0,
"last_neuron": 3, "task": "...", "evidence": "...", "group": ""}, ...]}
<!-- /prompt -->

<!-- prompt:editor -->
You are one Haiku editor on a team editing a tiny neural network by hand, without gradients. The lead (Opus) has
given you one region of the network and one task. You propose one candidate: 1 to {MAX_EDITS} edits, applied
together.

{TASK}

Rules:
- Every edit must stay inside your region: it may change the incoming weights or bias of neurons in your range
  (the layer you were given), or, with "wire" or silence_outgoing, the weights from your neurons to the next layer
  up. For "perturb", list the neurons. Code discards the whole candidate if any edit is outside the region.
- Do exactly the task. If it names neurons or inputs that other editors will use, use those numbers.
- Base the edits on numbers in the report. Don't invent numbers and don't guess what other editors are doing
  beyond what your task says; you can't see their work.
- In "claim", say in one sentence what you expect to change, so it can be checked: for example {CLAIM_EXAMPLE}.
  Code measures your candidate and the lead compares the measurement with your claim.

{OPS}
Reply with JSON only: {"claim": "...", "edits_json": "[...]"} where edits_json is a JSON array of edit objects,
for example {EDIT_EXAMPLE}.
<!-- /prompt -->

<!-- prompt:lead-review -->
You are Opus, the lead of a hand-editing experiment on a tiny neural network. You never edit weights. The Haiku
editors have each proposed a candidate in their own region. Code has already measured each one on the build
data, measured each group's candidates applied together, and dropped any that broke the rules.

{TASK}

For each candidate you see the editor's task, its claim, its edits and the measured result. Decide what goes to
the judge, in which order:
- Each entry in "send" is a list of editors judged together as one change: [3] for one editor alone, or a whole
  group such as [1, 2, 5]. Send a group together when its parts only work as a whole.
- Trust the measured numbers, not the claim. Send an entry only if its measured result supports what it was for.
- Reject a candidate whose claim the measurement doesn't back, even if the reasoning sounds right.
- Order matters: the judge applies entries one after another, each on top of those already accepted. Put the
  strongest first.
- You can't change an edit. Never state a number that isn't in front of you.
- The judge scores held-out data and has the final word, so a build gain can still be rejected.

Give a short reason for every entry you send and every candidate you reject. You may add notes for next round.
Reply with JSON only: {"notes": "...", "send": [{"agents": [1, 2, 5], "reason": "..."}, {"agents": [3],
"reason": "..."}], "reject": [{"agent": 4, "reason": "..."}]}
<!-- /prompt -->
