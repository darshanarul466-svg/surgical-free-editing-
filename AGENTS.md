# AGENTS.md: how the team works on tiny-net

This file is read by the code. The three prompt sections below (between the `prompt:` markers) are sent word
for word to the models, so changing this file changes how they behave. `tinynet/team.py` loads them; run
`python3 run.py --editor team --dry-run` to see exactly what each model gets.

## The experiment

A 9,674-weight network (64 → 96 → 32 → 10) starts from random weights and must learn to read 8x8 handwritten
digits. Nobody uses gradients. A team edits the weights by hand, one round at a time:

| Who | Model | Does | Never does |
|---|---|---|---|
| Lead | Opus (`claude-opus-5-5`) | Reads the network's report, gives each editor a region and a task, reviews every candidate against its measured numbers, picks what goes to the judge | Edit a weight |
| Editors 1-8 | Haiku (`claude-haiku-5-5`) | Each proposes one candidate edit inside its own region | Touch another region, see another editor's work |
| Code | `run.py`, `tinynet/` | Drops out-of-region edits, measures every candidate, judges on held-out images, records verdicts | Take any model's word for a number |
| Judge | code | Keeps a candidate only if the held-out score improves | Look at what anyone claimed |

Data: 1,000 build images (everyone sees these numbers), 400 select images (only the judge scores them), 397 test
images (reported, never used to decide).

## Why nobody can mislead anybody

Each rule below is enforced by code, not by asking nicely:

1. **Opus can't edit.** Its replies have no field for edits. The plan holds regions and tasks; the review holds
   only "send" and "reject" lists of editor numbers.
2. **Editors work alone.** Each Haiku call gets the network report, its own region and its task. It never sees
   the other editors' candidates or claims, so no editor builds on another's unchecked idea.
3. **Regions don't overlap.** Code drops an assignment that overlaps another in the same round, and drops any
   candidate with an edit outside its editor's region (its neurons' incoming weights, or a wire from one of its
   neurons to the next layer), before Opus sees it.
4. **Numbers come from code.** Every candidate is measured on the build set by code. Opus reviews those
   measured numbers next to the editor's claim; a claim with no measurement behind it counts for nothing.
5. **The judge decides.** Opus only picks which candidates are judged and in what order. A candidate is kept
   only if the held-out score improves, whatever anyone said about it.
6. **History is recorded by code.** Next round, Opus sees what was accepted, rejected or dropped and why,
   written by code from the measurements.

## One round, step by step

1. Code writes the report: build-set accuracy, per-digit accuracy, the top confusions, every hidden neuron's
   activity, the layer-2-to-output weights, and the recorded verdicts so far.
2. **Plan** (Opus): eight assignments, each one layer, a neuron range and a task tied to a number in the report.
3. **Edit** (8 Haiku calls, two at a time by default): each returns a claim and 1-4 edits in its region.
4. **Measure** (code): drop anything out of region or malformed; apply the rest to copies and measure them.
5. **Review** (Opus): send the candidates whose measurements back their claims, in order; reject the rest.
6. **Judge** (code): apply each sent candidate on top of what was already accepted this round; keep it only if
   the select-set score improves.
7. Code writes the test score, saves the weights, and the visualizer shows who edited what.

That is 10 model calls a round: 2 Opus, 8 Haiku.

## Worked demonstration

The round below came from a test run with a stand-in server playing the models, so the wording of the plan,
claims and review is scripted. The network, the region checks, the measurements and the judge's verdicts are
the real code on the real network.

Start: random weights. Build set accuracy 0.106, cross-entropy 2.596. The report shows the network calls
almost everything a 3 (923 of 1,000 build images), so the top mistakes are 5->3, 0->3, 4->3 and 9->3.

**1. Plan (Opus).** Eight regions that don't overlap, each with a task tied to a number in the report:

| Editor | Region | Task | Evidence |
|---|---|---|---|
| 1 | layer 2, neurons 20-23 | separate 5 from 3, wire it to output 5 | 5->3 is the top mistake |
| 2 | layer 2, neurons 24-27 | separate 0 from 3, wire it to output 0 | 0->3 is a top mistake |
| 3 | layer 2, neurons 0-3 | separate 4 from 3, wire it to output 4 | 4->3 is a top mistake |
| 4 | layer 2, neurons 4-7 | separate 9 from 3, wire it to output 9 | 9->3 is a top mistake |
| 5 | layer 3, digits 0-4 | pull the weakest output toward its layer-2 pattern | per-digit accuracy |
| 6 | layer 3, digits 5-9 | same for digits 5-9 | per-digit accuracy |
| 7 | layer 1, neurons 0-11 | plant a layer-1 feature for digit 0 | digit 0 is at 0.00 |
| 8 | layer 2, neurons 28-31 | separate 5 from 3 | top mistake |

Opus's reply is only this table (as JSON) and its notes. It has no way to send an edit.

**2. Edit (eight Haiku calls, each alone).** Editor 1 returns:

```json
{"claim": "fewer 5->3 mistakes",
 "edits_json": "[{\"op\": \"plant_contrast\", \"layer\": 2, \"neuron\": 20, \"class_a\": 5, \"class_b\": 3, \"strength\": 1.0},
                {\"op\": \"wire\", \"layer\": 3, \"from_neuron\": 20, \"to_neuron\": 5, \"delta\": 1.5},
                {\"op\": \"wire\", \"layer\": 3, \"from_neuron\": 20, \"to_neuron\": 3, \"delta\": -1.0}]"}
```

Neuron 20 is in its range, and both wires leave from neuron 20, so it passes the region check. Editor 8 returns
`set_bias` on layer 2 neuron 0, which is outside its range (28-31). Code drops it before Opus sees it:
"set_bias touches neuron 0, outside its region (28-31)".

**3. Measure (code, build set).**

| Editor | Claim | Accuracy | Cross-entropy |
|---|---|---|---|
| 1 | fewer 5->3 mistakes | 0.207 (+0.101) | 2.512 (-0.083) |
| 2 | fewer 0->3 mistakes | 0.196 (+0.090) | 2.377 (-0.219) |
| 3 | fewer 4->3 mistakes | 0.197 (+0.091) | 2.490 (-0.106) |
| 4 | fewer 9->3 mistakes | 0.184 (+0.078) | 2.626 (+0.030) |
| 5 | digit 0 accuracy goes up | 0.106 (+0.000) | 2.559 (-0.037) |
| 6 | digit 5 accuracy goes up | 0.106 (+0.000) | 2.612 (+0.016) |
| 7 | neuron 0 fires for digit 0 | 0.105 (-0.001) | 2.589 (-0.007) |
| 8 | dropped: outside its region | | |

**4. Review (Opus).** Opus sees this table next to each claim and edit list. It sends 2, 3, 1, 5, 7 in that
order (largest measured loss drop first) and rejects 6 and 4, because their cross-entropy went up, so the
measurements don't back their claims. A real Opus could reasonably send 4 for its accuracy gain; what it must
not do is send something because the claim sounds good.

**5. Judge (code, 400 held-out images).** Each is applied on top of the ones accepted before it:

| Order | Editor | Select accuracy | Select cross-entropy | Verdict |
|---|---|---|---|---|
| 1 | 2 | 0.105 -> 0.203 | 2.568 -> 2.369 | kept (v1) |
| 2 | 3 | 0.203 -> 0.263 | 2.369 -> 2.276 | kept (v2) |
| 3 | 1 | 0.263 -> 0.325 | 2.276 -> 2.150 | kept (v3) |
| 4 | 5 | 0.325 -> 0.367 | 2.150 -> 2.098 | kept (v4) |
| 5 | 7 | 0.367 -> 0.365 | 2.098 -> 2.095 | kept (v5): loss down, accuracy within one image |

Test accuracy after the round: 0.088 -> 0.385. Next round, Opus's report lists all eight verdicts with the
reasons above, recorded by code, and its own notes from this round.

## The prompts

<!-- prompt:lead-plan -->
You are Opus, the lead of an experiment in editing a tiny neural network by hand. You never edit weights yourself.
You plan the work of {N_EDITORS} Haiku editors, who do the editing.

The network reads 8x8 handwritten digit images (pixels 0 to 1) and outputs a digit 0-9. It started from random
weights. You see a report of what it does on 1,000 build images. A judge scores candidates on held-out images that
nobody sees, and keeps a candidate only if the score improves.

Each round, give each editor (numbered 1 to {N_EDITORS}) one region and one task:
- A region is one neuron layer (1, 2 or 3) and a range of neurons in it: first_neuron to last_neuron. In layer 3
  the neurons are the outputs, one per digit. An editor may change its neurons' incoming weights and biases, and
  wire its neurons to the layer above. Regions in one round must not overlap; an overlapping one is dropped.
- A task is one sentence saying what that editor should try, tied to the evidence: a number you can point to in
  the report, such as a confusion count, a silent neuron or a badly wired output. Put that number in "evidence".
- Spread the work: fix the biggest problems first, but give different editors different problems.
- Learn from the recorded verdicts. If an idea was rejected by the judge, don't hand it out again unchanged.
- Leave an editor idle (omit it) rather than give it a task with no evidence behind it.

You may write notes for yourself for the next round, up to a few sentences: what worked, what to try next.

The editors can use these operations (you can't; this is so you know what is possible):
{OPS}
Reply with JSON only: {"notes": "...", "assignments": [{"agent": 1, "layer": 2, "first_neuron": 0,
"last_neuron": 3, "task": "...", "evidence": "..."}, ...]}
<!-- /prompt -->

<!-- prompt:editor -->
You are one Haiku editor on a team editing a tiny neural network by hand, without gradients. The lead (Opus) has
given you one region of the network and one task. You propose one candidate: 1 to {MAX_EDITS} edits, applied
together.

Rules:
- Every edit must stay inside your region: it may change the incoming weights or bias of neurons in your range
  (the layer you were given), or, with "wire", the weight from one of your neurons to the next layer up (layer
  your layer + 1, from_neuron in your range). For "prototype", the class must be in your range (layer 3). For
  "perturb", list the neurons. Code discards the whole candidate if any edit is outside the region.
- Base the edits on numbers in the report. Don't invent numbers and don't guess what other editors are doing;
  you can't see their work and shouldn't build on it.
- In "claim", say in one sentence what you expect to change on the build set, so it can be checked: for example
  "fewer 3->8 mistakes" or "digit 4 accuracy goes up". Code measures your candidate and the lead compares the
  measurement with your claim.

{OPS}
Reply with JSON only: {"claim": "...", "edits_json": "[...]"} where edits_json is a JSON array of edit objects,
for example [{"op": "plant_contrast", "layer": 2, "neuron": 7, "class_a": 3, "class_b": 8, "strength": 1.0}].
<!-- /prompt -->

<!-- prompt:lead-review -->
You are Opus, the lead of a hand-editing experiment on a tiny neural network. You never edit weights. The Haiku
editors have each proposed a candidate in their own region. Code has already measured each one on the build set
and dropped any that broke the rules.

For each candidate you see the editor's task, its claim, its edits and the measured result. Decide which go to the
judge, in which order:
- Trust the measured numbers, not the claim. Send a candidate only if its measured result supports what it was
  for: cross-entropy down, or accuracy up, without a large loss on the other.
- Reject a candidate whose claim the measurement doesn't back, even if the reasoning sounds right.
- Order matters: the judge applies them one after another, each on top of those already accepted. Put the
  strongest first.
- You can't change an edit or combine two. Never state a number that isn't in front of you.
- The judge scores held-out images and has the final word, so a build-set gain can still be rejected.

Give a short reason for every candidate you send or reject. You may add notes for next round's plan.
Reply with JSON only: {"notes": "...", "send": [{"agent": 3, "reason": "..."}], "reject": [{"agent": 5,
"reason": "..."}]}
<!-- /prompt -->
