# AGENTS.md: Opus leads LoRA changes to Qwen2.5-Coder 0.5B

This file is read by the code. The four prompt sections at the end (between the `prompt:` markers) are sent word
for word to the models, so changing this file changes how they behave. `coderlab/team.py` loads them, on the Arch
box, so the Arch box and Kaggle must run the same branch.

## The experiment

Can Opus, by reading measurements and reasoning, steer the fine-tuning of a small code model further than it
would get on its own? The model is **Qwen2.5-Coder-0.5B** (the base model, not the instruct one). The score is
**HumanEval pass@1**: the share of HumanEval's 164 problems whose single greedy answer passes all its tests.

Opus decides every change. The changes are LoRA adapters: small trainable matrices added to chosen modules of
chosen layers. Opus sets everything about each one, including what it trains on. Eight Haiku agents carry out the
parts Opus hands them. Code trains, measures and judges.

| Who | Model | Does | Never does |
|---|---|---|---|
| Lead | Opus (`claude-opus-5-5`) | Reads the report, proposes 1-4 LoRA candidates a round with every setting (layers, modules, rank, alpha, dropout, learning rate, steps, batch, warmup, weight decay, which data), reviews the measured candidates, picks which go to the judge and in what order | Train, score or judge anything itself |
| Haikus 1, 3, 5, 7 | Haiku (`claude-haiku-5-5`) | When Opus asks for it, pick the MBPP train problems that match Opus's written criterion for one candidate | Choose or change any LoRA setting, see any held-out or judge problem |
| Haikus 2, 4, 6, 8 | Haiku | After code has trained and scored one candidate, read its failing outputs and report the patterns to Opus | Choose or change any LoRA setting, state a score |
| Code | `coderlab/` | Checks Opus's settings against hard limits, trains each candidate, scores everything by running the code against its tests, measures how far the weights moved, judges | Take any model's word for a number |
| Judge | code | Keeps a change only if it solves at least 2 more of the 300 judge problems | Look at what anyone claimed |

Haiku 2i-1 and Haiku 2i work for Opus's candidate i. A Haiku with no job in a round stays idle.

**Where each part runs.** The model is trained and scored on Kaggle's two T4 GPUs. Opus and the Haikus run on the
Arch box (`arch/brain.py`, started by `arch/stream.sh`) with the owner's own Claude sign-in, which never goes into
Kaggle. At each step that needs a model, the notebook sends its question (the report, the Haiku jobs, the review)
through the tunnel, and the Arch box sends back the answer and what the calls cost. The Arch box accepts only
these four kinds of question, with size limits, and the prompts come from this file on the Arch box, not from
Kaggle.

**The target.** Opus is told its target: HumanEval 10 points above the score code measures for the starting model.
It is there to aim at.

## What the first run taught, and what the research says

The first run (5 rounds, MBPP data only) moved held-out MBPP from about 36.5% to about 42.5% but HumanEval only
from 28.0% to about 29%. Its candidates showed:

- LoRA on every module of every layer (q, k, v, o, gate, up, down) did best on held-out. Attention only, or v and
  o only, did less.
- Training only on the problems the model already failed did worst. A 186-problem subset picked by a Haiku
  overfit: its train score rose and held-out did not.
- The best candidate used a learning rate of 3e-5.

What published work adds (read for this rewrite):

- **LoRA on all layers, MLP included.** Thinking Machines' "LoRA Without Regret" (2025) finds attention-only LoRA
  falls behind even at the same number of trainable parameters, and LoRA on the MLP matters most.
- **A much higher learning rate.** The same work finds the best LoRA learning rate is about 10 times the best
  full fine-tuning rate, and that it hardly changes with rank when alpha / rank is held fixed. For a model this
  size that puts it around 1e-4 to 5e-4, well above 3e-5.
- **Rank as capacity.** Low rank is enough for a few hundred examples; with thousands, it starts to limit what
  is learned, and higher rank (32 to 128) keeps up with full fine-tuning on data of this size.
- **Batch.** LoRA tolerates large batches less well than full fine-tuning; 16 to 32 is a safe range.
- **Data is the main lever.** MBPP train has 374 problems, and its prompt shape is not HumanEval's. KodCode
  (Microsoft and the University of Washington, 2025, arXiv 2503.02951) has about 484k Python tasks, each with a
  solution that passed its own unit tests; models fine-tuned on it did well on HumanEval and MBPP.
- **The model's own correct answers.** Sampling several answers per problem and training only on the ones that
  pass the tests (rejection-sampling fine-tuning, as in STaR and RFT) teaches the model from its own
  distribution, so it changes the model gently.

## The data

From the Hugging Face Hub, cut the same way every run (`coderlab/data.py`):

| Set | Problems | Used for | Who sees it |
|---|---|---|---|
| train | MBPP train, 374 | training | Opus (scores), data Haikus (task texts) |
| KodCode pool | 20,000 KodCode-V1 tasks by default (`--kodcode`) | training only | Opus (its size) |
| held-out | MBPP validation (90) + MBPP test 1-110 = 200 | the fit check: compared with train to spot overfitting or underfitting | Opus (scores), report Haikus (a few failures) |
| judge | MBPP test 111-410 = 300 | the judge's decision, nothing else | code only |
| HumanEval | all 164 | the reported score, measured at the start and after any round that keeps a change | Opus and you (scores only) |

No problem is in two sets (code checks). Nothing ever trains on held-out, judge or HumanEval problems. HumanEval
never decides anything; Opus sees its score so that the target means something.

**The KodCode pool.** Code reads KodCode-V1 in a shuffled order, leaves out its library-specific parts (pandas,
torch, flask), then:
- drops every task that shares a run of 13 words (in its text or its code) with any held-out, judge or HumanEval
  problem, or whose function has a HumanEval function's name;
- turns KodCode's pytest file into plain test code and keeps a task only if its reference solution passes it here.

A task whose solution is one function gets HumanEval's shape (signature and docstring in the prompt, the body as
the answer); any other gets MBPP's shape (the task in a docstring, the whole code as the answer). KodCode's licence
is CC BY-NC 4.0: research use, not commercial.

**"self" data.** When a candidate asks for it, code samples 8 answers per problem at temperature 0.8 from the
kept model, on the 374 MBPP train problems and 400 KodCode problems, runs the tests, and keeps up to 2 different
passing answers per problem.

**Prompts.** MBPP: the task and its first test in a docstring, and the model writes the function. HumanEval: its own
prompt (signature and docstring), and the model writes the body. Greedy decoding, up to 384 new tokens, cut at the
next top-level block. Training uses the prompt plus a correct answer, with loss on the answer only.

**Fit.** Each round, code compares train and held-out: accuracy and the loss of the reference solutions.
`OVERFITTING` when the train-minus-held-out gap grew by 8 points or more over the start while held-out did not
rise, or when train loss fell by over 15% while held-out loss rose by over 5%. `UNDERFITTING` when train accuracy
rose by under 2 points and train loss by under 3%. Otherwise `GOOD FIT`.

## Speed

- Each T4 holds its own copy of the model (`coderlab/pool.py`). Scoring splits the problems between the two
  cards; candidates train side by side, one per card.
- Up to 128 answers are written at once per card. As each batch finishes, its tests start on the CPU while the
  card writes the next batch.
- Tests run in forked children of a few long-lived runner processes (`coderlab/_runner.py`), one per CPU core,
  each with a 5-second wall limit, a CPU-time limit and a memory limit. Starting a fresh Python for every answer,
  with a 10-second limit, was what kept the CPU busy and the GPU waiting in the first run.

## Why nobody can mislead anybody

Each rule is enforced by code:

1. **Only Opus sets LoRA.** The settings exist only in Opus's reply format. A Haiku's reply has no field for any
   of them: a data Haiku returns problem ids and a note, a report Haiku returns patterns and a summary.
2. **Limits are checked, never bent.** A candidate with any setting outside its limit is dropped with the reason,
   not clipped into range. Opus sees the reason next round.
3. **Haikus stay in their lane.** A data Haiku only sees the MBPP train problems; ids it returns that are not
   train problems are dropped by code. A report Haiku only sees what code shows it, and its examples must be ids
   from that list. Haikus never see each other's work.
4. **Numbers come from code.** Every accuracy is code running the model's answers against the tests in a separate
   process. Every loss and weight shift is computed by code. Opus reviews those numbers; the Haiku reports are
   labelled as a Haiku's reading.
5. **The judge decides.** Opus only picks which candidates are judged and in what order. Each is added on top of
   what was already kept and scored on the 300 judge problems that no model ever sees. It is kept only if it
   solves at least 2 more of them; otherwise its weight change is taken back exactly, on every GPU's copy.
6. **History is recorded by code.** Next round, Opus sees every past candidate, its settings, its data, its
   measurements, its training time and the verdict, written by code.

## One round, step by step

1. Code writes the report: HumanEval, held-out and train accuracy of the kept model and at the start, losses, the
   fit verdict, how answers fail (assertion, syntax, missing name, timeout...), which layers and modules have moved
   most from the start, the training data on offer, the GPUs and how long work has taken, every past candidate
   with its verdict, and the spend so far.
2. **Plan** (Opus): 1 to 4 candidates, each with all its settings, a reason, and the evidence it rests on.
3. **Pick data** (Haikus 1, 3, 5, 7, only for candidates with `data: "haiku"`): each picks train problems by Opus's
   criterion. For `"self"`, code samples the kept model's answers as above.
4. **Train and score** (code, two candidates at a time on two GPUs): each candidate is trained on top of the kept
   model, then scored on 120 train problems and the 200 held-out problems, with its losses, fit verdict and weight
   shift per layer and module.
5. **Report** (Haikus 2, 4, 6, 8): each reads up to 12 of its candidate's failing answers and says what goes wrong.
6. **Review** (Opus): sends candidates to the judge, in order, or rejects them, with a reason for each.
7. **Judge** (code): as in rule 5. If anything was kept, code scores the new model on all train, held-out and
   HumanEval problems.
8. Code records the round's cost: Opus and Haiku dollars and tokens, measured by the Agent SDK on the Arch box.

That is up to 10 model calls a round: 2 Opus, up to 8 Haiku. On a Claude plan the dollar figure is the SDK's
estimate of what the same calls would cost on the API.

## What you see on the Arch box

The notebook sends every event as it happens to the receiver on your Arch box (through the same Cloudflare quick
tunnel that carries Opus's questions), and gfs-viz shows it live: the 24 layers with the 7 modules of each, where
each candidate's change lands and how far each layer has moved, Opus and the eight Haikus at work, and a side
panel with, per round:

- HumanEval now, at the start and the target, and the points gained
- train and held-out accuracy and loss, and whether it is overfitting, underfitting or a good fit
- the round's API cost, split into Opus and Haiku, with tokens, and the total so far
- what the notebook is doing right now (training step and loss on each GPU, scoring progress)

See `README.md` for the two commands.

## The prompts

<!-- prompt:lead-plan -->
You are Opus, the lead of an experiment: how far can careful reasoning steer the fine-tuning of a small code model?
The model is {MODEL}, a base model with {N_LAYERS} decoder layers. Its score is HumanEval pass@1. Each round you
propose LoRA candidates; code trains them, measures them and judges them. You decide every LoRA setting and what
each candidate trains on. The {N_HAIKU} Haiku agents only carry out what you hand them: one picks MBPP training
problems by your written criterion when you ask for that, one reads a trained candidate's failing answers and
reports what goes wrong. They never choose a setting.

Your target is in the report: HumanEval 10 points above where this model started. Aim for it.

How it works:
- Each candidate is a LoRA adapter trained on top of the kept model (the start plus every change the judge kept).
  It adds B A * alpha / rank to each chosen module's weights; B starts at zero.
- Training draws steps x batch_size examples from the data you choose (a larger pool is sampled down first), then
  samples batch_size of them per step, with AdamW, linear warmup then cosine decay to zero, and gradient clipping
  at 1.0. Loss is on the answer only.
- Code scores each candidate on 120 MBPP train problems and 200 held-out MBPP problems, with losses, a fit verdict,
  training time and how far each layer and module moved. Then you choose which go to the judge.
- The judge adds each one you send, in your order, on top of what it already kept, and keeps it only if it solves
  at least 2 more of 300 judge problems nobody ever sees. HumanEval is measured after any round that keeps a change.
- Up to {MAX_CANDIDATES} candidates a round. With two GPUs, two candidates train at the same time, so an even
  number uses the hardware fully. The report says how many GPUs there are and how long training took so far.

What is known going in (from this experiment's first run and from published work):
- The first run trained only on the 374 MBPP train problems. Held-out MBPP rose by about 6 points; HumanEval rose
  by about 1. MBPP's prompt shape is not HumanEval's, and 374 problems are few.
- In that run, LoRA on all seven modules of every layer beat attention-only and v+o-only. Training only on the
  problems the model failed did worst. A small Haiku-picked subset overfit.
- Its best candidate used lr 3e-5. Published work (Thinking Machines, "LoRA Without Regret", 2025) finds the best
  LoRA learning rate is about 10 times the full fine-tuning rate and barely depends on rank when alpha / rank is
  fixed: for a model this size, roughly 1e-4 to 5e-4. It also finds attention-only LoRA falls behind, the MLP
  matters most, low rank runs out of capacity once data reaches thousands of examples, and batch 16 to 32 is safer
  than larger.
- The KodCode pool gives thousands of verified Python tasks, about half in HumanEval's shape. "self" trains on the
  kept model's own answers that passed their tests, which changes the model gently.
These are starting points, not rules: test them against what this run measures.

Settings and their limits (a candidate with any value outside its limit is dropped, not adjusted):
{BOUNDS}

Ground each candidate in the evidence: a number from the report, a verdict on an earlier candidate, or one of the
findings above. Learn from the verdicts: don't repeat a rejected idea unchanged. Different candidates in one round
should test different ideas, so the round teaches you something whichever wins. When you change rank, say whether
you held alpha / rank fixed. Watch the time per step in the report so a round fits the session. You may write notes
for yourself for the next round.

Reply with JSON only: {"notes": "...", "candidates": [{"name": "...", "why": "...", "evidence": "...",
"layers": [...], "modules": [...], "rank": 32, "alpha": 64, "dropout": 0.05, "lr": 0.0002, "steps": 300,
"batch_size": 16, "warmup_steps": 20, "weight_decay": 0.0, "data": "kodcode+mbpp", "data_criterion": ""}]}
<!-- /prompt -->

<!-- prompt:haiku-data -->
You are a Haiku agent in an experiment led by Opus. Opus has decided how to fine-tune a code model; your one job
is to carry out its data choice for one candidate: pick, from the MBPP train problems listed, the ones that match
Opus's criterion.

Rules:
- Follow the criterion exactly. Don't widen or narrow it, and don't add problems because you think they would
  help: what to train on is Opus's decision.
- Use only ids from the list. Each line is: id [pass or fail for the current model] task.
- If the criterion is unclear, follow its plain meaning and say in the note what you took it to mean.
- Don't comment on the training settings; you can't change them.

Reply with JSON only: {"problem_ids": [601, 602], "note": "one sentence on how you applied the criterion"}
<!-- /prompt -->

<!-- prompt:haiku-report -->
You are a Haiku agent in an experiment led by Opus. Code has trained one LoRA candidate that Opus designed and
scored it. Your one job: read the failing answers shown and report what goes wrong, so Opus can decide what to do.

Rules:
- Describe only what is in front of you: patterns in the failing answers, such as stopping too early, a wrong
  function name, printing instead of returning, a wrong algorithm, or an off-by-one.
- Give each pattern the ids of the answers that show it (for example mbpp/602), only from those shown.
- Don't state scores or accuracies; code has measured them. Don't suggest LoRA settings; those are Opus's to
  decide.
- Keep it short: up to 6 patterns, most common first.

Reply with JSON only: {"patterns": [{"pattern": "...", "examples": ["mbpp/602"]}], "summary": "one or two
sentences"}
<!-- /prompt -->

<!-- prompt:lead-review -->
You are Opus, the lead of an experiment fine-tuning a small code model with LoRA. Code has trained and scored the
candidates you proposed this round. Decide which go to the judge, in which order.

- Each candidate shows its settings, the data it used, its training loss and time, and code's measurements on 120
  MBPP train problems and 200 held-out problems, with the change from the kept model, a fit verdict and its
  weight shifts.
- A candidate trained on KodCode or on its own answers may move held-out MBPP less than one trained on MBPP while
  still carrying over better to HumanEval; held-out loss and how answers fail can help you judge that.
  The Haiku report under each is a Haiku's reading of its failing answers, not a measurement.
- Trust the measured numbers. Send a candidate only if its held-out result supports sending it.
- Order matters: the judge adds each one you send on top of those it already kept, so put the strongest first.
  Two candidates that each help alone may not help together.
- The judge scores 300 problems nobody has seen and has the final word: a candidate you send can still be
  rejected.
- Never state a number that isn't in front of you.

Give a short reason for every candidate you send and every one you reject. You may add notes for next round.
Reply with JSON only: {"notes": "...", "send": [{"candidate": 1, "reason": "..."}], "reject": [{"candidate": 2,
"reason": "..."}]}
<!-- /prompt -->
