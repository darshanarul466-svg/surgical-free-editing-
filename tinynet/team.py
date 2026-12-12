"""The team: Opus leads, eight Haiku agents edit the weights, measured scores decide.

Opus never edits a weight. Each round:
  1. plan    - Opus reads the report and gives each Haiku editor a region (one layer, a neuron range) and a task.
               Editors given the same group label build one change together (say a circuit across layers).
  2. edit    - each Haiku editor, on its own, proposes one candidate that only touches its region.
               Code drops any edit outside the region before anyone sees it.
  3. measure - code applies each candidate to a copy and measures it on the build set, and each group together.
  4. review  - Opus sees every candidate with its measured result and picks which go to the judge, in order.
               It can send several editors as one entry, judged together.
  5. judge   - code scores each picked entry on held-out data (images or games) and keeps it only if it helps.
Editors never see each other's output; everything passes through Opus and through measurements made by code.

The prompts live in AGENTS.md (between the "prompt:" markers), so the file you read is the file the models get.
Calls go through the Claude Agent SDK, which can run on your Claude plan. Credentials come only from the
environment: CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`) or ANTHROPIC_API_KEY.
"""
import json
import os
import re

from .edits import EditError, apply_candidate

LEAD_MODEL = "claude-opus-5-5"
EDITOR_MODEL = "claude-haiku-5-5"
N_EDITORS = 8
MAX_EDITS = 4

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "agent": {"type": "integer"},
                    "layer": {"type": "integer"},
                    "first_neuron": {"type": "integer"},
                    "last_neuron": {"type": "integer"},
                    "task": {"type": "string"},
                    "evidence": {"type": "string"},
                    "group": {"type": "string"},
                },
                "required": ["agent", "layer", "first_neuron", "last_neuron", "task", "evidence", "group"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["notes", "assignments"],
    "additionalProperties": False,
}

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "claim": {"type": "string"},
        "edits_json": {"type": "string"},
    },
    "required": ["claim", "edits_json"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "send": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"agents": {"type": "array", "items": {"type": "integer"}},
                               "reason": {"type": "string"}},
                "required": ["agents", "reason"],
                "additionalProperties": False,
            },
        },
        "reject": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"agent": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["agent", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["notes", "send", "reject"],
    "additionalProperties": False,
}


def load_prompts(task, path=os.path.join(HERE, "AGENTS.md")):
    """Read the three prompts from AGENTS.md: <!-- prompt:NAME --> ... <!-- /prompt -->, filled in for the task."""
    text = open(path, encoding="utf-8").read()
    found = dict(re.findall(r"<!-- prompt:([a-z-]+) -->\n(.*?)<!-- /prompt -->", text, re.S))
    missing = {"lead-plan", "editor", "lead-review"} - found.keys()
    if missing:
        raise SystemExit(f"AGENTS.md is missing the prompt sections: {', '.join(sorted(missing))}")
    fill = {"{OPS}": task.ops, "{MAX_EDITS}": str(MAX_EDITS), "{N_EDITORS}": str(N_EDITORS),
            "{TASK}": task.prompt_task, "{CLAIM_EXAMPLE}": task.claim_example, "{EDIT_EXAMPLE}": task.edit_example}
    out = {}
    for name, body in found.items():
        for k, v in fill.items():
            body = body.replace(k, v)
        out[name] = body.strip()
    return out


# ---------------------------------------------------------------- regions

def region_ok(a, SIZES):
    """An assignment's region: layer 1-3 and a neuron range inside that layer. Returns an error string or None."""
    L, lo, hi = a.get("layer"), a.get("first_neuron"), a.get("last_neuron")
    if L not in (1, 2, 3):
        return "layer must be 1, 2 or 3"
    if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi < SIZES[L]):
        return f"neuron range must be inside 0-{SIZES[L] - 1}"
    return None


def check_assignments(raw, sizes):
    """Keep valid, non-overlapping assignments for agents 1..N. Returns (kept by agent, problems)."""
    kept, problems, taken = {}, [], []
    for a in raw[:N_EDITORS * 2]:
        ag = a.get("agent")
        if not isinstance(ag, int) or not 1 <= ag <= N_EDITORS or ag in kept:
            problems.append(f"assignment for agent {ag!r} ignored (needs a new agent number 1-{N_EDITORS})")
            continue
        err = region_ok(a, sizes)
        if err:
            problems.append(f"agent {ag}: {err}")
            continue
        span = (a["layer"], a["first_neuron"], a["last_neuron"])
        if any(L == span[0] and not (span[2] < lo or span[1] > hi) for L, lo, hi in taken):
            problems.append(f"agent {ag}: region overlaps another agent's this round")
            continue
        taken.append(span)
        kept[ag] = {k: a[k] for k in ("layer", "first_neuron", "last_neuron")} | {
            "task": str(a.get("task", ""))[:300], "evidence": str(a.get("evidence", ""))[:300],
            "group": str(a.get("group", "") or "").strip()[:40]}
    return kept, problems


def in_region(e, a):
    """None if the edit stays in the region, else why not. An edit may change the incoming weights of neurons in
    the region, or (with "wire") an outgoing weight from a region neuron to the next layer."""
    op, L = e.get("op"), e.get("layer")
    lo, hi = a["first_neuron"], a["last_neuron"]
    inside = lambda n: isinstance(n, int) and lo <= n <= hi
    if op == "prototype":
        L, ns = 3, [e.get("class")]
    elif op == "wire":
        if L == a["layer"] + 1 and inside(e.get("from_neuron")):
            return None  # an outgoing weight of a region neuron
        ns = [e.get("to_neuron")]
    elif op == "perturb":
        ns = e.get("neurons")  # must be listed; a whole-layer perturb is outside any region
    else:
        ns = [e.get("neuron")]
    if L != a["layer"]:
        return f"{op} changes layer {L}, outside its region (layer {a['layer']})"
    if not isinstance(ns, list) or not ns:
        return f"{op} must list the neurons it changes"
    for n in ns:
        if not inside(n):
            return f"{op} touches neuron {n!r}, outside its region ({lo}-{hi})"
    return None


def outside_region(edits, a):
    """Error string if the candidate is the wrong size or any edit reaches outside the region, else None."""
    if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_EDITS:
        return f"needs 1 to {MAX_EDITS} edits"
    for e in edits:
        if not isinstance(e, dict):
            return "each edit must be an object"
        bad = in_region(e, a)
        if bad:
            return bad
    return None


def region_text(a):
    """Plain region text (tasks have their own, which name the outputs)."""
    return f"layer {a['layer']} neurons {a['first_neuron']}-{a['last_neuron']}"


# ---------------------------------------------------------------- the calls

def check_credentials():
    """The team only uses credentials from environment variables."""
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    key = os.environ.get("ANTHROPIC_API_KEY")
    if token and key:
        raise SystemExit("Both CLAUDE_CODE_OAUTH_TOKEN and ANTHROPIC_API_KEY are set. The API key would be used and "
                         "billed per call. Unset ANTHROPIC_API_KEY to run on your Claude plan, or unset the token "
                         "to pay per call with the key.")
    if not token and not key:
        raise SystemExit("No credentials in the environment. To run on your Claude plan: run `claude setup-token`, "
                         "then `export CLAUDE_CODE_OAUTH_TOKEN=<the token it prints>`. "
                         "To pay per call instead: `export ANTHROPIC_API_KEY=...`.")
    return "Claude plan token" if token else "API key"


async def ask(model, system, prompt, schema, effort, sem):
    """One Agent SDK request with no tools and structured output. Returns (dict or None, cost, error)."""
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=model,
        system_prompt=system,
        tools=[],                       # no built-in tools: no shell, no file access
        mcp_servers={}, strict_mcp_config=True,
        setting_sources=[],             # ignore ~/.claude settings and any CLAUDE.md on the machine
        max_turns=3,
        thinking={"type": "adaptive"},
        effort=effort,
        output_format={"type": "json_schema", "schema": schema},
    )
    async with sem:
        result = None
        try:
            async for msg in query(prompt=prompt, options=options):
                if isinstance(msg, ResultMessage):
                    result = msg
        except Exception as e:  # a crashed or refused call costs one agent one round, not the run
            return None, 0.0, f"{type(e).__name__}: {str(e)[:200]}"
    if result is None:
        return None, 0.0, "no result came back"
    cost = float(result.total_cost_usd or 0.0)
    out = result.structured_output
    if result.is_error or out is None:
        why = result.stop_reason or result.subtype
        if result.errors:
            why += ": " + "; ".join(str(e) for e in result.errors)[:200]
        return None, cost, why
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except json.JSONDecodeError:
            return None, cost, "reply was not valid JSON"
    return out, cost, None


class Team:
    name = "team"

    def __init__(self, task, lead_effort="medium", editor_effort="low", parallel=4, dry_run=False,
                 lead_model=LEAD_MODEL, editor_model=EDITOR_MODEL):
        self.task = task
        self.prompts = load_prompts(task)
        self.lead_effort, self.editor_effort = lead_effort, editor_effort
        self.parallel = parallel
        self.dry_run = dry_run
        self.lead_model, self.editor_model = lead_model, editor_model
        self.notes = ""

    # prompts -----------------------------------------------------------
    def plan_prompt(self, net, history):
        text = self.task.report(net, history)
        if self.notes:
            text += f"\n\nYour notes from last round: {self.notes}"
        text += f"\n\nAssign regions and tasks to editors 1-{N_EDITORS} for this round."
        return text

    def editor_prompt(self, ag, a, picture):
        # editors get the network's picture, not other agents' history
        return (f"{picture}\n\nYou are editor {ag}. Your region: {self.task.region_text(a)}.\n"
                f"Your task from the lead: {a['task']}\nThe lead's evidence: {a['evidence']}\n"
                f"Propose one candidate of 1 to {MAX_EDITS} edits inside your region.")

    def review_prompt(self, assignments, cands, base, groups=None):
        T = self.task
        lines = [f"Current network on the build set: {T.describe(base)}.",
                 "Candidates (the 'measured' numbers were computed by code on the build set, not reported by the "
                 "editor):"]
        for ag in sorted(assignments):
            a, c = assignments[ag], cands.get(ag)
            grp = f" Group: {a['group']}." if a.get("group") else ""
            head = f"\nEditor {ag}, {T.region_text(a)}.{grp} Task: {a['task']}"
            if c is None:
                lines.append(head + "\n  no candidate (the editor's call failed)")
            elif c.get("problem"):
                lines.append(head + f"\n  claim: {c['claim']}\n  dropped by code: {c['problem']}")
            else:
                m = c["measured"]
                lines.append(head + f"\n  claim: {c['claim']}\n  edits: {json.dumps(c['edits'])[:600]}\n"
                             f"  measured on build: {T.describe(m, base)}")
        for label, g in (groups or {}).items():
            who = ", ".join(str(x) for x in g["agents"])
            if g.get("problem"):
                lines.append(f"\nGroup {label} (editors {who}) applied together: {g['problem']}")
            else:
                lines.append(f"\nGroup {label} (editors {who}) applied together, measured on build: "
                             f"{T.describe(g['measured'], base)}")
        lines.append("\nPick which candidates go to the judge, in order, and reject the rest.")
        return "\n".join(lines)

    # the round ------------------------------------------------------------
    def run_round(self, net, history, on_assign=None):
        """Returns (assignments, candidates by agent, review, cost, problems). Candidates hold 'net' when valid."""
        import anyio

        if self.dry_run:
            print("----- lead plan: system -----\n" + self.prompts["lead-plan"])
            print("----- lead plan: user -----\n" + self.plan_prompt(net, history))
            print("----- editor: system -----\n" + self.prompts["editor"])
            print("----- lead review: system -----\n" + self.prompts["lead-review"])
            raise SystemExit("dry run: printed the prompts, no call made")

        check_credentials()
        return anyio.run(self._round, net, history, on_assign)

    async def _round(self, net, history, on_assign):
        import anyio

        sem = anyio.Semaphore(self.parallel)
        cost, problems = 0.0, []

        plan, c, err = await ask(self.lead_model, self.prompts["lead-plan"], self.plan_prompt(net, history),
                                 PLAN_SCHEMA, self.lead_effort, sem)
        cost += c
        if plan is None:
            return {}, {}, None, cost, [f"lead plan failed: {err}"]
        self.notes = str(plan.get("notes", ""))[:1500]
        assignments, probs = check_assignments(plan.get("assignments") or [], net.sizes)
        problems += probs
        if on_assign:
            for ag, a in sorted(assignments.items()):
                on_assign(ag, a)

        T = self.task
        base = T.measure(net, "build")
        picture = T.report(net, [])
        cands = {}

        async def one(ag, a):
            nonlocal cost
            out, c, err = await ask(self.editor_model, self.prompts["editor"],
                                    self.editor_prompt(ag, a, picture), EDIT_SCHEMA, self.editor_effort, sem)
            cost += c
            if out is None:
                problems.append(f"editor {ag}: {err}")
                return
            claim = str(out.get("claim", ""))[:300]
            try:
                edits = json.loads(out.get("edits_json", ""))
            except json.JSONDecodeError:
                cands[ag] = {"claim": claim, "edits": None, "problem": "edits_json was not valid JSON"}
                return
            bad = outside_region(edits, a)
            if bad:
                cands[ag] = {"claim": claim, "edits": edits, "problem": bad}
                return
            try:
                new = apply_candidate(net, edits, T.build_data)
            except EditError as e:
                cands[ag] = {"claim": claim, "edits": edits, "problem": f"malformed: {e}"}
                return
            cands[ag] = {"claim": claim, "edits": edits, "net": new, "measured": T.measure(new, "build")}

        async with anyio.create_task_group() as tg:
            for ag, a in sorted(assignments.items()):
                tg.start_soon(one, ag, a)

        valid = [ag for ag, c in cands.items() if c.get("net") is not None]
        groups = {}
        for ag in sorted(valid):
            label = assignments[ag].get("group")
            if label:
                groups.setdefault(label, {"agents": []})["agents"].append(ag)
        for label in list(groups):
            g = groups[label]
            if len(g["agents"]) < 2:
                del groups[label]
                continue
            try:
                combo = net
                for ag in g["agents"]:
                    combo = apply_candidate(combo, cands[ag]["edits"], T.build_data)
                g["measured"] = T.measure(combo, "build")
            except EditError as e:
                g["problem"] = f"does not apply together: {e}"
        review = {"notes": "", "send": [], "reject": [], "groups": groups}
        if valid:
            out, c, err = await ask(self.lead_model, self.prompts["lead-review"],
                                    self.review_prompt(assignments, cands, base, groups), REVIEW_SCHEMA,
                                    self.lead_effort, sem)
            cost += c
            if out is None:
                problems.append(f"lead review failed, nothing sent to the judge: {err}")
            else:
                seen = set()
                for s in out.get("send") or []:
                    ags = s.get("agents")
                    if not isinstance(ags, list):
                        continue
                    ags = [ag for ag in dict.fromkeys(ags) if ag in valid and ag not in seen]
                    if ags:
                        seen.update(ags)
                        review["send"].append({"agents": ags, "reason": str(s.get("reason", ""))[:300]})
                for s in out.get("reject") or []:
                    ag = s.get("agent")
                    if ag in cands and ag not in seen:
                        seen.add(ag)
                        review["reject"].append({"agent": ag, "reason": str(s.get("reason", ""))[:300]})
                for ag in valid:  # anything the lead skipped counts as rejected
                    if ag not in seen:
                        review["reject"].append({"agent": ag, "reason": "not picked by the lead"})
                note = str(out.get("notes", ""))[:800]
                review["notes"] = note
                if note:
                    self.notes = (self.notes + " | review: " + note)[:2000]
        return assignments, cands, review, cost, problems
