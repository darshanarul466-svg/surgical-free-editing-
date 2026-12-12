"""The calls: Opus plans and reviews, Haiku agents carry out. Every call goes through the Claude Agent SDK with no
tools at all (no shell, no files, no web) and a JSON schema for its reply, so each reply holds only the fields
its role may fill. The prompts are read from AGENTS.md, between the "prompt:" markers.

Credentials come only from the environment: CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`, runs on a Claude
plan) or ANTHROPIC_API_KEY (billed per call). Each call's cost and tokens are recorded in a Ledger.
"""
import json
import os
import re

from . import spec

LEAD_MODEL = "claude-opus-5-5"
HAIKU_MODEL = "claude-haiku-5-5"
N_HAIKU = 8

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ("lead-plan", "haiku-data", "haiku-report", "lead-review")

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "candidates": {"type": "array", "items": spec.CANDIDATE_SCHEMA},
    },
    "required": ["notes", "candidates"],
    "additionalProperties": False,
}

DATA_SCHEMA = {
    "type": "object",
    "properties": {"problem_ids": {"type": "array", "items": {"type": "integer"}}, "note": {"type": "string"}},
    "required": ["problem_ids", "note"],
    "additionalProperties": False,
}

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "patterns": {"type": "array", "items": {
            "type": "object",
            "properties": {"pattern": {"type": "string"},
                           "examples": {"type": "array", "items": {"type": "string"}}},
            "required": ["pattern", "examples"], "additionalProperties": False}},
        "summary": {"type": "string"},
    },
    "required": ["patterns", "summary"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "send": {"type": "array", "items": {
            "type": "object", "properties": {"candidate": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["candidate", "reason"], "additionalProperties": False}},
        "reject": {"type": "array", "items": {
            "type": "object", "properties": {"candidate": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["candidate", "reason"], "additionalProperties": False}},
    },
    "required": ["notes", "send", "reject"],
    "additionalProperties": False,
}


def load_prompts(fill, path=os.path.join(HERE, "AGENTS.md")):
    text = open(path, encoding="utf-8").read()
    found = dict(re.findall(r"<!-- prompt:([a-z-]+) -->\n(.*?)<!-- /prompt -->", text, re.S))
    missing = set(PROMPTS) - found.keys()
    if missing:
        raise SystemExit(f"AGENTS.md is missing the prompt sections: {', '.join(sorted(missing))}")
    out = {}
    for name in PROMPTS:
        body = found[name]
        for k, v in fill.items():
            body = body.replace("{" + k + "}", str(v))
        out[name] = body.strip()
    return out


def check_credentials():
    token, key = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"), os.environ.get("ANTHROPIC_API_KEY")
    if token and key:
        raise SystemExit("Both CLAUDE_CODE_OAUTH_TOKEN and ANTHROPIC_API_KEY are set; keep one. The API key would be "
                         "billed per call.")
    if token or key:
        return "Claude plan token" if token else "API key"
    if os.path.exists(os.path.expanduser("~/.claude/.credentials.json")):
        return "Claude Code sign-in"
    raise SystemExit("No Claude sign-in on this machine. Put CLAUDE_CODE_OAUTH_TOKEN=... (from `claude setup-token`) "
                     "in the repo's .env, or sign in with `claude` once.")


class Ledger:
    """Cost and tokens per round and per role. On a Claude plan the SDK's dollar figure is its estimate of what
    the same calls would cost on the API, not a bill."""

    ROLES = ("opus", "haiku")

    def __init__(self):
        self.rounds = {}

    def add(self, rnd, role, usd, usage):
        r = self.rounds.setdefault(rnd, {x: {"usd": 0.0, "in": 0, "out": 0, "cache_read": 0, "cache_write": 0,
                                             "calls": 0} for x in self.ROLES})[role]
        r["usd"] += float(usd or 0.0)
        r["calls"] += 1
        u = usage or {}
        r["in"] += int(u.get("input_tokens") or 0)
        r["out"] += int(u.get("output_tokens") or 0)
        r["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
        r["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)

    def round(self, rnd):
        r = self.rounds.get(rnd) or {x: {"usd": 0.0, "in": 0, "out": 0, "cache_read": 0, "cache_write": 0,
                                         "calls": 0} for x in self.ROLES}
        return {"round_usd": round(sum(v["usd"] for v in r.values()), 4),
                **{f"{role}_{k}": (round(v, 4) if k == "usd" else v) for role, d in r.items() for k, v in d.items()},
                "total_usd": round(self.total(), 4)}

    def total(self):
        return sum(v["usd"] for r in self.rounds.values() for v in r.values())


async def ask(model, system, prompt, schema, effort, sem):
    """One SDK request with no tools and a JSON-schema reply. Returns (dict or None, usd, usage, error)."""
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=model, system_prompt=system, tools=[], mcp_servers={}, strict_mcp_config=True, setting_sources=[],
        max_turns=3, thinking={"type": "adaptive"}, effort=effort,
        output_format={"type": "json_schema", "schema": schema},
    )
    async with sem:
        result = None
        try:
            async for msg in query(prompt=prompt, options=options):
                if isinstance(msg, ResultMessage):
                    result = msg
        except Exception as e:  # a failed call costs one role one round, not the run
            return None, 0.0, {}, f"{type(e).__name__}: {str(e)[:200]}"
    if result is None:
        return None, 0.0, {}, "no result came back"
    usd, usage = float(result.total_cost_usd or 0.0), dict(result.usage or {})
    out = result.structured_output
    if result.is_error or out is None:
        why = str(result.stop_reason or result.subtype)
        if result.errors:
            why += ": " + "; ".join(str(e) for e in result.errors)[:200]
        return None, usd, usage, why
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except json.JSONDecodeError:
            return None, usd, usage, "reply was not valid JSON"
    return out, usd, usage, None


class Team:
    def __init__(self, fill, ledger, lead_effort="high", haiku_effort="low", parallel=4,
                 lead_model=LEAD_MODEL, haiku_model=HAIKU_MODEL):
        self.prompts = load_prompts(fill)
        self.ledger = ledger
        self.lead_effort, self.haiku_effort, self.parallel = lead_effort, haiku_effort, parallel
        self.lead_model, self.haiku_model = lead_model, haiku_model
        self.notes = ""

    async def _call(self, rnd, role, prompt_name, prompt, schema, sem):
        model, effort = (self.lead_model, self.lead_effort) if role == "opus" else (self.haiku_model,
                                                                                     self.haiku_effort)
        out, usd, usage, err = await ask(model, self.prompts[prompt_name], prompt, schema, effort, sem)
        self.ledger.add(rnd, role, usd, usage)
        return out, err

    def run(self, coro_fn, *args):
        import anyio
        return anyio.run(coro_fn, *args)

    # each of these is called with anyio.run by the experiment, one stage at a time, so the stream and the
    # viewer can show every stage as it happens
    async def plan(self, rnd, report):
        import anyio
        sem = anyio.Semaphore(1)
        prompt = report + (f"\n\nYour notes so far: {self.notes}" if self.notes else "") + \
            f"\n\nPropose 1 to {spec.MAX_CANDIDATES} LoRA candidates for round {rnd}."
        out, err = await self._call(rnd, "opus", "lead-plan", prompt, PLAN_SCHEMA, sem)
        if out is not None:
            self.notes = str(out.get("notes", ""))[:1500]
        return out, err

    async def haikus(self, rnd, jobs):
        """jobs: list of (haiku number, "haiku-data" or "haiku-report", prompt). Runs them side by side."""
        import anyio
        sem = anyio.Semaphore(self.parallel)
        results = {}

        async def one(n, kind, prompt):
            schema = DATA_SCHEMA if kind == "haiku-data" else REPORT_SCHEMA
            results[n] = await self._call(rnd, "haiku", kind, f"You are Haiku {n}.\n\n{prompt}", schema, sem)

        async with anyio.create_task_group() as tg:
            for n, kind, prompt in jobs:
                tg.start_soon(one, n, kind, prompt)
        return results

    async def review(self, rnd, text):
        import anyio
        out, err = await self._call(rnd, "opus", "lead-review", text, REVIEW_SCHEMA, anyio.Semaphore(1))
        if out is not None and out.get("notes"):
            self.notes = (self.notes + " | review: " + str(out["notes"]))[-2000:]
        return out, err
