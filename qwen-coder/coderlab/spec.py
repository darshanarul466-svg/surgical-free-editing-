"""A LoRA candidate: every field is Opus's choice. Code checks each one against hard bounds and drops a
candidate that breaks one; it never changes a value to make it fit. No Haiku reply has a field for any of these.
"""
N_LAYERS = 24  # Qwen2.5-Coder-0.5B has 24 decoder layers
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DATA_CHOICES = ("all", "failed", "haiku", "kodcode", "kodcode+mbpp", "self")
MAX_CANDIDATES = 4

BOUNDS = {
    "rank": (1, 128),
    "alpha": (1.0, 512.0),
    "dropout": (0.0, 0.3),
    "lr": (1e-6, 2e-3),
    "steps": (10, 3000),
    "batch_size": (1, 64),
    "warmup_steps": (0, 300),
    "weight_decay": (0.0, 0.1),
}
INTS = {"rank", "steps", "batch_size", "warmup_steps"}

CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "why": {"type": "string"},
        "evidence": {"type": "string"},
        "layers": {"type": "array", "items": {"type": "integer"}},
        "modules": {"type": "array", "items": {"type": "string", "enum": list(MODULES)}},
        "rank": {"type": "integer"},
        "alpha": {"type": "number"},
        "dropout": {"type": "number"},
        "lr": {"type": "number"},
        "steps": {"type": "integer"},
        "batch_size": {"type": "integer"},
        "warmup_steps": {"type": "integer"},
        "weight_decay": {"type": "number"},
        "data": {"type": "string", "enum": list(DATA_CHOICES)},
        "data_criterion": {"type": "string"},
    },
    "required": ["name", "why", "evidence", "layers", "modules", "rank", "alpha", "dropout", "lr", "steps",
                 "batch_size", "warmup_steps", "weight_decay", "data", "data_criterion"],
    "additionalProperties": False,
}


def bounds_text():
    lines = [f"- layers: a list of decoder layers, each 0-{N_LAYERS - 1}",
             f"- modules: any of {', '.join(MODULES)}"]
    for k, (lo, hi) in BOUNDS.items():
        lines.append(f"- {k}: {lo} to {hi}")
    lines.append("- data: one of\n"
                 "  - \"all\": all 374 MBPP train problems\n"
                 "  - \"failed\": the MBPP train problems the kept model fails now\n"
                 "  - \"haiku\": MBPP train problems a Haiku picks by your data_criterion\n"
                 "  - \"kodcode\": the KodCode pool (verified Python tasks, checked against every scored problem; "
                 "the report gives its size)\n"
                 "  - \"kodcode+mbpp\": the KodCode pool and the 374 MBPP train problems together\n"
                 "  - \"self\": the kept model's own answers that passed their tests, sampled this round on the MBPP "
                 "train problems and a slice of the KodCode pool")
    lines.append("- a candidate trains on steps x batch_size examples drawn from its data; a pool larger than that "
                 "is sampled down first")
    return "\n".join(lines)


def check(c):
    """Returns (clean candidate, None) or (None, why it was dropped). Out-of-bound values are not clipped."""
    if not isinstance(c, dict):
        return None, "not an object"
    out = {"name": str(c.get("name", ""))[:60] or "unnamed", "why": str(c.get("why", ""))[:400],
           "evidence": str(c.get("evidence", ""))[:300], "data_criterion": str(c.get("data_criterion", ""))[:400]}
    layers = c.get("layers")
    if not isinstance(layers, list) or not layers:
        return None, "layers must be a non-empty list"
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < N_LAYERS for x in layers):
        return None, f"layers must each be 0-{N_LAYERS - 1}"
    out["layers"] = sorted(set(layers))
    mods = c.get("modules")
    if not isinstance(mods, list) or not mods or any(m not in MODULES for m in mods):
        return None, f"modules must be a non-empty list of {', '.join(MODULES)}"
    out["modules"] = [m for m in MODULES if m in mods]
    for k, (lo, hi) in BOUNDS.items():
        v = c.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"{k} must be a number"
        if k in INTS and int(v) != v:
            return None, f"{k} must be a whole number"
        if not lo <= v <= hi:
            return None, f"{k} = {v} is outside {lo} to {hi}"
        out[k] = int(v) if k in INTS else float(v)
    if c.get("data") not in DATA_CHOICES:
        return None, f"data must be one of {', '.join(DATA_CHOICES)}"
    out["data"] = c["data"]
    if out["data"] == "haiku" and len(out["data_criterion"].strip()) < 5:
        return None, "data is \"haiku\" but data_criterion says nothing for the Haiku to pick by"
    return out, None


def summary(c):
    return (f"layers {compact(c['layers'])}, {'+'.join(m.replace('_proj', '') for m in c['modules'])}, "
            f"rank {c['rank']}, alpha {c['alpha']:g}, dropout {c['dropout']:g}, lr {c['lr']:.1e}, "
            f"{c['steps']} steps x batch {c['batch_size']}, warmup {c['warmup_steps']}, wd {c['weight_decay']:g}, "
            f"data {c['data']}")


def compact(nums):
    """[0,1,2,5,7,8] -> '0-2,5,7-8'"""
    out, i = [], 0
    nums = sorted(nums)
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)
