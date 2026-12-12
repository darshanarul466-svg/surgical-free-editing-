"""The edit operations every editor uses (the Haiku editors, the scripted rules and random search).

An edit is a JSON object with an "op" and its fields. A candidate is a short list of edits that the judge
accepts or rejects as a whole. No gradients anywhere: each op is a direct, readable change to weights.

Neuron layers: 0 = inputs, 1 and 2 = hidden ReLU layers, 3 = outputs. Sizes depend on the task.
"weights k" means the matrix feeding neuron layer k from layer k-1.
"""
import numpy as np

MAX_OPS = 6

COMMON_OPS_DOC = """\
- set_incoming {layer 1|2|3, neuron, weights, bias (optional, -3 to 3), keep (optional, default false),
  silence_outgoing (optional, default false)}: set the neuron's incoming weights. weights is an object from
  neuron number in the layer below (as a string) to a value -3 to 3, at most 12 entries, e.g. {"17": -2.0, "51": 1.5}.
  Without keep, every incoming weight not listed becomes 0, so the neuron computes exactly what you wrote; with
  keep, only the listed ones change. silence_outgoing sets the neuron's weights to the layer above to 0, so a new
  detector changes nothing until someone wires it up.
- wire {layer 1|2|3, from_neuron, to_neuron, delta -3 to 3}: add delta to one weight, from neuron `from_neuron` in
  layer-1 to `to_neuron` in `layer`.
- scale_neuron {layer 1|2|3, neuron, factor 0-2}: multiply a neuron's incoming weights and bias (0 silences it).
- set_bias {layer 1|2|3, neuron, delta -2 to 2}: add delta to a neuron's bias.
- perturb {layer 1|2|3, scale 0.01-0.5, seed, neurons (optional list)}: add Gaussian noise (scale times the
  layer's weight std) to the incoming weights of the listed neurons, or of the whole layer.
"""

DIGIT_OPS_DOC = """\
- plant_contrast {layer 1|2, neuron, class_a, class_b, strength 0.1-3}: replace the neuron's incoming weights with
  the direction (mean input of digit a) minus (mean input of digit b), measured on the build set at the layer below,
  scaled to `strength` times the layer's typical incoming-weight norm, and set its bias so it fires for a, not b.
- plant_class {layer 1|2, neuron, class, strength 0.1-3}: same, with (mean input of digit c) minus (mean of all digits).
- prototype {class, alpha 0-1}: blend the output logit for digit c toward (mean layer-2 activity for c) minus
  (mean layer-2 activity overall). alpha 1 replaces it, 0.3 nudges it.
"""


def ops_doc(task_name):
    head = ("Edit ops (all fields required unless marked optional). \"layer\" is always the neuron layer whose "
            "incoming weights change (1, 2 or 3); layer 0 is the inputs.\n")
    return head + (DIGIT_OPS_DOC if task_name == "digits" else "") + COMMON_OPS_DOC


OPS_DOC = ops_doc("digits")


class EditError(ValueError):
    pass


def _int(e, key, lo, hi):
    v = e.get(key)
    if not isinstance(v, (int, float)) or int(v) != v or not lo <= int(v) <= hi:
        raise EditError(f"{e.get('op')}: {key} must be an integer {lo}-{hi}, got {v!r}")
    return int(v)


def _num(e, key, lo, hi):
    v = e.get(key)
    if not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
        raise EditError(f"{e.get('op')}: {key} must be a number {lo} to {hi}, got {v!r}")
    return float(v)


def _layer_means(net, x, y, layer):
    """Mean activation of neuron layer `layer` per digit, and overall, on the build set."""
    a = net.forward(x)[layer]
    per = np.stack([a[y == c].mean(0) for c in range(10)])
    return per, a.mean(0)


def _plant(net, layer, neuron, direction, strength, x, y, below_a, below_b):
    n = np.linalg.norm(direction)
    if n < 1e-8:
        raise EditError("that direction is empty (the two groups look the same at that layer)")
    typical = float(np.median(np.linalg.norm(net.W[layer], axis=0))) or 1.0
    w = direction / n * typical * strength
    net.W[layer][:, neuron] = w
    # bias: put the threshold halfway between the two group means along w
    net.b[layer][neuron] = -0.5 * float(below_a @ w + below_b @ w)


def apply_edit(net, e, data):
    """Apply one edit in place. data = (x_build, y_build) for digits, None for snake. Raises EditError."""
    SIZES = net.sizes
    op = e.get("op")
    if op in ("plant_contrast", "plant_class", "prototype"):
        if data is None:
            raise EditError(f"{op} only exists in the digits task")
        x, y = data
    if op in ("plant_contrast", "plant_class"):
        layer = _int(e, "layer", 1, 2)
        neuron = _int(e, "neuron", 0, SIZES[layer] - 1)
        strength = _num(e, "strength", 0.1, 3)
        per, overall = _layer_means(net, x, y, layer - 1)
        if op == "plant_contrast":
            a, b = _int(e, "class_a", 0, 9), _int(e, "class_b", 0, 9)
            if a == b:
                raise EditError("plant_contrast: class_a and class_b must differ")
            _plant(net, layer, neuron, per[a] - per[b], strength, x, y, per[a], per[b])
        else:
            c = _int(e, "class", 0, 9)
            _plant(net, layer, neuron, per[c] - overall, strength, x, y, per[c], overall)
    elif op == "prototype":
        c = _int(e, "class", 0, 9)
        alpha = _num(e, "alpha", 0, 1)
        per, overall = _layer_means(net, x, y, 2)
        d = per[c] - overall
        if np.linalg.norm(d) < 1e-8:
            raise EditError("prototype: layer 2 shows no difference for that digit (all neurons silent?)")
        col = net.W[3][:, c]
        target = d / np.linalg.norm(d) * max(float(np.linalg.norm(col)), 1.0)
        net.W[3][:, c] = (1 - alpha) * col + alpha * target
    elif op == "set_incoming":
        layer = _int(e, "layer", 1, 3)
        n = _int(e, "neuron", 0, SIZES[layer] - 1)
        ws = e.get("weights")
        if not isinstance(ws, dict) or not 1 <= len(ws) <= 12:
            raise EditError("set_incoming: weights must be an object with 1 to 12 entries")
        col = net.W[layer][:, n].copy() if e.get("keep") else np.zeros(SIZES[layer - 1], np.float32)
        for k, v in ws.items():
            try:
                i = int(k)
            except (TypeError, ValueError):
                raise EditError(f"set_incoming: {k!r} is not a neuron number")
            if not 0 <= i < SIZES[layer - 1]:
                raise EditError(f"set_incoming: neuron {i} is not in layer {layer - 1} (0-{SIZES[layer - 1] - 1})")
            if not isinstance(v, (int, float)) or not -3 <= v <= 3:
                raise EditError(f"set_incoming: weight for {i} must be a number -3 to 3, got {v!r}")
            col[i] = v
        net.W[layer][:, n] = col
        if "bias" in e:
            net.b[layer][n] = _num(e, "bias", -3, 3)
        if e.get("silence_outgoing") and layer + 1 in net.W:
            net.W[layer + 1][n, :] = 0.0
    elif op == "wire":
        layer = _int(e, "layer", 1, 3)
        f = _int(e, "from_neuron", 0, SIZES[layer - 1] - 1)
        t = _int(e, "to_neuron", 0, SIZES[layer] - 1)
        net.W[layer][f, t] += _num(e, "delta", -3, 3)
    elif op == "scale_neuron":
        layer = _int(e, "layer", 1, 3)
        n = _int(e, "neuron", 0, SIZES[layer] - 1)
        f = _num(e, "factor", 0, 2)
        net.W[layer][:, n] *= f
        net.b[layer][n] *= f
    elif op == "set_bias":
        layer = _int(e, "layer", 1, 3)
        n = _int(e, "neuron", 0, SIZES[layer] - 1)
        net.b[layer][n] += _num(e, "delta", -2, 2)
    elif op == "perturb":
        layer = _int(e, "layer", 1, 3)
        scale = _num(e, "scale", 0.01, 0.5)
        seed = _int(e, "seed", 0, 2**31 - 1)
        rng = np.random.default_rng(seed)
        std = float(net.W[layer].std()) or 0.1
        ns = e.get("neurons")
        if ns is None:
            ns = list(range(SIZES[layer]))
        if not isinstance(ns, list) or not ns:
            raise EditError("perturb: neurons must be a non-empty list or left out")
        for n in ns:
            if not isinstance(n, int) or not 0 <= n < SIZES[layer]:
                raise EditError(f"perturb: neuron {n!r} is not in layer {layer}")
        ns = sorted(set(ns))
        net.W[layer][:, ns] += (rng.standard_normal((SIZES[layer - 1], len(ns))) * std * scale).astype(np.float32)
    else:
        raise EditError(f"unknown op {op!r}")


def apply_candidate(net, edits, data, max_ops=MAX_OPS):
    if not isinstance(edits, list) or not 1 <= len(edits) <= max_ops:
        raise EditError(f"a candidate needs 1 to {max_ops} edits")
    out = net.copy()
    for e in edits:
        if not isinstance(e, dict):
            raise EditError("each edit must be an object")
        apply_edit(out, e, data)
    if not all(np.isfinite(v).all() for v in out.W.values()):
        raise EditError("the edit produced non-finite weights")
    return out


def describe_change(old, new, top=12):
    """What changed, per neuron layer, for the visualizer: [{layer, norm, rel, top: [[neuron, change]]}]."""
    out = []
    for k in old.W:
        dW = new.W[k] - old.W[k]
        db = new.b[k] - old.b[k]
        per = np.sqrt((dW ** 2).sum(0) + db ** 2)
        norm = float(np.sqrt((per ** 2).sum()))
        if norm < 1e-9:
            continue
        rel = norm / (float(np.linalg.norm(old.W[k])) + 1e-9)
        order = np.argsort(-per)[:top]
        out.append({"name": f"W{k}", "layer": int(k), "norm": round(norm, 5), "rel": round(rel, 5),
                    "top": [[int(i), round(float(per[i]), 5)] for i in order if per[i] > 0]})
    return out
