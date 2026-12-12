"""Editors propose candidates (lists of edits from edits.py). The judge in run.py decides.

- RandomEditor: random search, free, any task. Small Gaussian nudges to a few neurons; the judge keeps what helps.
- RulesEditor: digits, a fixed script, free. Always does the obvious thing with the Haiku editors' ops.
- SnakeRulesEditor: snake, a fixed script, free. Plants a hand-built circuit with set_incoming in round 1.
- report(): the digits report the lead and the editors read (the snake report is in tasks.py). Build set only.
"""
import numpy as np

from .net import SIZES


def confusion(net, x, y):
    _, _, pred = net.evaluate(x, y)
    m = np.zeros((10, 10), int)
    np.add.at(m, (y, pred), 1)
    return m


def neuron_profile(net, x, y, layer):
    """Per neuron: share of build images it fires on, the digit it fires most for, and how selective it is."""
    a = net.forward(x)[layer]
    active = (a > 0).mean(0)
    per = np.stack([a[y == c].mean(0) for c in range(10)])  # (10, n)
    top = per.argmax(0)
    sel = per.max(0) / (per.mean(0) + 1e-6)
    return active, top, sel, per


def report(net, data, history, max_history=12):
    x, y = data
    acc, loss, _ = net.evaluate(x, y)
    m = confusion(net, x, y)
    lines = [f"Build set: {len(y)} images. Accuracy {acc:.3f}, cross-entropy {loss:.3f}."]
    per_digit = [m[c, c] / max(m[c].sum(), 1) for c in range(10)]
    lines.append("Per-digit accuracy: " + ", ".join(f"{c}:{p:.2f}" for c, p in enumerate(per_digit)))
    pred_counts = m.sum(0)
    lines.append("How often each digit is predicted: " + ", ".join(f"{c}:{int(n)}" for c, n in enumerate(pred_counts)))
    off = [(int(m[a, b]), a, b) for a in range(10) for b in range(10) if a != b and m[a, b]]
    off.sort(reverse=True)
    lines.append("Most common mistakes (true -> predicted: count): "
                 + (", ".join(f"{a}->{b}: {n}" for n, a, b in off[:10]) or "none"))

    for layer in (1, 2):
        active, top, sel, _ = neuron_profile(net, x, y, layer)
        dead = [int(i) for i in np.where(active == 0)[0]]
        always = [int(i) for i in np.where(active == 1)[0]]
        lines.append(f"\nLayer {layer} ({SIZES[layer]} ReLU neurons). Silent on every build image: {dead or 'none'}. "
                     f"On for every image: {always or 'none'}.")
        lines.append(f"Layer {layer} neurons as neuron:fires-on-share/favourite-digit/selectivity (selectivity = mean "
                     "activity for its favourite digit divided by its mean over all digits):")
        cells = [f"{i}:{active[i]:.2f}/{top[i]}/{sel[i]:.1f}" if active[i] > 0 else f"{i}:silent"
                 for i in range(SIZES[layer])]
        for s in range(0, len(cells), 12):
            lines.append("  " + "  ".join(cells[s:s + 12]))

    W3 = net.W[3]
    lines.append("\nWeights from each layer-2 neuron to the 10 outputs (rows = layer-2 neuron, columns = digit 0-9):")
    for i in range(SIZES[2]):
        lines.append(f"  {i:2d}: " + " ".join(f"{w:+.2f}" for w in W3[i]))
    lines.append("Output biases: " + " ".join(f"{b:+.2f}" for b in net.b[3]))
    norms = {k: float(np.linalg.norm(net.W[k], axis=0).mean()) for k in net.W}
    lines.append("Mean incoming-weight norm per neuron: " + ", ".join(f"layer {k}: {v:.2f}" for k, v in norms.items()))

    if history:
        lines.append(f"\nThe last {min(len(history), max_history)} candidates and their verdicts (recorded by code):")
        for h in history[-max_history:]:
            who = f", {h['who']}" if h.get("who") else ""
            lines.append(f"  round {h['round']}{who}: {h['verdict']} ({h['reason']}). Edits: {h['edits']}")
    return "\n".join(lines)


class RandomEditor:
    name = "random"

    def __init__(self, seed=0, tries=20):
        self.rng = np.random.default_rng(seed + 1000)
        self.tries = tries

    def propose(self, net, data, history, k):
        SIZES = net.sizes
        out = []
        for _ in range(self.tries):
            layer = int(self.rng.integers(1, 4))
            n = int(self.rng.integers(1, 9))
            ns = sorted(set(int(v) for v in self.rng.integers(0, SIZES[layer], n)))
            out.append({"hypothesis": f"random nudge to {len(ns)} neurons in layer {layer}",
                        "edits": [{"op": "perturb", "layer": layer, "neurons": ns,
                                   "scale": float(round(self.rng.uniform(0.05, 0.3), 3)),
                                   "seed": int(self.rng.integers(0, 2**31 - 1))}]})
        return out, 0.0


class RulesEditor:
    """The scripted version of the obvious idea: for the biggest mistake, plant a detector and wire it up."""
    name = "rules"

    def __init__(self, seed=0):
        self.tried = set()
        self.next_l2 = 0
        self.next_l1 = 0

    def propose(self, net, data, history, k):
        x, y = data
        m = confusion(net, x, y)
        off = sorted(((m[a, b], a, b) for a in range(10) for b in range(10) if a != b), reverse=True)
        active2, _, _, _ = neuron_profile(net, x, y, 2)
        usefulness = np.abs(net.W[3]).sum(1) * (active2 + 0.01)
        cands = []
        for _, a, b in off:
            if (a, b) in self.tried:
                continue
            self.tried.add((a, b))
            n = int(np.argsort(usefulness)[self.next_l2 % 4])
            self.next_l2 += 1
            cands.append({"hypothesis": f"layer-2 neuron {n} as a {a}-not-{b} detector, wired to outputs {a} and {b}",
                          "edits": [{"op": "plant_contrast", "layer": 2, "neuron": n, "class_a": int(a),
                                     "class_b": int(b), "strength": 1.0},
                                    {"op": "wire", "layer": 3, "from_neuron": n, "to_neuron": int(a), "delta": 1.5},
                                    {"op": "wire", "layer": 3, "from_neuron": n, "to_neuron": int(b), "delta": -1.5}]})
            break
        per_digit = np.array([m[c, c] / max(m[c].sum(), 1) for c in range(10)])
        worst = int(per_digit.argmin())
        cands.append({"hypothesis": f"pull output {worst} toward what layer 2 does on {worst}s",
                      "edits": [{"op": "prototype", "class": worst, "alpha": 0.5}]})
        active1, _, _, _ = neuron_profile(net, x, y, 1)
        n1 = int(np.argsort(active1)[self.next_l1 % 8])
        c1 = (self.next_l1 * 3) % 10
        self.next_l1 += 1
        cands.append({"hypothesis": f"layer-1 neuron {n1} as a detector for {c1}s",
                      "edits": [{"op": "plant_class", "layer": 1, "neuron": n1, "class": c1, "strength": 1.0}]})
        if len(self.tried) > 60:
            self.tried.clear()
        return cands[:k], 0.0


class SnakeRulesEditor:
    """Round 1: wire a readable circuit by hand (blocked cells and apple direction -> relays -> moves), the same
    thing a hand-written player does. Later rounds: small random nudges to the outputs."""
    name = "rules"
    max_ops = 20

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed + 2000)
        self.done = False

    def propose(self, net, data, history, k):
        from . import snake as S
        if not self.done:
            self.done = True
            feats = [S.I_AHEAD, S.I_LEFT, S.I_RIGHT, S.I_APPLE, S.I_APPLE + 2, S.I_APPLE + 3, S.I_APPLE + 1]
            ed = [{"op": "set_incoming", "layer": 1, "neuron": i, "weights": {str(f): 1.0}, "bias": 0}
                  for i, f in enumerate(feats)]
            ed += [{"op": "set_incoming", "layer": 2, "neuron": i, "weights": {str(i): 1.0}, "bias": 0}
                   for i in range(len(feats))]
            ed += [{"op": "set_incoming", "layer": 3, "neuron": 0, "weights": {"0": -3.0, "3": 1.0}, "bias": 0.1},
                   {"op": "set_incoming", "layer": 3, "neuron": 1, "weights": {"1": -3.0, "4": 1.0, "6": 0.5}, "bias": 0},
                   {"op": "set_incoming", "layer": 3, "neuron": 2, "weights": {"2": -3.0, "5": 1.0, "6": 0.5},
                    "bias": -0.01}]
            return [{"hypothesis": "hand-built circuit: avoid blocked cells, turn toward the apple", "edits": ed}], 0.0
        out = []
        for _ in range(k):
            out.append({"hypothesis": "small nudge to the move outputs",
                        "edits": [{"op": "perturb", "layer": 3, "neurons": [int(self.rng.integers(3))],
                                   "scale": 0.1, "seed": int(self.rng.integers(0, 2**31 - 1))}]})
        return out, 0.0
