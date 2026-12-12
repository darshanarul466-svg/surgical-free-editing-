"""The two tasks the network can be edited for. Each task says what the network looks like, how a candidate is
measured, what the judge accepts, and what report the lead and the editors read.

- snake (default): play Snake on a 10x10 grid. Network 56 -> 96 -> 48 -> 3, 10,275 weights and biases.
  Score = apples eaten per game, averaged over hundreds of seeded games.
- digits: read 8x8 handwritten digits. Network 64 -> 96 -> 32 -> 10, 9,674 weights and biases.
"""
import os
import zlib

import numpy as np

from . import snake as S
from .edits import ops_doc
from .net import load_digits, split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _history(history, max_history=12):
    if not history:
        return []
    lines = [f"\nThe last {min(len(history), max_history)} candidates and their verdicts (recorded by code):"]
    for h in history[-max_history:]:
        who = f", {h['who']}" if h.get("who") else ""
        lines.append(f"  round {h['round']}{who}: {h['verdict']} ({h['reason']}). Edits: {h['edits']}")
    return lines


class DigitsTask:
    name = "digits"
    sizes = [64, 96, 32, 10]
    unit = "accuracy"
    prompt_task = ("The network reads 8x8 handwritten digit images (pixels 0 to 1) and outputs a digit 0-9. It "
                   "started from random weights. You see a report of what it does on 1,000 build images. A judge "
                   "scores candidates on held-out images that nobody sees, and keeps a candidate only if the score "
                   "improves.")
    claim_example = '"fewer 3->8 mistakes" or "digit 4 accuracy goes up"'
    edit_example = '[{"op": "plant_contrast", "layer": 2, "neuron": 7, "class_a": 3, "class_b": 8, "strength": 1.0}]'

    def __init__(self, seed=0):
        x, y = load_digits(os.path.join(HERE, "data", "digits.npz"))
        self.build, self.select, self.test = split(x, y, seed)
        self.build_data = self.build
        self.probe_x = self.select[0][:64]
        self.ops = ops_doc(self.name)

    def measure(self, net, which):
        """(accuracy, cross-entropy) on 'build', 'select' or 'test'."""
        return tuple(net.evaluate(*getattr(self, which))[:2])

    def headline(self, m):
        return m[0]

    def judge(self, old, new):
        (a0, l0), (a1, l1) = old, new
        tol = 1.0 / 400  # one image
        if l1 < l0 - 1e-4 and a1 >= a0 - tol:
            return True, f"loss {l0:.3f}->{l1:.3f}, accuracy {a0:.3f}->{a1:.3f}"
        if a1 > a0 + 1e-9 and l1 < l0 + 0.05:
            return True, f"accuracy {a0:.3f}->{a1:.3f}, loss {l0:.3f}->{l1:.3f}"
        return False, f"no gain: accuracy {a0:.3f}->{a1:.3f}, loss {l0:.3f}->{l1:.3f}"

    def describe(self, m, base=None):
        if base is None:
            return f"accuracy {m[0]:.4f}, cross-entropy {m[1]:.4f}"
        return (f"accuracy {m[0]:.4f} ({m[0] - base[0]:+.4f}), cross-entropy {m[1]:.4f} ({m[1] - base[1]:+.4f})")

    def short(self, m):
        return f"acc {m[0]:.3f} loss {m[1]:.3f}"

    def region_text(self, a):
        what = "outputs (digits)" if a["layer"] == 3 else "neurons"
        return f"layer {a['layer']} {what} {a['first_neuron']}-{a['last_neuron']}"

    def report(self, net, history):
        from .editors import report
        return report(net, self.build, history)


class SnakeTask:
    name = "snake"
    sizes = [S.N_IN, 96, 48, 3]
    unit = "apples per game"
    BUILD = range(0, 200)
    SELECT = range(10_000, 10_300)
    TEST = range(20_000, 20_300)
    CRASH_COST = 0.5  # fitness = apples - 0.5 * share of games that end in a crash
    MIN_GAIN = 0.01
    prompt_task = (
        "The network plays Snake on a 10x10 grid. Each step it sees a 7x7 window around the snake's head, turned "
        "so the snake faces up (1 = wall or snake body, 0 = free), plus where the apple is, and its 3 outputs pick "
        "the move: 0 straight, 1 turn left, 2 turn right (the largest output wins). A game ends on a crash into a "
        "wall or the body, or after 100 steps without an apple. It started from random weights. You see a report "
        "of how it plays 200 build games. A judge plays 300 held-out games and keeps a candidate only if the "
        f"fitness (apples per game minus {CRASH_COST} times the share of games ending in a crash) improves, or if "
        "the network plays every held-out game exactly as before, which lets editors plant a part of a circuit "
        "that only pays off once a later edit wires it up. A hand-written player that heads for the apple and "
        "never steps into a blocked cell scores about 17 apples a game; that is the bar to reach and then beat.")
    claim_example = '"fewer moves into a blocked cell ahead" or "turns toward the apple more often"'
    edit_example = ('[{"op": "set_incoming", "layer": 1, "neuron": 4, "weights": {"17": 2.0}, "bias": 0, '
                    '"silence_outgoing": true}]')

    def __init__(self, seed=0):
        self.build_data = None
        self.seed = seed
        probe = S.play(S.greedy_policy, range(90_000, 90_012), collect=True)["obs"]
        self.probe_x = probe[np.linspace(0, len(probe) - 1, 64).astype(int)]
        self.probe_states = probe
        self.ops = ops_doc(self.name)
        self._greedy = None

    def greedy_reference(self, which="test"):
        if self._greedy is None:
            self._greedy = S.score(S.greedy_policy, self.TEST)
        return self._greedy

    def measure(self, net, which):
        """(apples per game, crash share, mean steps, fingerprint of every game) on 'build', 'select' or 'test'."""
        seeds = {"build": self.BUILD, "select": self.SELECT, "test": self.TEST}[which]
        r = S.play(S.net_policy(net), seeds)
        fp = zlib.crc32(np.stack([r["apples"], r["steps"]]).astype(np.int64).tobytes())
        return (float(r["apples"].mean()), float(r["crashed"].mean()), float(r["steps"].mean()), fp)

    def fitness(self, m):
        return m[0] - self.CRASH_COST * m[1]

    def headline(self, m):
        return m[0]

    def judge(self, old, new):
        f0, f1 = self.fitness(old), self.fitness(new)
        nums = f"apples {old[0]:.2f}->{new[0]:.2f}, crashes {old[1]:.0%}->{new[1]:.0%}"
        if f1 >= f0 + self.MIN_GAIN:
            return True, f"fitness {f0:.3f}->{f1:.3f} ({nums})"
        if new[3] == old[3]:
            return True, "neutral: plays every held-out game exactly as before (kept so later edits can build on it)"
        return False, f"no gain: fitness {f0:.3f}->{f1:.3f} ({nums})"

    def describe(self, m, base=None):
        txt = (f"apples per game {m[0]:.3f}, crashes {m[1]:.1%}, steps per game {m[2]:.1f}, "
               f"fitness {self.fitness(m):.3f}")
        if base is not None:
            same = " (plays every build game exactly as before)" if m[3] == base[3] else ""
            txt += f" (fitness {self.fitness(m) - self.fitness(base):+.3f}){same}"
        return txt

    def short(self, m):
        return f"apples {m[0]:.2f} crash {m[1]:.0%}"

    def region_text(self, a):
        what = "outputs (0 straight, 1 left, 2 right)" if a["layer"] == 3 else "neurons"
        return f"layer {a['layer']} {what} {a['first_neuron']}-{a['last_neuron']}"

    def report(self, net, history):
        r = S.play(S.net_policy(net), self.BUILD, collect=True)
        obs, mv = r["obs"], r["moves"]
        n = len(r["apples"])
        starved = (~r["crashed"]).mean()
        lines = [f"Build games: {n}. Apples per game {r['apples'].mean():.2f} (best game {r['apples'].max()}), "
                 f"games ending in a crash {r['crashed'].mean():.0%}, ending hungry or at the step limit "
                 f"{starved:.0%}, steps per game {r['steps'].mean():.1f}. Fitness "
                 f"{r['apples'].mean() - self.CRASH_COST * r['crashed'].mean():.3f}."]
        lines.append(f"Moves over all {len(mv)} steps: " + ", ".join(
            f"{S.MOVES[k]} {np.mean(mv == k):.0%}" for k in range(3)))
        blocked = obs[:, [S.I_AHEAD, S.I_LEFT, S.I_RIGHT]] > 0.5
        chose_blocked = blocked[np.arange(len(mv)), mv]
        had_free = (~blocked).any(1)
        lines.append(f"Moves into a blocked cell when a free one existed: {(chose_blocked & had_free).sum()} of "
                     f"{had_free.sum()} steps ({(chose_blocked & had_free).sum() / max(had_free.sum(), 1):.1%}).")

        def table(cond, label):
            k = int(cond.sum())
            if k == 0:
                return f"  {label}: never happened"
            return f"  {label} ({k} steps): " + ", ".join(f"{S.MOVES[j]} {np.mean(mv[cond] == j):.0%}"
                                                         for j in range(3))
        A = obs[:, S.I_APPLE:S.I_APPLE + 4] > 0.5  # ahead, behind, left, right
        lines.append("What it does in each situation (share of moves):")
        lines += [table(blocked[:, 0], "cell ahead blocked"), table(blocked[:, 1], "cell to the left blocked"),
                  table(blocked[:, 2], "cell to the right blocked"),
                  table(A[:, 0] & ~A[:, 2] & ~A[:, 3], "apple straight ahead"),
                  table(A[:, 2] & ~blocked[:, 1], "apple to the left, left cell free"),
                  table(A[:, 3] & ~blocked[:, 2], "apple to the right, right cell free"),
                  table(A[:, 1] & ~A[:, 2] & ~A[:, 3], "apple straight behind")]

        lines.append(
            "\nInputs (layer 0, 56 neurons). 0-48: the 7x7 window, row by row from 3 cells ahead to 3 cells behind, "
            "each row from 3 cells left to 3 cells right; 1 = wall or body. Input 24 is the head (always 0). "
            f"Cell ahead = {S.I_AHEAD}, cell left = {S.I_LEFT}, cell right = {S.I_RIGHT}. "
            "49 apple is ahead, 50 apple is behind, 51 apple is to the left, 52 apple is to the right (each 0 or 1), "
            "53 apple forward distance / 9, 54 apple right distance / 9 (negative = left), 55 snake length / 100.")

        acts = net.forward(self.probe_states)
        for layer in (1, 2):
            a = acts[layer]
            active = (a > 0).mean(0)
            W = net.W[layer]
            lines.append(f"\nLayer {layer} ({W.shape[1]} ReLU neurons), on {len(a)} reference board states: "
                         "neuron: fires-on-share, bias, its 3 strongest incoming weights as from:weight")
            cells = []
            for j in range(W.shape[1]):
                top = np.argsort(-np.abs(W[:, j]))[:3]
                ws = " ".join(f"{int(i)}:{W[i, j]:+.2f}" for i in top)
                cells.append(f"{j}: {active[j]:.2f} b{net.b[layer][j]:+.2f} [{ws}]")
            for s in range(0, len(cells), 4):
                lines.append("  " + " | ".join(cells[s:s + 4]))
        W3 = net.W[3]
        lines.append("\nWeights from each layer-2 neuron to the 3 outputs (straight, left, right):")
        for i in range(0, W3.shape[0], 4):
            lines.append("  " + " | ".join(f"{j:2d}: " + " ".join(f"{w:+.2f}" for w in W3[j])
                                           for j in range(i, min(i + 4, W3.shape[0]))))
        lines.append("Output biases (straight, left, right): " + " ".join(f"{b:+.2f}" for b in net.b[3]))
        norms = {k: float(np.linalg.norm(net.W[k], axis=0).mean()) for k in net.W}
        lines.append("Mean incoming-weight norm per neuron: " + ", ".join(f"layer {k}: {v:.2f}" for k, v in norms.items()))
        lines += _history(history)
        return "\n".join(lines)

    def watch_game(self, net, seed):
        """Frames of one game, for the viewer."""
        return S.play(S.net_policy(net), [seed], record=0)


def sgd_round(task, net, rnd, rng):
    """The gradient-descent reference (not used by any editor): digits trains on the build images; snake trains
    the network to copy the hand-written player's move in the states it visits (its own games and the player's)."""
    new = net.copy()
    if task.name == "digits":
        new.sgd_epoch(*task.build, lr=0.1, rng=rng)
        return new
    if getattr(task, "_imitate", None) is None:
        x = S.play(S.greedy_policy, range(50_000, 50_100), collect=True)["obs"]
        task._imitate = x
    own = S.play(S.net_policy(net), range(60_000 + 50 * rnd, 60_050 + 50 * rnd), collect=True)["obs"]
    task._imitate = np.concatenate([task._imitate, own])[-60_000:]
    x = task._imitate
    new.sgd_epoch(x, S.greedy_policy(x).astype(np.int64), lr=0.05, rng=rng)
    return new


TASKS = {"snake": SnakeTask, "digits": DigitsTask}
