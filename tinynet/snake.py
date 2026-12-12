"""Snake on a 10x10 grid, the 2D task the network learns to play. Plain numpy, every game seeded.

The network sees the board from the snake's point of view (a 7x7 window around the head, turned so the snake
always faces up) plus where the apple is, and picks one of three moves: straight, turn left, turn right.

A game ends when the snake hits a wall or itself, when it goes 100 steps without eating, or after 2,000 steps.
Score = apples eaten. Many games run at once, as one batch.
"""
import numpy as np

H = W = 10
START_LEN = 3
STARVE = 100  # steps without an apple before the game ends
MAX_STEPS = 2000
VIEW = 3  # window radius: 7x7

# headings: 0 up, 1 right, 2 down, 3 left, as (dy, dx)
FWD = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
RIGHT = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])
MOVES = ["straight", "turn left", "turn right"]

N_IN = (2 * VIEW + 1) ** 2 + 7  # 56


def input_names():
    """One name per input neuron, in order."""
    names = []
    for i in range(2 * VIEW + 1):
        for j in range(2 * VIEW + 1):
            f, r = VIEW - i, j - VIEW
            names.append("head" if f == 0 and r == 0 else f"cell(ahead {f:+d}, right {r:+d})")
    names += ["apple is ahead", "apple is behind", "apple is to the left", "apple is to the right",
              "apple forward distance / 9", "apple right distance / 9", "snake length / 100"]
    return names


INPUT_NAMES = input_names()
# the three cells next to the head, by input index
I_AHEAD = (VIEW - 1) * (2 * VIEW + 1) + VIEW
I_LEFT = VIEW * (2 * VIEW + 1) + VIEW - 1
I_RIGHT = VIEW * (2 * VIEW + 1) + VIEW + 1
I_APPLE = (2 * VIEW + 1) ** 2  # first apple input

# window offsets: for heading h, window cell k sits at head + OFF[h, k]
_f = np.repeat(np.arange(VIEW, -VIEW - 1, -1), 2 * VIEW + 1)
_r = np.tile(np.arange(-VIEW, VIEW + 1), 2 * VIEW + 1)
OFF = np.stack([_f[:, None] * FWD[h] + _r[:, None] * RIGHT[h] for h in range(4)])  # (4, 49, 2)


class Games:
    """n games played side by side. seeds: one integer per game, so every game is repeatable."""

    def __init__(self, seeds):
        self.n = n = len(seeds)
        self.rngs = [np.random.default_rng([7919, int(s)]) for s in seeds]
        self.grid = np.zeros((n, H, W), np.int32)  # body cells hold their remaining life; head = length
        self.head = np.zeros((n, 2), np.int64)
        self.heading = np.zeros(n, np.int64)
        self.length = np.full(n, START_LEN)
        self.apple = np.zeros((n, 2), np.int64)
        self.apples = np.zeros(n, np.int64)
        self.steps = np.zeros(n, np.int64)
        self.hungry = np.zeros(n, np.int64)
        self.alive = np.ones(n, bool)
        self.crashed = np.zeros(n, bool)
        for g, rng in enumerate(self.rngs):
            h = int(rng.integers(4))
            y, x = (int(v) for v in rng.integers(3, 7, size=2))
            self.heading[g], self.head[g] = h, (y, x)
            for k in range(START_LEN):
                py, px = y - k * FWD[h][0], x - k * FWD[h][1]
                self.grid[g, py, px] = START_LEN - k
            self._place_apple(g)

    def _place_apple(self, g):
        free = np.flatnonzero(self.grid[g].ravel() == 0)
        if len(free) == 0:
            self.alive[g] = False
            return
        c = int(free[self.rngs[g].integers(len(free))])
        self.apple[g] = divmod(c, W)

    def observe(self, idx=None):
        """Network inputs for the games in idx (default: the live ones). Shape (len(idx), 56)."""
        if idx is None:
            idx = np.flatnonzero(self.alive)
        m = len(idx)
        pad = np.ones((m, H + 2 * VIEW, W + 2 * VIEW), np.float32)  # walls = 1
        pad[:, VIEW:VIEW + H, VIEW:VIEW + W] = self.grid[idx] > 0
        off = OFF[self.heading[idx]]  # (m, 49, 2)
        ys = self.head[idx, 0][:, None] + off[..., 0] + VIEW
        xs = self.head[idx, 1][:, None] + off[..., 1] + VIEW
        win = pad[np.arange(m)[:, None], ys, xs]
        win[:, (2 * VIEW + 1) ** 2 // 2] = 0.0  # the head itself
        d = self.apple[idx] - self.head[idx]
        fw = (d * FWD[self.heading[idx]]).sum(1)
        rt = (d * RIGHT[self.heading[idx]]).sum(1)
        extra = np.stack([fw > 0, fw < 0, rt < 0, rt > 0, fw / 9.0, rt / 9.0, self.length[idx] / 100.0], 1)
        return np.concatenate([win, extra.astype(np.float32)], 1)

    def step(self, idx, moves):
        """Apply moves (0 straight, 1 left, 2 right) to the live games idx."""
        h = (self.heading[idx] + np.where(moves == 1, -1, np.where(moves == 2, 1, 0))) % 4
        self.heading[idx] = h
        new = self.head[idx] + FWD[h]
        out = (new[:, 0] < 0) | (new[:, 0] >= H) | (new[:, 1] < 0) | (new[:, 1] >= W)
        ny, nx = np.clip(new[:, 0], 0, H - 1), np.clip(new[:, 1], 0, W - 1)
        hit = out | (self.grid[idx, ny, nx] >= 2)  # a cell with life 1 is the tail, which moves away
        eat = ~hit & (ny == self.apple[idx, 0]) & (nx == self.apple[idx, 1])
        self.steps[idx] += 1
        for k, g in enumerate(idx):
            if hit[k]:
                self.alive[g] = False
                self.crashed[g] = True
                continue
            if eat[k]:
                self.length[g] += 1
                self.apples[g] += 1
                self.hungry[g] = 0
            else:
                gr = self.grid[g]
                np.subtract(gr, 1, out=gr, where=gr > 0)
                self.hungry[g] += 1
            self.grid[g, ny[k], nx[k]] = self.length[g]
            self.head[g] = (ny[k], nx[k])
            if eat[k]:
                self._place_apple(g)
            if self.hungry[g] >= STARVE or self.steps[g] >= MAX_STEPS:
                self.alive[g] = False

    def frame(self, g):
        """A small picture of game g for the viewer: rows of '.', 'o' (body), 'H' (head), '*' (apple)."""
        rows = [["." for _ in range(W)] for _ in range(H)]
        for y, x in zip(*np.nonzero(self.grid[g])):
            rows[y][x] = "o"
        rows[self.apple[g][0]][self.apple[g][1]] = "*"
        rows[self.head[g][0]][self.head[g][1]] = "H"
        return ["".join(r) for r in rows]


def net_policy(net):
    return lambda obs: net.forward(obs)[-1].argmax(1)


def greedy_policy(obs):
    """A hand-written reference player (not a network): head for the apple, never step into a blocked cell."""
    free = 1.0 - obs[:, [I_AHEAD, I_LEFT, I_RIGHT]]
    want = np.stack([obs[:, I_APPLE] + 0.1 * (1 - obs[:, I_APPLE + 1]),  # straight
                     obs[:, I_APPLE + 2] + 0.5 * obs[:, I_APPLE + 1],  # left
                     obs[:, I_APPLE + 3] + 0.5 * obs[:, I_APPLE + 1] - 0.01], 1)  # right
    return np.argmax(want + 10 * free, 1)


def play(policy, seeds, record=None, collect=False):
    """Play one game per seed. Returns dict(apples, crashed, steps) as arrays, plus 'frames' of game `record`,
    and with collect=True every input the policy saw ('obs') and the move it made ('moves')."""
    g = Games(seeds)
    frames = [g.frame(record)] if record is not None else None
    seen, made = [], []
    while g.alive.any():
        idx = np.flatnonzero(g.alive)
        obs = g.observe(idx)
        mv = np.asarray(policy(obs))
        if collect:
            seen.append(obs)
            made.append(mv)
        g.step(idx, mv)
        if record is not None and (g.alive[record] or len(frames) == g.steps[record]):
            frames.append(g.frame(record))
    out = {"apples": g.apples, "crashed": g.crashed, "steps": g.steps}
    if collect:
        out["obs"], out["moves"] = np.concatenate(seen), np.concatenate(made)
    if record is not None:
        out["frames"] = frames
    return out


def score(policy, seeds):
    """(mean apples, share of games that ended in a crash, mean steps)."""
    r = play(policy, seeds)
    return float(r["apples"].mean()), float(r["crashed"].mean()), float(r["steps"].mean())
