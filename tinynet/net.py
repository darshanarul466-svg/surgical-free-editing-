"""A tiny numpy MLP: 64 pixels -> 96 -> 32 -> 10 digits, 9,674 weights and biases.

Neuron layers are numbered 0 (the 64 input pixels) to 3 (the 10 outputs).
Weight matrix W[k] (k = 1, 2, 3) feeds neuron layer k from neuron layer k-1,
with shape (fan_in, fan_out), so W[k][i, j] is the link from neuron i in layer k-1
to neuron j in layer k. b[k] holds the biases of neuron layer k.
"""
import numpy as np

SIZES = [64, 96, 32, 10]


def load_digits(path):
    d = np.load(path)
    x = d["x"].astype(np.float32) / 16.0
    y = d["y"].astype(np.int64)
    return x, y


def split(x, y, seed=0):
    """Fixed split: build (edits look at it), select (the judge scores on it), test (reported, never judged on)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    b, s = idx[:1000], idx[1000:1400]
    t = idx[1400:]
    return (x[b], y[b]), (x[s], y[s]), (x[t], y[t])


class Net:
    def __init__(self, W, b):
        self.W = W  # dict k -> array
        self.b = b

    @staticmethod
    def random(seed=0):
        rng = np.random.default_rng(seed)
        W, b = {}, {}
        for k in range(1, len(SIZES)):
            fi, fo = SIZES[k - 1], SIZES[k]
            W[k] = (rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi)).astype(np.float32)
            b[k] = np.zeros(fo, np.float32)
        return Net(W, b)

    def copy(self):
        return Net({k: v.copy() for k, v in self.W.items()}, {k: v.copy() for k, v in self.b.items()})

    def n_params(self):
        return sum(v.size for v in self.W.values()) + sum(v.size for v in self.b.values())

    def forward(self, x):
        """Returns the activations of every neuron layer: [x, h1, h2, logits]."""
        acts = [x]
        h = x
        last = len(SIZES) - 1
        for k in range(1, last + 1):
            z = h @ self.W[k] + self.b[k]
            h = z if k == last else np.maximum(z, 0.0)
            acts.append(h)
        return acts

    def evaluate(self, x, y):
        logits = self.forward(x)[-1]
        z = logits - logits.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        loss = float(-logp[np.arange(len(y)), y].mean())
        pred = logits.argmax(1)
        return float((pred == y).mean()), loss, pred

    def save(self, path):
        np.savez_compressed(path, **{f"W{k}": v for k, v in self.W.items()}, **{f"b{k}": v for k, v in self.b.items()})

    @staticmethod
    def load(path):
        d = np.load(path)
        ks = range(1, len(SIZES))
        return Net({k: d[f"W{k}"] for k in ks}, {k: d[f"b{k}"] for k in ks})

    def sgd_epoch(self, x, y, lr=0.1, batch=32, rng=None):
        """One epoch of plain minibatch gradient descent (the reference baseline, not used by any editor)."""
        rng = rng or np.random.default_rng(0)
        last = len(SIZES) - 1
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            i = order[s:s + batch]
            acts = self.forward(x[i])
            p = np.exp(acts[-1] - acts[-1].max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(i)), y[i]] -= 1.0
            g = p / len(i)
            for k in range(last, 0, -1):
                gW = acts[k - 1].T @ g
                gb = g.sum(0)
                if k > 1:
                    g = (g @ self.W[k].T) * (acts[k - 1] > 0)
                self.W[k] -= lr * gW
                self.b[k] -= lr * gb
