"""Writes the .jsonl event feed that gfs-viz reads (same event kinds as the gradient-free surgery runs)."""
import json
import time

import numpy as np


class Feed:
    def __init__(self, path, pace=0.0):
        self.f = open(path, "a", buffering=1) if path else None
        self.pace = pace

    def emit(self, kind, **fields):
        if not self.f:
            return
        ev = {"t": round(time.time(), 3), "kind": kind, **fields}
        self.f.write(json.dumps(ev) + "\n")
        if self.pace:
            time.sleep(self.pace)

    def probe(self, net, x, version, arm):
        """The most active neurons of each layer on a fixed batch, strongest first (up to 64 per layer)."""
        acts = net.forward(x)
        layers = []
        for i, a in enumerate(acts):
            m = np.abs(a).mean(0)
            order = np.argsort(-m)[:64]
            layers.append({"layer": i, "size": int(a.shape[1]),
                           "top": [[int(n), round(float(m[n]), 4)] for n in order]})
        # model and n_layers tell gfs-viz to draw this net's 4 columns instead of Gemma's 35 (older viewers ignore them)
        self.emit("probe", version=version, arm=arm, model=f"tiny-net {'-'.join(str(a.shape[1]) for a in acts)}",
                  n_layers=len(acts), layers=layers, experts=[], carved=[])

    def close(self):
        if self.f:
            self.f.close()
