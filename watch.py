#!/usr/bin/env python3
"""Watch a saved network play Snake in the terminal.

  python3 watch.py runs/<folder>                 # the run's latest weights, 3 held-out games
  python3 watch.py runs/<folder>/weights_v0.npz  # any saved weights
  python3 watch.py --greedy                      # the hand-written reference player
  options: --games N, --seed N (first game), --fps N
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinynet import snake as S  # noqa: E402
from tinynet.net import Net  # noqa: E402

COLORS = {"H": "\033[93m@\033[0m", "o": "\033[92mo\033[0m", "*": "\033[91m*\033[0m", ".": "\033[90m.\033[0m"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", nargs="?", help="a run folder or a .npz weights file")
    p.add_argument("--greedy", action="store_true", help="watch the hand-written player instead")
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--seed", type=int, default=20_000, help="first game's seed (20000+ are the test games)")
    p.add_argument("--fps", type=float, default=12)
    a = p.parse_args()
    if a.greedy:
        policy, name = S.greedy_policy, "hand-written player"
    elif a.path:
        path = os.path.join(a.path, "weights_latest.npz") if os.path.isdir(a.path) else a.path
        net = Net.load(path)
        if net.sizes[0] != S.N_IN:
            raise SystemExit(f"{path} is not a Snake network (sizes {net.sizes})")
        policy, name = S.net_policy(net), path
    else:
        raise SystemExit("give a run folder or weights file, or --greedy")
    total = 0
    for k in range(a.games):
        seed = a.seed + k
        r = S.play(policy, [seed], record=0)
        frames = r["frames"]
        for i, fr in enumerate(frames):
            apples = sum(row.count("o") + row.count("H") for row in fr) - S.START_LEN
            out = ["\033[H\033[2J" + f"{name}  game {k + 1}/{a.games} (seed {seed})  step {i}/{len(frames) - 1}  "
                   f"apples {max(apples, 0)}", "#" * (S.W + 2)]
            out += ["#" + "".join(COLORS[c] for c in row) + "#" for row in fr]
            out.append("#" * (S.W + 2))
            print("\n".join(out), flush=True)
            time.sleep(1.0 / a.fps)
        total += int(r["apples"][0])
        end = "crashed" if r["crashed"][0] else "stopped (100 steps without an apple, or the step limit)"
        print(f"game over: {int(r['apples'][0])} apples, {end}")
        time.sleep(1.5)
    print(f"{a.games} games, {total / a.games:.1f} apples a game")


if __name__ == "__main__":
    main()
