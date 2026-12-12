#!/usr/bin/env python3
"""Improve a random tiny network round by round and write a gfs-viz feed.

  python3 run.py --editor random            # free: random search
  python3 run.py --editor rules             # free: a fixed script using the same edit ops as the editors
  python3 run.py --editor sgd               # free: plain gradient descent, for reference
  python3 run.py --editor team --dry-run    # free: print the prompts, no call made
  python3 run.py --editor team --rounds 10  # Opus leads, 8 Haiku agents edit (uses your plan or key)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinynet.net import Net, load_digits, split  # noqa: E402
from tinynet.edits import apply_candidate, describe_change, EditError  # noqa: E402
from tinynet.editors import RandomEditor, RulesEditor  # noqa: E402
from tinynet.feed import Feed  # noqa: E402
from tinynet.team import region_text  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def judge(old, new):
    """old/new = (accuracy, loss) on the select set. Returns (accepted, reason)."""
    (a0, l0), (a1, l1) = old, new
    tol = 1.0 / 400  # one image
    if l1 < l0 - 1e-4 and a1 >= a0 - tol:
        return True, f"loss {l0:.3f}->{l1:.3f}, accuracy {a0:.3f}->{a1:.3f}"
    if a1 > a0 + 1e-9 and l1 < l0 + 0.05:
        return True, f"accuracy {a0:.3f}->{a1:.3f}, loss {l0:.3f}->{l1:.3f}"
    return False, f"no gain: accuracy {a0:.3f}->{a1:.3f}, loss {l0:.3f}->{l1:.3f}"


def team_round(team, rnd, net, cur, version, vnum, build, sel, history, feed, arm):
    """One round of the Opus-led team. Opus plans and reviews; Haiku editors edit; measured scores decide."""
    cid = lambda ag: f"r{rnd}h{ag}"
    name = lambda ag: f"haiku-{ag}"

    def on_assign(ag, a):
        feed.emit("assign", editor=name(ag), hypothesis_id=cid(ag), hypothesis=f"{region_text(a)}: {a['task']}",
                  layer=a["layer"], expert=None)

    assignments, cands, review, cost, problems = team.run_round(net, build, history, on_assign)
    for p in problems:
        print("  " + p)
    feed.emit("lead", round=rnd, stage="plan", notes=team.notes[:500], problems=problems[:16],
              assignments={str(ag): a for ag, a in sorted(assignments.items())})

    # every candidate shows up in the feed, with who made it and what it changed
    for ag in sorted(cands):
        c = cands[ag]
        feed.emit("submit", editor=name(ag))
        tensors = describe_change(net, c["net"]) if c.get("net") is not None else []
        extra = {"build_acc": round(c["measured"][0], 4), "build_loss": round(c["measured"][1], 4)} if c.get("measured") else {}
        feed.emit("edit", candidate=cid(ag), editor=name(ag), control=False, tensors=tensors, claim=c["claim"],
                  edits=c["edits"], **extra)
        if c.get("problem"):
            reason = f"dropped by code: {c['problem']}"
            feed.emit("judge", candidate=cid(ag), accepted=False, reason=reason, version_after=version, control=False)
            history.append({"round": rnd, "who": f"editor {ag}, {region_text(assignments[ag])}",
                            "verdict": "dropped", "reason": reason, "edits": json.dumps(c["edits"])[:300]})
    if review is None:
        return 0, cur, net, version, vnum, cost
    feed.emit("lead", round=rnd, stage="review", notes=review["notes"], send=review["send"], reject=review["reject"])
    for r in review["reject"]:
        ag = r["agent"]
        if cands[ag].get("problem"):
            continue
        reason = f"lead rejected: {r['reason']}"
        feed.emit("judge", candidate=cid(ag), accepted=False, reason=reason, version_after=version, control=False)
        history.append({"round": rnd, "who": f"editor {ag}, {region_text(assignments[ag])}", "verdict": "rejected",
                        "reason": reason, "edits": json.dumps(cands[ag]["edits"])[:300]})

    accepted = 0
    for s in review["send"]:  # in the lead's order, each on top of whatever was accepted before it
        ag = s["agent"]
        c = cands[ag]
        try:
            new = apply_candidate(net, c["edits"], build)
            score = sel(new)
            ok, reason = judge(cur, score)
        except EditError as e:
            ok, reason, new = False, f"malformed on the updated network: {e}", None
        if ok:
            vnum += 1
            parent, version, net, cur = version, f"v{vnum}", new, score
            accepted += 1
            feed.emit("judge", candidate=cid(ag), accepted=True, reason=reason, version_after=version, control=False)
            feed.emit("version", version=version, parent=parent, edit=cid(ag), control=False)
            feed.emit("score", version=version, set="select", value=round(cur[0], 4), run_id=arm)
        else:
            feed.emit("judge", candidate=cid(ag), accepted=False, reason=reason, version_after=version, control=False)
        history.append({"round": rnd, "who": f"editor {ag}, {region_text(assignments[ag])}",
                        "verdict": "accepted" if ok else "rejected by the judge", "reason": reason,
                        "edits": json.dumps(c["edits"])[:300]})
    return accepted, cur, net, version, vnum, cost


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--editor", choices=["random", "rules", "sgd", "team"], default="random")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--candidates", type=int, default=3, help="candidates the rules propose per round")
    p.add_argument("--tries", type=int, default=20, help="random-search tries per round")
    p.add_argument("--seed", type=int, default=0, help="seed for the random starting weights and the data split")
    p.add_argument("--start", help="start from saved weights (.npz) instead of random ones")
    p.add_argument("--out", help="run folder (default runs/<editor>-<time>)")
    p.add_argument("--feed", help="gfs-viz event file (default <out>/events.jsonl)")
    p.add_argument("--pace", type=float, default=0.0, help="seconds to wait after each event, to watch it live")
    p.add_argument("--max-usd", type=float, default=5.0,
                   help="team: stop once the usage the SDK reports reaches this many API-price dollars")
    p.add_argument("--lead-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--editor-effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--parallel", type=int, default=2,
                   help="team: Haiku calls at once (each is a separate process; keep it low on 4 GB of RAM)")
    p.add_argument("--dry-run", action="store_true", help="team: print the prompts and stop, no call made")
    args = p.parse_args()

    x, y = load_digits(os.path.join(HERE, "data", "digits.npz"))
    build, select, test = split(x, y, args.seed)
    net = Net.load(args.start) if args.start else Net.random(args.seed)

    out = args.out or os.path.join(HERE, "runs", f"{args.editor}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    feed = Feed(args.feed or os.path.join(out, "events.jsonl"), args.pace)
    arm = {"team": "Opus", "rules": "rules", "random": "random", "sgd": "SGD"}[args.editor]

    if args.editor == "team":
        from tinynet.team import Team
        editor = Team(lead_effort=args.lead_effort, editor_effort=args.editor_effort,
                      parallel=max(1, args.parallel), dry_run=args.dry_run)
    elif args.editor == "rules":
        editor = RulesEditor(args.seed)
    elif args.editor == "random":
        editor = RandomEditor(args.seed, args.tries)
    else:
        editor = None

    probe_x = select[0][:64]
    sel = lambda n: n.evaluate(*select)[:2]
    tst = lambda n: n.evaluate(*test)[0]
    cur = sel(net)
    version, vnum = "v0", 0
    spent, history, summary = 0.0, [], []
    print(f"{net.n_params()} weights and biases. Start: select accuracy {cur[0]:.3f}, test accuracy {tst(net):.3f}")
    feed.probe(net, probe_x, version, arm)
    feed.emit("version", version=version, parent=None, edit=None, control=False)
    feed.emit("score", version=version, set="select", value=round(cur[0], 4), run_id=arm)
    feed.emit("score", version=version, set="test", value=round(tst(net), 4), run_id=arm)
    net.save(os.path.join(out, "weights_v0.npz"))
    rng = np.random.default_rng(args.seed + 7)

    for rnd in range(1, args.rounds + 1):
        feed.emit("round", round=rnd, status="start", arm=arm, cost_usd=round(spent, 4))
        accepted = 0
        if editor is None:  # plain gradient descent, one epoch per round, no judge
            new = net.copy()
            new.sgd_epoch(*build, lr=0.1, rng=rng)
            feed.emit("assign", editor="sgd", hypothesis_id=f"r{rnd}", hypothesis="one epoch of gradient descent",
                      layer=3, expert=None)
            cid = f"r{rnd}c1"
            feed.emit("edit", candidate=cid, editor="sgd", control=False, tensors=describe_change(net, new))
            vnum += 1
            parent, version, net = version, f"v{vnum}", new
            cur = sel(net)
            feed.emit("judge", candidate=cid, accepted=True, reason="gradient step (reference, not judged)",
                      version_after=version, control=False)
            feed.emit("version", version=version, parent=parent, edit=cid, control=False)
            accepted = 1
        elif args.editor == "team":
            n_acc, cur, net, version, vnum, cost = team_round(editor, rnd, net, cur, version, vnum, build, sel,
                                                              history, feed, arm)
            spent += cost
            accepted = n_acc
        else:
            cands, cost = editor.propose(net, build, history, args.candidates)
            spent += cost
            for i, c in enumerate(cands, 1):
                ed_name = f"{editor.name}-{(i - 1) % 8 + 1}"
                cid = f"r{rnd}c{i}"
                hyp = c.get("hypothesis", "")
                layers = [e.get("layer", 3) for e in (c.get("edits") or []) if isinstance(e, dict)]
                layer = next((l for l in layers if isinstance(l, int) and 0 <= l <= 3), 3)
                if editor.name != "random" or i <= 8:
                    feed.emit("assign", editor=ed_name, hypothesis_id=cid, hypothesis=hyp, layer=layer, expert=None)
                try:
                    new = apply_candidate(net, c.get("edits"), build)
                except EditError as e:
                    ok, reason, new = False, f"malformed: {e}", None
                if new is not None:
                    feed.emit("submit", editor=ed_name)
                    feed.emit("edit", candidate=cid, editor=ed_name, control=False, tensors=describe_change(net, new))
                    score = sel(new)
                    ok, reason = judge(cur, score)
                if ok:
                    vnum += 1
                    parent, version, net, cur = version, f"v{vnum}", new, score
                    accepted += 1
                    feed.emit("judge", candidate=cid, accepted=True, reason=reason, version_after=version, control=False)
                    feed.emit("version", version=version, parent=parent, edit=cid, control=False)
                    feed.emit("score", version=version, set="select", value=round(cur[0], 4), run_id=arm)
                elif new is not None:
                    feed.emit("judge", candidate=cid, accepted=False, reason=reason, version_after=version, control=False)
                if editor.name != "random":
                    history.append({"round": rnd, "verdict": "accepted" if ok else "rejected", "reason": reason,
                                    "edits": json.dumps(c.get("edits"))[:400]})
        t_acc = tst(net)
        feed.emit("score", version=version, set="test", value=round(t_acc, 4), run_id=arm)
        feed.probe(net, probe_x, version, arm)
        feed.emit("round", round=rnd, status="done", arm=arm, cost_usd=round(spent, 4))
        net.save(os.path.join(out, "weights_latest.npz"))
        summary.append({"round": rnd, "version": version, "accepted": accepted, "select_acc": round(cur[0], 4),
                        "select_loss": round(cur[1], 4), "test_acc": round(t_acc, 4), "usd": round(spent, 4)})
        print(f"round {rnd:3d}: {accepted} accepted, {version}, select acc {cur[0]:.3f} loss {cur[1]:.3f}, "
              f"test acc {t_acc:.3f}" + (f", usage ${spent:.2f} at API prices" if args.editor == "team" else ""))
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump({"editor": args.editor, "seed": args.seed, "rounds": summary}, f, indent=1)
        if args.editor == "team" and spent >= args.max_usd:
            print(f"stopping: usage reached ${spent:.2f} at API prices, the --max-usd limit is ${args.max_usd:.2f}")
            break
    feed.close()
    print(f"done. Folder: {out}")


if __name__ == "__main__":
    main()
