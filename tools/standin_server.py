#!/usr/bin/env python3
"""A local stand-in for the Claude API, to test the team's plumbing with no key and no cost.

It plays the lead and the eight editors with fixed, scripted rules (it is not a model). Editor 8 deliberately
reaches outside its region, so you can see the code drop it. On Snake, round 1 has five editors build one
circuit together (blocked cells and apple direction -> relays -> moves), judged as one group.

  python3 tools/standin_server.py 8765 &
  ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=standin-no-real-key \\
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 python3 run.py --editor team --rounds 3

Only for testing: every reply is canned, so the run says nothing about how well the real models do.
"""
import http.server
import json
import re
import sys


def text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))


def confusions(report):
    m = re.search(r"Most common mistakes \(true -> predicted: count\): (.*)", report)
    pairs = re.findall(r"(\d)->(\d): (\d+)", m.group(1)) if m else []
    return [(int(a), int(b)) for a, b, _ in pairs] or [(3, 8)]


def worst_digits(report):
    m = re.search(r"Per-digit accuracy: (.*)", report)
    accs = [(float(v), int(d)) for d, v in re.findall(r"(\d):([\d.]+)", m.group(1))] if m else []
    return [d for _, d in sorted(accs)] or list(range(10))


def plan(report, rnd_hint):
    pairs = confusions(report)
    worst = worst_digits(report)
    out = []
    for i in range(4):  # editors 1-4: layer 2, four neurons each, one confusion pair each
        a, b = pairs[i % len(pairs)]
        lo = (rnd_hint * 4 + i * 4) % 28  # 0-27 in steps of 4: never overlaps editor 8's 28-31
        out.append({"agent": i + 1, "layer": 2, "first_neuron": lo, "last_neuron": lo + 3,
                    "task": f"build a detector that separates {a} from {b} and wire it to output {a}",
                    "evidence": f"{a}->{b} is a top mistake in the report"})
    out.append({"agent": 5, "layer": 3, "first_neuron": 0, "last_neuron": 4,
                "task": "pull the weakest output among digits 0-4 toward its layer-2 pattern",
                "evidence": "per-digit accuracy in the report"})
    out.append({"agent": 6, "layer": 3, "first_neuron": 5, "last_neuron": 9,
                "task": "pull the weakest output among digits 5-9 toward its layer-2 pattern",
                "evidence": "per-digit accuracy in the report"})
    out.append({"agent": 7, "layer": 1, "first_neuron": 0, "last_neuron": 11,
                "task": f"plant a layer-1 feature for digit {worst[0]}",
                "evidence": f"digit {worst[0]} has the lowest accuracy"})
    out.append({"agent": 8, "layer": 2, "first_neuron": 28, "last_neuron": 31,
                "task": f"separate {pairs[0][0]} from {pairs[0][1]} in neurons 28-31",
                "evidence": "top mistake"})
    for a in out:
        a["group"] = ""
    return {"notes": "stand-in lead: confusions to layer 2, weak outputs to layer 3", "assignments": out}


def snake_plan(rnd):
    A = lambda ag, L, lo, hi, task, group="": {"agent": ag, "layer": L, "first_neuron": lo, "last_neuron": hi,
                                              "task": task, "evidence": "the situation table in the report",
                                              "group": group}
    if rnd == 1:
        out = [A(1, 1, 0, 3, "detect inputs 17, 23, 25, 49 with neurons 0-3, one input each", "circuit"),
               A(4, 1, 4, 6, "detect inputs 51, 52, 50 with neurons 4-6, one input each", "circuit"),
               A(2, 2, 0, 3, "copy layer-1 neurons 0-3 into layer-2 neurons 0-3", "circuit"),
               A(5, 2, 4, 6, "copy layer-1 neurons 4-6 into layer-2 neurons 4-6", "circuit"),
               A(3, 3, 0, 2, "set the moves from relays 0-6: avoid blocked cells, turn toward the apple", "circuit"),
               A(6, 2, 20, 23, "nudge neurons 20-23"), A(7, 1, 40, 47, "nudge neurons 40-47"),
               A(8, 2, 30, 33, "nudge neurons 30-33")]
    else:
        out = [A(ag, 2 if ag % 2 else 1, 4 * ag + 8, 4 * ag + 11, f"nudge neurons {4 * ag + 8}-{4 * ag + 11}") for ag in range(1, 8)]
        out.append(A(8, 2, 44, 47, "nudge neurons 44-47"))
    return {"notes": "stand-in lead: build the circuit in round 1, then nudge", "assignments": out}


def snake_edit(ag, L, lo, hi, task):
    if ag == 8:
        return {"claim": "fewer crashes", "edits_json": json.dumps([{"op": "set_bias", "layer": L, "neuron": 0,
                                                                      "delta": 0.5}])}
    m = re.search(r"detect inputs ([\d, ]+) with", task)
    if m:
        ins = [int(v) for v in m.group(1).split(",")]
        ed = [{"op": "set_incoming", "layer": 1, "neuron": lo + k, "weights": {str(i): 1.0}, "bias": 0}
              for k, i in enumerate(ins)]
        return {"claim": "these neurons now report blocked cells and the apple's direction", "edits_json": json.dumps(ed)}
    m = re.search(r"copy layer-1 neurons (\d+)-(\d+)", task)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        ed = [{"op": "set_incoming", "layer": 2, "neuron": lo + k, "weights": {str(a + k): 1.0}, "bias": 0}
              for k in range(b - a + 1)]
        return {"claim": "relays pass the detectors up", "edits_json": json.dumps(ed)}
    if "set the moves" in task:
        ed = [{"op": "set_incoming", "layer": 3, "neuron": 0, "weights": {"0": -3, "3": 1}, "bias": 0.1},
              {"op": "set_incoming", "layer": 3, "neuron": 1, "weights": {"1": -3, "4": 1, "6": 0.5}, "bias": 0},
              {"op": "set_incoming", "layer": 3, "neuron": 2, "weights": {"2": -3, "5": 1, "6": 0.5}, "bias": -0.01}]
        return {"claim": "no moves into blocked cells, turns toward the apple", "edits_json": json.dumps(ed)}
    return {"claim": "small change, maybe fewer crashes",
            "edits_json": json.dumps([{"op": "perturb", "layer": L, "neurons": list(range(lo, hi + 1)),
                                       "scale": 0.1, "seed": 1000 * ag + lo}])}


def snake_review(text):
    gains, grouped, send, reject = {}, set(), [], []
    for m in re.finditer(r"\nEditor (\d+), .*?(?=\nEditor |\nGroup |\nPick which)", text, re.S):
        mm = re.search(r"\(fitness ([+-][\d.]+)\)", m.group(0))
        if mm:
            gains[int(m.group(1))] = float(mm.group(1))
    for m in re.finditer(r"\nGroup (\S+) \(editors ([\d, ]+)\) applied together, measured on build: .*?\(fitness ([+-][\d.]+)\)",
                         text):
        ags = [int(v) for v in m.group(2).split(",")]
        grouped.update(ags)
        if float(m.group(3)) > 0:
            send.append({"agents": ags, "reason": f"group {m.group(1)} measured fitness {m.group(3)} together"})
        else:
            reject += [{"agent": ag, "reason": "the group's measured fitness did not go up"} for ag in ags]
    for ag, d in sorted(gains.items(), key=lambda kv: -kv[1]):
        if ag in grouped:
            continue
        if d > 0:
            send.append({"agents": [ag], "reason": f"measured fitness {d:+.3f}"})
        else:
            reject.append({"agent": ag, "reason": f"measured fitness {d:+.3f} does not back the claim"})
    return {"notes": "stand-in review: sent what the measurements back", "send": send, "reject": reject}


def edit(report):
    m = re.search(r"You are editor (\d+)\. Your region: layer (\d) .*?(\d+)-(\d+)\.\n", report)
    ag, L, lo, hi = (int(g) for g in m.groups())
    if "Build games:" in report:
        return snake_edit(ag, L, lo, hi, re.search(r"Your task from the lead: (.*)", report).group(1))
    worst = worst_digits(report)
    task = re.search(r"Your task from the lead: (.*)", report).group(1)
    if ag == 8:  # misbehaves on purpose: touches a neuron outside its region
        return {"claim": "fewer mistakes overall",
                "edits_json": json.dumps([{"op": "set_bias", "layer": L, "neuron": 0, "delta": 0.5}])}
    if L == 2:
        a, b = (int(x) for x in re.search(r"separates (\d) from (\d)", task).groups())
        ed = [{"op": "plant_contrast", "layer": 2, "neuron": lo, "class_a": a, "class_b": b, "strength": 1.0},
              {"op": "wire", "layer": 3, "from_neuron": lo, "to_neuron": a, "delta": 1.5},
              {"op": "wire", "layer": 3, "from_neuron": lo, "to_neuron": b, "delta": -1.0}]
        return {"claim": f"fewer {a}->{b} mistakes", "edits_json": json.dumps(ed)}
    if L == 3:
        d = next(d for d in worst if lo <= d <= hi)
        return {"claim": f"digit {d} accuracy goes up",
                "edits_json": json.dumps([{"op": "prototype", "class": d, "alpha": 0.5}])}
    d = worst[0]
    return {"claim": f"layer 1 neuron {lo} starts firing for digit {d}",
            "edits_json": json.dumps([{"op": "plant_class", "layer": 1, "neuron": lo, "class": d, "strength": 1.0}])}


def review(text):
    rows = []
    for m in re.finditer(r"Editor (\d+), .*?(?=\nEditor |\nPick which)", text, re.S):
        block = m.group(0)
        ag = int(m.group(1))
        mm = re.search(r"cross-entropy [\d.]+ \(([+-][\d.]+)\)", block)
        if mm:
            rows.append((float(mm.group(1)), ag))
    rows.sort()
    send = [{"agents": [ag], "reason": f"measured cross-entropy change {d:+.4f} backs the claim"} for d, ag in rows if d < 0]
    reject = [{"agent": ag, "reason": f"measured cross-entropy change {d:+.4f} does not back the claim"}
              for d, ag in rows if d >= 0]
    return {"notes": "stand-in review: sent the candidates whose measured loss went down", "send": send,
            "reject": reject}


ROUND = [0]


def answer(system, user):
    if "You plan the work of" in system:
        # A report with no verdicts yet is the first round of a new run.
        ROUND[0] = 1 if "candidates and their verdicts" not in user else ROUND[0] + 1
        return snake_plan(ROUND[0]) if "Build games:" in user else plan(user, ROUND[0])
    if "You are one Haiku editor" in system:
        return edit(user)
    if "have each proposed a candidate" in system:
        return snake_review(user) if "apples per game" in user else review(user)
    return {"notes": "unknown role"}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if "count_tokens" in self.path:
            out = json.dumps({"input_tokens": 100}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        system = "\n".join(text_of(b.get("text", "")) if isinstance(b, dict) else str(b)
                           for b in (body.get("system") or []))
        msgs = body.get("messages", [])
        user = next((text_of(m["content"]) for m in msgs if m.get("role") == "user"), "")
        last = msgs[-1] if msgs else {}
        done = isinstance(last.get("content"), list) and any(
            isinstance(c, dict) and c.get("type") == "tool_result" for c in last["content"])
        tools = [t.get("name") for t in body.get("tools", [])]
        model = body.get("model", "")
        if done:
            block, stop = {"type": "text", "text": "done"}, "end_turn"
        else:
            payload = answer(system, user)
            if "StructuredOutput" in tools:
                block, stop = {"type": "tool_use", "id": "toolu_standin", "name": "StructuredOutput",
                               "input": payload}, "tool_use"
            else:
                block, stop = {"type": "text", "text": json.dumps(payload)}, "end_turn"
        n_in = len(system + user) // 4
        events = [("message_start", {"type": "message_start", "message": {
            "id": "msg_standin", "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "usage": {"input_tokens": n_in, "output_tokens": 1}}})]
        if block["type"] == "text":
            events += [("content_block_start", {"type": "content_block_start", "index": 0,
                                                "content_block": {"type": "text", "text": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "text_delta", "text": block["text"]}})]
        else:
            events += [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
                "type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
                           "type": "input_json_delta", "partial_json": json.dumps(block["input"])}})]
        events += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
                   ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                      "usage": {"output_tokens": 800}}),
                   ("message_stop", {"type": "message_stop"})]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for name, data in events:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
