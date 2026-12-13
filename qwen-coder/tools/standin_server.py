#!/usr/bin/env python3
"""A local stand-in for the Claude API, to test the plumbing with no key and no cost. It is not a model.

It plays Opus and the Haikus with fixed, scripted rules: Opus proposes four candidates a round (KodCode data on
every module, Haiku-picked data, the model's own passing answers, and one with a learning rate outside the limit,
so you can see code drop it), the data Haiku picks problems whose text says
"string", the report Haiku names a pattern, and Opus sends every candidate whose held-out score went up.

  python3 tools/standin_server.py 8765 &
  ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=standin-no-real-key \\
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 python3 arch/receiver.py --brain --port 8792 &
  GFS_STREAM_URL=http://127.0.0.1:8792 GFS_STREAM_KEY=... python3 run.py --standin --rounds 2

Every reply is canned, so a run against it says nothing about how the real models would do.
"""
import http.server
import json
import re
import sys

ROUND = [0]


def text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))


def cand(name, layers, modules, rank, lr, steps, data, crit=""):
    return {"name": name, "why": f"stand-in: try {name}", "evidence": "the report", "layers": layers,
            "modules": modules, "rank": rank, "alpha": 2 * rank, "dropout": 0.05, "lr": lr, "steps": steps,
            "batch_size": 8, "warmup_steps": 5, "weight_decay": 0.0, "data": data, "data_criterion": crit}


def plan(user):
    ROUND[0] = 1 if "No candidates yet" in user else ROUND[0] + 1
    r = ROUND[0]
    return {"notes": f"stand-in lead, round {r}", "candidates": [
        cand(f"kodcode all modules r{r}", list(range(24)), ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"], 32, 3e-4, 60 + 20 * r, "kodcode"),
        cand(f"late mlp strings r{r}", list(range(16, 24)), ["gate_proj", "up_proj", "down_proj"], 16, 1e-4, 80,
             "haiku", "problems whose task mentions a string"),
        cand(f"own answers r{r}", list(range(24)), ["gate_proj", "up_proj", "down_proj"], 16, 2e-4, 40, "self"),
        cand(f"too hot r{r}", [5], ["o_proj"], 4, 0.01, 50, "failed"),
    ]}


def pick(user):
    ids = [int(m.group(1)) for m in re.finditer(r"^(\d+) \[(?:pass|fail|\?)\] (.*)$", user, re.M)
           if "string" in m.group(2)]
    return {"problem_ids": ids + [999999], "note": "stand-in: every task that mentions a string (and one bad id)"}


def report(user):
    shown = re.findall(r"^### (\S+) ", user, re.M)
    return {"patterns": [{"pattern": "returns None instead of computing the answer", "examples": shown[:3]},
                         {"pattern": "a made-up example", "examples": ["mbpp/0"]}],
            "summary": "stand-in: most failures return nothing"}


def review(user):
    send, reject = [], []
    for m in re.finditer(r"Candidate (\d+) .*?held-out [\d.]+% \(([+-][\d.]+)\)", user, re.S):
        n, d = int(m.group(1)), float(m.group(2))
        (send if d > 0 else reject).append({"candidate": n, "reason": f"held-out {d:+.1f}"})
    send.sort(key=lambda s: -float(s["reason"].split()[-1]))
    return {"notes": "stand-in review: sent what raised held-out", "send": send, "reject": reject}


def answer(system, user):
    if "propose LoRA candidates" in system:
        return plan(user)
    if "carry out its data choice" in system:
        return pick(user)
    if "read the failing answers" in system:
        return report(user)
    if "Decide which go to the judge" in system:
        return review(user)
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
