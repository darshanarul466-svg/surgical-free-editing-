"""The real model: Qwen2.5-Coder 0.5B on a GPU.

LoRA here is a small hand-written version rather than a library, so that what a candidate changes is plain to
see: for each chosen layer and module, two small matrices A (rank x in) and B (out x rank), and the module's output
gets  + (x A^T B^T) * alpha / rank  added by a forward hook. B starts at zero, so a fresh candidate changes nothing.
Its change to the weight matrix is exactly  dW = B A * alpha / rank, which is what the weight-shift report measures
and what the judge adds to (or takes back from) the kept model.
"""
import math
import random

import torch
import torch.nn.functional as F

from .data import cut_at_stops
from .spec import MODULES

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"


def _module(layer, name):
    return getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, name)


class Lora:
    """One candidate's adapters, attached by forward hooks. detach() takes them off again."""

    def __init__(self, backend, cand, seed=0):
        self.backend, self.cand = backend, cand
        self.scale = cand["alpha"] / cand["rank"]
        self.p_drop = cand["dropout"]
        self.training = False
        g = torch.Generator().manual_seed(seed)
        self.A, self.B, self.hooks = {}, {}, []
        for L in cand["layers"]:
            for m in cand["modules"]:
                lin = backend.linears[(L, m)]
                out_f, in_f = lin.weight.shape
                a = torch.empty(cand["rank"], in_f)
                torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
                self.A[(L, m)] = a.to(backend.device).requires_grad_(True)
                self.B[(L, m)] = torch.zeros(out_f, cand["rank"], device=backend.device, requires_grad=True)
                self.hooks.append(lin.register_forward_hook(self._hook((L, m))))

    def _hook(self, key):
        def fn(mod, inp, out):
            x = inp[0].float()
            if self.training and self.p_drop > 0:
                x = F.dropout(x, self.p_drop)
            return out + ((x @ self.A[key].t()) @ self.B[key].t() * self.scale).to(out.dtype)
        return fn

    def params(self):
        return list(self.A.values()) + list(self.B.values())

    def deltas(self):
        """The change for every adapted module as its low-rank factors (A, B, scale) on the CPU, float32, so that
        dW = B @ A * scale. Factors are small enough to pass between processes; a dense dW for every module of
        every layer would be about 1.4 GB."""
        with torch.no_grad():
            return {k: (self.A[k].detach().float().cpu(), self.B[k].detach().float().cpu(), self.scale)
                    for k in self.A}

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


class HFBackend:
    def __init__(self, model_id=MODEL_ID, device=None, gen_batch=128, max_new_tokens=384, max_len=768):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.startswith("cuda:"):
            torch.cuda.set_device(int(self.device.split(":")[1]))
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        self._setup(model, model_id.split("/")[-1], gen_batch, max_new_tokens, max_len)

    @classmethod
    def from_objects(cls, model, tok, name, device="cpu", gen_batch=8, max_new_tokens=64, max_len=256):
        """For tests: a model and tokenizer built in memory, no download."""
        self = cls.__new__(cls)
        self.device, self.tok = device, tok
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self._setup(model, name, gen_batch, max_new_tokens, max_len)
        return self

    def _setup(self, model, name, gen_batch, max_new_tokens, max_len):
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.name = name
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.linears = {(i, m): _module(l, m) for i, l in enumerate(self.layers) for m in MODULES}
        # the starting weights, kept on the CPU, so "how far has each layer moved" is always measurable
        self.start = {k: v.weight.detach().to("cpu", copy=True) for k, v in self.linears.items()}
        self.gen_batch, self.max_new_tokens, self.max_len = gen_batch, max_new_tokens, max_len

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, problems, on_chunk=None, n=1, temperature=0.0):
        """Completions in problem order: n per problem (problem-major), greedy when temperature is 0. Batches are
        formed from prompts with the same stop strings and similar length. on_chunk(indices, texts) is called
        as each batch finishes, so tests can start on it while the next batch is generated."""
        items = [(i, s) for i in range(len(problems)) for s in range(n)]
        order = sorted(range(len(items)), key=lambda j: (tuple(problems[items[j][0]].stops),
                                                         len(problems[items[j][0]].prompt)))
        out = [""] * len(items)
        b = 0
        while b < len(order):
            stops = problems[items[order[b]][0]].stops
            e = b
            while e < len(order) and e - b < self.gen_batch and problems[items[order[e]][0]].stops == stops:
                e += 1
            idx = order[b:e]
            prompts = [problems[items[j][0]].prompt for j in idx]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            kw = dict(do_sample=False) if temperature <= 0 else dict(do_sample=True, temperature=temperature,
                                                                      top_p=0.95)
            gen = self.model.generate(**enc, **kw, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id, stop_strings=stops, tokenizer=self.tok)
            texts = [cut_at_stops(t, stops)
                     for t in self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            for j, t in zip(idx, texts):
                out[j] = t
            if on_chunk:
                on_chunk(idx, texts)
            b = e
        return out

    # ---------------------------------------------------------------- loss
    def _encode(self, problems):
        """Prompt + reference completion, with the prompt tokens masked out of the loss."""
        rows = []
        for p in problems:
            a = self.tok(p.prompt, add_special_tokens=False)["input_ids"]
            b = self.tok(p.reference, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
            ids = (a + b)[: self.max_len]
            lab = ([-100] * len(a) + b)[: self.max_len]
            rows.append((ids, lab))
        return rows

    def _batch_loss(self, rows):
        n = max(len(r[0]) for r in rows)
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (n - len(i)) + i for i, _ in rows], device=self.device)
        lab = torch.tensor([[-100] * (n - len(l)) + l for _, l in rows], device=self.device)
        att = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i, _ in rows], device=self.device)
        h = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
        # logits only where there is a label: the full vocabulary at every position would not fit on a T4
        h, y = h[:, :-1], lab[:, 1:]
        keep = y != -100
        logits = self.model.lm_head(h[keep]).float()
        return F.cross_entropy(logits, y[keep], reduction="sum"), int(keep.sum())

    @torch.no_grad()
    def loss_parts(self, problems, batch=16):
        """(summed loss, token count) over the reference solutions, teacher-forced."""
        rows, tot, n = self._encode(problems), 0.0, 0
        for b in range(0, len(rows), batch):
            s, k = self._batch_loss(rows[b:b + batch])
            tot, n = tot + float(s), n + k
        return tot, n

    def loss(self, problems):
        """Mean loss per token of the reference solutions."""
        tot, n = self.loss_parts(problems)
        return tot / max(n, 1)

    # ---------------------------------------------------------------- training a candidate
    def train(self, cand, problems, seed=0, on_step=None, micro=None):
        """Trains one LoRA candidate on top of the kept model. Returns the attached Lora (call detach() after)."""
        micro = micro or (8 if self.device.startswith("cuda") else 4)
        torch.manual_seed(seed)
        lora = Lora(self, cand, seed)
        opt = torch.optim.AdamW(lora.params(), lr=cand["lr"], weight_decay=cand["weight_decay"])
        warm, steps = cand["warmup_steps"], cand["steps"]
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / (warm + 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
        scaler = torch.amp.GradScaler("cuda", enabled=self.device.startswith("cuda"))
        rng = random.Random(seed)
        cache = {}

        def row(i):
            if i not in cache:
                cache[i] = self._encode([problems[i]])[0]
            return cache[i]
        lora.training = True
        losses = []
        for step in range(steps):
            batch = [row(rng.randrange(len(problems))) for _ in range(cand["batch_size"])]
            opt.zero_grad(set_to_none=True)
            tot_tok = sum(sum(1 for x in l if x != -100) for _, l in batch)
            step_loss = 0.0
            for b in range(0, len(batch), micro):
                s, _ = self._batch_loss(batch[b:b + micro])
                scaler.scale(s / max(tot_tok, 1)).backward()
                step_loss += float(s.detach())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora.params(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(step_loss / max(tot_tok, 1))
            if on_step and (step % 25 == 24 or step == steps - 1):
                on_step(step + 1, steps, sum(losses[-10:]) / len(losses[-10:]))
        lora.training = False
        return lora, losses

    # ---------------------------------------------------------------- applying and measuring changes
    def _dense(self, k, d):
        """dW on the model's device, float32, from (A, B, scale) factors or a dense tensor."""
        if isinstance(d, tuple):
            a, b, scale = d
            return (b.to(self.device, torch.float32) @ a.to(self.device, torch.float32)) * scale
        return d.to(self.device, torch.float32)

    @torch.no_grad()
    def apply(self, deltas):
        """Adds dW to the model's weights. Returns what to restore if the judge says no."""
        saved = {}
        for k, d in deltas.items():
            w = self.linears[k].weight
            saved[k] = w.detach().to("cpu", copy=True)
            w.add_(self._dense(k, d).to(w.dtype))
        return saved

    @torch.no_grad()
    def restore(self, saved):
        for k, w in saved.items():
            self.linears[k].weight.copy_(w.to(self.device))

    @torch.no_grad()
    def shift(self, deltas):
        """|dW| / |W| for each adapted (layer, module)."""
        return {k: float(self._dense(k, d).norm() / self.linears[k].weight.float().norm()) for k, d in deltas.items()}

    # ---------------------------------------------------------------- the round's work for one candidate
    def candidates(self, jobs, on_event=None, on_result=None):
        """Runs candidate jobs one after another on this one device (GPUPool runs them side by side)."""
        from .jobs import run_candidate
        out = []
        for j in jobs:
            r = run_candidate(self, j, lambda text: on_event and on_event(j["n"], text))
            if on_result:
                on_result(j, r)
            out.append(r)
        return out

    def forget(self, saved):
        pass

    def close(self):
        pass

    @torch.no_grad()
    def shift_from_start(self):
        """How far each layer's weights have moved from the original model, |W - W0| / |W0| per (layer, module)."""
        out = {}
        for k, lin in self.linears.items():
            w0 = self.start[k]
            d = (lin.weight.detach().float().cpu() - w0.float()).norm()
            if d > 0:
                out[k] = float(d / w0.float().norm())
        return out

    def save(self, path):
        self.model.save_pretrained(path, safe_serialization=True)
        self.tok.save_pretrained(path)
