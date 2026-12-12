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
        """dW for every adapted module, on the CPU, float32."""
        with torch.no_grad():
            return {k: (self.B[k] @ self.A[k] * self.scale).float().cpu() for k in self.A}

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


class HFBackend:
    def __init__(self, model_id=MODEL_ID, device=None, gen_batch=32, max_new_tokens=384, max_len=768):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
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
    def generate(self, problems, on_batch=None):
        """Greedy completions, in problem order. Batches are formed from prompts of similar length."""
        order = sorted(range(len(problems)), key=lambda i: len(problems[i].prompt))
        out = [""] * len(problems)
        for b in range(0, len(order), self.gen_batch):
            idx = order[b:b + self.gen_batch]
            prompts = [problems[i].prompt for i in idx]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id, stop_strings=problems[idx[0]].stops,
                                      tokenizer=self.tok)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, t in zip(idx, texts):
                out[i] = cut_at_stops(t, problems[i].stops)
            if on_batch:
                on_batch(min(b + self.gen_batch, len(order)), len(order))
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
    def loss(self, problems, batch=8):
        """Mean loss per token of the reference solutions (teacher-forced)."""
        rows, tot, n = self._encode(problems), 0.0, 0
        for b in range(0, len(rows), batch):
            s, k = self._batch_loss(rows[b:b + batch])
            tot, n = tot + float(s), n + k
        return tot / max(n, 1)

    # ---------------------------------------------------------------- training a candidate
    def train(self, cand, problems, seed=0, on_step=None, micro=4):
        """Trains one LoRA candidate on top of the kept model. Returns the attached Lora (call detach() after)."""
        torch.manual_seed(seed)
        lora = Lora(self, cand, seed)
        opt = torch.optim.AdamW(lora.params(), lr=cand["lr"], weight_decay=cand["weight_decay"])
        warm, steps = cand["warmup_steps"], cand["steps"]
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / (warm + 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rows = self._encode(problems)
        rng = random.Random(seed)
        lora.training = True
        losses = []
        for step in range(steps):
            batch = [rows[rng.randrange(len(rows))] for _ in range(cand["batch_size"])]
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
            if on_step and (step % 10 == 9 or step == steps - 1):
                on_step(step + 1, steps, sum(losses[-10:]) / len(losses[-10:]))
        lora.training = False
        return lora, losses

    # ---------------------------------------------------------------- applying and measuring changes
    @torch.no_grad()
    def apply(self, deltas):
        """Adds dW to the model's weights. Returns what to restore if the judge says no."""
        saved = {}
        for k, d in deltas.items():
            w = self.linears[k].weight
            saved[k] = w.detach().to("cpu", copy=True)
            w.add_(d.to(w.device, w.dtype))
        return saved

    @torch.no_grad()
    def restore(self, saved):
        for k, w in saved.items():
            self.linears[k].weight.copy_(w.to(self.device))

    def shift(self, deltas):
        """|dW| / |W| for each adapted (layer, module)."""
        return {k: float(d.norm() / self.linears[k].weight.float().norm().cpu()) for k, d in deltas.items()}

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
