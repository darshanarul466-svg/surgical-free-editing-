"""The real GPU code path (generation, loss, the hand-written LoRA, apply and restore, weight shifts) on a tiny
random Qwen2 built in memory, on the CPU. Needs torch, transformers and tokenizers; downloads nothing.
The tiny model is random, so its answers are nonsense: this checks the mechanics, not the quality."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from coderlab import execute, spec  # noqa: E402
from coderlab.backend_hf import HFBackend  # noqa: E402
from fixtures import small_sets  # noqa: E402


def tiny():
    sets = small_sets()
    corpus = [p.prompt + p.reference for ps in sets.values() for p in ps]
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<eos>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=24,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True)
    return HFBackend.from_objects(Qwen2ForCausalLM(cfg), tok, "tiny-random-qwen2"), sets


def tiny_backend(device="cpu"):
    """The builder a GPUPool worker calls in the pool test (on the CPU here)."""
    torch.set_num_threads(1)
    return tiny()[0]


def pool_check(sets):
    """Two workers, each with its own copy: generation is split and streamed back in order, candidates train side
    by side, and a change is added to (and taken back from) both copies."""
    from coderlab.pool import GPUPool
    single = tiny_backend()
    probs = sets["train"][:8] + sets["humaneval"][:4]
    want = single.generate(probs)
    pool = GPUPool("test_hf_tiny:tiny_backend", [{"device": "cpu"}, {"device": "cpu"}])
    try:
        seen = []
        got = pool.generate(probs, on_chunk=lambda idx, texts: seen.extend(idx))
        assert got == want and sorted(seen) == list(range(len(probs))), "split generation differs from one copy"
        assert abs(pool.loss(probs) - single.loss(probs)) < 1e-4
        samples = pool.generate(probs[:3], n=4, temperature=0.9)
        assert len(samples) == 12
        cand, err = spec.check({"name": "p", "why": "", "evidence": "", "layers": list(range(24)),
                                "modules": list(spec.MODULES), "rank": 4, "alpha": 8, "dropout": 0.0, "lr": 1e-3,
                                "steps": 10, "batch_size": 4, "warmup_steps": 1, "weight_decay": 0.0, "data": "all",
                                "data_criterion": ""})
        jobs = [{"n": n, "cand": cand, "data": sets["train"][:10], "seed": n, "eval": {"heldout": probs[:4]},
                 "loss": {"heldout": probs[:4]}} for n in (1, 2, 3)]
        done = []
        res = pool.candidates(jobs, on_result=lambda j, r: done.append(j["n"]))
        assert [r["n"] for r in res] == [1, 2, 3] and sorted(done) == [1, 2, 3]
        a, bb, scale = res[0]["deltas"][(0, "q_proj")]
        assert a.shape[0] == 4 and bb.shape[1] == 4, "the change should travel as rank-4 factors"
        l0 = pool.loss(probs)
        tok = pool.apply(res[0]["deltas"])
        l1 = pool.loss(probs)
        moved = pool.shift_from_start()
        assert moved and abs(l1 - l0) > 1e-6
        pool.restore(tok)
        assert abs(pool.loss(probs) - l0) < 1e-5 and not pool.shift_from_start()
        print(f"pool of 2 ok: split generation matches one copy, 3 candidates side by side, apply and restore on "
              f"both copies (loss {l0:.4f} -> {l1:.4f} -> back)")
    finally:
        pool.close()


def main():
    b, sets = tiny()
    assert b.n_layers == 24 and len(b.linears) == 24 * 7
    probs = sets["train"][:6]
    comps = b.generate(probs)
    assert len(comps) == 6 and all(isinstance(c, str) for c in comps)
    res = execute.run_all(probs, comps)
    print("generation ok; kinds on random weights:", execute.kinds(res))
    l0 = b.loss(sets["train"][:10])
    cand, err = spec.check({"name": "t", "why": "", "evidence": "", "layers": [0, 5, 23], "modules": ["q_proj", "v_proj", "down_proj"],
                            "rank": 4, "alpha": 8, "dropout": 0.0, "lr": 1e-3, "steps": 40, "batch_size": 4,
                            "warmup_steps": 2, "weight_decay": 0.0, "data": "all", "data_criterion": ""})
    assert err is None
    w_before = b.linears[(5, "v_proj")].weight.detach().clone()
    lora, losses = b.train(cand, sets["train"][:10], seed=1)
    l_with = b.loss(sets["train"][:10])
    print(f"loss on its 10 training problems: {l0:.3f} before, {l_with:.3f} with the LoRA "
          f"(training loss {losses[0]:.3f} -> {losses[-1]:.3f})")
    assert l_with < l0, "training did not lower the loss on its own data"
    # the hooks never touch the stored weights
    assert torch.equal(w_before, b.linears[(5, "v_proj")].weight)
    deltas = lora.deltas()
    assert set(deltas) == {(L, m) for L in (0, 5, 23) for m in ("q_proj", "v_proj", "down_proj")}
    lora.detach()
    assert abs(b.loss(sets["train"][:10]) - l0) < 1e-5, "detach did not take the LoRA off"
    # adding dW to the weights gives the same model as the hooks did
    saved = b.apply(deltas)
    l_applied = b.loss(sets["train"][:10])
    print(f"loss with dW added to the weights: {l_applied:.3f}")
    assert abs(l_applied - l_with) < 1e-3, (l_applied, l_with)
    sh = b.shift(deltas)
    moved = b.shift_from_start()
    assert set(moved) == set(deltas) and all(v > 0 for v in sh.values())
    b.restore(saved)
    assert abs(b.loss(sets["train"][:10]) - l0) < 1e-5 and not b.shift_from_start(), "restore was not exact"
    print("apply, restore and weight shifts ok:", {f"{k[0]}.{k[1]}": round(v, 5) for k, v in list(sh.items())[:3]})
    chunks = []
    many = b.generate(sets["train"][:3] + sets["humaneval"][:2], on_chunk=lambda idx, t: chunks.append(len(idx)))
    assert len(many) == 5 and sum(chunks) == 5 and len(chunks) >= 2, "MBPP and HumanEval must not share a batch"
    pool_check(sets)


if __name__ == "__main__":
    main()
