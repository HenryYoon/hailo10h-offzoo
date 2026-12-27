"""Llama-style decoders (RMSNorm with gain, RoPE, grouped-query attention, SwiGLU): TinyStories-LLaMA2, SmolLM2,
Qwen2 / Qwen2.5 (the same block with biases on the q/k/v projections), ...

build : python -m hailo10h_offzoo.models.llama --model <hf dir> --ref-hn <reference .hn> --layers 0-3 --ctx 512 --out chunk/t00
"""
import argparse
import json

import numpy as np

from .. import blocks as B
from ..hn import Graph

SCOPE = "llama"


class LlamaRef:
    """Plain-torch reference forward with the intermediates the chunks need."""

    def __init__(self, model_dir):
        import torch
        from safetensors import safe_open
        self.torch = torch
        self.cfg = cfg = json.load(open(f"{model_dir}/config.json"))
        st = safe_open(f"{model_dir}/model.safetensors", "pt")
        keys = list(st.keys())
        self.W = lambda k: st.get_tensor("model." + k).float()
        self.bias = lambda k: st.get_tensor("model." + k).float() if "model." + k in keys else None     # Qwen2: q/k/v
        self.D = cfg["hidden_size"]; self.NH = cfg["num_attention_heads"]; self.KVH = cfg.get("num_key_value_heads") or self.NH
        self.NL = cfg["num_hidden_layers"]; self.hd = self.D // self.NH; self.eps = cfg["rms_norm_eps"]
        self.emb = self.W("embed_tokens.weight"); self.final_w = self.W("norm.weight")
        self.lm_head = st.get_tensor("lm_head.weight").float() if "lm_head.weight" in keys else self.emb
        inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, self.hd, 2).float() / self.hd))
        self.theta = torch.cat([inv, inv])                       # rotate-half layout [hd]

    def rms(self, x, w):
        return x * self.torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos):                                      # x [T, heads, hd]
        torch = self.torch
        ang = pos[:, None].float() * self.theta[None, :]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        h = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin

    def layer(self, i, h, nadd=None, gate=None, probe=None):
        torch = self.torch; W = self.W; p = f"layers.{i}."; T = h.shape[0]
        n = self.rms(h, W(p + "input_layernorm.weight"))
        if nadd is not None: n = n * gate + nadd
        lin = lambda name: n @ W(p + f"self_attn.{name}.weight").T + (0 if self.bias(p + f"self_attn.{name}.bias") is None else self.bias(p + f"self_attn.{name}.bias"))
        q = lin("q_proj").view(T, self.NH, self.hd); k = lin("k_proj").view(T, self.KVH, self.hd); v = lin("v_proj").view(T, self.KVH, self.hd)
        if probe is not None: probe["q"], probe["k"] = q, k           # before RoPE
        pos = torch.arange(T); q, k = self.rope(q, pos), self.rope(k, pos)
        g = self.NH // self.KVH
        k = k.repeat_interleave(g, dim=1); v = v.repeat_interleave(g, dim=1)
        s = torch.einsum("thd,shd->hts", q, k) * self.hd ** -0.5 + torch.triu(torch.full((T, T), float("-inf")), 1)
        h = h + torch.einsum("hts,shd->thd", s.softmax(-1), v).reshape(T, -1) @ W(p + "self_attn.o_proj.weight").T
        m = self.rms(h, W(p + "post_attention_layernorm.weight"))
        x = torch.nn.functional.silu(m @ W(p + "mlp.gate_proj.weight").T) * (m @ W(p + "mlp.up_proj.weight").T)
        if probe is not None: probe["prod"] = x
        return h + x @ W(p + "mlp.down_proj.weight").T

    def run(self, ids, lo=0, hi=None, first_fix=False):
        """returns hidden before block lo, hidden after block hi, {} (no host-carried state).

        With first_fix the chunk is run the way a `--first-token-fix` graph runs it: the first token enters as
        zeros, and in every block its normalized input is gated off and replaced by `nfix_i`, the real model's
        value, so Q/K/V of the first token come out as in the real model. Later tokens are unchanged (they only
        see the first token through its K/V). The first token's own output is then meaningless; the real one is
        returned as `out0`."""
        torch = self.torch
        with torch.no_grad():
            hi = self.NL - 1 if hi is None else hi
            h = self.emb[torch.as_tensor(ids)]; hin = None; n0 = {}
            for i in range(hi + 1):
                if i == lo: hin = h.clone()
                if i >= lo: n0[i] = self.rms(h[0], self.W(f"layers.{i}.input_layernorm.weight"))
                h = self.layer(i, h)
            if not first_fix:
                return hin, h, {}
            hin[0] = 0; g = hin.clone(); junk = []
            gate = torch.ones(len(ids), 1); gate[0] = 0
            for i in range(lo, hi + 1):
                nadd = torch.zeros_like(g); nadd[0] = n0[i]
                g = self.layer(i, g, nadd, gate); junk.append(float(g[0].abs().max()))
            nfix = {i: n0[i] for i in range(lo, hi + 1)}
            assert len(ids) == 1 or float((g[1:] - h[1:]).abs().max()) <= 1e-3 * float(h[1:].abs().max()), "first-token fix changed later tokens"
        return hin, g, {"nfix": nfix, "out0": h[0].clone(), "junk_absmax": junk}

    def logits(self, h_last):
        return self.rms(h_last, self.final_w) @ self.lm_head.T


BALANCE_TEXT = ("The committee met on Tuesday to review the budget. Revenue rose 4.2% in 2023, while costs fell.\n\n"
                "def mean(xs):\n    return sum(xs) / len(xs)\n\nQ: What is the capital of France?\nA: Paris, of course! "
                "She opened the door slowly; the room was dark, and somewhere a clock was ticking. ") * 2


def balance(R, model_dir, lo, hi):
    """Exact per-channel rescalings that even out what the 8-bit tensors have to hold. Returns two dicts by block:

    qk[i]  [NH*hd]: q is multiplied by it, k divided. q.k does not change when a channel of q is scaled by a and
        the same channel of k by 1/a (the two channels of a RoPE pair share one scale, so the rotation commutes
        with it). Qwen2's q_proj/k_proj carry biases two orders of magnitude above the signal (layer 0 k_proj:
        |bias| up to 130, signal std 0.35). The matmul inputs are 8-bit with one range per tensor, so those few
        channels set the step and the rest of the signal falls below it. Each pair is scaled to the geometric
        mean of its q and k ranges.
    mlp[i] [ff]: up_proj rows are divided by it, down_proj columns multiplied. silu(gate)*up is heavy-tailed
        (Qwen2.5-0.5B: max 8, rms 0.1) and is the 8-bit input of down_proj; this is the usual cross-layer
        equalization between that product and the down_proj columns.

    Ranges are measured on a short built-in text; the first token is left out (see --first-token-fix)."""
    import torch
    from transformers import AutoTokenizer
    from ..calib import start_token
    tok = AutoTokenizer.from_pretrained(model_dir); sid = start_token(tok)
    ids = tok(BALANCE_TEXT, add_special_tokens=False)["input_ids"]; ids = ([sid] if ids[0] != sid else []) + ids
    NH, KV, hd = R.NH, R.KVH, R.hd; qk, mlp = {}, {}
    with torch.no_grad():
        h = R.emb[torch.as_tensor(ids)]
        for i in range(hi + 1):
            pr = {}; h = R.layer(i, h, probe=pr)
            if i < lo: continue
            rq = pr["q"][1:].abs().amax(0).view(NH, 2, hd // 2).amax(1)                           # [NH, hd/2] per RoPE pair
            rk = pr["k"][1:].abs().amax(0).view(KV, 2, hd // 2).amax(1).repeat_interleave(NH // KV, 0)
            qk[i] = (rk / rq.clamp_min(1e-6)).sqrt().clamp(1 / 64, 64).repeat(1, 2).reshape(-1).numpy()
            wd = R.W(f"layers.{i}.mlp.down_proj.weight").abs().amax(0)
            mlp[i] = (pr["prod"][1:].abs().amax(0).clamp_min(1e-6) / wd.clamp_min(1e-9)).sqrt().numpy()
            mlp[i] = mlp[i] / np.exp(np.log(mlp[i]).mean())                                       # keep the overall scale
    return qk, mlp


def build(model_dir, ref_hn, lo, hi, ctx, per_block_inputs=False, expand_kv=True, first_fix=False, taps=False, balance_qk=False, balance_mlp=False):
    R = LlamaRef(model_dir)
    W = lambda k: R.W(k).numpy()
    bias = lambda k, s=1.0: None if R.bias(k) is None else R.bias(k).numpy() * s
    D, NH, KVH, hd = R.D, R.NH, R.KVH, R.hd
    blocks = list(range(lo, hi + 1))
    # Grouped-query attention is undone here: K and V are projected once per query head (rows of k_proj / v_proj
    # repeated), so the matmuls need no input_tiles. With narrow K/V the compiler implements the cached matmul
    # through a transpose, and on the chip that path combined with input_tiles reads the cache wrongly (outputs
    # depend on stale cache rows; measured on TinyStories-25M and Qwen2.5-0.5B). LFM2 (512-wide K) is not affected.
    KV0 = KVH
    if expand_kv: KVH = NH
    kvw = lambda w: w if w is None or KVH == KV0 else np.repeat(w.reshape(KV0, hd, -1), NH // KV0, axis=0).reshape(NH * hd, *w.shape[1:])
    g = Graph(SCOPE, ctx, ref_hn, R.eps)
    assert not balance_qk or expand_kv, "balance_qk needs one K row per query head"
    bal, mbal = balance(R, model_dir, lo, hi) if balance_qk or balance_mlp else ({}, {})
    if not balance_qk: bal = {}
    if not balance_mlp: mbal = {}
    ibal = lambda i: None if i not in bal else 1.0 / bal[i]
    sc = lambda w, a: w if w is None or a is None else w * a.reshape(-1, *([1] * (w.ndim - 1)))
    res = g.input(D, "hidden_in")
    # Mask and RoPE tables are shared by the blocks of a chunk. Keep chunks to 2-3 blocks: with 4 blocks the shared
    # inputs have to cross too many context boundaries and allocation fails ("Did not find i/o hw node").
    # per_block_inputs gives every block its own copies; that compiles, but 5 streams per block soon exceed what
    # the firmware accepts when the network group is activated (BURST_CREDITS_TASK_STATUS_TOO_MANY_ACTIONS at 21).
    if not per_block_inputs:
        mask = B.mask_input(g, NH, "mask_full")
        cos, sin = B.rope_inputs(g, hd, R.theta.numpy(), [("k", KVH), ("q", NH)], tag="_full")
    tapped = []                                                  # debug outputs (--taps): where a quantized chunk loses accuracy
    gate = g.input(D, "tok_gate") if first_fix else None         # 0 for the first token of a sequence, 1 otherwise
    for i in blocks:
        p, b = f"layers.{i}.", f"block{i}__"
        if per_block_inputs:
            mask = B.mask_input(g, NH, f"mask_full_b{i}")
            cos, sin = B.rope_inputs(g, hd, R.theta.numpy(), [("k", KVH), ("q", NH)], tag=f"_full_b{i}")
        ln1 = B.norm_gain(g, b + "ln_in", res, W(p + "input_layernorm.weight"))
        if first_fix:
            # The first token of a sequence carries a residual two orders of magnitude larger than every other
            # token (SmolLM2-135M: ~20000 against ~150 from block 11 on; Qwen2.5-0.5B: ~1700 against ~15), whatever
            # the token is. One quantization range cannot hold both. Its Q/K/V are constants once the first token
            # is fixed, so the host feeds zeros for that token and supplies its normalized input here instead: the
            # gate removes what the chip computed for it, nfix_i puts the real value in (see LlamaRef.run).
            # Correcting by a difference instead (no gate) fails on the chip: the first token is an attention sink,
            # and the small mismatch between the float and the quantized junk shifts every later token's attention.
            ln1 = g.ew(b + "nfix_add", "ew_add", g.ew(b + "ngate_mul", "ew_mult", ln1, gate, "block0__ew_mult5"), g.input(D, f"nfix_{i}"), "block0__ew_add4")
        # no Q/K/V norms: the 1/sqrt(hd) attention scaling is folded into q_proj, and v_proj feeds matmul2 directly,
        # so it must be quantized with an 8-bit output
        q = B.rope(g, b + "q", g.conv(b + "q_proj", ln1, sc(W(p + "self_attn.q_proj.weight") * hd ** -0.5, bal.get(i)), bias=sc(bias(p + "self_attn.q_proj.bias", hd ** -0.5), bal.get(i))), cos["q"], sin["q"], NH, hd, "q")
        k = B.rope(g, b + "k", g.conv(b + "k_proj", ln1, sc(kvw(W(p + "self_attn.k_proj.weight")), ibal(i)), role="block0__conv1", bias=sc(kvw(bias(p + "self_attn.k_proj.bias")), ibal(i))), cos["k"], sin["k"], KVH, hd, "k")
        v = g.conv(b + "v_proj", ln1, kvw(W(p + "self_attn.v_proj.weight")), role="block0__conv3", bias=kvw(bias(p + "self_attn.v_proj.bias")))
        av = B.attention_core(g, b, i, q, k, v, mask, NH, hd, NH // KVH)
        h1 = g.ew(b + "res_attn", "ew_add", res, g.conv(b + "o_proj", av, W(p + "self_attn.o_proj.weight"), role="block0__conv5"), "block0__ew_add4")
        ln2 = B.norm_gain(g, b + "ln_ffn", h1, W(p + "post_attention_layernorm.weight"))
        ms = mbal.get(i, 1.0)
        dn = B.gated_mlp(g, b, ln2, W(p + "mlp.gate_proj.weight"), W(p + "mlp.up_proj.weight") / np.reshape(ms, (-1, 1)), W(p + "mlp.down_proj.weight") * ms, act="silu")
        res = g.ew(b + "res_ffn", "ew_add", h1, dn, "block0__ew_add5")
        tapped += [(f"b{i}.norm1", ln1), (f"b{i}.attn", av), (f"b{i}.res_attn", h1), (f"b{i}.norm2", ln2), (f"b{i}.mlp", dn), (f"b{i}.res", res)]
    if taps: tapped = [(n, x) for n, x in tapped if x != res]
    hn = g.finalize([res] + ([x for _, x in tapped] if taps else []))
    meta = {"blocks": blocks, "ctx": ctx, "head": "chunk", "D": D, "NH": NH, "KVH": KVH, "hd": hd, "conv_blocks": [],
            "has_attn": True, "first_fix": first_fix, "balance_qk": balance_qk, "balance_mlp": balance_mlp, "theta": R.theta.tolist(), "inputs": g.input_map(), "outputs": {"hidden": g.nm(f"output_{res}")}}
    if taps: meta["taps"] = [n for n, _ in tapped]
    return g, hn, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ref-hn", required=True)
    ap.add_argument("--layers", default="0-3"); ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--out", required=True)
    ap.add_argument("--per-block-inputs", action="store_true")
    ap.add_argument("--keep-gqa", action="store_true", help="keep grouped K/V heads (input_tiles); see build()")
    ap.add_argument("--balance-qk", action="store_true", help="even out q/k channel ranges (models with q/k biases); see balance()")
    ap.add_argument("--balance-mlp", action="store_true", help="equalize the gate*up product against down_proj; see balance()")
    ap.add_argument("--taps", action="store_true", help="debug: also output the intermediate tensors of every block")
    ap.add_argument("--first-token-fix", action="store_true", help="keep the first token's huge residual off the chip; see build()")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    g, hn, meta = build(a.model, a.ref_hn, lo, hi, a.ctx, a.per_block_inputs, expand_kv=not a.keep_gqa, first_fix=a.first_token_fix, taps=a.taps, balance_qk=a.balance_qk, balance_mlp=a.balance_mlp)
    g.save(a.out, hn); json.dump(meta, open(f"{a.out}_meta.json", "w"))
    print(g.summary(), "inputs", list(meta["inputs"]), "outputs", list(meta["outputs"]))


if __name__ == "__main__":
    main()
