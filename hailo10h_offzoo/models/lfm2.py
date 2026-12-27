"""LFM2 (LiquidAI) -> Hailo HN, one chunk of consecutive blocks.

LFM2 mixes two block types: a gated causal conv (kernel 3 over tokens) and GQA attention with QK-norm.
Both are pre-norm, followed by a SwiGLU MLP. The embedding lookup, the final norm and lm_head stay on the host.

usage: python -m hailo10h_offzoo.models.lfm2 --model <dir> --ref-hn <Qwen2 fp.hn> --layers 0-2 --ctx 512 --out chunk/c00
"""
import argparse
import json

import numpy as np

from .. import blocks as B
from ..hn import Graph
from .lfm2_ref import LfmRef

SCOPE = "lfm2"


def build(model_dir, ref_hn, lo, hi, ctx, state_tap="scale", taps=False):
    R = LfmRef(model_dir)
    W = lambda k: R.W(k).numpy()
    D, NH, KVH, hd = R.D, R.NH, R.KVH, R.hd
    blocks = list(range(lo, hi + 1))
    g = Graph(SCOPE, ctx, ref_hn, R.eps)

    res = g.input(D, "hidden_in")
    has_attn = any(R.types[i] != "conv" for i in blocks)
    if has_attn:
        mask = B.mask_input(g, NH, "mask_full")
        cos, sin = B.rope_inputs(g, hd, R.theta.numpy(), [("k", KVH), ("q", NH)], tag="_full")

    states, tapped = [], []                                      # tapped: debug outputs (--taps)
    for i in blocks:
        p, b = f"layers.{i}.", f"block{i}__"
        ln1 = B.norm_gain(g, b + "ln_in", res, W(p + "operator_norm.weight"))
        if R.types[i] == "conv":
            op, st = B.causal_conv3_gate(g, b, i, ln1, W(p + "conv.in_proj.weight"), W(p + "conv.conv.weight")[:, 0, :],
                                         W(p + "conv.out_proj.weight"), tap=state_tap)
            states.append((i, st))
        else:
            q = g.conv(b + "q_proj", ln1, W(p + "self_attn.q_proj.weight"))
            # the 1/sqrt(hd) attention scaling is folded into the q-norm gain
            q = g.scale(b + "q_norm_w", g.rms(b + "q_norm", q, groups=NH), np.tile(W(p + "self_attn.q_layernorm.weight"), NH) * hd ** -0.5)
            q = B.rope(g, b + "q", q, cos["q"], sin["q"], NH, hd, "q")
            k = g.conv(b + "k_proj", ln1, W(p + "self_attn.k_proj.weight"), role="block0__conv1")
            k = g.scale(b + "k_norm_w", g.rms(b + "k_norm", k, groups=KVH), np.tile(W(p + "self_attn.k_layernorm.weight"), KVH))
            k = B.rope(g, b + "k", k, cos["k"], sin["k"], KVH, hd, "k")
            # LFM2 has no V-norm: V goes from the projection straight into matmul2, so v_proj must be quantized
            # with an 8-bit output (a 16-bit one stops the optimizer with "does not support shift delta")
            v = g.conv(b + "v_proj", ln1, W(p + "self_attn.v_proj.weight"), role="block0__conv3")
            av = B.attention_core(g, b, i, q, k, v, mask, NH, hd, NH // KVH)
            op = g.conv(b + "o_proj", av, W(p + "self_attn.out_proj.weight"), role="block0__conv5")
        h1 = g.ew(b + "res_attn", "ew_add", res, op, "block0__ew_add4")
        ln2 = B.norm_gain(g, b + "ln_ffn", h1, W(p + "ffn_norm.weight"))
        dn = B.gated_mlp(g, b, ln2, W(p + "feed_forward.w1.weight"), W(p + "feed_forward.w3.weight"), W(p + "feed_forward.w2.weight"), act="silu")
        res = g.ew(b + "res_ffn", "ew_add", h1, dn, "block0__ew_add5")
        tapped += [(f"b{i}.norm1", ln1), (f"b{i}.op", op), (f"b{i}.res_op", h1), (f"b{i}.norm2", ln2), (f"b{i}.mlp", dn), (f"b{i}.res", res)]

    tapped = [(n, x) for n, x in tapped if x != res] if taps else []
    outs = [res] + [n for _, n in states] + [x for _, x in tapped]
    hn = g.finalize(outs)
    meta = {"blocks": blocks, "ctx": ctx, "head": "chunk", "D": D, "NH": NH, "KVH": KVH, "hd": hd,
            "conv_blocks": [i for i, _ in states], "has_attn": has_attn, "theta": R.theta.tolist(),
            "inputs": g.input_map(),
            "outputs": {"hidden": g.nm(f"output_{res}"), **{f"cs_{i}": g.nm(f"output_{n}") for i, n in states}}}
    if taps: meta["taps"] = [f"cs_{i}" for i, _ in states] + [n for n, _ in tapped]
    return g, hn, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ref-hn", required=True)
    ap.add_argument("--layers", default="0-2"); ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state-tap", choices=["scale", "direct"], default="scale")
    ap.add_argument("--taps", action="store_true", help="debug: also output the intermediate tensors of every block")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    g, hn, meta = build(a.model, a.ref_hn, lo, hi, a.ctx, a.state_tap, a.taps)
    g.save(a.out, hn)
    json.dump(meta, open(f"{a.out}_meta.json", "w"))
    print(g.summary(), "inputs", list(meta["inputs"]), "outputs", list(meta["outputs"]))


if __name__ == "__main__":
    main()
