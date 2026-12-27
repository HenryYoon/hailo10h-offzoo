"""Gemma 4 E2B (text) -> Hailo HN, one chunk of consecutive blocks.

Port of the path wishlist369/gemma4-hailo10h uses for its released HEFs
(`g4conv.py --head chunk --fold scale --lnact --ple split`, MIT) onto the offzoo block dictionary.
The experimental options of the original (rotation, SmoothQuant, channel split, taps) are not ported.

Gemma specifics: sandwich norms, per-head QK-norm and V-norm, GELU-tanh MLP (double width on KV-shared
layers), the per-layer-embedding (PLE) branch, sliding and full attention, `layer_scalar`, and layers that
reuse the K/V of an earlier layer.

usage: python -m hailo10h_offzoo.models.gemma4 --model <dir> --ref-hn <Qwen2 fp.hn> --layers 3-5 --ctx 512 --out chunk/kv03
"""
import argparse
import json
import math

import numpy as np

from .. import blocks as B
from ..hn import Graph

SCOPE = "gemma4"
TYPES_ORDER = ("sliding_attention", "full_attention")


def build(model_dir, ref_hn, lo, hi, ctx, vocab_npz=(), ffsplit=6144):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    cfg = json.load(open(f"{model_dir}/config.json"))["text_config"]
    D, NH, NL, PLE = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"], cfg["hidden_size_per_layer_input"]
    HD = {"sliding_attention": cfg["head_dim"], "full_attention": cfg["global_head_dim"]}
    TYPES = cfg["layer_types"]
    first_shared = NL - cfg["num_kv_shared_layers"]
    blocks = list(range(lo, hi + 1))
    st = safe_open(f"{model_dir}/model.safetensors", "pt")
    W = lambda k: st.get_tensor(f"model.language_model.{k}").float().numpy()

    # KV sharing: a shared layer reads the K/V of the last layer of its type before `first_shared`
    prev = TYPES[:first_shared]
    kv_src = {i: (len(prev) - 1 - prev[::-1].index(TYPES[i]) if i >= first_shared else i) for i in range(NL)}
    kv_ext = sorted({kv_src[i] for i in blocks if kv_src[i] not in blocks})             # K/V this chunk receives
    kv_out = sorted({kv_src[j] for j in range(NL) if kv_src[j] in blocks and j not in blocks and kv_src[j] != j})   # K/V it hands on
    chunk = lo > 0

    g = Graph(SCOPE, ctx, ref_hn, cfg["rms_norm_eps"])
    vocab_ids = None
    if chunk:
        res = g.input(D, "hidden_in")
    else:                                    # first chunk: the DFC emulates the embedding lookup from token ids
        res = g.input(D, "inputs_embeds", "embedding")
        emb = W("embed_tokens.weight") * math.sqrt(D)
        if vocab_npz:                        # keep only the rows calibration and reference actually use
            ids = np.concatenate([np.load(f)["in__ids"].reshape(-1) for f in vocab_npz])
            vocab_ids = np.unique(np.concatenate([[0, 1, 2], ids])).astype(np.int64)
            emb = emb[vocab_ids]
        g.params[f"{g.nm(res)}/embed:0"] = emb.astype(np.float32)

    rot = Gemma4TextRotaryEmbedding(AutoConfig.from_pretrained(model_dir).get_text_config())
    theta, mask, cos, sin = {}, {}, {}, {}
    for t in TYPES_ORDER:
        inv = getattr(rot, f"{t}_inv_freq").float().numpy()
        theta[t] = np.concatenate([inv, inv]).astype(np.float32)
        assert getattr(rot, f"{t}_attention_scaling") == 1.0
        if any(TYPES[i] == t for i in blocks):
            mask[t] = B.mask_input(g, NH, f"mask_{t}")
            cos[t], sin[t] = B.rope_inputs(g, HD[t], theta[t], [("k", 1), ("q", NH)], tag=f"_{t}")
    ple_in = {i: g.input(PLE, f"ple_{i}") for i in blocks}
    KR, VN, KR_OUT, VN_OUT = {}, {}, {}, {}
    for src in kv_ext:
        k_in = g.input(HD[TYPES[src]], f"kv_k_{src}")
        v_in = g.input(HD[TYPES[src]], f"kv_v_{src}")
        # an input wired straight into a matmul sends the optimizer down a path that needs ~29 GB; an identity
        # multiply gives it the same entry as a regular block
        KR[src] = g.scale(f"kv_k_{src}_w", k_in, 1.0)
        VN[src] = g.scale(f"kv_v_{src}_w", v_in, 1.0)

    def kv_branch(b, p, ln1, t, sfx):
        hd = HD[t]
        k = g.conv(b + "k_proj" + sfx, ln1, W(p + "self_attn.k_proj.weight"))
        v = g.conv(b + "v_proj" + sfx, ln1, W(p + "self_attn.v_proj.weight"))
        ks = g.scale(b + "k_norm" + sfx + "_w", g.rms(b + "k_norm" + sfx, k, groups=1), W(p + "self_attn.k_norm.weight"))
        # blocks.rope names its layers <name>_rot/_cos/_sin/_rope; the original puts the suffix last (k_rot_out)
        r = ("block0__feature_shuffle1", "block0__ew_mult1", "block0__ew_mult3", "block0__ew_add1")
        sh = g.add(b + "k_rot" + sfx, "feature_shuffle", [ks], hd, role=r[0], params={"groups": 1, "groups_slice": [hd // 2, hd, 1]})
        c = g.ew(b + "k_cos" + sfx, "ew_mult", ks, cos[t]["k"], r[1])
        s = g.ew(b + "k_sin" + sfx, "ew_mult", sh, sin[t]["k"], r[2])
        kr = g.ew(b + "k_rope" + sfx, "ew_add", c, s, r[3])
        vn = g.scale(b + "v_norm" + sfx + "_w", g.rms(b + "v_norm" + sfx, v, groups=1), 1.0)   # identity: keeps the 16->8 bit step off the matmul input
        return kr, vn

    for i in blocks:
        t, hd = TYPES[i], HD[TYPES[i]]
        p, b = f"layers.{i}.", f"block{i}__"
        ln1 = B.norm_gain(g, b + "ln_in", res, W(p + "input_layernorm.weight"))
        q = g.conv(b + "q_proj", ln1, W(p + "self_attn.q_proj.weight"))
        q = g.scale(b + "q_norm_w", g.rms(b + "q_norm", q, groups=NH), np.tile(W(p + "self_attn.q_norm.weight"), NH))
        q = B.rope(g, b + "q", q, cos[t]["q"], sin[t]["q"], NH, hd, "q")
        if kv_src[i] == i:
            KR[i], VN[i] = kv_branch(b, p, ln1, t, "")
            if i in kv_out:
                # a fan-out on the matmul inputs makes the DFC insert a signed output + shortcut and the block
                # collapses, so the shared K/V output gets its own duplicate branch
                KR_OUT[i], VN_OUT[i] = kv_branch(b, p, ln1, t, "_out")
        av = B.attention_core(g, b, i, q, KR[kv_src[i]], VN[kv_src[i]], mask[t], NH, hd, NH)
        o = g.conv(b + "o_proj", av, W(p + "self_attn.o_proj.weight"))
        o = g.scale(b + "post_attn_w", g.rms(b + "post_attn_norm", o), W(p + "post_attention_layernorm.weight"))
        h1 = g.ew(b + "res_attn", "ew_add", res, o, "block0__ew_add4")
        ln2 = B.norm_gain(g, b + "ln_ffn", h1, W(p + "pre_feedforward_layernorm.weight"))
        dn = B.gated_mlp(g, b, ln2, W(p + "mlp.gate_proj.weight"), W(p + "mlp.up_proj.weight"), W(p + "mlp.down_proj.weight"), act="gelu", split=ffsplit)
        fs = g.scale(b + "post_ffn_w", g.rms(b + "post_ffn_norm", dn), W(p + "post_feedforward_layernorm.weight"))
        h2 = g.ew(b + "res_ffn", "ew_add", h1, fs, "block0__ew_add5")
        # PLE: the table lookup stays on the host, the gate and projection run on the chip
        pg = g.conv(b + "ple_gate", h2, W(p + "per_layer_input_gate.weight"), act="gelu", role="block0__conv6")
        pm = g.ew(b + "ple_mul", "ew_mult", pg, ple_in[i], "block0__ew_mult5")
        pp = g.conv(b + "ple_proj", pm, W(p + "per_layer_projection.weight"))
        ps = g.scale(b + "ple_w", g.rms(b + "ple_norm", pp), W(p + "post_per_layer_input_norm.weight"))
        h3 = g.ew(b + "res_ple", "ew_add", h2, ps, "block0__ew_add5")
        res = g.scale(b + "layer_scalar", h3, float(W(p + "layer_scalar")[0]))

    outs = [res] + [n for src in kv_out for n in (KR_OUT[src], VN_OUT[src])]
    hn = g.finalize(outs)
    meta = {"blocks": blocks, "ctx": ctx, "rot": False, "split": [], "chunk": chunk, "kv_ext": kv_ext, "kv_out": kv_out,
            "ls_out": 1.0, "head": "chunk", "perm": None, "out_perm": False,
            "vocab_ids": vocab_ids.tolist() if vocab_ids is not None else None, "ple": PLE, "ple_mode": "split",
            "inputs": g.input_map(), "outputs": [g.nm(o) for o in outs], "theta": {k: v.tolist() for k, v in theta.items()}}
    return g, hn, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ref-hn", required=True)
    ap.add_argument("--layers", default="3-5"); ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--vocab", default="", help="comma-separated npz files whose token ids define the compressed vocabulary (first chunk only)")
    ap.add_argument("--ffsplit", type=int, default=6144)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    g, hn, meta = build(a.model, a.ref_hn, lo, hi, a.ctx, [f for f in a.vocab.split(",") if f], a.ffsplit)
    g.save(a.out, hn)
    json.dump(meta, open(f"{a.out}_meta.json", "w"), indent=1)
    print(g.summary(), "inputs", list(meta["inputs"]))


if __name__ == "__main__":
    main()
