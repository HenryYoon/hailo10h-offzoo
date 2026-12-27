"""microGPT (Karpathy's character-level GPT: 1 layer, 4 heads, width 16, context 16) -> Hailo HN.

The smallest rung: learned position embeddings (added on the host), parameter-free RMSNorm in three places,
plain attention without RoPE or QK-norm, a ReLU MLP, and lm_head on the chip (27 outputs).

The model directory holds `config.json` and `weights.npz` (a PyTorch state_dict saved with numpy).

build : python -m hailo10h_offzoo.models.microgpt build --model <dir> --ref-hn <Qwen2 fp.hn> --out chunk/m00
score : python -m hailo10h_offzoo.models.microgpt score --model <dir> --dir <hef dir> --eval eval_prefixes.json     (on the device)
calib : python -m hailo10h_offzoo.models.microgpt calib --model <dir> --meta chunk/m00_meta.json --prefixes calib_prefixes.json
                                               --eval eval_prefixes.json --out chunk/m00_ref.npz --out_calib chunk/m00_calib.npz
`--prefixes` / `--eval` are JSON lists of `[[token ids starting with BOS], next token]`.
"""
import argparse
import json

import numpy as np

from .. import blocks as B
from ..hn import Graph

SCOPE = "microgpt"


class Ref:
    """numpy forward. `hidden_in` is what the host feeds the chip: wte[token] + wpe[position]."""

    def __init__(self, model_dir):
        self.cfg = json.load(open(f"{model_dir}/config.json"))
        assert self.cfg["norm"] == "rms", "only the parameter-free RMSNorm variants are supported"
        self.w = {k: v.astype(np.float32) for k, v in np.load(f"{model_dir}/weights.npz").items()}
        self.D, self.NH, self.NL, self.C = self.cfg["n_embd"], self.cfg["n_head"], self.cfg["n_layer"], self.cfg["block_size"]
        self.hd = self.D // self.NH

    def rms(self, x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.cfg["norm_eps"])

    def embed(self, ids):
        return self.w["wte.weight"][np.asarray(ids)] + self.w["wpe.weight"][: len(ids)]

    def logits(self, ids):
        """[T, vocab] for a prefix of T tokens (causal)."""
        w, T = self.w, len(ids)
        x = self.rms(self.embed(ids))
        for i in range(self.NL):
            p = f"core.blocks.{i}."
            h = self.rms(x)
            q, k, v = ((h @ w[p + f"attn.{n}.weight"].T).reshape(T, self.NH, self.hd).transpose(1, 0, 2) for n in "qkv")
            att = q @ k.transpose(0, 2, 1) / np.sqrt(self.hd) + np.triu(np.full((T, T), -np.inf, np.float32), 1)
            att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
            x = x + (att @ v).transpose(1, 0, 2).reshape(T, self.D) @ w[p + "attn.o.weight"].T
            x = x + np.maximum(self.rms(x) @ w[p + "fc1.weight"].T, 0) @ w[p + "fc2.weight"].T
        return x @ w["core.lm_head.weight"].T


def build(model_dir, ref_hn, ctx=None):
    R = Ref(model_dir); w = R.w
    D, NH, hd = R.D, R.NH, R.hd
    ctx = ctx or R.C
    g = Graph(SCOPE, ctx, ref_hn, R.cfg["norm_eps"])
    x = g.input(D, "hidden_in")
    mask = B.mask_input(g, NH, "mask_full")
    res = g.rms("norm0", x)
    for i in range(R.NL):
        p, b = f"core.blocks.{i}.", f"block{i}__"
        ln1 = g.rms(b + "ln_in", res)
        # no Q/K/V norms in this model: the projections feed the matmuls directly, so they must be quantized with
        # an 8-bit output (a 16-bit one stops the optimizer with "does not support shift delta")
        q = g.conv(b + "q_proj", ln1, w[p + "attn.q.weight"] * hd ** -0.5)      # attention scaling folded into q
        k = g.conv(b + "k_proj", ln1, w[p + "attn.k.weight"], role="block0__conv1")
        v = g.conv(b + "v_proj", ln1, w[p + "attn.v.weight"], role="block0__conv3")
        av = B.attention_core(g, b, i, q, k, v, mask, NH, hd, 1)
        h1 = g.ew(b + "res_attn", "ew_add", res, g.conv(b + "o_proj", av, w[p + "attn.o.weight"], role="block0__conv5"), "block0__ew_add4")
        dn = B.mlp(g, b, g.rms(b + "ln_ffn", h1), w[p + "fc1.weight"], w[p + "fc2.weight"], act="relu")
        res = g.ew(b + "res_ffn", "ew_add", h1, dn, "block0__ew_add5")
    out = g.conv("lm_head", res, w["core.lm_head.weight"])
    hn = g.finalize([out])
    meta = {"blocks": list(range(R.NL)), "ctx": ctx, "head": "logits", "D": D, "NH": NH, "hd": hd,
            "inputs": g.input_map(), "outputs": {"logits": g.nm(f"output_{out}")}}
    return g, hn, meta


def pack(R, ids, C):
    T = len(ids); pad = C - T
    h = np.zeros((1, 1, C, R.D), np.float32); h[0, 0, pad:] = R.embed(ids)
    return {"npos": np.array([T], np.int64), "hidden_in": h}, R.logits(ids)[-1]


def score(model_dir, chunk_dir, name, eval_json, limit):
    """Teacher-forced check on the chip: feed each evaluation prefix token by token, compare the last logits
    with the numpy reference."""
    import time
    from hailo_platform import VDevice
    from ..runtime import load_chunks, step_mask
    R = Ref(model_dir); rows = json.load(open(eval_json))[:limit]
    top1 = same = 0; nll = nll_ref = 0.0; steps = []; cos = []
    with VDevice() as vdev:
        ch = load_chunks(vdev, chunk_dir, [name])[0]; C = ch.meta["ctx"]
        try:
            for ids, target in rows:
                ids = ids[:C]; emb = R.embed(ids)
                for t in range(len(ids)):
                    t0 = time.time()
                    out = ch.run({"hidden_in": emb[t], "mask_full": step_mask(C, t, R.NH)}, advance=True)["logits"].reshape(-1)
                    steps.append((time.time() - t0) * 1e3)
                ref = R.logits(ids)[-1]
                lp = lambda z: z - z.max() - np.log(np.exp(z - z.max()).sum())
                top1 += int(out.argmax() == target); same += int(out.argmax() == ref.argmax())
                nll -= lp(out)[target]; nll_ref -= lp(ref)[target]
                cos.append(float(out @ ref / (np.linalg.norm(out) * np.linalg.norm(ref))))
        finally:
            ch.close()
    n = len(rows)
    print(json.dumps({"prefixes": n, "argmax_same_as_ref": same, "top1_vs_target": top1, "nll_chip": round(float(nll) / n, 4), "nll_ref": round(float(nll_ref) / n, 4),
                      "logit_cos_mean": round(float(np.mean(cos)), 5), "logit_cos_min": round(float(np.min(cos)), 5),
                      "step_ms_median": round(float(np.median(steps)), 3), "tok_per_s": round(1000 / float(np.median(steps)), 1)}))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--model", required=True); b.add_argument("--ref-hn", required=True); b.add_argument("--out", required=True)
    c = sub.add_parser("calib"); c.add_argument("--model", required=True); c.add_argument("--meta", required=True)
    c.add_argument("--prefixes", required=True); c.add_argument("--eval", required=True)
    c.add_argument("--out", required=True); c.add_argument("--out_calib", required=True); c.add_argument("--n", type=int, default=1000)
    sc = sub.add_parser("score"); sc.add_argument("--model", required=True); sc.add_argument("--dir", required=True); sc.add_argument("--name", default="m00")
    sc.add_argument("--eval", required=True); sc.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "score":
        return score(a.model, a.dir, a.name, a.eval, a.limit)
    if a.cmd == "build":
        g, hn, meta = build(a.model, a.ref_hn)
        g.save(a.out, hn); json.dump(meta, open(f"{a.out}_meta.json", "w"))
        print(g.summary(), "inputs", list(meta["inputs"]))
        return
    R = Ref(a.model); C = json.load(open(a.meta))["ctx"]
    ev = max(json.load(open(a.eval)), key=lambda r: len(r[0]))[0][:C]           # longest evaluation prefix as the reference
    X, want = pack(R, ev, C)
    np.savez(a.out, ids=np.array(ev), want=want, **{f"in__{k}": v for k, v in X.items()})
    rows = [r[0][:C] for r in json.load(open(a.prefixes))][: a.n]              # keep the natural mix of lengths: short prefixes matter
    acc = {}
    for ids in rows:
        Xs, _ = pack(R, ids, C)
        for k_, v_ in Xs.items(): acc.setdefault(k_, []).append(v_)
    np.savez(a.out_calib, lens=np.array([len(r) for r in rows]), **{f"in__{k}": np.concatenate(v, 0) for k, v in acc.items()})
    print("ref tokens", len(ev), "calib rows", len(rows), "lens", sorted({len(r) for r in rows}))


if __name__ == "__main__":
    main()
