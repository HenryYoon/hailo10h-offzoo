"""Token-by-token runtime pieces shared by every model. Runs on the device (needs HailoRT's `hailo_platform`).

Each chunk HEF is one network group with the K/V cache on the chip. The host feeds one token per step and,
for every chunk in order, the inputs the chunk's metadata lists. `update_cache_offset` is global to the
VDevice: it advances the caches of every configured chunk, so it is called once per token, before the first chunk.

Derived from wishlist369/gemma4-hailo10h (runtime/g4chat.py, MIT).
"""
import json
import time

import numpy as np


class Chunk:
    def __init__(self, vdev, hef_path, meta, gap=0.003, timeout_ms=10000, rotations=None, fix=None):
        from hailo_platform import HEF, FormatType
        self.meta, self.gap, self.timeout_ms = meta, gap, timeout_ms
        self.fix = fix                   # first-token fix (see models/llama.py): nfix [blocks, D], out0 [D], start_id
        self.rot = rotations or {}       # inputs the optimizer rotated (see hailo10h_offzoo.har): the host applies the matrix
        assert set(meta.get("rotated_inputs", [])) <= set(self.rot), f"{hef_path}: missing rotation for {meta.get('rotated_inputs')}"
        self.im = vdev.create_infer_model(hef_path, HEF(hef_path).get_network_group_names()[0])
        for n in self.im.input_names: self.im.input(n).set_format_type(FormatType.FLOAT32)
        for n in self.im.output_names: self.im.output(n).set_format_type(FormatType.FLOAT32)
        self.im._set_enable_kv_cache(True)
        self.cim = self.im.configure()
        self.raw = self.cim._configured_infer_model
        self.b = self.cim.create_bindings()
        self.bufs = {n: np.zeros(self.im.output(n).shape, np.float32) for n in self.im.output_names}
        for n in self.bufs: self.b.output(n).set_buffer(self.bufs[n])
        self.in_map = {orig: self._find(self.im.input_names, layer) for orig, layer in meta["inputs"].items()}
        outs = meta["outputs"]
        outs = outs if isinstance(outs, dict) else {str(i): n for i, n in enumerate(outs)}
        self.out_map = {key: self._find(self.im.output_names, layer) for key, layer in outs.items()}

    @staticmethod
    def _find(names, layer):
        suf = layer.split("/")[-1]
        c = [n for n in names if n.endswith("/" + suf) or n.endswith("/" + suf.replace("output_", ""))]
        assert c, f"no stream for {layer}: {list(names)}"
        return c[0]

    def run(self, X, advance):
        """X: original input name -> array. `advance` is true for the first chunk of a token step."""
        for orig, name in self.in_map.items():
            x = np.asarray(X[orig], np.float32)
            if orig in self.rot: x = x.reshape(-1, self.rot[orig].shape[0]) @ self.rot[orig]
            self.b.input(name).set_buffer(np.ascontiguousarray(x.reshape(self.im.input(name).shape)))
        if advance:
            self.raw.update_cache_offset(1); time.sleep(self.gap)
        self.cim.run([self.b], self.timeout_ms)
        return {key: self.bufs[name] for key, name in self.out_map.items()}

    def close(self):
        if self.cim is not None: self.cim.shutdown()
        self.cim = self.raw = self.b = None


def load_chunks(vdev, directory, names, **kw):
    out = []
    for n in names:
        meta = json.load(open(f"{directory}/{n}_meta.json"))
        rot = dict(np.load(f"{directory}/{n}_rot.npz")) if meta.get("rotated_inputs") else None
        fix = dict(np.load(f"{directory}/{n}_fix.npz")) if meta.get("first_fix") else None
        out.append(Chunk(vdev, f"{directory}/{n}_tbt.hef", meta, rotations=rot, fix=fix, **kw))
    return out


def step_mask(ctx, n_prev, heads, window=None):
    """0/1 mask for one token step, `[1, heads*ctx]`. Key slots are `[cache (ctx-1) | current token]`; the newest
    cached token sits last. Slots older than `n_prev` hold stale data from earlier prompts and stay masked,
    which is also how a new prompt starts without clearing the cache."""
    m = np.zeros(ctx, np.float32)
    n = min(n_prev, ctx - 1) if window is None else min(n_prev, ctx - 1, window - 1)
    if n: m[ctx - 1 - n:ctx - 1] = 1.0
    m[ctx - 1] = 1.0
    return np.tile(m, heads)[None]


def step_rope(pos, theta, heads):
    """cos/sin rows for one position, tiled over heads, with the rotate-half sign folded into sin."""
    theta = np.asarray(theta, np.float64); ang = pos * theta
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    sin[: len(theta) // 2] *= -1
    return np.tile(cos, heads)[None], np.tile(sin, heads)[None]


class Chain:
    """The chunks of one model, run in order, one token per step. Carries what lives on the host between
    steps: the position, and for LFM2 the short-conv state (B*x of the two previous tokens per conv block)."""

    def __init__(self, chunks):
        self.chunks = chunks
        m = chunks[0].meta
        self.ctx, self.D, self.NH, self.KVH = m["ctx"], m["D"], m["NH"], m.get("KVH", m["NH"])
        self.theta = np.asarray(m["theta"], np.float64) if "theta" in m else None
        self.conv = [ch.meta.get("conv_blocks", []) for ch in chunks]
        self.start_id = next((int(ch.fix["start_id"]) for ch in chunks if ch.fix is not None), None)   # sequences must start with it
        self.reset()

    def reset(self):
        """New prompt. The chip caches are not cleared: the mask hides everything older than this prompt."""
        self.n = 0
        self.s1 = {i: np.zeros((1, self.D), np.float32) for c in self.conv for i in c}
        self.s2 = {i: np.zeros((1, self.D), np.float32) for c in self.conv for i in c}

    def step(self, h):
        """One token: hidden after embedding -> hidden after the last chunk."""
        assert self.n < self.ctx - 1, "context full"
        shared = {"mask_full": step_mask(self.ctx, self.n, self.NH)}
        if self.theta is not None:
            shared["k_cos_full"], shared["k_sin_full"] = step_rope(self.n, self.theta, self.KVH)
            shared["q_cos_full"], shared["q_sin_full"] = step_rope(self.n, self.theta, self.NH)
        for j, ch in enumerate(self.chunks):
            X = {"hidden_in": h, **shared}
            if ch.fix is not None:                               # first token: zeros in, gate closed, the constant per block
                if self.n == 0: X["hidden_in"] = np.zeros_like(h)
                X["tok_gate"] = np.full((1, self.D), float(self.n > 0), np.float32)
                for r, i in enumerate(ch.meta["blocks"]):
                    X[f"nfix_{i}"] = ch.fix["nfix"][r:r + 1] if self.n == 0 else np.zeros((1, self.D), np.float32)
            for name in ch.meta["inputs"]:                       # per-block copies of a shared input: mask_full_b3, ...
                base = name.rsplit("_b", 1)[0]
                if name not in X and base in shared: X[name] = shared[base]
            for i in self.conv[j]:
                X[f"kv_cs1_{i}"], X[f"kv_cs2_{i}"] = self.s1[i], self.s2[i]
            out = ch.run(X, advance=j == 0)
            h = out["hidden"].reshape(1, self.D).copy()
            if ch.fix is not None and self.n == 0: h = ch.fix["out0"].reshape(1, self.D).astype(np.float32)
            for i in self.conv[j]:
                self.s2[i], self.s1[i] = self.s1[i], out[f"cs_{i}"].reshape(1, self.D).copy()
        self.n += 1
        return h

    def close(self):
        for ch in self.chunks: ch.close()


class Host:
    """What stays off the chip at both ends: the embedding table, the final norm and lm_head."""

    def __init__(self, path):
        z = np.load(path)
        self.emb, self.final_w, self.eps = z["emb"], z["final_w"].astype(np.float32), float(z["eps"])
        self.lm = z["lm_head"] if "lm_head" in z.files else self.emb          # tied unless the checkpoint says otherwise

    @staticmethod
    def save(path, emb, final_w, eps, lm_head=None):
        out = {"emb": np.asarray(emb, np.float16), "final_w": np.asarray(final_w, np.float32), "eps": np.float32(eps)}
        if lm_head is not None: out["lm_head"] = np.asarray(lm_head, np.float16)
        np.savez(path, **out)

    def embed(self, tok):
        return self.emb[tok].astype(np.float32)[None]

    def logits(self, h):
        h = h.reshape(-1).astype(np.float32)
        h = h / np.sqrt((h * h).mean() + self.eps) * self.final_w
        return (self.lm @ h.astype(self.lm.dtype)).astype(np.float32)
