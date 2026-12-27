"""Graph builder for Hailo HN, written by hand instead of going through ONNX.

`ClientRunner(hn=dict, hw_arch="hailo10h")` followed by `load_params(npz)` accepts a graph that never
existed as ONNX. The DFC optimizer recognises some chains (the softmax decomposition in particular) by
layer name, so layers copy their parameter templates and naming rules from a reference graph: the
`.fp.hn` inside Hailo's public Qwen2-1.5B HAR.

The builder and its conventions are derived from wishlist369/gemma4-hailo10h (convert/g4conv.py, MIT).
"""
import copy
import json

import numpy as np

REF_SCOPE = "Qwen2-1_5B-Instruct"


class Graph:
    """Layers are NHWC `[N, 1, W, channels]` with W = context width (tokens)."""

    def __init__(self, scope, ctx, ref_hn, eps):
        self.scope, self.ctx, self.eps = scope, ctx, eps
        self._ref = json.load(open(ref_hn))["layers"]
        self.layers = {}     # full name -> dict(type, input, params, qp, cp, out, extra)
        self.params = {}     # "<full name>/<tensor>:0" -> ndarray
        self._n_inputs = 0

    def nm(self, name):
        return f"{self.scope}/{name}"

    def _proto(self, role):
        v = self._ref[f"{REF_SCOPE}/{role}"]
        return (copy.deepcopy(v.get("params", {})), copy.deepcopy(v.get("quantization_params", {})),
                copy.deepcopy(v.get("compilation_params", {})))

    def channels(self, name):
        return self.layers[self.nm(name)]["out"][3]

    def width(self, name):
        return self.layers[self.nm(name)]["out"][2]

    # ---- generic layers -------------------------------------------------------------------------
    def add(self, name, typ, inputs, out_ch, out_w=None, role=None, params=None, extra=None):
        pr, qp, cp = self._proto(role) if role else ({}, {}, {})
        if params:
            pr.update(params)
        self.layers[self.nm(name)] = dict(type=typ, input=[self.nm(i) for i in inputs], params=pr, qp=qp, cp=cp,
                                          out=[-1, 1, self.ctx if out_w is None else out_w, out_ch], extra=extra or {})
        return name

    def input(self, ch, orig, conversion=None):
        """Next `input_layerN`. `conversion` is one of None / "embedding" / "mask" / "cos" / "sin"."""
        self._n_inputs += 1
        name = f"input_layer{self._n_inputs}"
        self.layers[self.nm(name)] = dict(type="input_layer", input=[], params=None, qp={}, cp={},
                                          out=[-1, 1, self.ctx, ch], extra={"conversion_type": conversion, "orig": orig})
        return name

    def conv(self, name, src, w_oi, act="linear", role="block0__conv2", bias=None):
        """Linear layer as a 1x1 conv. `w_oi` is torch layout `[out, in]`."""
        o, i = w_oi.shape
        self.add(name, "conv", [src], o, out_w=self.width(src), role=role,
                 params={"kernel_shape": [1, 1, i, o], "activation": act})
        f = self.nm(name)
        self.params[f"{f}/kernel:0"] = np.ascontiguousarray(w_oi.T.reshape(1, 1, i, o)).astype(np.float32)
        self.params[f"{f}/bias:0"] = np.zeros(o, np.float32) if bias is None else np.asarray(bias, np.float32)
        self.params[f"{f}/padding_const_value:0"] = np.float32(0)
        return name

    def rms(self, name, src, groups=1):
        """RMSNorm without the gain; `groups` > 1 normalises each head separately."""
        self.add(name, "layer_normalization", [src], self.channels(src), out_w=self.width(src),
                 role="block0__layer_normalization1", params={"groups": groups})
        self.params[f"{self.nm(name)}/epsilon:0"] = np.float32(self.eps)
        return name

    def scale(self, name, src, vec):
        """Per-channel multiply, expressed as a `normalization` layer."""
        ch = self.channels(src)
        vec = np.broadcast_to(np.asarray(vec, np.float32), (ch,))
        self.add(name, "normalization", [src], ch, out_w=self.width(src),
                 params={"elementwise_add": False, "activation": "linear"})
        f = self.nm(name)
        self.params[f"{f}/kernel:0"] = vec.reshape(1, 1, ch, 1).astype(np.float32).copy()
        self.params[f"{f}/bias:0"] = np.zeros(ch, np.float32)
        return name

    def act(self, name, src, activation="linear"):
        return self.add(name, "activation", [src], self.channels(src), params={"activation": activation})

    def ew(self, name, typ, a, b, role, params=None):
        return self.add(name, typ, [a, b], max(self.channels(a), self.channels(b)), out_w=self.width(a),
                        role=role, params=params)

    # ---- assembly -------------------------------------------------------------------------------
    def finalize(self, outputs, prefill=None):
        """Add output layers, drop inputs nobody reads, and return the HN dict."""
        L = self.layers
        for o in outputs:
            L[self.nm(f"output_{o}")] = dict(type="output_layer", input=[self.nm(o)], params=None, qp={}, cp={},
                                             out=L[self.nm(o)]["out"], extra={})
        succ = {n: [] for n in L}
        for n, v in L.items():
            for i in v["input"]:
                succ[i].append(n)
        for n in [n for n, v in L.items() if v["type"] == "input_layer" and not succ[n]]:
            del L[n], succ[n]                                    # HN schema: a layer needs at least one output
            for k in [k for k in self.params if k.startswith(n + "/")]:
                del self.params[k]
        hl = {}
        for n, v in L.items():
            d = {"type": v["type"], "input": v["input"], "output": succ[n],
                 "input_shapes": [L[i]["out"] for i in v["input"]] if v["input"] else [v["out"]],
                 "output_shapes": [v["out"] for _ in succ[n]] or [v["out"]],
                 "original_names": [v["extra"].get("orig", n.split("/")[-1])],
                 "compilation_params": v["cp"], "quantization_params": v["qp"]}
            if v["type"] in ("input_layer", "output_layer"):
                d.update({"transposed": False, "engine": "nn_core", "io_type": "standard"})
                if v["extra"].get("conversion_type"):
                    d.update({"conversion_type": v["extra"]["conversion_type"], "emulate_conversion": True})
            else:
                d["params"] = v["params"]
            hl[n] = d
        C = self.ctx
        return {"name": self.scope,
                "net_params": {"version": "1.0", "stage": "HN", "clusters_placement": [[]], "clusters_to_skip": [],
                               "output_layers_order": [self.nm(o) for o in outputs], "is_transformer": False,
                               "transposed_net": False, "prefill_size": min(96, C // 2) if prefill is None else prefill,
                               "cache_size": C, "net_scopes": [self.scope], "lora_adapters": [self.scope]},
                "layers": hl}

    def input_map(self):
        """original input name -> layer name, for the layers that survived `finalize`."""
        return {v["extra"]["orig"]: n for n, v in self.layers.items() if v["type"] == "input_layer"}

    def save(self, base, hn):
        json.dump(hn, open(f"{base}.hn.json", "w"))
        np.savez(f"{base}_params.npz", **self.params)

    def summary(self):
        return f"layers {len(self.layers)}  params {len(self.params)}  ({sum(np.size(x) for x in self.params.values()) / 1e6:.0f}M floats)"
