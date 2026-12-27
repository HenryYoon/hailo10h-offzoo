"""LFM2 reference forward in plain torch, with the intermediates the Hailo chunks need.

The conv block state (B*x of the previous two tokens) is exposed so the host can carry it between steps.
Check against Hugging Face: python -m hailo10h_offzoo.models.lfm2_ref <model_dir>
"""
import json, math
import numpy as np, torch
from safetensors import safe_open


class LfmRef:
    def __init__(self, model_dir):
        self.cfg = cfg = json.load(open(f"{model_dir}/config.json"))
        st = safe_open(f"{model_dir}/model.safetensors", "pt")
        keys = list(st.keys())
        pre = "model." if any(k.startswith("model.") for k in keys) else ""
        self.keys = keys
        self.W = lambda k: st.get_tensor(pre + k).float()
        self.D = cfg["hidden_size"]; self.NH = cfg["num_attention_heads"]; self.KVH = cfg["num_key_value_heads"]
        self.NL = cfg["num_hidden_layers"]; self.hd = self.D // self.NH; self.eps = cfg["norm_eps"]
        self.types = cfg.get("layer_types") or ["full_attention" if i in cfg["full_attn_idxs"] else "conv" for i in range(self.NL)]
        self.emb = self.W("embed_tokens.weight")
        self.final_w = self.W("embedding_norm.weight")
        lm = [k for k in keys if k.endswith("lm_head.weight")]
        self.lm_head = st.get_tensor(lm[0]).float() if lm else self.emb
        theta = cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"]
        inv = 1.0 / (theta ** (torch.arange(0, self.hd, 2).float() / self.hd))
        self.theta = torch.cat([inv, inv])                       # rotate-half layout [hd]

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos):                                      # x [T, heads, hd]
        ang = pos[:, None].float() * self.theta[None, :]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        h = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin

    def layer(self, i, h, cap=None):
        """h [T, D] -> h. cap (dict) collects bx for conv layers."""
        W = self.W; p = f"layers.{i}."; T = h.shape[0]
        n = self.rms(h, W(p + "operator_norm.weight"))
        if self.types[i] == "conv":
            z = n @ W(p + "conv.in_proj.weight").T
            B, Cc, x = z.chunk(3, dim=-1)
            bx = B * x
            w = W(p + "conv.conv.weight")[:, 0, :]               # [D, 3]; index 2 = current token
            pad = torch.cat([torch.zeros(2, self.D), bx], 0)
            y = w[:, 0] * pad[:-2] + w[:, 1] * pad[1:-1] + w[:, 2] * pad[2:]
            out = (Cc * y) @ W(p + "conv.out_proj.weight").T
            if cap is not None:
                cap[i] = bx
        else:
            q = (n @ W(p + "self_attn.q_proj.weight").T).view(T, self.NH, self.hd)
            k = (n @ W(p + "self_attn.k_proj.weight").T).view(T, self.KVH, self.hd)
            v = (n @ W(p + "self_attn.v_proj.weight").T).view(T, self.KVH, self.hd)
            q = self.rms(q, W(p + "self_attn.q_layernorm.weight")); k = self.rms(k, W(p + "self_attn.k_layernorm.weight"))
            pos = torch.arange(T)
            q, k = self.rope(q, pos), self.rope(k, pos)
            g = self.NH // self.KVH
            k = k.repeat_interleave(g, dim=1); v = v.repeat_interleave(g, dim=1)
            s = torch.einsum("thd,shd->hts", q, k) * self.hd ** -0.5
            s = s + torch.triu(torch.full((T, T), float("-inf")), 1)
            a = s.softmax(-1)
            out = torch.einsum("hts,shd->thd", a, v).reshape(T, -1) @ W(p + "self_attn.out_proj.weight").T
        h = h + out
        m = self.rms(h, W(p + "ffn_norm.weight"))
        ff = (torch.nn.functional.silu(m @ W(p + "feed_forward.w1.weight").T) * (m @ W(p + "feed_forward.w3.weight").T)) @ W(p + "feed_forward.w2.weight").T
        return h + ff

    @torch.no_grad()
    def run(self, ids, lo=0, hi=None):
        """returns hidden before block lo, hidden after block hi, {conv layer: bx [T,D]}"""
        hi = self.NL - 1 if hi is None else hi
        h = self.emb[torch.as_tensor(ids)]; cap = {}; hin = None
        for i in range(hi + 1):
            if i == lo: hin = h.clone()
            h = self.layer(i, h, cap)
        return hin, h, cap

    def logits(self, h_last):
        return self.rms(h_last, self.final_w) @ self.lm_head.T


if __name__ == "__main__":
    import sys
    from transformers import AutoTokenizer, AutoModelForCausalLM
    d = sys.argv[1]; R = LfmRef(d)
    tok = AutoTokenizer.from_pretrained(d); m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    ids = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France? Answer in one sentence."}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
    with torch.no_grad():
        want = m(torch.tensor([ids])).logits[0, -1]
    _, h, _ = R.run(ids); got = R.logits(h[-1])
    print("tokens", len(ids), "cos", float(torch.nn.functional.cosine_similarity(got, want, dim=0)), "argmax", int(got.argmax()), int(want.argmax()), repr(tok.decode([int(want.argmax())])))
