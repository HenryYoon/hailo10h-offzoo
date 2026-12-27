"""Reference answer and calibration set for one chunk (blocks lo..hi), from the family's plain-torch reference.

inputs : hidden_in, npos (the DFC emulates mask/cos/sin from it), for LFM2 also kv_cs1_i / kv_cs2_i
answer : want = last-token residual after block hi; want_cs_i = last-token B*x of conv block i

python -m hailo10h_offzoo.calib --family llama --model <dir> --meta chunk/t00_meta.json --out chunk/t00_ref.npz \\
       --calib 12 --out-calib chunk/t00_calib.npz [--texts <dir of .md>]

Without --texts the calibration text is sampled from the model itself, which keeps it in the model's own
distribution (a story model sees stories).
"""
import argparse
import glob
import json
import random

import numpy as np

from .models import reference


def start_token(tok):
    """The token every sequence starts with: BOS, or for chat models without one the first token of the template."""
    if tok.bos_token_id is not None: return tok.bos_token_id
    if tok.chat_template:
        return tok(tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False), add_special_tokens=False)["input_ids"][0]
    return tok.eos_token_id


def main():
    import torch
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True); ap.add_argument("--model", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--calib", type=int, default=0); ap.add_argument("--out-calib", default="")
    ap.add_argument("--texts", default=""); ap.add_argument("--no-chat-calib", action="store_true")
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one sentence, and name one famous food from that city.")
    a = ap.parse_args()
    meta = json.load(open(a.meta)); C = meta["ctx"]; lo, hi = meta["blocks"][0], meta["blocks"][-1]
    R = reference(a.family, a.model); tok = AutoTokenizer.from_pretrained(a.model); D = R.D
    start_id = start_token(tok); fix = bool(meta.get("first_fix")); kw = {"first_fix": True} if fix else {}; last = {}

    def pack(ids):
        hin, out, cap = R.run(ids, lo, hi, **kw); T = len(ids); pad = C - T
        X = {"npos": np.array([T], np.int64)}
        h = np.zeros((1, 1, C, D), np.float32); h[0, 0, pad:] = hin.numpy(); X["hidden_in"] = h
        if fix:
            assert ids[0] == start_id
            gt = np.ones((1, 1, C, D), np.float32); gt[0, 0, pad] = 0; X["tok_gate"] = gt
            for i, v in cap["nfix"].items():
                z = np.zeros((1, 1, C, D), np.float32); z[0, 0, pad] = v.numpy(); X[f"nfix_{i}"] = z
            out = out.clone(); out[0] = cap["out0"]; last.update(cap)
        want = {"want": out[-1].numpy(), "want_all": out.numpy()}      # want_all: every position, for the on-chip check
        for i in meta.get("conv_blocks", []):
            bx = cap[i].numpy()
            for sh in (1, 2):
                z = np.zeros((1, 1, C, D), np.float32)
                if T > sh: z[0, 0, pad + sh:] = bx[:-sh]
                X[f"kv_cs{sh}_{i}"] = z
            want[f"want_cs_{i}"] = bx[-1]
        return X, want

    if tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
    else:
        ids = tok("Once upon a time, there was a little girl named Lily. She loved to play outside with her")["input_ids"]
    if ids[0] != start_id: ids = [start_id] + ids
    X, want = pack(ids)
    if fix:
        np.savez(a.meta.replace("_meta.json", "_fix.npz"), nfix=np.stack([last["nfix"][i].numpy() for i in meta["blocks"]]), out0=last["out0"].numpy(), start_id=start_id)
        print("first-token fix saved: start", start_id, "junk absmax per block", [round(x, 1) for x in last["junk_absmax"]],
              "nfix absmax", [round(float(last["nfix"][i].abs().max()), 1) for i in meta["blocks"]])
    np.savez(a.out, ids=np.array(ids), **want, **{f"in__{k}": v for k, v in X.items()})
    print("ref saved", a.out, "tokens", len(ids), {k: v.shape for k, v in X.items()})
    if a.calib <= 0:
        return

    random.seed(0); torch.manual_seed(0)
    rows = []
    if a.texts:
        body = tok("\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{a.texts}/*.md"))))["input_ids"]
        for _ in range(a.calib):
            s0 = random.randrange(0, max(1, len(body) - C))
            rows.append([start_id] + body[s0:s0 + C - 1])
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
        start = torch.full((a.calib, 1), start_id)
        out = m.generate(start, attention_mask=torch.ones_like(start), do_sample=True, top_k=50, temperature=1.0,
                         min_new_tokens=C - 1, max_new_tokens=C - 1, pad_token_id=start_id)
        rows = [r[:C] for r in out.tolist()]
        print("self-generated sample:", repr(tok.decode(rows[0][1:60])))
    if tok.chat_template and not a.no_chat_calib:
        # Chat models meet their turn markers in the middle of every real prompt, and those tokens have their own
        # activation ranges. Plain text never contains them, so every second row is re-cut into a conversation.
        roles = ["user", "assistant"]
        for j in range(1, len(rows), 2):
            body, msgs, p = [t for t in rows[j][1:] if t not in tok.all_special_ids], [], 0
            if random.random() < 0.5:
                msgs.append({"role": "system", "content": tok.decode(body[:24])}); p = 24
            while p < len(body):
                n = random.randrange(8, 96)
                msgs.append({"role": roles[len([m for m in msgs if m["role"] != "system"]) % 2], "content": tok.decode(body[p:p + n])}); p += n
            ids_ = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=msgs[-1]["role"] == "user"), add_special_tokens=False)["input_ids"]
            if ids_[0] != start_id: ids_ = [start_id] + ids_
            rows[j] = ids_[:C]
        print("chat-formatted calib rows:", len(rows) // 2, "sample:", repr(tok.decode(rows[1][:40])))
    acc = {}
    for r in rows:
        Xs, _ = pack(r)
        for k, v in Xs.items(): acc.setdefault(k, []).append(v)
    np.savez(a.out_calib, lens=np.array([len(r) for r in rows]), **{f"in__{k}": np.concatenate(v, 0) for k, v in acc.items()})
    print("calib saved", a.out_calib, "rows", len(rows))


if __name__ == "__main__":
    main()
