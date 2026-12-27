"""Run compiled chunks on the chip, and prepare what the host needs for it.

On the PC (needs torch):
  host  : python -m hailo10h_offzoo.run host  --family llama --model <hf dir> --out host.npz
  bench : python -m hailo10h_offzoo.run bench --family llama --model <hf dir> --out bench.npz [--n 8 --len 96] [--texts <dir>]
On the device (needs HailoRT):
  check : python -m hailo10h_offzoo.run check --dir <hef dir> --chunk t00 --ref t00_ref.npz        one chunk against the reference
  score : python -m hailo10h_offzoo.run score --dir <hef dir> --chunks t00 --host host.npz --bench bench.npz
  chat  : python -m hailo10h_offzoo.run chat  --dir <hef dir> --chunks t00 --host host.npz --tokenizer tokenizer.json --prompt "..."
"""
import argparse
import json
import time

import numpy as np

from .runtime import Chain, Host, load_chunks


def cmd_host(a):
    from .models import reference
    R = reference(a.family, a.model)
    Host.save(a.out, R.emb.numpy(), R.final_w.numpy(), R.eps, None if R.lm_head is R.emb else R.lm_head.numpy())
    print("host table saved", a.out, tuple(R.emb.shape), "tied lm_head" if R.lm_head is R.emb else "separate lm_head")


def cmd_bench(a):
    """Token windows with the float reference's next-token choice at every position."""
    import glob, random, torch
    from transformers import AutoTokenizer
    from .models import reference
    from .calib import start_token
    R = reference(a.family, a.model); tok = AutoTokenizer.from_pretrained(a.model); random.seed(1); torch.manual_seed(1)
    start_id = start_token(tok)
    if a.texts:
        body = tok("\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{a.texts}/*.md"))))["input_ids"]
        rows = [[start_id] + body[s:s + a.len - 1] for s in (random.randrange(0, len(body) - a.len) for _ in range(a.n))]
    else:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
        start = torch.full((a.n, 1), start_id)
        rows = m.generate(start, attention_mask=torch.ones_like(start), do_sample=True, top_k=50, min_new_tokens=a.len - 1,
                          max_new_tokens=a.len - 1, pad_token_id=start_id).tolist()
    top1, top5 = [], []
    for r in rows:
        lg = R.logits(R.run(r)[1])
        top1.append(lg.argmax(-1).numpy()); top5.append(lg.topk(5, -1).indices.numpy())
    np.savez(a.out, ids=np.array(rows), ref_top1=np.array(top1), ref_top5=np.array(top5))
    print("bench saved", a.out, np.array(rows).shape, "sample:", repr(tok.decode(rows[0][1:40])))


def cmd_check(a):
    """Feed the reference prompt's hidden states through one chunk, token by token, and compare the last output."""
    from hailo_platform import VDevice
    z = np.load(a.ref)
    with VDevice() as vdev:
        chain = Chain(load_chunks(vdev, a.dir, [a.chunk]))
        try:
            D = chain.D; T = int(z["in__npos"].reshape(-1)[0])
            H = z["in__hidden_in"].reshape(-1, D)[-T:]                 # right-aligned in the calibration layout
            t0 = time.time()
            outs = []
            for t in range(T): outs.append(chain.step(H[t:t + 1]).reshape(-1))
            dt = (time.time() - t0) / T * 1e3
        finally:
            chain.close()
    cos = lambda a, b: round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 5)
    want = z["want"].reshape(-1, D)[-1]; got = outs[-1]
    res = {"tokens": T, "cos": cos(got, want), "rel_err": round(float(np.linalg.norm(got - want) / np.linalg.norm(want)), 4), "step_ms": round(dt, 2)}
    if "want_all" in z.files:            # per position: a first token that is right and later ones that are not points at the cache
        res["cos_by_position"] = [cos(o, w) for o, w in zip(outs, z["want_all"].reshape(-1, D))]
    print(json.dumps(res))


def cmd_score(a):
    """Teacher-forced: at every position, does the chip pick the token the float reference picks?"""
    from hailo_platform import VDevice
    z = np.load(a.bench); host = Host(a.host); ids, r1, r5 = z["ids"], z["ref_top1"], z["ref_top5"]
    same = in5 = n = 0; ms = []
    with VDevice() as vdev:
        chain = Chain(load_chunks(vdev, a.dir, a.chunks.split(",")))
        try:
            assert chain.start_id is None or all(int(r[0]) == chain.start_id for r in ids), "bench rows must start with the chunks' start token"
            for row, t1, t5 in zip(ids, r1, r5):
                chain.reset()
                for t, tok in enumerate(row):
                    t0 = time.time(); h = chain.step(host.embed(int(tok))); ms.append((time.time() - t0) * 1e3)
                    pick = int(host.logits(h).argmax())
                    same += pick == t1[t]; in5 += pick in t5[t]; n += 1
        finally:
            chain.close()
    print(json.dumps({"positions": n, "top1_same_as_ref": int(same), "top1_pct": round(100 * same / n, 1), "in_ref_top5_pct": round(100 * in5 / n, 1),
                      "chip_step_ms_median": round(float(np.median(ms)), 2), "chip_tok_per_s": round(1000 / float(np.median(ms)), 1)}))


def cmd_chat(a):
    from hailo_platform import VDevice
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer); host = Host(a.host)
    text = a.template.replace("\\n", "\n").format(prompt=a.prompt) if a.template else a.prompt
    ids = tok.encode(text, add_special_tokens=not a.template).ids
    stop = {tok.token_to_id(t) for t in a.stop.split(",") if t} - {None}
    with VDevice() as vdev:
        chain = Chain(load_chunks(vdev, a.dir, a.chunks.split(",")))
        try:
            if chain.start_id is not None and ids[:1] != [chain.start_id]: ids = [chain.start_id] + ids
            t0 = time.time()
            for t in ids: h = chain.step(host.embed(t))
            t1 = time.time(); out = []
            for _ in range(a.max_new):
                nxt = int(host.logits(h).argmax())
                if nxt in stop: break
                out.append(nxt); h = chain.step(host.embed(nxt))
            t2 = time.time()
        finally:
            chain.close()
    print(tok.decode(out))
    print(json.dumps({"prompt_tokens": len(ids), "prompt_s": round(t1 - t0, 2), "new_tokens": len(out), "tok_per_s": round(len(out) / max(t2 - t1, 1e-9), 2)}))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("host"); p.add_argument("--family", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("bench"); p.add_argument("--family", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=8); p.add_argument("--len", type=int, default=96); p.add_argument("--texts", default="")
    p = sub.add_parser("check"); p.add_argument("--dir", required=True); p.add_argument("--chunk", required=True); p.add_argument("--ref", required=True)
    p = sub.add_parser("score"); p.add_argument("--dir", required=True); p.add_argument("--chunks", required=True); p.add_argument("--host", required=True); p.add_argument("--bench", required=True)
    p = sub.add_parser("chat"); p.add_argument("--dir", required=True); p.add_argument("--chunks", required=True); p.add_argument("--host", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--prompt", required=True); p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--template", default="", help='chat template with {prompt}, e.g. "<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"')
    p.add_argument("--stop", default="<|im_end|>,<|endoftext|>,</s>")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
