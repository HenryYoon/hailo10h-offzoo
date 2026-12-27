"""Check that a chunk built with the block dictionary equals the one the original script wrote.

usage: python tests/compare_legacy.py <legacy base> <new base>     (bases without .hn.json / _params.npz / _meta.json)
"""
import json, sys
import numpy as np

old, new = sys.argv[1], sys.argv[2]
ho, hn_ = json.load(open(old + ".hn.json")), json.load(open(new + ".hn.json"))
ok = ho == hn_
if not ok:
    lo, ln = ho["layers"], hn_["layers"]
    print("layers only in legacy:", sorted(set(lo) - set(ln))[:8], "only in new:", sorted(set(ln) - set(lo))[:8])
    for n in lo:
        if n in ln and lo[n] != ln[n]:
            print("differs:", n, {k: (lo[n].get(k), ln[n].get(k)) for k in set(lo[n]) | set(ln[n]) if lo[n].get(k) != ln[n].get(k)}); break
    if ho["net_params"] != hn_["net_params"]: print("net_params differ")
po, pn = np.load(old + "_params.npz"), np.load(new + "_params.npz")
pk = set(po.files) == set(pn.files)
bad = [k for k in po.files if k in pn.files and not (po[k].shape == pn[k].shape and po[k].dtype == pn[k].dtype and np.array_equal(po[k], pn[k]))]
mo, mn = json.load(open(old + "_meta.json")), json.load(open(new + "_meta.json"))
print(f"hn equal: {ok} ({len(ho['layers'])} layers) | params keys equal: {pk}, tensors differing: {len(bad)} of {len(po.files)} {bad[:4]} | meta equal: {mo == mn}")
sys.exit(0 if ok and pk and not bad and mo == mn else 1)
