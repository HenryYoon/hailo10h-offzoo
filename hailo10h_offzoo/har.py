"""Things a quantized HAR knows that the runtime needs.

QuaRot rotates the residual stream. When the stream starts at a graph input, the optimizer does not add a
layer for it: it marks the input with `conversion_type: rotation` and keeps the matrix in the HAR. The DFC
emulator applies the matrix by itself, the chip does not, so the host has to multiply that input by the
matrix before every inference. Without it the chip runs and returns plausible-looking nonsense.
"""
import io
import json
import tarfile

import numpy as np


def input_rotations(har_path):
    """{input layer name: rotation matrix} for every input the host must rotate (`x @ R`).
    Checked on the chip only with a symmetric R (D=16), where `x @ R` and `x @ R.T` are the same thing.

    A HAR can hold several rotations (the residual stream, and one per attention head group). The one that
    belongs to an input is the one the first tracked layer downstream of it un-applies on its own input.
    """
    with tarfile.open(har_path) as t:
        names = t.getnames()
        hn = json.load(t.extractfile(next(n for n in names if n.endswith(".hn") and ".native." not in n and ".fp." not in n)))
        L = hn["layers"]
        marked = [k for k, v in L.items() if v["type"] == "input_layer" and v.get("conversion_type") == "rotation"]
        if not marked:
            return {}
        z = np.load(io.BytesIO(t.extractfile(next(n for n in names if n.endswith(".modification_params.npz"))).read()))
        tracker = json.load(t.extractfile(next(n for n in names if n.endswith(".modifications_meta_data.json"))))["tracker"]["layers"]
    tracker = {k.split("/")[-1]: v for k, v in tracker.items()}     # with a K/V cache the layers are cloned per scope (__prefill, __tbt)
    out = {}
    for inp in marked:
        queue, seen, key = list(L[inp]["output"]), set(), None
        while queue and key is None:
            n = queue.pop(0)
            if n in seen: continue
            seen.add(n)
            on_input = [d["kernel_key"] for d in tracker.get(n.split("/")[-1], []) if d.get("tracker_type") == "matrix_multiplication" and d.get("apply_on_input")]
            if on_input: key = on_input[0]
            else: queue += L[n]["output"]
        assert key is not None, f"no layer downstream of {inp} un-applies a rotation"
        out[inp] = z[key].astype(np.float32)
    return out


def export_rotations(har_path, base):
    """Write `<base>_rot.npz` (original input name -> matrix) and note it in `<base>_meta.json`."""
    meta = json.load(open(f"{base}_meta.json"))
    rots = input_rotations(har_path)
    by_layer = {layer.split("/")[-1]: orig for orig, layer in meta["inputs"].items()}
    out = {by_layer[k.split("/")[-1]]: r for k, r in rots.items()}     # the per-scope clones share one matrix
    meta["rotated_inputs"] = sorted(out)
    json.dump(meta, open(f"{base}_meta.json", "w"))
    if out:
        np.savez(f"{base}_rot.npz", **out)
    return out


if __name__ == "__main__":
    import sys
    print({k: v.shape for k, v in export_rotations(sys.argv[1], sys.argv[2]).items()})
