"""Block dictionary: each function appends one reusable sub-graph to a `Graph`.

Layer names are part of the contract. The DFC optimizer finds the softmax chain by name, and the
quantization recipes select layers by suffix (`q_proj`, `res_attn`, `gate_mul`, ...).
`b` is the per-block prefix, e.g. `"block3__"`.
"""
import numpy as np


def rope_inputs(g, hd, theta, sides, tag=""):
    """cos/sin inputs for RoPE in rotate-half layout. `sides` is `[(side, heads), ...]`, e.g. `[("k", 1), ("q", 8)]`.
    The DFC generates the tables on-chip-side from `theta`; the rotate-half sign is folded into the sin table."""
    theta = np.asarray(theta, np.float32)
    th_sin = theta.copy(); th_sin[: hd // 2] *= -1
    cos, sin = {}, {}
    for side, heads in sides:
        cos[side] = g.input(heads * hd, f"{side}_cos{tag}", "cos")
        sin[side] = g.input(heads * hd, f"{side}_sin{tag}", "sin")
        for n, th in ((cos[side], theta), (sin[side], th_sin)):
            f = g.nm(n)
            g.params[f"{f}/theta:0"] = th.copy()
            g.params[f"{f}/factor:0"] = np.ones(1, np.float32)
            g.params[f"{f}/tile:0"] = np.array([1, 1, heads], np.int32)
    return cos, sin


def mask_input(g, heads, orig):
    """0/1 multiplicative attention mask, tiled over heads."""
    m = g.input(heads * g.ctx, orig, "mask")
    g.params[f"{g.nm(m)}/tile:0"] = np.array([1, 1, heads], np.int32)
    return m


def norm_gain(g, name, src, gain, lnact=True):
    """RMSNorm, then the gain as its own channel multiply. The linear activation after it stops the DFC
    from folding the gain into the following convs, which keeps the gain on the activation side (16-bit)."""
    x = g.scale(name + "_w", g.rms(name, src), gain)
    return g.act(name + "_act", x) if lnact else x


def rope(g, name, x, cos, sin, heads, hd, side):
    """x*cos + rotate_half(x)*sin. `side` is "q" or "k"; the two use different reference templates."""
    r = {"q": ("block0__feature_shuffle2", "block0__ew_mult2", "block0__ew_mult4", "block0__ew_add2"),
         "k": ("block0__feature_shuffle1", "block0__ew_mult1", "block0__ew_mult3", "block0__ew_add1")}[side]
    sh = g.add(name + "_rot", "feature_shuffle", [x], heads * hd, role=r[0],
               params={"groups": heads, "groups_slice": [hd // 2, hd, 1]})
    c = g.ew(name + "_cos", "ew_mult", x, cos, r[1])
    s = g.ew(name + "_sin", "ew_mult", sh, sin, r[2])
    return g.ew(name + "_rope", "ew_add", c, s, r[3])


def attention_core(g, b, layer_idx, q, k, v, mask, heads, hd, kv_repeat):
    """softmax(Q K^T) V with the softmax decomposed the way the DFC expects.

    `q` has `heads` heads; `k` and `v` have `heads / kv_repeat` heads. `input_tiles` repeats each K/V head
    `kv_repeat` times in place (the order of HF `repeat_interleave`), so GQA needs no head reordering.
    Any attention scaling must already be folded into `q`.
    """
    C = g.ctx
    s = g.add(b + "matmul1", "matmul", [q, k], heads * C, role="block0__matmul1",
              params={"kernel_shape": [1, 1, heads * hd, heads * C], "groups": heads,
                      "input_tiles": [[1, 1, 1], [1, 1, kv_repeat]]})
    so = {"orig": f"/model/layers.{layer_idx}/self_attn/Softmax"}
    m1 = g.add(b + "ew_mult2_softmax1", "ew_mult", [s, mask], heads * C, role="block0__ew_mult2_softmax1", extra=so)
    mx = g.add(b + "reduce_max_softmax1", "reduce_max", [m1], heads, role="block0__reduce_max_softmax1",
               params={"groups": heads}, extra=so)
    ex = g.add(b + "ew_sub_softmax1", "ew_sub", [m1, mx], heads * C, role="block0__ew_sub_softmax1",
               params={"input_repeats": [[1, 1, 1], [1, 1, C]]}, extra=so)
    m3 = g.add(b + "ew_mult3_softmax1", "ew_mult", [ex, mask], heads * C, role="block0__ew_mult3_softmax1", extra=so)
    sm = g.add(b + "reduce_sum_softmax1", "reduce_sum", [m3], heads, role="block0__reduce_sum_softmax1",
               params={"groups": heads}, extra=so)
    pr = g.add(b + "ew_mult_softmax1", "ew_mult", [sm, m3], heads * C, role="block0__ew_mult_softmax1",
               params={"input_repeats": [[1, 1, C], [1, 1, 1]]}, extra=so)
    return g.add(b + "matmul2", "matmul", [pr, v], heads * hd, role="block0__matmul2",
                 params={"kernel_shape": [1, 1, heads * C, heads * hd], "groups": heads,
                         "input_tiles": [[1, 1, 1], [1, 1, kv_repeat]]})


def gated_mlp(g, b, src, w_gate, w_up, w_down, act, split=0):
    """down(act(gate(x)) * up(x)): SwiGLU with act="silu", Gemma's MLP with act="gelu".

    With `split` > 0 an intermediate wider than `split` is cut into equal slices whose down projections are
    summed. A 12288-wide gate*up -> down fails DFC kernel validation in one piece.
    """
    ff = w_gate.shape[0]
    n = max(1, -(-ff // split)) if split > 0 else 1
    if n == 1:
        gt = g.conv(b + "gate_proj", src, w_gate, act=act, role="block0__conv6")
        up = g.conv(b + "up_proj", src, w_up, role="block0__conv7")
        return g.conv(b + "down_proj", g.ew(b + "gate_mul", "ew_mult", gt, up, "block0__ew_mult5"), w_down, role="block0__conv8")
    parts = []
    for j in range(n):
        lo, hi = j * ff // n, (j + 1) * ff // n
        sb = f"{b}s{j}__"
        gt = g.conv(sb + "gate_proj", src, w_gate[lo:hi], act=act, role="block0__conv6")
        up = g.conv(sb + "up_proj", src, w_up[lo:hi], role="block0__conv7")
        parts.append(g.conv(sb + "down_proj", g.ew(sb + "gate_mul", "ew_mult", gt, up, "block0__ew_mult5"),
                            w_down[:, lo:hi], role="block0__conv8"))
    out = parts[0]
    for j in range(1, n):
        out = g.ew(f"{b}down_sum{j}", "ew_add", out, parts[j], "block0__ew_add5")
    return out


def mlp(g, b, src, w_up, w_down, act):
    """Plain two-layer MLP: down(act(up(x)))."""
    return g.conv(b + "down_proj", g.conv(b + "up_proj", src, w_up, act=act, role="block0__conv6"), w_down, role="block0__conv8")


def causal_conv3_gate(g, b, layer_idx, src, w_in, w_taps, w_out, tap="scale"):
    """LFM2 short-conv operator: `out_proj(C * conv3(B * x))` with B, C, x = in_proj(src) and a causal
    depthwise conv of kernel 3 over tokens.

    The token-by-token graph sees one token per step, so the conv cannot reach back on its own. The graph
    takes B*x of tokens t-1 and t-2 as inputs and emits B*x of token t as an extra output; the host carries
    that state between steps. Returns `(operator output, state output layer)`.
    `w_taps` is `[D, 3]` with column 2 multiplying the current token.
    """
    D = w_out.shape[0]
    cb = g.conv(b + "cb_proj", src, w_in[:D])
    cc = g.conv(b + "cc_proj", src, w_in[D:2 * D])
    cx = g.conv(b + "cx_proj", src, w_in[2 * D:])
    bx = g.ew(b + "conv_bx", "ew_mult", cb, cx, "block0__ew_mult5")
    s1 = g.input(D, f"kv_cs1_{layer_idx}")
    s2 = g.input(D, f"kv_cs2_{layer_idx}")
    t0 = g.scale(b + "conv_w2", bx, w_taps[:, 2])
    t1 = g.scale(b + "conv_w1", s1, w_taps[:, 1])
    t2 = g.scale(b + "conv_w0", s2, w_taps[:, 0])
    y = g.ew(b + "conv_s2", "ew_add", g.ew(b + "conv_s1", "ew_add", t0, t1, "block0__ew_add4"), t2, "block0__ew_add4")
    cy = g.ew(b + "conv_cy", "ew_mult", cc, y, "block0__ew_mult5")
    out = g.conv(b + "o_proj", cy, w_out)
    state = g.scale(b + "cs_out", bx, 1.0) if tap == "scale" else bx
    return out, state
