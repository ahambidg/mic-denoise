"""Rewrite the DeepFilterNet3 streaming ONNX into a static, FP16-safe graph for Intel NPU.

The NPU compiler needs every tensor shape fixed at compile time and has no control flow,
and the NPU computes in float16. The torchDF export breaks both.

Static graph (shapes and control flow):

1. NonZero -> Shape -> Equal ("is this the very first frame?"): it swaps in the initial
   normalisation state when the state vector is all zeros. We make the test always
   false and pass in the initial state from Python (`initial_state`).
2. If (atten_lim_db > 0): the else branch is the identity, so we inline the then branch.
   With the branch always taken, atten_lim_db = 0 would mean "return the noisy signal",
   so callers must pass a large value (e.g. 100 dB) for "unlimited" (`STATIC_UNLIMITED_DB`).
3. SplitToSequence + SequenceAt(constant index): replaced by an ordinary Split.

FP16 safety (issue #2: the NPU returned NaN for every sample). The model's STFT is scaled
by 1/960, so ordinary speech gives spectrum values around 3e-4 and powers around 1e-7,
below float16's smallest normal number (6.1e-5). They flush to zero, log10(0 + 1e-10)
becomes log(0) because 1e-10 is itself 0 in float16, and the -inf turns into NaN in the
recurrent state, permanently. The fix runs the whole spectral path K = 256 times larger
and compensates exactly wherever the maths isn't linear:

4. Analysis: the STFT scale 1/960 becomes K/960, so the spectrum is K times larger.
   Mask, deep filter and the noisy-mix are linear, so they need nothing.
5. ERB features, log(P + 1e-10): P spans about 1e-10 (quiet bands) to 0.4 (loud speech),
   more than float16's range, so no single scale fits. Each frequency bin's power is taken
   at (16K)^2 if it is small enough to fit there and at K^2 if not, and the band sums of the
   two kinds are combined in the log. A band of only small bins is computed at (16K)^2,
   where the original "+ 1e-10" becomes 1.7e-3 and is kept exactly; a band with a large
   bin is computed at K^2, where the 1e-10 is negligible.
6. Unit-norm features: |x| is computed as M * sqrt(1 + (m/M)^2) with M, m the larger and
   smaller of |re|, |im|, so no square is formed. x / sqrt(s), with x and the running mean
   s both K times larger, gets multiplied by 1/sqrt(K). The initial s is scaled by K (`initial_state`), and s is
   floored at 1e-4 so a long run of near-silence can't decay it to 0 and divide by zero.
7. Synthesis: the inverse-STFT factor 960 is folded into the matrix, so the intermediate
   isn't 960 times smaller than the audio. The output frame is K times too loud; callers
   divide by `FP16_SAFE_GAIN`.
8. Silence check (mean(x^2) >= 1e-7, which underflows in float16): this export was made
   with always_apply_all_stages=True, so the check is OR'd with a constant True and never
   fires. We replace it with True so the float16-fragile sum of squares is pruned away.

All of this is exact in float32 apart from the floors (max diff ~1e-5). Run `python static_model.py`
to build it and compare it with the original on the CPU; `tools/fp16_check.py` runs it
under float16 emulation.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

STATIC_UNLIMITED_DB = 100.0
N_ERB, N_DF = 32, 96
REWRITE_VERSION = "4-fp16safe"   # bump when build() changes, so cached copies are rebuilt

FP16_SAFE_GAIN = 256.0           # K: spectrum, synthesis memory and output scale
ERB_POWER_FLOOR = 6.2e-5         # just above float16's smallest normal, in K^2-scaled power
UNIT_NORM_FLOOR = 1e-4           # K-scaled
ERB_HI_GAIN = 16.0               # quiet-band ERB path runs K*16 = 4096x larger
ERB_HI_CLIP = 150.0              # clip on that path so it can't overflow: 2 * 150^2 < 65504
ERB_HI_LARGE = 100.0             # bins at/above this there are summed at K^2 instead


def initial_state(n_state: int, fp16_safe: bool = True) -> np.ndarray:
    """What the original graph fills in on the first frame (see torch_df_streaming.py)."""
    s = np.zeros(n_state, np.float32)
    s[:N_ERB] = np.linspace(-60.0, -90.0, N_ERB, dtype=np.float32)
    s[N_ERB:N_ERB + N_DF] = np.linspace(0.001, 0.0001, N_DF, dtype=np.float32)
    if fp16_safe:
        s[N_ERB:N_ERB + N_DF] *= FP16_SAFE_GAIN
    return s


def build(src: Path, dst: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes = []

    def const(name, value):
        t = numpy_helper.from_array(np.asarray(value, np.float32), name)
        g.initializer.append(t)
        return name

    for n in g.node:
        if n.op_type == "Equal" and any(
                p.op_type == "Gather" for p in g.node if p.output and p.output[0] == n.input[0]):
            # (1) first-frame test -> constant False. Only the two NonZero-fed Equals match.
            new_nodes.append(helper.make_node(
                "Constant", [], [n.output[0]],
                value=helper.make_tensor(n.output[0] + "_false", TensorProto.BOOL, [], [False])))
        elif n.op_type == "If":
            then = next(a.g for a in n.attribute if a.name == "then_branch")
            for init in then.initializer:
                if init.name in inits:
                    raise RuntimeError(f"name clash inlining If: {init.name}")
                g.initializer.append(init)
            new_nodes.extend(then.node)
            new_nodes.append(helper.make_node("Identity", [then.output[0].name], [n.output[0]]))
        elif n.op_type == "SplitToSequence":
            seq_out = n.output[0]
            at = [x for x in g.node if x.op_type == "SequenceAt" and x.input[0] == seq_out]
            lens = numpy_helper.to_array(inits[n.input[1]])
            outs = [f"{seq_out}_part{i}" for i in range(len(lens))]
            for x in at:
                idx = int(numpy_helper.to_array(inits[x.input[1]]))
                outs[idx] = x.output[0]
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            new_nodes.append(helper.make_node("Split", [n.input[0], n.input[1]], outs, axis=axis))
        elif n.op_type == "SequenceAt":
            continue
        else:
            new_nodes.append(n)

    # ---- FP16 safety (4-8). Node names are those of the checksum-pinned model.
    K = FP16_SAFE_GAIN
    by_name = {n.name: n for n in new_nodes}
    const("fp16safe_one", 1.0)

    def node(name, op):
        n = by_name.get(name)
        if n is None or n.op_type != op:
            raise RuntimeError(f"expected {op} node {name!r}; is this the pinned model?")
        return n

    def insert_after(tensor, op, other_input, new_name):
        """Insert `tensor (op) other_input` and point every consumer of tensor at it."""
        for n in new_nodes:
            for k, i in enumerate(n.input):
                if i == tensor:
                    n.input[k] = new_name
        new_nodes.append(helper.make_node(op, [tensor, other_input], [new_name]))

    # (4) analysis scale
    stft = node("/MatMul_FusedMatMulAndScale", "FusedMatMul")
    alpha = next(a for a in stft.attribute if a.name == "alpha")
    if not math.isclose(alpha.f, 1 / 960, rel_tol=1e-6):
        raise RuntimeError(f"unexpected STFT scale {alpha.f}")
    alpha.f = K / 960
    # (5) ERB log, per-bin two scales. Each frequency bin's power is taken at (16K)^2 if
    # the bin is small there (|re|,|im| < ERB_HI_LARGE) and at K^2 otherwise, so neither
    # overflows. A = band sum of the small bins at (16K)^2, B = band sum of the large bins
    # at K^2. Band power P = A/(16K)^2 + B/K^2, and the original feature is log10(P + 1e-10).
    rs1, mm1 = node("/ReduceSum_1", "ReduceSum"), node("/MatMul_1", "MatMul")
    pow1, add, log = node("/Pow_1", "Pow"), node("/Add", "Add"), node("/Log", "Log")
    spec, p_lo, w_erb = pow1.input[0], rs1.output[0], mm1.input[1]
    keepdims = next(a.i for a in rs1.attribute if a.name == "keepdims")
    kh = K * ERB_HI_GAIN
    for n in (mm1, add, log):  # replaced below; Div_1 (ln -> log10) will read our result
        new_nodes.remove(n)
    new_nodes.extend([
        helper.make_node("Mul", [spec, const("fp16safe_hi_gain", ERB_HI_GAIN)], ["fp16safe_hi_x"]),
        helper.make_node("Clip", ["fp16safe_hi_x", const("fp16safe_hi_min", -ERB_HI_CLIP),
                                  const("fp16safe_hi_max", ERB_HI_CLIP)], ["fp16safe_hi_xc"]),
        helper.make_node("Mul", ["fp16safe_hi_xc", "fp16safe_hi_xc"], ["fp16safe_hi_x2"]),
        helper.make_node("ReduceSum", ["fp16safe_hi_x2", rs1.input[1]], ["fp16safe_p_hi"],
                         keepdims=keepdims),
        helper.make_node("Abs", ["fp16safe_hi_xc"], ["fp16safe_hi_abs"]),
        helper.make_node("ReduceMax", ["fp16safe_hi_abs"], ["fp16safe_hi_m"],
                         axes=[-1], keepdims=keepdims),
        helper.make_node("GreaterOrEqual", ["fp16safe_hi_m", const("fp16safe_hi_large",
                                                                    ERB_HI_LARGE)],
                         ["fp16safe_large"]),
        helper.make_node("Where", ["fp16safe_large", const("fp16safe_zero", 0.0), "fp16safe_p_hi"],
                         ["fp16safe_p_small"]),
        helper.make_node("Where", ["fp16safe_large", p_lo, "fp16safe_zero"], ["fp16safe_p_large"]),
        helper.make_node("MatMul", ["fp16safe_p_small", w_erb], ["fp16safe_A"]),
        helper.make_node("MatMul", ["fp16safe_p_large", w_erb], ["fp16safe_B"]),
        # band has a large bin: work at K^2, where A/256 is the small bins' share
        helper.make_node("Mul", ["fp16safe_A", const("fp16safe_hi_to_lo", 1 / ERB_HI_GAIN ** 2)],
                         ["fp16safe_A_lo"]),
        helper.make_node("Add", ["fp16safe_B", "fp16safe_A_lo"], ["fp16safe_P_lo"]),
        helper.make_node("Max", ["fp16safe_P_lo", const("fp16safe_erb_floor", ERB_POWER_FLOOR)],
                         ["fp16safe_P_lo_f"]),
        helper.make_node("Log", ["fp16safe_P_lo_f"], ["fp16safe_ln_lo"]),
        helper.make_node("Sub", ["fp16safe_ln_lo", const("fp16safe_log_k2", 2 * math.log(K))],
                         ["fp16safe_log_lo"]),
        # all bins small: work at (16K)^2, where the original "+ 1e-10" is 1.7e-3, exactly
        helper.make_node("Add", ["fp16safe_A", const("fp16safe_hi_eps", 1e-10 * kh * kh)],
                         ["fp16safe_P_hi"]),
        helper.make_node("Log", ["fp16safe_P_hi"], ["fp16safe_ln_hi"]),
        helper.make_node("Sub", ["fp16safe_ln_hi", const("fp16safe_log_kh2", 2 * math.log(kh))],
                         ["fp16safe_log_hi"]),
        helper.make_node("Greater", ["fp16safe_B", "fp16safe_zero"], ["fp16safe_use_lo"]),
        helper.make_node("Where", ["fp16safe_use_lo", "fp16safe_log_lo", "fp16safe_log_hi"],
                         [log.output[0]]),
    ])
    # (6) unit norm. |x| = sqrt(re^2 + im^2) as M * sqrt(1 + (m/M)^2), M = max(|re|, |im|),
    # m = min(...): exact, and it never forms a square that can overflow or underflow.
    pow3 = node("/Pow_3", "Pow")
    absx = node("/Abs", "Abs").output[0]
    new_nodes.remove(pow3)
    new_nodes.extend([
        helper.make_node("ReduceMax", [absx], ["fp16safe_mag_M"], axes=[-1], keepdims=1),
        helper.make_node("ReduceMin", [absx], ["fp16safe_mag_m"], axes=[-1], keepdims=1),
        helper.make_node("Max", ["fp16safe_mag_M", const("fp16safe_mag_tiny", ERB_POWER_FLOOR)],
                         ["fp16safe_mag_Mc"]),
        helper.make_node("Div", ["fp16safe_mag_m", "fp16safe_mag_Mc"], ["fp16safe_mag_r"]),
        helper.make_node("Mul", ["fp16safe_mag_r", "fp16safe_mag_r"], ["fp16safe_mag_r2"]),
        helper.make_node("Add", ["fp16safe_mag_r2", "fp16safe_one"], ["fp16safe_mag_1r2"]),
        helper.make_node("Sqrt", ["fp16safe_mag_1r2"], ["fp16safe_mag_h"]),
        helper.make_node("Mul", ["fp16safe_mag_M", "fp16safe_mag_h"], [pow3.output[0]]),
    ])
    insert_after(node("/Where_3", "Where").output[0], "Max",
                 const("fp16safe_unit_floor", UNIT_NORM_FLOOR), "fp16safe_unit_state")
    insert_after(node("/Div_3", "Div").output[0], "Mul",
                 const("fp16safe_inv_sqrt_k", 1 / math.sqrt(K)), "fp16safe_unit_feat")
    # (7) synthesis: fold *960 into the inverse-STFT matrix
    ein, mul14 = node("/Einsum", "Einsum"), node("/Mul_14", "Mul")
    if float(numpy_helper.to_array(inits[mul14.input[1]])) != 960.0:
        raise RuntimeError("unexpected synthesis scale")
    ein.input[1] = const("fp16safe_irfft_matrix", numpy_helper.to_array(inits[ein.input[1]]) * 960)
    mul14.input[1] = "fp16safe_one"
    # (8) silence check -> always true (it already was, via the OR with always_apply)
    ge = node("/GreaterOrEqual", "GreaterOrEqual")
    new_nodes[new_nodes.index(ge)] = helper.make_node(
        "Constant", [], [ge.output[0]],
        value=helper.make_tensor(ge.output[0] + "_true", TensorProto.BOOL, [], [True]))

    # inserted nodes were appended at the end; restore a valid topological order
    ordered = _toposort(new_nodes, [i.name for i in g.input] + [i.name for i in g.initializer])

    # prune everything no longer reachable from the graph outputs (NonZero, Shape, ...)
    producer = {o: n for n in ordered for o in n.output}
    keep, stack = set(), [o.name for o in g.output]
    while stack:
        name = stack.pop()
        n = producer.get(name)
        if n is None or id(n) in keep:
            continue
        keep.add(id(n))
        stack.extend(i for i in n.input if i)
    del g.node[:]
    g.node.extend(n for n in ordered if id(n) in keep)
    used = {i for n in g.node for i in n.input}
    live = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(live)

    left = {n.op_type for n in g.node} & {"If", "NonZero", "SplitToSequence", "SequenceAt", "Loop"}
    if left:
        raise RuntimeError(f"dynamic ops remain: {left}")
    onnx.checker.check_model(m)
    dst.parent.mkdir(exist_ok=True)
    onnx.save(m, str(dst))


def _toposort(nodes, available):
    have = set(available) | {""}
    out, pending = [], list(nodes)
    while pending:
        progressed = False
        rest = []
        for n in pending:
            if all(i in have for i in n.input):
                out.append(n)
                have.update(n.output)
                progressed = True
            else:
                rest.append(n)
        if not progressed:
            raise RuntimeError(f"graph has a cycle or a missing input near {rest[0].name!r}")
        pending = rest
    return out


class StaticRunner:
    """Runs the static model with the Python side of the contract: scaled state (6), output (7)."""

    def __init__(self, run_fn, n_state: int):
        self.run_fn = run_fn  # (frame, state, lim) -> (out, new_state)
        self.state = initial_state(n_state)

    def process(self, frame: np.ndarray, lim: np.ndarray) -> np.ndarray:
        y, new_state = self.run_fn(frame, self.state, lim)
        if not (np.isfinite(y).all() and np.isfinite(new_state).all()):
            raise FloatingPointError("model produced NaN/inf")
        self.state = new_state
        return y / FP16_SAFE_GAIN


def verify(src: Path, dst: Path, seconds: float = 6.0) -> float:
    """Max abs difference between original and static model on noisy synthetic audio."""
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    n = int(seconds * 100)
    t = np.arange(n * 480) / 48000
    x = (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)
         + 0.03 * rng.standard_normal(len(t))).astype(np.float32)
    x[48000:72000] = 0  # include digital silence, which the wrapper handles
    a = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    n_state = a.get_inputs()[1].shape[0]
    sa = np.zeros(n_state, np.float32)
    rb = StaticRunner(lambda f, s, lim: b.run(
        None, {"input_frame": f, "states": s, "atten_lim_db": lim})[:2], n_state)
    lim_b = np.array(STATIC_UNLIMITED_DB, np.float32)
    worst = 0.0
    for i in range(n):
        f = x[i * 480:(i + 1) * 480]
        ya, sa, _ = a.run(None, {"input_frame": f, "states": sa,
                                 "atten_lim_db": np.array(0, np.float32)})
        yb = rb.process(f, lim_b)
        worst = max(worst, float(np.abs(ya - yb).max()))
    return worst


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "models"
    src, dst = here / "denoiser_model.onnx", here / "denoiser_static.onnx"
    build(src, dst)
    print(f"built {dst.name}; max abs diff vs original: {verify(src, dst):.2e}")
