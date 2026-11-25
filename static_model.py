"""Rewrite the DeepFilterNet3 streaming ONNX into a fully static graph for Intel NPU.

The NPU compiler needs every tensor shape fixed at compile time and has no control flow.
The torchDF export has three things that break that, all removable without changing
the maths:

1. NonZero -> Shape -> Equal ("is this the very first frame?"): it swaps in the initial
   normalisation state when the state vector is all zeros. We make the test always
   false and instead pass in the initial state from Python (`initial_state`).
2. If (atten_lim_db > 0): the else branch is the identity, so we inline the then branch.
   With the branch always taken, atten_lim_db = 0 would mean "return the noisy signal",
   so callers must pass a large value (e.g. 100 dB) for "unlimited" (`STATIC_UNLIMITED_DB`).
3. SplitToSequence + SequenceAt(constant index): replaced by an ordinary Split.

Run `python static_model.py` to build and verify it against the original on CPU.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

STATIC_UNLIMITED_DB = 100.0
N_ERB, N_DF = 32, 96


def initial_state(n_state: int) -> np.ndarray:
    """What the original graph fills in on the first frame (see torch_df_streaming.py)."""
    s = np.zeros(n_state, np.float32)
    s[:N_ERB] = np.linspace(-60.0, -90.0, N_ERB, dtype=np.float32)
    s[N_ERB:N_ERB + N_DF] = np.linspace(0.001, 0.0001, N_DF, dtype=np.float32)
    return s


def build(src: Path, dst: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes = []

    for n in g.node:
        if n.op_type == "Equal" and any(
                p.op_type == "Gather" for p in g.node if p.output and p.output[0] == n.input[0]):
            # (2) first-frame test -> constant False. Only the two NonZero-fed Equals match.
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

    # prune everything no longer reachable from the graph outputs (NonZero, Shape, ...)
    producer = {o: n for n in new_nodes for o in n.output}
    keep, stack = set(), [o.name for o in g.output]
    while stack:
        name = stack.pop()
        n = producer.get(name)
        if n is None or id(n) in keep:
            continue
        keep.add(id(n))
        stack.extend(i for i in n.input if i)
    del g.node[:]
    g.node.extend(n for n in new_nodes if id(n) in keep)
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


def verify(src: Path, dst: Path, seconds: float = 6.0) -> float:
    """Max abs difference between original and static model on noisy synthetic audio."""
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    n = int(seconds * 100)
    t = np.arange(n * 480) / 48000
    x = (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)
         + 0.03 * rng.standard_normal(len(t))).astype(np.float32)
    a = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    n_state = a.get_inputs()[1].shape[0]
    sa, sb = np.zeros(n_state, np.float32), initial_state(n_state)
    worst = 0.0
    for i in range(n):
        f = x[i * 480:(i + 1) * 480]
        ya, sa, _ = a.run(None, {"input_frame": f, "states": sa,
                                 "atten_lim_db": np.array(0, np.float32)})
        yb, sb, _ = b.run(None, {"input_frame": f, "states": sb,
                                 "atten_lim_db": np.array(STATIC_UNLIMITED_DB, np.float32)})
        worst = max(worst, float(np.abs(ya - yb).max()))
    return worst


if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "models"
    src, dst = here / "denoiser_model.onnx", here / "denoiser_static.onnx"
    build(src, dst)
    print(f"built {dst.name}; max abs diff vs original: {verify(src, dst):.2e}")
