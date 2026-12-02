"""Emulate an FP16 accelerator (Intel NPU) on the CPU, to test models without one.

Every floating-point tensor the graph produces (and every float input) is rounded to
float16 and, with flush-to-zero, values below the smallest normal float16 (6.1e-5)
become 0. Arithmetic inside each op still runs in float32, much as an NPU accumulates
matmuls in higher precision. It is an approximation of the hardware, but it reproduces
the failure modes that matter: underflow to zero, overflow to inf, and the NaNs they cause.

    python tools/fp16_emulate.py MODEL.onnx            # writes MODEL.fp16emu.onnx
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FP16_MIN_NORMAL = 6.103515625e-05


def build(src: Path, dst: Path, ftz: bool = True) -> None:
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    m = onnx.load(str(src))
    g = m.graph

    # Find every float tensor by running the graph once with all outputs exposed.
    probe = onnx.load(str(src))
    existing = {o.name for o in probe.graph.output}
    for n in probe.graph.node:
        for o in n.output:
            if o and o not in existing:
                probe.graph.output.append(helper.make_empty_tensor_value_info(o))
    sess = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = np.zeros(shape, np.float32)
    names = [o.name for o in sess.get_outputs()]
    vals = sess.run(names, feeds)
    float_tensors = {n for n, v in zip(names, vals) if np.asarray(v).dtype == np.float32}
    float_tensors |= {i.name for i in g.input if i.type.tensor_type.elem_type == TensorProto.FLOAT}

    graph_outputs = {o.name for o in g.output}
    tiny = helper.make_tensor("_fp16emu_min", TensorProto.FLOAT, [], [FP16_MIN_NORMAL])
    zero = helper.make_tensor("_fp16emu_zero", TensorProto.FLOAT, [], [0.0])
    g.initializer.extend([tiny, zero])

    def quantise(name: str, out: str) -> list:
        h, f = f"{name}__h", f"{name}__f"
        nodes = [helper.make_node("Cast", [name], [h], to=TensorProto.FLOAT16),
                 helper.make_node("Cast", [h], [f if ftz else out], to=TensorProto.FLOAT)]
        if ftz:
            a, lt = f"{name}__abs", f"{name}__lt"
            nodes += [helper.make_node("Abs", [f], [a]),
                      helper.make_node("Less", [a, "_fp16emu_min"], [lt]),
                      helper.make_node("Where", [lt, "_fp16emu_zero", f], [out])]
        return nodes

    new_nodes = []
    rename = {}
    for inp in g.input:  # quantise float inputs once, up front
        if inp.name in float_tensors:
            q = f"{inp.name}__q"
            new_nodes += quantise(inp.name, q)
            rename[inp.name] = q
    for n in g.node:
        for k, i in enumerate(n.input):
            if i in rename:
                n.input[k] = rename[i]
        new_nodes.append(n)
        for k, o in enumerate(n.output):
            if o in float_tensors:
                raw = f"{o}__raw"
                n.output[k] = raw
                new_nodes += quantise(raw, o)
    del g.node[:]
    g.node.extend(new_nodes)
    assert graph_outputs == {o.name for o in g.output}
    onnx.save(m, str(dst))


if __name__ == "__main__":
    src = Path(sys.argv[1])
    dst = src.with_suffix(".fp16emu.onnx")
    build(src, dst)
    print(f"wrote {dst}")
