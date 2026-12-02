"""Compare a model under FP16 emulation against the original float32 model.

    python tools/fp16_check.py EMULATED.onnx [--safe]

--safe: the model is the fp16-safe variant (scaled initial state and output).
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mic_denoise as md  # noqa: E402
import static_model as sm  # noqa: E402

emu_path, safe = sys.argv[1], "--safe" in sys.argv
if "--gain" in sys.argv:  # for trying other scale factors
    sm.FP16_SAFE_GAIN = float(sys.argv[sys.argv.index("--gain") + 1])
x, _ = md.read_wav(Path(__file__).resolve().parent.parent / "samples" / "noisy_snr0.wav")
x = x / np.sqrt(np.mean(x ** 2))
rng = np.random.default_rng(0)
room = lambda s, db: (rng.standard_normal(int(s * 48000)) * 10 ** (db / 20)).astype(np.float32)
loud = np.clip(x * 10 ** (-8 / 20), -1, 1)  # peaks clip at full scale: overflow test
L = len(x)
sig = np.concatenate([x * 10 ** (-26 / 20), np.zeros(48000, np.float32), room(2, -65),
                      x * 10 ** (-42 / 20), room(2, -75), loud]).astype(np.float32)
n = len(sig) // 480

ref = ort.InferenceSession(str(md.MODEL_PATH), providers=["CPUExecutionProvider"])
emu = ort.InferenceSession(emu_path, providers=["CPUExecutionProvider"])
sr = np.zeros(ref.get_inputs()[1].shape[0], np.float32)
se = sm.initial_state(len(sr), fp16_safe=safe) if safe else sm.initial_state(len(sr))
lim_e = np.array(sm.STATIC_UNLIMITED_DB, np.float32)
yr, ye = [], []
for i in range(n):
    f = np.ascontiguousarray(sig[i * 480:(i + 1) * 480])
    a, sr, _ = ref.run(None, {"input_frame": f, "states": sr, "atten_lim_db": np.array(0, np.float32)})
    b, se, _ = emu.run(None, {"input_frame": f, "states": se, "atten_lim_db": lim_e})
    if safe:
        b = b / sm.FP16_SAFE_GAIN
    yr.append(a); ye.append(b)
yr, ye = np.concatenate(yr), np.concatenate(ye)
bad = ~np.isfinite(ye)
print(f"non-finite output samples: {bad.sum()} / {len(ye)}"
      + (f"  (first at {np.argmax(bad) / 48000:.2f}s)" if bad.any() else ""))
print(f"non-finite state values at end: {(~np.isfinite(se)).sum()}")
o2 = L + 48000 * 3
o3 = 2 * L + 48000 * 5
seg = {"speech -26 dBFS": (0, L), "speech -42 dBFS": (o2, o2 + L), "speech -8 dBFS, clipping": (o3, o3 + L)}
for name, (s, e) in seg.items():
    r, t = yr[s:e], np.nan_to_num(ye[s:e])
    err = 10 * np.log10(np.mean((r - t) ** 2) / (np.mean(r ** 2) + 1e-20) + 1e-20)
    print(f"{name:25}: output level ref {md.dbfs(r):6.1f} dB, emulated {md.dbfs(t):6.1f} dB, "
          f"error vs ref {err:6.1f} dB (lower is better; < -25 dB is inaudible in practice)")
    # noise left between words (frames where the reference output is quietest)
    fr = lambda a: np.array([np.mean(a[i:i + 480] ** 2) for i in range(0, len(a) - 479, 480)])
    er, et = fr(r), fr(t)
    q = er < np.percentile(er, 25)
    db = lambda v: 10 * np.log10(v.mean() + 1e-20)
    print(f"{'':27}noise between words: ref {db(er[q]):6.1f} dB, emulated {db(et[q]):6.1f} dB")
