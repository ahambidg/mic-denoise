#!/usr/bin/env python3
"""mic-denoise: real-time DeepFilterNet3 noise suppression into a virtual microphone.

Pipeline (one 10 ms hop at a time, 48 kHz mono):

    mic (AirPods hands-free or laptop mic, resampled to 48 kHz by WASAPI)
      -> DeepFilterNet3 (streaming ONNX, CPU)  removes non-speech noise
      -> voice gate                            mutes speech that isn't you (quieter, farther away)
      -> output device (VB-Cable "CABLE Input") -> Teams microphone = "CABLE Output"

Commands:
    list                     show audio devices
    test                     record a few seconds, play back raw then cleaned
    calibrate                measure the office vs your voice and set the gate threshold
    bench                    time the model on cpu / OpenVINO cpu / gpu / npu
    run                      the real-time denoiser
    file IN.wav OUT.wav      clean a 48 kHz 16-bit WAV file

Settings given on the command line are saved to config.json next to this script,
so after the first run plain `python mic_denoise.py run` is enough.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

SR = 48000
HOP = 480  # 10 ms
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "denoiser_model.onnx"
MODEL_URL = "https://huggingface.co/kimtos-labs/denoiser-dfn3/resolve/main/denoiser_model.onnx"
MODEL_SHA256 = "fe5eb64fa2e4154c83f8e4935e82871c850c154387ee892e0ab65fe179e7d8c9"
CONFIG_PATH = HERE / "config.json"
RECORDINGS = HERE / "recordings"
IS_WINDOWS = sys.platform == "win32"

DEFAULTS = {
    "input": None,              # substring of the mic name; None = system default
    "output": "CABLE Input",    # substring of the virtual cable's playback device
    "monitor": None,            # optional device to also hear yourself on
    "atten_lim_db": 0.0,        # 0 = remove as much noise as possible; 12-20 sounds more natural
    "device": "cpu",            # cpu | ov-cpu | gpu | npu  (see `bench`)
    "gate": True,
    "gate_threshold_db": -45.0, # set by `calibrate`
    "gate_floor_db": -40.0,     # how far the gate turns down when closed
    "gate_hold_ms": 350,
    "gate_release_ms": 150,
    "buffer_ms": 30,
}


# ---------------------------------------------------------------- config / model

def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    for k in ("gate_threshold_db", "atten_lim_db", "gate_floor_db"):
        if not isinstance(cfg.get(k), (int, float)) or not np.isfinite(cfg[k]):
            print(f"config.json has an invalid {k} ({cfg.get(k)!r}); using {DEFAULTS[k]}.")
            cfg[k] = DEFAULTS[k]
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model() -> None:
    if MODEL_PATH.exists() and sha256(MODEL_PATH) == MODEL_SHA256:
        return
    MODEL_PATH.parent.mkdir(exist_ok=True)
    print(f"Downloading model (16 MB) from {MODEL_URL} ...")
    tmp = MODEL_PATH.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)  # honours HTTPS_PROXY
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Model download failed ({e}).\nDownload it in a browser from\n  {MODEL_URL}\n"
                 f"and save it as\n  {MODEL_PATH}")
    if sha256(tmp) != MODEL_SHA256:
        tmp.unlink()
        sys.exit("Downloaded model failed its checksum; not using it.")
    tmp.replace(MODEL_PATH)


# ---------------------------------------------------------------- DSP

def dbfs(x: np.ndarray) -> float:
    return 10.0 * np.log10(float(np.mean(x * x)) + 1e-12)


DEVICES = {
    "cpu": "onnxruntime on CPU (default, fewest dependencies)",
    "ov-cpu": "OpenVINO on CPU",
    "gpu": "OpenVINO on the Intel integrated GPU",
    "npu": "OpenVINO on the Intel NPU",
}


def static_model_path() -> Path:
    """NPU-friendly copy of the model (see static_model.py), built on first use."""
    import static_model
    dst = MODEL_PATH.with_name("denoiser_static.onnx")
    stamp = dst.with_suffix(".src-sha256")
    want = f"{MODEL_SHA256} {static_model.REWRITE_VERSION}"
    if not (dst.exists() and stamp.exists() and stamp.read_text() == want):
        print("Building static model for OpenVINO (one-off, a few seconds)...")
        static_model.build(MODEL_PATH, dst)
        diff = static_model.verify(MODEL_PATH, dst, seconds=2)
        if diff > 1e-3:
            dst.unlink()
            raise RuntimeError(f"static model differs from the original (max diff {diff:.2e})")
        stamp.write_text(want)
    return dst


def static_model_initial(n_state: int) -> np.ndarray:
    import static_model
    return static_model.initial_state(n_state)


class Denoiser:
    """DeepFilterNet3, torchDF streaming export: raw 480-sample hops in and out.

    device: "cpu" (onnxruntime) or "ov-cpu" / "gpu" / "npu" (OpenVINO, static model).
    If an OpenVINO device can't load the model it falls back to "cpu" and says why.
    """

    def __init__(self, atten_lim_db: float = 0.0, device: str = "cpu", quiet: bool = False):
        ensure_model()
        self.device = device
        self.last_ms = 0.0
        if device != "cpu":
            try:
                self._init_openvino(device)
            except Exception as e:  # noqa: BLE001
                if not quiet:
                    print(f"Could not use {device} ({str(e).splitlines()[0][:200]}); "
                          f"falling back to cpu.")
                self.device = "cpu"
        if self.device == "cpu":
            self._init_ort()
        self.set_atten_lim(atten_lim_db)

    def _init_ort(self):
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.sess = ort.InferenceSession(str(MODEL_PATH), o, providers=["CPUExecutionProvider"])
        n_state = self.sess.get_inputs()[1].shape[0]
        self.state = np.zeros(n_state, np.float32)  # graph initialises its norm states from zeros
        self.static = False

    nan_resets = 0  # times the model produced NaN/inf and its state was reset

    def _init_openvino(self, device: str):
        import openvino as ov
        import static_model
        core = ov.Core()
        ov_dev = {"ov-cpu": "CPU", "gpu": "GPU", "npu": "NPU"}[device]
        if ov_dev not in core.available_devices:
            raise RuntimeError(f"OpenVINO sees no {ov_dev} (devices: {core.available_devices}); "
                               f"on Windows update the Intel {ov_dev} driver")
        cache = MODEL_PATH.parent / "ov_cache"  # NPU/GPU compiles are slow; cache the blob
        cfg = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(cache)}
        if ov_dev == "CPU":
            cfg["INFERENCE_NUM_THREADS"] = 1
        compiled = core.compile_model(str(static_model_path()), ov_dev, cfg)
        self.req = compiled.create_infer_request()
        n_state = compiled.input("states").get_partial_shape()[0].get_length()
        self.n_state = n_state
        self.state = static_model.initial_state(n_state)
        self.out_gain = 1.0 / static_model.FP16_SAFE_GAIN  # see static_model.py (7)
        self.static = True

    def set_atten_lim(self, db: float) -> None:
        db = abs(db)
        if self.static and db == 0:
            import static_model
            db = static_model.STATIC_UNLIMITED_DB  # static graph always applies the limit
        self.lim = np.array(db, np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        if self.static:
            self.req.infer({"input_frame": frame, "states": self.state, "atten_lim_db": self.lim})
            y = self.req.get_output_tensor(0).data * self.out_gain
            new_state = self.req.get_output_tensor(1).data.copy()  # output buffer is reused
        else:
            y, new_state, _lsnr = self.sess.run(
                None, {"input_frame": frame, "states": self.state, "atten_lim_db": self.lim})
        self.last_ms = (time.perf_counter() - t) * 1000
        if not (np.isfinite(y).all() and np.isfinite(new_state).all()):
            # Never let NaN reach the output or stick in the recurrent state (issue #2).
            self.nan_resets += 1
            self.state = (static_model_initial(self.n_state) if self.static
                          else np.zeros_like(self.state))
            return np.zeros_like(frame)
        self.state = new_state
        return y


class Gate:
    """Level gate with hold and click-free ramps.

    After DeepFilterNet only speech is left, and your own voice (mic at your mouth) is
    much louder than colleagues' voices across the room, so a level threshold separates them.
    """

    def __init__(self, threshold_db, floor_db, hold_ms, release_ms, enabled=True):
        self.threshold_db = threshold_db
        self.floor = 10 ** (floor_db / 20)
        self.hold_frames = int(hold_ms / 10)
        self.release_step = (1 - self.floor) / max(1, release_ms / 10)
        self.enabled = enabled
        self.gain = self.floor
        self.hold = 0
        self.is_open = False

    def process(self, y: np.ndarray) -> np.ndarray:
        if not self.enabled:
            self.is_open = True
            self.gain = 1.0
            return y
        if dbfs(y) > self.threshold_db:
            self.hold = self.hold_frames
            target = 1.0
        elif self.hold > 0:
            self.hold -= 1
            target = 1.0
        else:
            target = self.floor
        self.is_open = target == 1.0
        new = 1.0 if target > self.gain else max(target, self.gain - self.release_step)
        ramp = np.linspace(self.gain, new, len(y), endpoint=False, dtype=np.float32)
        self.gain = new
        return y * ramp


def make_gate(cfg: dict) -> Gate:
    return Gate(cfg["gate_threshold_db"], cfg["gate_floor_db"], cfg["gate_hold_ms"],
                cfg["gate_release_ms"], cfg["gate"])


def process_offline(x: np.ndarray, cfg: dict, gate: bool = True):
    """Run a whole signal through denoiser (+gate). Returns (output, per-hop dB after denoise)."""
    dn = Denoiser(cfg["atten_lim_db"], cfg["device"])
    g = make_gate(cfg)
    g.enabled = gate and cfg["gate"]
    n = len(x) // HOP
    out = np.zeros(n * HOP, np.float32)
    levels = np.zeros(n)
    for i in range(n):
        y = dn.process(np.ascontiguousarray(x[i * HOP:(i + 1) * HOP], dtype=np.float32))
        levels[i] = dbfs(y)
        out[i * HOP:(i + 1) * HOP] = g.process(y)
    if dn.nan_resets:
        # results would be partly silence; never save a calibration or file from them
        sys.exit(f"The model on {dn.device!r} returned invalid numbers (NaN) {dn.nan_resets} "
                 f"times, so this result can't be used.\nRun `python mic_denoise.py bench` and "
                 f"choose a --device that doesn't show NaN.")
    return out, levels


# ---------------------------------------------------------------- WAV I/O (16-bit PCM, stdlib only)

def read_wav(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            sys.exit("Only 16-bit PCM WAV supported.")
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x.reshape(-1, ch).mean(axis=1), sr


def write_wav(path, x: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- devices

def sd():
    import sounddevice
    return sounddevice


def preferred_hostapi() -> int | None:
    if not IS_WINDOWS:
        return None
    for i, h in enumerate(sd().query_hostapis()):
        if "WASAPI" in h["name"]:
            return i
    return None


def find_device(name: str | None, kind: str) -> int | None:
    """Pick a device by case-insensitive substring, preferring WASAPI on Windows.

    With no name, returns the default device. On Windows that must be WASAPI's own default:
    PortAudio's global default is the MME device, which rejects the WASAPI stream settings
    (PaErrorCode -9984 "Incompatible host API specific stream info", issue #1).
    """
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    api = preferred_hostapi()
    if not name:
        if api is None:
            return None  # PortAudio default
        idx = sd().query_hostapis(api)[f"default_{kind}_device"]
        if idx < 0:
            sys.exit(f"Windows reports no default {kind} device. Pass --{'input' if kind == 'input' else 'output'} "
                     f"with a name from `python mic_denoise.py list`.")
        return idx
    devs = sd().query_devices()
    matches = [i for i, d in enumerate(devs)
               if d[key] > 0 and name.lower() in d["name"].lower()
               and (api is None or d["hostapi"] == api)]
    if not matches:
        sys.exit(f"No {kind} device matching {name!r}. Run `python mic_denoise.py list`.")
    exact = [i for i in matches if devs[i]["name"].lower() == name.lower()]
    # "Cable" matches both "CABLE Input (...)" and "CABLE In 16ch (...)": take the shortest
    matches = exact or sorted(matches, key=lambda i: len(devs[i]["name"]))
    if len(matches) > 1:
        names = ", ".join(repr(devs[i]["name"]) for i in matches)
        print(f"Note: {len(matches)} {kind} devices match {name!r} ({names}); "
              f"using {devs[matches[0]]['name']!r}.")
    return matches[0]


def stream_kwargs(device: int | None) -> dict:
    # Shared-mode WASAPI only opens at the device's own rate unless auto_convert is on;
    # with it, Windows resamples the 16 kHz AirPods hands-free mic to 48 kHz for us.
    # Only valid on a WASAPI device; any other host API rejects it (issue #1).
    api = preferred_hostapi()
    if IS_WINDOWS and api is not None and device is not None \
            and sd().query_devices(device)["hostapi"] == api:
        return {"extra_settings": sd().WasapiSettings(auto_convert=True)}
    return {}


def device_name(idx: int | None, kind: str) -> str:
    if idx is None:
        idx = sd().default.device[0 if kind == "input" else 1]
    return sd().query_devices(idx)["name"]


def cmd_list(_args, _cfg):
    api = preferred_hostapi()
    devs = sd().query_devices()
    apis = sd().query_hostapis()
    for kind, key in (("INPUT (microphones)", "max_input_channels"),
                      ("OUTPUT (playback / virtual cable)", "max_output_channels")):
        print(f"\n{kind}:")
        for i, d in enumerate(devs):
            if d[key] > 0 and (api is None or d["hostapi"] == api):
                print(f"  [{i:2}] {d['name']}  ({apis[d['hostapi']]['name']}, "
                      f"{int(d['default_samplerate'])} Hz)")
    print("\nUse part of a name, e.g.  --input \"AirPods\"  --output \"CABLE Input\"")


# ---------------------------------------------------------------- real-time engine

class Ring:
    """Thread-safe FIFO between the processing thread and one output stream.

    Input and output devices run on different clocks (Bluetooth vs VB-Cable), so the
    buffer slowly drifts; it is trimmed back to the target when it grows too large and
    re-primed after an underrun.
    """

    def __init__(self, target_ms: int):
        self.target = SR * target_ms // 1000
        self.max = self.target * 3
        self.buf = np.zeros(0, np.float32)
        self.lock = threading.Lock()
        self.primed = False
        self.drops = 0
        self.underruns = 0

    def write(self, x: np.ndarray) -> None:
        with self.lock:
            self.buf = np.concatenate((self.buf, x))
            if len(self.buf) > self.max:
                self.buf = self.buf[-self.target:]
                self.drops += 1
            if len(self.buf) >= self.target:
                self.primed = True

    def read(self, n: int) -> np.ndarray:
        with self.lock:
            if not self.primed or len(self.buf) < n:
                if self.primed:
                    self.underruns += 1
                self.primed = False
                return np.zeros(n, np.float32)
            out, self.buf = self.buf[:n], self.buf[n:]
            return out

    def ms(self) -> float:
        return len(self.buf) * 1000 / SR


class Engine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dn = Denoiser(cfg["atten_lim_db"], cfg["device"])
        self.gate = make_gate(cfg)
        self.bypass = False
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        self.sinks: list[Ring] = []
        self.streams = []
        self.running = True
        self.in_db = self.out_db = -120.0
        self.in_overflows = 0

    def _in_cb(self, indata, frames, t, status):
        if status.input_overflow:
            self.in_overflows += 1
        try:
            self.q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _out_cb_for(self, ring: Ring):
        def cb(outdata, frames, t, status):
            outdata[:] = ring.read(frames)[:, None]
        return cb

    def _worker(self):
        pending = np.zeros(0, np.float32)
        while self.running:
            try:
                pending = np.concatenate((pending, self.q.get(timeout=0.2)))
            except queue.Empty:
                continue
            while len(pending) >= HOP:
                frame, pending = pending[:HOP], pending[HOP:]
                self.in_db = dbfs(frame)
                y = self.dn.process(frame)  # keep model state warm even in bypass
                y = frame if self.bypass else self.gate.process(y)
                self.out_db = dbfs(y)
                for ring in self.sinks:
                    ring.write(y)

    def start(self):
        s = sd()
        in_dev = find_device(self.cfg["input"], "input")
        outs = [find_device(self.cfg["output"], "output")]
        if self.cfg.get("monitor"):
            outs.append(find_device(self.cfg["monitor"], "output"))
        print(f"Model:   DeepFilterNet3 on {self.dn.device}")
        print(f"Mic:     {device_name(in_dev, 'input')}")
        for i, o in enumerate(outs):
            print(f"{'Output' if i == 0 else 'Monitor'}:  {device_name(o, 'output')}")
        for o in outs:
            ring = Ring(self.cfg["buffer_ms"])
            self.sinks.append(ring)
            st = s.OutputStream(device=o, samplerate=SR, channels=1, dtype="float32",
                                blocksize=HOP, latency="low", callback=self._out_cb_for(ring),
                                **stream_kwargs(o))
            self.streams.append(st)
        self.streams.append(s.InputStream(device=in_dev, samplerate=SR, channels=1, dtype="float32",
                                          blocksize=HOP, latency="low", callback=self._in_cb,
                                          **stream_kwargs(in_dev)))
        threading.Thread(target=self._worker, daemon=True).start()
        for st in self.streams:
            st.start()

    def stop(self):
        self.running = False
        for st in self.streams:
            st.stop()
            st.close()

    def status(self) -> str:
        g = self.gate
        gate = "off " if not g.enabled else ("OPEN" if g.is_open else "shut")
        ring = self.sinks[0]
        return (f"in {self.in_db:6.1f} dB | out {self.out_db:6.1f} dB | gate {gate} "
                f"thr {g.threshold_db:5.1f} | {'BYPASS' if self.bypass else 'clean '} | "
                f"buf {ring.ms():3.0f}ms | dfn {self.dn.last_ms:4.1f}ms | "
                f"xruns {ring.underruns + ring.drops + self.in_overflows}"
                + (f" | NaN resets {self.dn.nan_resets}" if self.dn.nan_resets else ""))


def key_reader():
    """Yield single keypresses without blocking the status display."""
    if IS_WINDOWS:
        import msvcrt
        while True:
            if msvcrt.kbhit():
                yield msvcrt.getwch()
            else:
                yield None
    else:
        import select
        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0)
            yield sys.stdin.readline().strip()[:1] or None if r else None


def cmd_run(args, cfg):
    eng = Engine(cfg)
    eng.start()
    print("\nKeys: [b] bypass  [g] gate on/off  [ / ] gate threshold -/+ 2 dB  "
          "[s] save settings  [q] quit" + ("" if IS_WINDOWS else "   (press Enter after the key)"))
    print("In Teams: Settings > Devices > Microphone = 'CABLE Output'.\n")
    keys = key_reader()
    try:
        while True:
            k = next(keys)
            if k == "q":
                break
            elif k == "b":
                eng.bypass = not eng.bypass
            elif k == "g":
                eng.gate.enabled = not eng.gate.enabled
                cfg["gate"] = eng.gate.enabled
            elif k and k in "[]":
                eng.gate.threshold_db += 2 if k == "]" else -2
                cfg["gate_threshold_db"] = eng.gate.threshold_db
            elif k == "s":
                save_config(cfg)
                print("\nSaved to config.json")
            print("\r" + eng.status() + "  ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        eng.stop()
        print()


# ---------------------------------------------------------------- record-based commands

def record(cfg, seconds: float, prompt: str) -> np.ndarray:
    s = sd()
    dev = find_device(cfg["input"], "input")
    input(f"{prompt}\n  Press Enter to start ({seconds:.0f} s, mic: {device_name(dev, 'input')}) ")
    print("  Recording...", end="", flush=True)
    x = s.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=dev,
              **stream_kwargs(dev))
    s.wait()
    print(" done.")
    return x[:, 0]


def play(x: np.ndarray, cfg, label: str):
    s = sd()
    dev = find_device(cfg.get("monitor"), "output")
    print(f"  Playing {label} on {device_name(dev, 'output')} ...")
    s.play(x, SR, device=dev, **stream_kwargs(dev))
    s.wait()


def cmd_test(args, cfg):
    x = record(cfg, args.seconds, "Talk normally for a few seconds while the office does its thing.")
    y, _ = process_offline(x, cfg)
    RECORDINGS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    write_wav(RECORDINGS / f"{stamp}-raw.wav", x)
    write_wav(RECORDINGS / f"{stamp}-clean.wav", y)
    print(f"  Saved recordings/{stamp}-raw.wav and -clean.wav")
    if not args.no_play:
        play(x, cfg, "RAW (what Teams hears today)")
        play(y, cfg, "CLEAN (what Teams would hear)")


MAX_GATE_BELOW_VOICE_DB = 30.0  # calibrate never sets the gate lower than this under your voice


def cmd_calibrate(args, cfg):
    print("Calibration: two short recordings.\n")
    amb = record(cfg, args.seconds,
                 "1) Stay SILENT. Ideally while colleagues nearby are talking on their calls.")
    voice = record(cfg, args.seconds,
                   "2) Now read something aloud at your normal meeting volume.")
    _, amb_db = process_offline(amb, cfg, gate=False)
    _, voice_db = process_offline(voice, cfg, gate=False)
    amb_db, voice_db = amb_db[50:], voice_db[50:]  # skip model warm-up
    office = float(np.percentile(amb_db, 98))   # loudest bits of other people
    you = float(np.percentile(voice_db, 60))    # a typical frame of you speaking
    gap = you - office
    if not np.isfinite([office, you]).all():  # belt and braces; process_offline checks too
        sys.exit("\n  The model returned invalid numbers (NaN), so nothing was saved.")
    # the same statistics on the raw mic signal, to tell "the mic never heard it" apart from
    # "DeepFilterNet removed it"
    hop_db = lambda x: np.array([dbfs(x[i:i + HOP]) for i in range(0, len(x) - HOP + 1, HOP)])[50:]
    office_raw = float(np.percentile(hop_db(amb), 98))
    you_raw = float(np.percentile(hop_db(voice), 60))
    print(f"\n  {'':22}{'mic (raw)':>11}{'after denoise':>15}")
    print(f"  {'Office (loudest 2%):':22}{office_raw:8.1f} dB{office:12.1f} dB")
    print(f"  {'Your voice (typical):':22}{you_raw:8.1f} dB{you:12.1f} dB")
    print(f"  {'Gap:':22}{you_raw - office_raw:8.1f} dB{gap:12.1f} dB")
    if you_raw - office_raw >= 25:
        print("  The mic barely heard the office (25+ dB below your voice before any processing):\n"
              "  the headset's own call processing, or distance, is already keeping it out.")
    elif office_raw - office >= 20:
        print(f"  The mic heard the office, and DeepFilterNet removed {office_raw - office:.0f} dB of it.")
    if gap >= 6:
        thr = office + gap * 0.4  # nearer the office level so your quiet syllables still open it
        if thr < you - MAX_GATE_BELOW_VOICE_DB:
            # Denoising left the office near-silent (e.g. -119 dB): the rule above would put
            # the gate ~85 dB below your voice, where anything opens it. Keep it in range.
            thr = you - MAX_GATE_BELOW_VOICE_DB
            print(f"  The office was almost silent after denoising, so the gate is set "
                  f"{MAX_GATE_BELOW_VOICE_DB:.0f} dB below your voice.\n"
                  f"  Recalibrate while colleagues are talking for a threshold that blocks them.")
        print(f"  -> gate threshold {thr:.1f} dB")
    else:
        thr = office + 2
        print(f"  Gap is small, so the gate can't cleanly tell you apart from them.\n"
              f"  Setting threshold just above the office ({thr:.1f} dB); expect some leaks.\n"
              f"  Tip: the AirPods mic usually gives a bigger gap than the laptop mic.")
    cfg["gate_threshold_db"] = round(thr, 1)
    save_config(cfg)
    print("  Saved to config.json. Fine-tune live with [ and ] in `run`.")


def cmd_file(args, cfg):
    x, sr = read_wav(args.inp)
    if sr != SR:
        sys.exit(f"{args.inp} is {sr} Hz; this command needs 48000 Hz.")
    y, _ = process_offline(x, cfg, gate=not args.no_gate)
    write_wav(args.out, y)
    print(f"Wrote {args.out}")


def cmd_bench(args, cfg):
    """Time each backend on the same audio and check it matches onnxruntime's output."""
    rng = np.random.default_rng(0)
    n = int(args.seconds * 100)
    t = np.arange(n * HOP) / SR
    # speech-ish bursts in noise, so the model does real work
    x = (0.1 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 3 * t) ** 2
         * (np.sin(2 * np.pi * 0.4 * t) > 0) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
    ref = None
    rows = []
    for dev, desc in DEVICES.items():
        t0 = time.perf_counter()
        dn = Denoiser(0.0, dev, quiet=True)
        load_s = time.perf_counter() - t0
        if dn.device != dev:
            rows.append((dev, desc, "not available", "", "", "", ""))
            continue
        for i in range(30):  # warm-up
            dn.process(x[i * HOP:(i + 1) * HOP])
        dn = Denoiser(0.0, dev, quiet=True)  # fresh state for the comparison
        wall, cpu, out = [], [], []
        for i in range(n):
            f = x[i * HOP:(i + 1) * HOP]
            w0, c0 = time.perf_counter(), time.process_time()
            out.append(dn.process(f))
            wall.append(time.perf_counter() - w0)
            cpu.append(time.process_time() - c0)
        y = np.concatenate(out)
        if ref is None:
            ref = y
        diff = float(np.abs(y - ref).max())
        wall_ms, cpu_ms = np.array(wall) * 1000, np.array(cpu) * 1000
        verdict = f"{diff:.1e}" if not dn.nan_resets else f"NaN x{dn.nan_resets}"
        rows.append((dev, desc, f"{load_s:5.1f}s", f"{np.median(wall_ms):5.2f}",
                     f"{np.percentile(wall_ms, 99):5.2f}", f"{cpu_ms.mean():5.2f}", verdict))
    print(f"\n{n} hops of 10 ms. Budget is 10 ms per hop; under ~5 ms at p99 is comfortable.")
    print("'cpu ms' is CPU time this process burned per hop (lower = less battery/heat).\n")
    hdr = ("device", "load", "median ms", "p99 ms", "cpu ms", "max diff")
    print(f"{hdr[0]:7} {hdr[1]:>6} {hdr[2]:>10} {hdr[3]:>7} {hdr[4]:>7} {hdr[5]:>9}")
    for dev, desc, load, med, p99, cpu_ms, diff in rows:
        print(f"{dev:7} {load:>6} {med:>10} {p99:>7} {cpu_ms:>7} {diff:>9}   {desc}")
    print("\n'max diff' compares against onnxruntime; anything under ~1e-3 is inaudible.")
    print("Pick one with:  python mic_denoise.py --device <name> run")


# ---------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", help="microphone name (substring), e.g. AirPods")
    p.add_argument("--output", help="output device name (substring), default 'CABLE Input'")
    p.add_argument("--monitor", help="also play the cleaned audio here, e.g. AirPods")
    p.add_argument("--no-monitor", action="store_true", help="clear a saved --monitor")
    p.add_argument("--atten-lim", type=float, dest="atten_lim_db",
                   help="max noise reduction in dB (0 = unlimited, 15 = more natural)")
    p.add_argument("--device", choices=list(DEVICES),
                   help="where the model runs; `bench` shows which is best")
    p.add_argument("--gate", choices=["on", "off"])
    p.add_argument("--gate-threshold", type=float, dest="gate_threshold_db")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("run")
    b = sub.add_parser("bench", aliases=["benchmark"])
    b.add_argument("--seconds", type=float, default=10)
    t = sub.add_parser("test")
    t.add_argument("--seconds", type=float, default=10)
    t.add_argument("--no-play", action="store_true")
    c = sub.add_parser("calibrate")
    c.add_argument("--seconds", type=float, default=8)
    f = sub.add_parser("file")
    f.add_argument("inp")
    f.add_argument("out")
    f.add_argument("--no-gate", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    changed = False
    for k in ("input", "output", "monitor", "atten_lim_db", "device", "gate_threshold_db"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
            changed = True
    if args.no_monitor:
        cfg["monitor"] = None
        changed = True
    if args.gate:
        cfg["gate"] = args.gate == "on"
        changed = True
    if changed:
        save_config(cfg)

    {"list": cmd_list, "run": cmd_run, "test": cmd_test,
     "calibrate": cmd_calibrate, "file": cmd_file, "bench": cmd_bench,
     "benchmark": cmd_bench}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
