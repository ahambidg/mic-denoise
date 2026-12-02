# mic-denoise

Free, local noise suppression for your Teams mic on Windows, aimed at noisy open offices.
It runs DeepFilterNet3 (a neural speech-enhancement model) and then a **voice gate** that
mutes speech quieter than yours. Your mic is at your mouth; colleagues on their own calls
are a few metres away, so after denoising there is usually a clear level gap between them.

```
AirPods mic ──► DeepFilterNet3 ──► voice gate ──► VB-Cable "CABLE Input" ──► Teams mic = "CABLE Output"
(16 kHz, Windows    (removes non-     (mutes other
 upsamples to 48k)   speech noise)     people's voices)
```

CPU use is about 2 ms per 10 ms of audio on one core, and it can run on the Intel NPU
instead (see below). Added delay is roughly 40–60 ms.

## One-time setup (Windows)

1. **Python 3.12**: install from python.org (tick *Add python.exe to PATH*) or
   `winget install Python.Python.3.12`.
2. **VB-Cable** (free): download from <https://vb-audio.com/Cable/>, extract, run
   `VBCABLE_Setup_x64.exe` as administrator, then reboot.
3. **This tool**:
   ```
   git clone https://github.com/ahambidg/mic-denoise.git
   cd mic-denoise
   pip install -r requirements.txt
   ```
   The first run downloads the 16 MB model from Hugging Face and checks its SHA-256.
   If the proxy blocks that, open the URL the error message prints in a browser and save
   the file where it says.

## Use

```
python mic_denoise.py list                                  # find your device names
python mic_denoise.py --input "AirPods" test                # record 10 s, hear raw vs cleaned
python mic_denoise.py calibrate                             # sets the voice-gate threshold
python mic_denoise.py run                                   # or double-click run.bat
```

Settings you pass (`--input`, `--output`, `--atten-lim`, …) are saved to `config.json`,
so after the first time `run` needs no arguments.

**In Teams**, under Settings > Devices:
- **Microphone**: `CABLE Output (VB-Audio Virtual Cable)`
- **Speaker**: the AirPods *Hands-Free* / *Headset* device. While the tool has the AirPods
  mic open, Windows keeps the AirPods in hands-free mode, and the stereo endpoint goes silent.
- Noise suppression: try it both on and off. It usually doesn't hurt.

### Keys while running
| key | action |
|---|---|
| `b` | bypass (hear the difference: colleagues will hear your raw mic) |
| `g` | voice gate on/off |
| `[` / `]` | gate threshold down/up 2 dB (lower = opens more easily) |
| `s` | save current settings |
| `q` | quit |

The status line shows the input and output levels, whether the gate is open, the buffer
size, and how long the model takes per 10 ms of audio.

### Hearing yourself
`--monitor "AirPods"` also plays the cleaned signal into your AirPods. Use it briefly to
check how you sound; leave it off on calls (`--no-monitor`).

## Running on the NPU (or GPU)

```
python mic_denoise.py bench                 # times cpu / ov-cpu / gpu / npu on this machine
python mic_denoise.py --device npu run      # saved; later runs use it automatically
```

`bench` reports, for each device, the time per 10 ms of audio, the CPU time used per hop
(how much the CPU still works, i.e. battery and heat), and the largest difference from the
default output (under 1e-3 is inaudible). A device that isn't usable shows *not available*.
If `run` can't load the chosen device it says why and falls back to `cpu`.

- The first `npu`/`gpu` run compiles the model, which can take 10–60 s. The result is
  cached in `models/ov_cache`, so later starts are quick.
- OpenVINO needs the Intel NPU driver. If `bench` reports no NPU, update it through Dell
  Command Update or Intel's driver page.
- These devices use `models/denoiser_static.onnx`, built automatically from the downloaded
  model by `static_model.py` and checked against it (it is rebuilt whenever that rewrite
  changes). It is the same network, changed in two ways:
  - **Static:** the first-frame check, the `If` and the sequence ops are removed, because
    the NPU needs a graph with fixed shapes and no branches.
  - **Float16-safe:** the NPU computes in float16. The original model's spectrum values are
    so small that they flush to zero there, and the result was NaN, i.e. silence (issue #2).
    The rewrite runs the spectral path 256× larger and compensates exactly, so float32
    output matches the original to ~1e-5.
- Pick whichever device has the lowest `cpu ms` and a p99 comfortably under 10 ms. The
  model is so small that the NPU mainly saves power. Float16 rounding makes the NPU's
  output differ very slightly from the CPU's (`max diff` around 1e-3); that is inaudible.
- If a device ever shows `NaN` in `bench`, or `NaN resets` appears on the status line,
  use another `--device` and open an issue with the output.

### Testing without an NPU

`tools/fp16_emulate.py` rewrites a model so that it rounds every tensor to float16 with
flush-to-zero on the CPU, and `tools/fp16_check.py` compares it with the original on
quiet, normal and clipping speech (it needs `samples/noisy_snr0.wav` from the DeepFilterNet
repo's `assets/`):

```
python static_model.py
python tools/fp16_emulate.py models/denoiser_static.onnx
python tools/fp16_check.py models/denoiser_static.fp16emu.onnx --safe
```

## Tuning

- **Calibrate in the real situation**: run `calibrate` while colleagues nearby are on calls.
  It reports the level gap between them and you. 10 dB or more works well; under 6 dB the
  gate can't separate you reliably.
- **Your first word gets cut off** → press `[` a couple of times, or raise `gate_hold_ms`
  in `config.json`.
- **Colleagues still leak through between your sentences** → press `]`.
- **You sound processed or underwater** → `--atten-lim 15` caps noise reduction at 15 dB,
  which leaves a little room tone and sounds more natural.
- **AirPods mic or laptop mic?** The AirPods mic is closer to your mouth, so the gate works
  better with it, but Bluetooth limits it to 16 kHz. The laptop mic records full 48 kHz
  and keeps the AirPods in high-quality listening mode, but sits further away. Try both
  with `test`.

## Limits

- The gate works on level, not on who is speaking. A colleague leaning over your desk is
  as loud as you and will get through, and while you talk, the people behind you are only
  reduced by DeepFilterNet, not removed.
- Close the tool when you're not on a call: holding the AirPods mic open keeps them in
  lower-quality hands-free mode.

## Credits

- Model: DeepFilterNet3 by Hendrik Schröter (MIT/Apache-2.0),
  <https://github.com/Rikorose/DeepFilterNet>
- Streaming ONNX export: torchDF by grazder, <https://github.com/grazder/DeepFilterNet/tree/torchDF_main/torchDF>
- Hosted model file: <https://huggingface.co/kimtos-labs/denoiser-dfn3> (Apache-2.0)

## License

The code in this repository is MIT-licensed (see [LICENSE](LICENSE)). The model file is not
part of this repository: it is downloaded on first run and keeps its own licence
(DeepFilterNet3 is MIT/Apache-2.0; the hosted ONNX export is Apache-2.0).
