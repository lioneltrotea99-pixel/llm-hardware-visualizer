# AI Mission Control

**v0.2.1 — early public preview**

An animated, local-first Windows dashboard for visualising LLM inference hardware. See GPU and system memory fill and release as models load, PCIe and disk traffic pulse along a conceptual hardware topology, and GPU and CPU cooling motion respond to load.

## See it in action

![AI Mission Control animated replay of recorded model loading and inference](demo.gif)

**Recorded telemetry replay.** This time-compressed demonstration combines measured GPU/PCIe samples from a Qwen3.5-9B Q8_0 cached-model reload and selected observations from a separate inference run. The animation uses the dashboard's hardware renderer; it is not continuous screen footage. The observed PCIe receive peak was 16.42 GB/s, and the separate inference test reached 99% GPU utilisation at 67.6 tokens/s (run average). Device-wide measurements do not prove individual tensor transfers, exact weight/KV placement or a cold SSD read. Missing readings remain unavailable. Fan animation is utilisation-responsive; physical GPU fan percentage is a separate sensor reading.

### Rendered dashboard views

These are offline visualisations using the current dashboard hardware renderer, not screenshots of a running browser. The inference panel replays a recorded sample; the dense and MoE panels use illustrative data.

**Recorded inference telemetry (selected sample)**

![Dashboard replay showing GPU and system RAM utilisation during inference](dashboard-inference.png)

**Illustrative model allocation — dense and mixture-of-experts**

![Illustrative dense model dashboard](dashboard-dense.png)

![Illustrative MoE model dashboard with GPU and system RAM split](dashboard-moe.png)

The two model scenarios are explicitly illustrative. They are not measured placements from the Qwen test.

## Quick start

Requirements: Windows 10/11, Python 3.10+ on PATH, a modern browser, and (for live GPU measurements) NVIDIA drivers with `nvidia-smi` available. No additional Python packages are required.

Download or clone this repository, then double-click **Launch-Mission-Control.cmd**, or from its directory run:

```powershell
python mission_control.py --open
```

The local dashboard opens at http://127.0.0.1:18100/. Stop with Ctrl+C in its own console. If the port is occupied, choose another with `--port 18101`.

Optional settings (no changes to model runtimes):

```powershell
python mission_control.py --open --models-root "D:\Models" --storage-path "D:\"
```

By default, only the home volume is displayed and no GGUF file metadata is opened. Set `--models-root` to explicitly permit bounded metadata header reads from already identified GGUF models in that directory. The optional `--legacy-routers` flag enables existing Unified/Basalt/Loyal loopback health adapters when used with compatible installations. The default runtime sources are Ollama and discovered llama-server listeners.

To explore the visuals without hardware polling, run `python mission_control.py --preview --open` and select **Model scenarios**. Use `python mission_control.py --self-test` for the included unit tests.

## Features

- Animated 3D-style GPU, CPU, system RAM, SSD and radiator topology.
- Live NVIDIA VRAM utilisation, GPU temperature, power, cooling percentage and PCIe rates where supported.
- Windows CPU, RAM, disk throughput and process GPU memory counters.
- Load-responsive GPU and AIO fan motion, or sensor-driven motion when available.
- Illustrative dense, MoE and oversized dense/offloaded model scenarios.
- Read-only runtime observation: Ollama and detected llama-server, optional local router adapters.
- GPU/RAM weights, KV cache and compute allocation only when explicitly reported by compatible runtimes.

## Privacy and limitations

The observer runs locally and binds to loopback. It has no external asset dependencies, does not send prompts, does not change runtime settings, load or unload models, or control physical fans. It makes bounded local metadata requests; protected endpoints remain protected. It intentionally does not claim to trace individual tensors, determine expert activation, or reveal model thoughts. Device-wide memory and traffic are not exact model-specific allocations. Load-responsive fan motion is illustrative; reported physical GPU fan percentage and optional AIO RPM are separate measurements. AIO readings require an already available identifiable sensor provider.

This is a Windows/NVIDIA-first prototype, not a universal hardware monitor. Actual counters and supported fields depend on the driver, OS and runtime. Live device VRAM release/refill and inference were validated on a Qwen3.5-9B Q8_0 setup; exact tensor routes, cold SSD reads and physical AIO RPM were not established. The periodic GPU process re-enumeration improvement passed software tests but awaits normal-host live verification.

The public repository contains source, documentation and a curated demonstration using anonymised selected telemetry readings. No raw host logs, personal identifiers, model weights or private configuration files are published. The visual shapes are representative hardware, not an exact hardware inventory.

## Project status

Early public preview. Feedback and reproducible issues are welcome. Licensed under the [MIT License](LICENSE).
