# Forward (this fork)

Upstream: https://github.com/DingoOz/llm-visuals

This fork expands llm-visuals to **handle multiple GPUs from different vendors simultaneously** and adds sysfs-based monitoring for Intel Arc B70 hardware.

## Multi-vendor GPU support

The original code could detect both NVIDIA and Intel cards, but would only show one card type at a time. This fork fixes the collection pipeline so all detected GPUs render together regardless of whether they're NVIDIA (NVML/nvidia-smi), Intel (xpu-smi), or Apple Silicon (macmon/powermetrics).

## Intel Arc B70: sysfs patching (Xe driver only)

The upstream xpu-smi tool returns `"N/A"` for utilization, power, temperature, and name on Arc B70 hardware. This fork supplements `xpu-smi` with:

- **Name** — `xpu-smi discovery` table parsed from header lines.
- **Temperature** — `hwmon/<N>/temp2_input` (package sensor, Xe hwmon).
- **Fan speed** — `hwmon/<N>/fan1_input` (already had partial support).
- **GPU utilization** — delta of `tile0/gt{0,1}/gtidle/idle_residency_ms` (Xe architecture only).
- **Power draw** — delta of `hwmon/<N>/energy1_input` (μJ / Δt → W).

Detection scans `/sys/class/hwmon` for entries named `"xe"` — the Intel Xe driver's hwmon node. This covers **Gen11+ Intel GPUs** (Ice Lake, Tiger Lake, Iris Xe, Arc, Battlemage). Pre-Xe i915-based GPUs (Gen9 Skylake and earlier) are not supported by this sysfs patching.

These fields are patched into the existing `GpuStats` struct when xpu-smi reports N/A, so the display is identical — no UI changes needed.

## Integrated GPU exclusion

`xpu-smi` lists integrated GPUs next to discrete cards. They share system memory, so their VRAM readings are misleading and they are not compute-capable. The fork drops any GPU with no PCIe link (`pcie_gen = 0` and `pcie_width = 0`) from the display by default; pass `--no-integrated=false` to show them again.

Because `xpu-smi` reports `-1` for both PCIe fields on Xe hardware (which would parse as 0 and misclassify a real card as integrated), the PCIe link is read from sysfs instead: `/sys/bus/pci/devices/<bdf>/current_link_speed` and `current_link_width`, with the BDF taken from `xpu-smi discovery`. This also fixes the PCIe display for Arc cards, which previously showed 0/0.
