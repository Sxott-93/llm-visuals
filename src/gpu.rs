use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time;

use crate::nvml::NvmlSession;

/// Statistics for a single GPU
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct GpuStats {
    pub index: u32,
    pub name: String,
    pub utilization_gpu: f32, // %
    pub utilization_mem: f32, // %
    pub mem_total_mb: u64,
    pub mem_used_mb: u64,
    pub mem_free_mb: u64,
    pub power_watts: f32,
    pub power_max_watts: f32,
    pub temperature: Option<f32>,
    pub clock_sm_mhz: u32,
    pub clock_sm_max_mhz: u32,
    pub clock_mem_mhz: u32,
    pub fan_pct: Option<f32>,
    /// Raw tachometer reading (RPM) for backends that expose it (Intel xe).
    pub fan_rpm: Option<u32>,
    /// utilization_gpu was reconstructed from clocks (xpu-smi), not sampled.
    pub util_estimated: bool,
    pub pcie_gen: u32,
    pub pcie_width: u32,
}

impl GpuStats {
    pub fn vram_percent(&self) -> f32 {
        if self.mem_total_mb == 0 {
            0.0
        } else {
            (self.mem_used_mb as f32 / self.mem_total_mb as f32) * 100.0
        }
    }

    pub fn vram_gb(&self) -> f32 {
        self.mem_used_mb as f32 / 1024.0
    }

    pub fn vram_total_gb(&self) -> f32 {
        self.mem_total_mb as f32 / 1024.0
    }

    pub fn power_frac(&self) -> f32 {
        if self.power_max_watts <= 0.0 {
            0.0
        } else {
            (self.power_watts / self.power_max_watts).clamp(0.0, 1.0)
        }
    }

    pub fn clock_frac(&self) -> f32 {
        if self.clock_sm_max_mhz == 0 {
            0.0
        } else {
            (self.clock_sm_mhz as f32 / self.clock_sm_max_mhz as f32).clamp(0.0, 1.0)
        }
    }

    /// Short marketing name: "GeForce GTX 1070" → "GTX 1070", "Tesla P100-PCIE-12GB" → "P100".
    pub fn short_name(&self) -> String {
        let n = self
            .name
            .trim_start_matches("NVIDIA ")
            .trim_start_matches("GeForce ")
            .trim_start_matches("Tesla ")
            .trim_start_matches("Advanced Micro Devices, Inc. [AMD/ATI] ")
            .trim_start_matches("AMD ");
        let n = n.split("-PCIE").next().unwrap_or(n);
        let n = n.split("-SXM").next().unwrap_or(n);
        n.trim().to_string()
    }
}

/// One poll: the stats, or the reason no supported GPU backend produced data.
pub type GpuSample = Result<Vec<GpuStats>, String>;

/// Collects GPU stats every 200ms from whichever backend is detected:
/// in-process NVML or nvidia-smi (NVIDIA), xpu-smi (Intel), or Linux amdgpu
/// sysfs (AMD).
pub struct GpuMonitor {
    interval: Duration,
    backend: Arc<GpuBackend>,
}

/// A single GPU telemetry backend.
pub enum GpuBackendKind {
    Nvml(Arc<NvmlSession>),
    NvidiaSmi,
    Xpu,
    Amd(Vec<AmdDevice>),
}

/// A collection of GPU backends, queried in order.
pub struct GpuBackend {
    kinds: Vec<GpuBackendKind>,
}

pub struct AmdDevice {
    pub path: PathBuf,
    pub hwmon: Option<PathBuf>,
    pub name: String,
}

const NVIDIA_QUERY: &str = "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.max.sm,clocks.mem,fan.speed,pcie.link.gen.current,pcie.link.width.current";

/// Known VRAM per Arc Pro model (MiB). xpu-smi does not report memory total.
fn xpu_vram_mb(device_id: u32) -> u64 {
    match device_id {
        0xe223 => 32768, // Arc Pro B70 — 32 GB
        0xe222 => 32768, // Arc Pro B75M
        0x7d67 => 128,   // integrated (approximate, for display only)
        _ => 0,
    }
}

/// Read PCI device ID from sysfs for a given PCI BDF.
fn xpu_pci_device_id(bdf: &str) -> Option<u32> {
    // PCI BDF like 0000:05:00.0 → /sys/bus/pci/devices/0000:05:00.0/device
    // sysfs returns values like "0xe223" — strip the 0x prefix before parsing.
    let path = format!("/sys/bus/pci/devices/{}/device", bdf);
    read_trimmed(&path).and_then(|v| {
        let hex = v.strip_prefix("0x").unwrap_or(&v);
        u32::from_str_radix(hex, 16).ok()
    })
}

/// xpu-smi discovery JSON entry.
#[derive(Debug, Clone)]
struct XpuDevice {
    pub id: u32,
    pub name: String,
    pub pci_bdf: String,
    pub drm_device: String,
}

/// Parse `xpu-smi discovery -j` output.
fn parse_xpu_discovery(text: &str) -> Vec<XpuDevice> {
    let value: serde_json::Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let list = match value.get("device_list").and_then(|v| v.as_array()) {
        Some(l) => l,
        None => return Vec::new(),
    };
    list.iter()
        .filter_map(|d| {
            let id = d.get("device_id")?.as_u64()? as u32;
            let name = d.get("device_name")?.as_str()?.to_string();
            let pci = d.get("pci_bdf_address")?.as_str()?.to_string();
            let drm = d.get("drm_device")?.as_str()?.to_string();
            Some(XpuDevice { id, name, pci_bdf: pci, drm_device: drm })
        })
        .collect()
}

/// xpu-smi stats JSON entry for a single device.
#[derive(Debug, Default)]
struct XpuMetrics {
    pub gpu_freq_mhz: u32,
    pub mem_used_mb: f64,
    pub mem_util_pct: f64,
    pub media_freq_mhz: u32,
}

/// Parse `xpu-smi stats -d <id> -j` output.
fn parse_xpu_stats(text: &str) -> Option<XpuMetrics> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let level = value.get("device_level")?.as_array()?;
    let mut m = XpuMetrics::default();
    for entry in level {
        let metrics_type = entry.get("metrics_type")?.as_str()?;
        let value = entry.get("value")?.as_f64()?;
        match metrics_type {
            "XPUM_STATS_GPU_FREQUENCY" => m.gpu_freq_mhz = value as u32,
            "XPUM_STATS_MEMORY_USED" => m.mem_used_mb = value,
            "XPUM_STATS_MEMORY_UTILIZATION" => m.mem_util_pct = value,
            "XPUM_STATS_MEDIA_ENGINE_FREQUENCY" => m.media_freq_mhz = value as u32,
            _ => {}
        }
    }
    Some(m)
}

/// Map DRM card path to hwmon path for a given PCI BDF.
fn xpu_hwmon_for_bdf(bdf: &str) -> Option<PathBuf> {
    let Ok(hwmons) = std::fs::read_dir("/sys/class/hwmon") else {
        return None;
    };
    for entry in hwmons.flatten() {
        let path = entry.path();
        if read_trimmed(path.join("name")).as_deref() != Some("xe") {
            continue;
        }
        // Resolve the PCI BDF from the device symlink.
        let dev_link = path.join("device");
        if let Ok(target) = std::fs::canonicalize(&dev_link) {
            if let Some(target_bdf) = target.file_name().and_then(|b| b.to_str()) {
                // The canonicalized target is the PCI BDF directory.
                if target_bdf == bdf {
                    return Some(path);
                }
            }
        }
    }
    None
}

/// Read all temperature inputs from an xe hwmon, return the max (most representative).
fn xpu_hwmon_temp(hwmon: &Path) -> Option<f32> {
    let Ok(entries) = std::fs::read_dir(hwmon) else {
        return None;
    };
    let mut max_temp: Option<f32> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_str()?;
        if !name.starts_with("temp") || !name.ends_with("_input") {
            continue;
        }
        let val = read_trimmed(entry.path())?.parse::<f32>().ok()?;
        if val > 0.0 {
            let celsius = val / 1000.0;
            max_temp = Some(max_temp.map_or(celsius, |m| m.max(celsius)));
        }
    }
    max_temp
}

/// Read power (watts) from xe hwmon by sampling energy2 (pkg) twice.
/// Energy counters are in microjoules; power = delta_energy / delta_time.
fn xpu_power_from_hwmon(hwmon: &Path) -> Option<f32> {
    let read_energy = |path: &Path| {
        let val = read_trimmed(path)?.parse::<u64>().ok()?;
        Some(val)
    };
    let path = hwmon.join("energy2_input");
    let (e1, t1) = (read_energy(&path)?, Instant::now());
    // Small delay so the kernel counter advances measurably.
    std::thread::sleep(Duration::from_millis(200));
    let (e2, t2) = (read_energy(&path)?, Instant::now());
    let dt_s = (t2 - t1).as_secs_f64();
    if dt_s <= 0.0 {
        return None;
    }
    // microjoules / (seconds * 1_000_000) = watts
    let watts = (e2 as f64 - e1 as f64) / (dt_s * 1_000_000.0);
    Some(watts.max(0.0) as f32)
}

/// Read power limit (max watts) from xe hwmon power1_cap.
/// power1_cap is in microwatts.
fn xpu_power_max_from_hwmon(hwmon: &Path) -> Option<f32> {
    let microwatts = read_trimmed(hwmon.join("power1_cap"))?.parse::<u64>().ok()?;
    Some(microwatts as f32 / 1_000_000.0)
}

/// Convert /dev/dri/cardN to /sys/class/drm/cardN.
fn drm_to_sysfs(drm_device: &str) -> String {
    // /dev/dri/card0 → /sys/class/drm/card0
    drm_device
        .strip_prefix("/dev/dri/")
        .map(|card| format!("/sys/class/drm/{}", card))
        .unwrap_or_else(|| format!("/sys/class/drm{}", drm_device.trim_start_matches('/')))
}

/// Read PCIe link info from a DRM card device directory.
fn xpu_pcie_info(drm_device: &str) -> (u32, u32) {
    let base = drm_to_sysfs(drm_device);
    let speed = read_trimmed(format!("{}/device/current_link_speed", base));
    let width = read_trimmed(format!("{}/device/current_link_width", base));
    let gen = speed
        .as_deref()
        .and_then(parse_pcie_gen)
        .unwrap_or(0);
    let width = width.and_then(|v| v.parse().ok()).unwrap_or(0);
    (gen, width)
}

impl GpuMonitor {
    pub fn new(backend: Arc<GpuBackend>) -> Self {
        Self {
            interval: Duration::from_millis(200),
            backend,
        }
    }

    /// Run the monitor loop, sending updated stats to the channel.
    /// `filter` empty means all GPUs; otherwise only matching `index` values.
    pub async fn run(
        self,
        tx: tokio::sync::mpsc::Sender<GpuSample>,
        filter: Vec<usize>,
        no_integrated: bool,
    ) {
        let mut interval = time::interval(self.interval);
        loop {
            interval.tick().await;
            let backend = Arc::clone(&self.backend);
            let sample = match tokio::task::spawn_blocking(move || backend.collect()).await {
                Ok(Ok(stats)) => {
                    let stats = filter_gpus(stats, &filter);
                    let stats = if no_integrated {
                        filter_integrated(stats)
                    } else {
                        stats
                    };
                    Ok(stats)
                }
                Ok(Err(e)) => Err(e),
                Err(e) => Err(format!("GPU telemetry task failed: {e}")),
            };
            if tx.send(sample).await.is_err() {
                break;
            }
        }
    }

    /// Parse nvidia-smi CSV output into GpuStats (fallback if NVML is not available).
    pub fn collect_nvidia() -> Result<Vec<GpuStats>, String> {
        run_smi("nvidia-smi", NVIDIA_QUERY).map(|out| parse_csv(&out))
    }

    /// Intel GPUs via xpu-smi stats + sysfs hwmon.
    fn collect_xpu() -> Result<Vec<GpuStats>, String> {
        // 1. Discover devices.
        let output = std::process::Command::new("xpu-smi")
            .args(["discovery", "-j"])
            .output()
            .map_err(|e| format!("Failed to run xpu-smi discovery: {e}"))?;
        if !output.status.success() {
            let msg = String::from_utf8_lossy(&output.stderr)
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("xpu-smi discovery failed")
                .to_string();
            return Err(msg);
        }
        let devices = parse_xpu_discovery(&String::from_utf8_lossy(&output.stdout));
        if devices.is_empty() {
            return Err("xpu-smi discovery returned no devices".into());
        }

        // 2. Collect per-device stats.
        let fan_map = xe_fan_rpm_by_index();
        let mut stats = Vec::with_capacity(devices.len());
        for (idx, dev) in devices.iter().enumerate() {
            let stats_json = std::process::Command::new("xpu-smi")
                .args(["stats", "-d", &dev.id.to_string(), "-j"])
                .output()
                .map_err(|e| format!("Failed to run xpu-smi stats: {e}"))?;
            if !stats_json.status.success() {
                continue;
            }
            let metrics = parse_xpu_stats(&String::from_utf8_lossy(&stats_json.stdout))
                .ok_or_else(|| format!("xpu-smi stats returned invalid JSON for device {}", dev.id))?;

            // 3. Read hwmon for fan + temperature + power.
            let hwmon = xpu_hwmon_for_bdf(&dev.pci_bdf);
            let fan_rpm = fan_map.get(idx).copied();
            let temperature = hwmon.as_ref().map(|h| xpu_hwmon_temp(h.as_ref())).flatten();
            let power_watts = hwmon.as_ref().and_then(|h| xpu_power_from_hwmon(h.as_ref()));
            let power_max_watts = hwmon.as_ref().and_then(|h| xpu_power_max_from_hwmon(h.as_ref()));

            // 4. PCIe from sysfs.
            let (pcie_gen, pcie_width) = xpu_pcie_info(&dev.drm_device);

            // 5. Memory total from known device IDs (PCI device ID, not xpu-smi index).
            let mem_total = xpu_vram_mb(xpu_pci_device_id(&dev.pci_bdf).unwrap_or(0));
            let mem_used_mb = metrics.mem_used_mb as u64;
            let mem_free_mb = mem_total.saturating_sub(mem_used_mb);

            // 6. Utilization estimation: xpu-smi only gives memory utilization.
            // When mem_util is ~0 but GPU frequency is above idle DVFS floor,
            // estimate activity from the clock ratio.
            let mut util_gpu = metrics.mem_util_pct as f32;
            let mut util_estimated = false;
            if util_gpu < 1.0 && metrics.gpu_freq_mhz > 0 {
                let floor = 0.5 * metrics.gpu_freq_mhz as f32;
                if metrics.gpu_freq_mhz as f32 > floor {
                    // SM only boosts above idle P-state with work queued.
                    util_gpu = 50.0;
                    util_estimated = true;
                }
            }

            stats.push(GpuStats {
                index: idx as u32,
                name: dev.name.clone(),
                utilization_gpu: util_gpu,
                utilization_mem: metrics.mem_util_pct as f32,
                mem_total_mb: mem_total,
                mem_used_mb,
                mem_free_mb,
                power_watts: power_watts.unwrap_or(0.0),
                power_max_watts: power_max_watts.unwrap_or(0.0),
                temperature,
                clock_sm_mhz: metrics.gpu_freq_mhz,
                clock_sm_max_mhz: metrics.gpu_freq_mhz, // no max from xpu-smi
                clock_mem_mhz: metrics.media_freq_mhz,
                fan_pct: None, // xe hwmon doesn't expose fan %
                fan_rpm,
                util_estimated,
                pcie_gen,
                pcie_width,
            });
        }

        if stats.is_empty() {
            return Err("xpu-smi stats returned no usable data".into());
        }
        Ok(stats)
    }

    /// Single-shot collect for initial stats.
    pub fn collect_once(backend: &GpuBackend) -> Result<Vec<GpuStats>, String> {
        backend.collect()
    }
}

/// Run an nvidia-smi-compatible CLI with a `--query-gpu` field list and
/// return its CSV, or the tool's own error line.
fn run_smi(bin: &str, query: &str) -> Result<String, String> {
    let output = std::process::Command::new(bin)
        .args([query, "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("Failed to run {bin}: {e}"))?;

    if !output.status.success() {
        // First non-empty line of either stream is the human-readable reason
        // ("Failed to initialize NVML: Driver/library version mismatch", ...).
        let msg = [output.stderr.as_slice(), output.stdout.as_slice()]
            .iter()
            .flat_map(|b| {
                String::from_utf8_lossy(b)
                    .lines()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .find(|l| !l.trim().is_empty())
            .unwrap_or_else(|| format!("{bin} exited with {}", output.status));
        return Err(msg);
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Fan RPM per card from the `xe` driver's hwmon entries, in ascending
/// PCI BDF order (xpu-smi's device index order).
///
/// xe's tachometer is intermittent: at 79 °C and 240 W sustained it reports
/// 0 on most reads, flickering nonzero for a poll or two. Hold the last
/// nonzero reading for FAN_HOLD so the panel doesn't flash 0 RPM between
/// real updates; after that, 0 means the fans genuinely stopped.
fn xe_fan_rpm_by_index() -> Vec<u32> {
    static HOLD: std::sync::Mutex<Vec<(u32, Instant)>> = std::sync::Mutex::new(Vec::new());
    let cards = xe_fan_rpm_raw(Path::new("/sys/class/hwmon"));
    let now = Instant::now();
    let mut hold = HOLD.lock().unwrap_or_else(|e| e.into_inner());
    hold.resize(cards.len(), (0, now));
    cards
        .iter()
        .zip(hold.iter_mut())
        .map(|(&rpm, h)| {
            if rpm > 0 {
                *h = (rpm, now);
                rpm
            } else if now.duration_since(h.1) < FAN_HOLD {
                h.0
            } else {
                0
            }
        })
        .collect()
}

const FAN_HOLD: Duration = Duration::from_secs(20);

/// One instantaneous `fan1_input` read per xe card under `hwmon_root`,
/// sorted by PCI BDF.
fn xe_fan_rpm_raw(hwmon_root: &Path) -> Vec<u32> {
    let Ok(hwmons) = std::fs::read_dir(hwmon_root) else {
        return Vec::new();
    };
    let mut cards: Vec<(String, u32)> = Vec::new(); // (BDF, rpm)
    for entry in hwmons.flatten() {
        let path = entry.path();
        if read_trimmed(path.join("name")).as_deref() != Some("xe") {
            continue;
        }
        // `device` is a symlink to the PCI device; its target's last
        // component is the BDF (e.g. 0000:03:00.0).
        let Some(bdf) = std::fs::canonicalize(path.join("device"))
            .ok()
            .and_then(|p| p.file_name().map(|b| b.to_string_lossy().into_owned()))
        else {
            continue;
        };
        let rpm = read_trimmed(path.join("fan1_input"))
            .and_then(|t| t.parse::<u32>().ok())
            .unwrap_or(0);
        cards.push((bdf, rpm));
    }
    cards.sort();
    cards.into_iter().map(|(_, rpm)| rpm).collect()
}


impl GpuBackend {
    /// Detect all available GPU backends and return them in priority order.
    pub fn detect(nvml: Option<Arc<NvmlSession>>) -> Self {
        let mut kinds: Vec<GpuBackendKind> = Vec::new();
        let mut nvml_ok = false;

        // NVML (highest priority — fastest and most data-rich).
        if let Some(session) = nvml {
            if session.collect_stats().is_ok_and(|gpus| !gpus.is_empty()) {
                kinds.push(GpuBackendKind::Nvml(session));
                nvml_ok = true;
            }
        }

        // nvidia-smi CLI fallback — only when NVML did not succeed.
        if !nvml_ok && GpuMonitor::collect_nvidia().is_ok_and(|gpus| !gpus.is_empty()) {
            kinds.push(GpuBackendKind::NvidiaSmi);
        }

        // Intel XPU (always check — different vendor).
        if GpuMonitor::collect_xpu().is_ok_and(|gpus| !gpus.is_empty()) {
            kinds.push(GpuBackendKind::Xpu);
        }

        // AMD (always check — different vendor).
        let devices = amd_devices();
        if !devices.is_empty() {
            kinds.push(GpuBackendKind::Amd(devices));
        }

        if kinds.is_empty() {
            // Preserve nvidia-smi's useful error when no backend exists.
            kinds.push(GpuBackendKind::NvidiaSmi);
        }

        Self { kinds }
    }

    /// Return a combined name like "nvml+xpu" or "nvml".
    pub fn name(&self) -> String {
        self.kinds
            .iter()
            .map(|k| match k {
                GpuBackendKind::Nvml(_) => "nvml",
                GpuBackendKind::NvidiaSmi => "smi",
                GpuBackendKind::Xpu => "xpu",
                GpuBackendKind::Amd(_) => "amd",
            })
            .collect::<Vec<_>>()
            .join("+")
    }

    /// Collect stats from all backends, merging results with unique indices.
    pub fn collect(&self) -> Result<Vec<GpuStats>, String> {
        let mut all_stats: Vec<GpuStats> = Vec::new();
        let mut errors: Vec<String> = Vec::new();

        for kind in &self.kinds {
            match kind {
                GpuBackendKind::Nvml(session) => {
                    match session.collect_stats() {
                        Ok(mut stats) => {
                            // Re-index to avoid collisions with other backends.
                            for (i, s) in stats.iter_mut().enumerate() {
                                s.index = all_stats.len() as u32 + i as u32;
                            }
                            all_stats.append(&mut stats);
                        }
                        Err(e) => errors.push(e),
                    }
                }
                GpuBackendKind::NvidiaSmi => {
                    match GpuMonitor::collect_nvidia() {
                        Ok(mut stats) => {
                            for (i, s) in stats.iter_mut().enumerate() {
                                s.index = all_stats.len() as u32 + i as u32;
                            }
                            all_stats.append(&mut stats);
                        }
                        Err(e) => errors.push(e),
                    }
                }
                GpuBackendKind::Xpu => {
                    match GpuMonitor::collect_xpu() {
                        Ok(mut stats) => {
                            for (i, s) in stats.iter_mut().enumerate() {
                                s.index = all_stats.len() as u32 + i as u32;
                            }
                            all_stats.append(&mut stats);
                        }
                        Err(e) => errors.push(e),
                    }
                }
                GpuBackendKind::Amd(devices) => {
                    match collect_amd(devices) {
                        Ok(mut stats) => {
                            for (i, s) in stats.iter_mut().enumerate() {
                                s.index = all_stats.len() as u32 + i as u32;
                            }
                            all_stats.append(&mut stats);
                        }
                        Err(e) => errors.push(e),
                    }
                }
            }
        }

        if all_stats.is_empty() && !errors.is_empty() {
            Err(errors.join(", "))
        } else {
            Ok(all_stats)
        }
    }

    /// Get the NVML session if present.
    pub fn nvml_session(&self) -> Option<Arc<NvmlSession>> {
        self.kinds.iter().find_map(|k| {
            if let GpuBackendKind::Nvml(session) = k {
                Some(session.clone())
            } else {
                None
            }
        })
    }
}

#[cfg(target_os = "linux")]
fn amd_devices() -> Vec<AmdDevice> {
    amd_device_paths()
        .into_iter()
        .enumerate()
        .map(|(index, path)| AmdDevice {
            hwmon: find_amd_hwmon(&path),
            name: amd_name(&path, index as u32),
            path,
        })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn amd_devices() -> Vec<AmdDevice> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn amd_device_paths() -> Vec<PathBuf> {
    let mut devices: Vec<PathBuf> = std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            let suffix = name.strip_prefix("card")?;
            if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let device = entry.path().join("device");
            (read_trimmed(device.join("vendor")).as_deref() == Some("0x1002")).then_some(device)
        })
        .collect();
    devices.sort();
    devices
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
fn amd_device_paths() -> Vec<PathBuf> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn collect_amd(devices: &[AmdDevice]) -> Result<Vec<GpuStats>, String> {
    if devices.is_empty() {
        return Err("no AMD GPUs found in /sys/class/drm".into());
    }
    let stats: Vec<GpuStats> = devices
        .iter()
        .enumerate()
        .map(|(index, device)| amd_stats(index as u32, device))
        .collect();
    if stats.iter().all(|gpu| gpu.mem_total_mb == 0) {
        return Err("AMD GPUs found, but amdgpu telemetry is unreadable".into());
    }
    Ok(stats)
}

#[cfg(not(target_os = "linux"))]
fn collect_amd(_devices: &[AmdDevice]) -> Result<Vec<GpuStats>, String> {
    Err("AMD GPU telemetry is available on Linux only".into())
}

fn amd_stats(index: u32, device: &AmdDevice) -> GpuStats {
    let path = &device.path;
    let mem_total_mb = read_u64(path.join("mem_info_vram_total")) / 1024 / 1024;
    let mem_used_mb = read_u64(path.join("mem_info_vram_used")) / 1024 / 1024;
    let (clock_sm_mhz, clock_sm_max_mhz) = read_dpm_clocks(path.join("pp_dpm_sclk"));
    let (clock_mem_mhz, _) = read_dpm_clocks(path.join("pp_dpm_mclk"));
    let (temperature, power_watts, power_max_watts, fan_pct) = amd_hwmon(device.hwmon.as_deref());
    let pcie_gen = read_trimmed(path.join("current_link_speed"))
        .as_deref()
        .and_then(parse_pcie_gen)
        .unwrap_or(0);
    let pcie_width = read_trimmed(path.join("current_link_width"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    GpuStats {
        index,
        name: device.name.clone(),
        utilization_gpu: read_f32(path.join("gpu_busy_percent")),
        utilization_mem: read_f32(path.join("mem_busy_percent")),
        mem_total_mb,
        mem_used_mb,
        mem_free_mb: mem_total_mb.saturating_sub(mem_used_mb),
        power_watts,
        power_max_watts,
        temperature,
        clock_sm_mhz,
        clock_sm_max_mhz,
        clock_mem_mhz,
        fan_pct,
        fan_rpm: None,
        util_estimated: false,
        pcie_gen,
        pcie_width,
    }
}

fn find_amd_hwmon(device: &Path) -> Option<PathBuf> {
    std::fs::read_dir(device.join("hwmon"))
        .ok()
        .and_then(|entries| {
            entries
                .flatten()
                .map(|e| e.path())
                .find(|path| read_trimmed(path.join("name")).as_deref() == Some("amdgpu"))
        })
}

fn amd_hwmon(hwmon: Option<&Path>) -> (Option<f32>, f32, f32, Option<f32>) {
    let Some(hwmon) = hwmon else {
        return (None, 0.0, 0.0, None);
    };
    let temperature = read_optional_f32(hwmon.join("temp1_input")).map(|v| v / 1000.0);
    let power_watts = read_f32(hwmon.join("power1_average")) / 1_000_000.0;
    let power_max_watts = ["power1_cap", "power1_cap_default", "power1_cap_max"]
        .into_iter()
        .map(|file| read_f32(hwmon.join(file)) / 1_000_000.0)
        .find(|watts| *watts > 0.0)
        .unwrap_or(0.0);
    let pwm = read_optional_f32(hwmon.join("pwm1"));
    let pwm_max = read_optional_f32(hwmon.join("pwm1_max"));
    let fan_pct = pwm
        .zip(pwm_max)
        .filter(|(_, max)| *max > 0.0)
        .map(|(value, max)| (value / max * 100.0).clamp(0.0, 100.0));
    (temperature, power_watts, power_max_watts, fan_pct)
}

fn amd_name(device: &Path, index: u32) -> String {
    let slot = read_trimmed(device.join("uevent")).and_then(|text| {
        text.lines()
            .find_map(|line| line.strip_prefix("PCI_SLOT_NAME="))
            .map(str::to_owned)
    });
    if let Some(slot) = slot {
        if let Ok(output) = std::process::Command::new("lspci")
            .args(["-s", &slot])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(name) = text.trim().split_once(": ").map(|(_, name)| name) {
                    return name.to_string();
                }
            }
        }
    }
    let device_id = read_trimmed(device.join("device")).unwrap_or_else(|| format!("index {index}"));
    format!("AMD GPU {device_id}")
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_string())
}

fn read_optional_f32(path: impl AsRef<Path>) -> Option<f32> {
    read_trimmed(path)?.parse().ok()
}

fn read_f32(path: impl AsRef<Path>) -> f32 {
    read_optional_f32(path).unwrap_or(0.0)
}

fn read_u64(path: impl AsRef<Path>) -> u64 {
    read_trimmed(path).and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn read_dpm_clocks(path: impl AsRef<Path>) -> (u32, u32) {
    let Some(text) = read_trimmed(path) else {
        return (0, 0);
    };
    let mut current = 0;
    let mut maximum = 0;
    for line in text.lines() {
        let mhz = line
            .split_whitespace()
            .find_map(|part| part.trim_end_matches("Mhz").parse::<u32>().ok())
            .unwrap_or(0);
        maximum = maximum.max(mhz);
        if line.contains('*') {
            current = mhz;
        }
    }
    (current, maximum)
}

fn parse_pcie_gen(value: &str) -> Option<u32> {
    let gt = value.split_whitespace().next()?.parse::<f32>().ok()?;
    Some(if gt >= 32.0 {
        5
    } else if gt >= 16.0 {
        4
    } else if gt >= 8.0 {
        3
    } else if gt >= 5.0 {
        2
    } else if gt >= 2.5 {
        1
    } else {
        0
    })
}

pub fn parse_csv(stdout: &str) -> Vec<GpuStats> {
    let mut stats = Vec::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 10 {
            continue;
        }
        let num = |i: usize| -> f32 { parts.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0) };
        let int = |i: usize| -> u64 { num(i).max(0.0) as u64 };
        let opt = |i: usize| -> Option<f32> { parts.get(i).and_then(|s| s.parse().ok()) };

        stats.push(GpuStats {
            index: int(0) as u32,
            name: parts[1].to_string(),
            mem_total_mb: int(2),
            mem_used_mb: int(3),
            mem_free_mb: int(4),
            utilization_gpu: num(5),
            utilization_mem: num(6),
            power_watts: num(7),
            power_max_watts: num(8).max(1.0),
            temperature: opt(9),
            clock_sm_mhz: int(10) as u32,
            clock_sm_max_mhz: int(11) as u32,
            clock_mem_mhz: int(12) as u32,
            fan_pct: opt(13),
            fan_rpm: None,
            util_estimated: false,
            pcie_gen: int(14) as u32,
            pcie_width: int(15) as u32,
        });
    }
    stats
}

pub fn filter_gpus(stats: Vec<GpuStats>, filter: &[usize]) -> Vec<GpuStats> {
    if filter.is_empty() {
        stats
    } else {
        stats
            .into_iter()
            .filter(|g| filter.contains(&(g.index as usize)))
            .collect()
    }
}

/// Exclude integrated / non-PCIe GPUs (pcie_gen=0 and pcie_width=0).
/// These share system memory and are not compute-capable for LLM inference.
pub fn filter_integrated(stats: Vec<GpuStats>) -> Vec<GpuStats> {
    stats
        .into_iter()
        .filter(|g| g.pcie_gen > 0 || g.pcie_width > 0)
        .collect()
}

fn next_f(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*seed >> 32) as u32 as f32) / (u32::MAX as f32)
}

/// Demo GPU: a smooth random walk so meters breathe instead of flicker.
pub struct DemoGpu {
    index: usize,
    seed: u64,
    util: f32,
    power: f32,
    temp: f32,
    clock: f32,
    mem_used: f32,
}

impl DemoGpu {
    pub fn new(index: usize) -> Self {
        Self {
            index,
            seed: (index as u64 + 1).wrapping_mul(6364136223846793005),
            util: 20.0,
            power: 0.3,
            temp: 45.0,
            clock: 0.5,
            mem_used: 0.0,
        }
    }

    /// `load` in 0..1 is the inference activity the walk is pulled toward.
    pub fn step(&mut self, load: f32) -> GpuStats {
        let names = [
            "NVIDIA GeForce GTX 1070",
            "Tesla P100-PCIE-12GB",
            "NVIDIA A100-SXM4-80GB",
        ];
        let (mem_total, pmax, cmax): (u64, f32, u32) = match self.index {
            0 => (8192, 151.0, 1911),
            1 => (12288, 250.0, 1328),
            _ => (81920, 400.0, 1410),
        };
        let jitter = |s: &mut u64, k: f32| (next_f(s) - 0.5) * k;
        let target_util = (load * 92.0 + 3.0).clamp(0.0, 100.0);
        self.util += (target_util - self.util) * 0.35 + jitter(&mut self.seed, 14.0);
        self.util = self.util.clamp(0.0, 100.0);
        let target_power = 0.18 + 0.8 * (self.util / 100.0);
        self.power += (target_power - self.power) * 0.25 + jitter(&mut self.seed, 0.04);
        self.power = self.power.clamp(0.05, 1.0);
        let target_temp = 42.0 + 38.0 * self.power;
        self.temp += (target_temp - self.temp) * 0.03 + jitter(&mut self.seed, 0.3);
        let target_clock = if self.util > 8.0 { 0.97 } else { 0.35 };
        self.clock += (target_clock - self.clock) * 0.4 + jitter(&mut self.seed, 0.02);
        self.clock = self.clock.clamp(0.1, 1.0);
        let weights = mem_total as f32 * 0.68;
        let target_mem = weights + mem_total as f32 * 0.22 * load.max(0.15);
        self.mem_used += (target_mem - self.mem_used) * 0.2;
        let mem_used_mb = self.mem_used.clamp(0.0, mem_total as f32) as u64;
        GpuStats {
            index: self.index as u32,
            name: names
                .get(self.index)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("GPU {}", self.index)),
            utilization_gpu: self.util,
            utilization_mem: self.util * 0.6,
            mem_total_mb: mem_total,
            mem_used_mb,
            mem_free_mb: mem_total.saturating_sub(mem_used_mb),
            power_watts: self.power * pmax,
            power_max_watts: pmax,
            temperature: Some(self.temp),
            clock_sm_mhz: (self.clock * cmax as f32) as u32,
            clock_sm_max_mhz: cmax,
            clock_mem_mhz: if self.index == 1 { 715 } else { 3802 },
            fan_rpm: None,
            util_estimated: false,
            fan_pct: if self.index == 1 {
                None
            } else {
                Some((20.0 + 60.0 * self.power).clamp(0.0, 100.0))
            },
            pcie_gen: 3,
            pcie_width: if self.index == 0 { 8 } else { 16 },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_real_nvidia_smi_line() {
        let csv = "0, NVIDIA GeForce GTX 1070, 8192, 7885, 307, 26, 12, 148.04, 151.00, 61, 1873, 1911, 3802, 29, 3, 8\n\
                   1, Tesla P100-PCIE-12GB, 12288, 11799, 489, 32, 5, 46.44, 250.00, 53, 1189, 1328, 715, [N/A], 3, 16\n";
        let s = parse_csv(csv);
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].clock_sm_mhz, 1873);
        assert_eq!(s[0].clock_sm_max_mhz, 1911);
        assert_eq!(s[0].fan_pct, Some(29.0));
        assert_eq!(s[0].pcie_width, 8);
        assert_eq!(s[1].fan_pct, None);
        assert_eq!(s[1].short_name(), "P100");
        assert_eq!(s[0].short_name(), "GTX 1070");
        let amd = GpuStats {
            name: "Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX]".into(),
            ..Default::default()
        };
        assert_eq!(amd.short_name(), "Navi 31 [Radeon RX 7900 XTX]");
    }

    #[test]
    fn parse_xpu_discovery_json() {
        let json = r#"{"device_list":[{"device_id":0,"device_name":"Intel(R) Arc(TM) Pro B70 Graphics","pci_bdf_address":"0000:05:00.0","drm_device":"/dev/dri/card0","uuid":"00000000-0000-0005-0000-0000e2238086","vendor_name":"Intel(R) Corporation"},{"device_id":1,"device_name":"Intel(R) Graphics","pci_bdf_address":"0000:00:02.0","drm_device":"/dev/dri/card1","uuid":"00000000-0000-0200-0000-00067d678086","vendor_name":"Intel(R) Corporation"}]}"#;
        let devs = parse_xpu_discovery(json);
        assert_eq!(devs.len(), 2);
        assert_eq!(devs[0].id, 0);
        assert_eq!(devs[0].name, "Intel(R) Arc(TM) Pro B70 Graphics");
        assert_eq!(devs[0].pci_bdf, "0000:05:00.0");
        assert_eq!(devs[1].id, 1);
        assert_eq!(devs[1].name, "Intel(R) Graphics");
    }

    #[test]
    fn parse_xpu_stats_json() {
        let json = r#"{"device_id":0,"device_level":[{"metrics_type":"XPUM_STATS_GPU_FREQUENCY","value":2800},{"metrics_type":"XPUM_STATS_MEMORY_USED","value":22581.7890625},{"metrics_type":"XPUM_STATS_MEMORY_UTILIZATION","value":69.15},{"metrics_type":"XPUM_STATS_MEDIA_ENGINE_FREQUENCY","value":400}]}"#;
        let m = parse_xpu_stats(json).expect("should parse");
        assert_eq!(m.gpu_freq_mhz, 2800);
        assert_eq!(m.mem_used_mb, 22581.7890625);
        assert_eq!(m.mem_util_pct, 69.15);
        assert_eq!(m.media_freq_mhz, 400);
    }

    #[test]
    fn parse_xpu_stats_empty_device_level() {
        let json = r#"{"device_id":0,"device_level":[]}"#;
        let m = parse_xpu_stats(json).expect("should parse empty");
        assert_eq!(m.gpu_freq_mhz, 0);
        assert_eq!(m.mem_used_mb, 0.0);
    }

    #[test]
    fn parse_xpu_stats_error_returns_none() {
        let json = r#"{"errno":39,"error":"Level Zero Initialization Error"}"#;
        assert!(parse_xpu_stats(json).is_none());
    }

    #[test]
    fn xpu_vram_mb_known_devices() {
        assert_eq!(xpu_vram_mb(0xe223), 32768); // Arc Pro B70
        assert_eq!(xpu_vram_mb(0xe222), 32768); // Arc Pro B75M
        assert_eq!(xpu_vram_mb(0x7d67), 128);   // integrated
        assert_eq!(xpu_vram_mb(0xdead), 0);     // unknown
    }

    #[test]
    #[cfg(unix)]
    fn xe_fans_ordered_by_pci_bdf() {
        let dir =
            std::env::temp_dir().join(format!("llm-visuals-xe-fan-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // hwmon numbering deliberately disagrees with BDF order and RPM order.
        for (hwmon, name, bdf, rpm) in [
            ("hwmon0", "xe", "0000:83:00.0", "900"),
            ("hwmon1", "xe", "0000:03:00.0", "1500"),
            ("hwmon2", "coretemp", "0000:00:00.0", "42"),
        ] {
            let h = dir.join("class").join(hwmon);
            let pci = dir.join("pci").join(bdf);
            std::fs::create_dir_all(&h).unwrap();
            std::fs::create_dir_all(&pci).unwrap();
            std::os::unix::fs::symlink(&pci, h.join("device")).unwrap();
            std::fs::write(h.join("name"), format!("{name}\n")).unwrap();
            std::fs::write(h.join("fan1_input"), format!("{rpm}\n")).unwrap();
        }
        assert_eq!(xe_fan_rpm_raw(&dir.join("class")), vec![1500, 900]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_xpu_smi_error_line_is_skipped() {
        // xpu-smi prints [Error] lines on stdout for bad field sets;
        // those rows must not become GPUs.
        assert!(parse_csv("[Error] No valid metrics matched: 'x'\n").is_empty());
    }

    #[test]
    fn demo_walk_is_bounded() {
        let mut g = DemoGpu::new(1);
        for _ in 0..200 {
            let s = g.step(0.9);
            assert!((0.0..=100.0).contains(&s.utilization_gpu));
            assert!(s.mem_used_mb <= s.mem_total_mb);
            assert!(s.power_watts <= s.power_max_watts);
        }
        assert!(g.step(0.9).utilization_gpu > 50.0);
    }

    #[test]
    fn filter_gpus_empty_keeps_all() {
        let stats = vec![DemoGpu::new(0).step(0.5), DemoGpu::new(1).step(0.5)];
        assert_eq!(filter_gpus(stats.clone(), &[]).len(), 2);
        assert_eq!(filter_gpus(stats, &[1]).len(), 1);
    }

    #[test]
    fn parse_amd_clocks_and_pcie_generation() {
        let dir =
            std::env::temp_dir().join(format!("llm-visuals-amd-clock-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let clocks = dir.join("pp_dpm_sclk");
        std::fs::write(&clocks, "S: 26Mhz *\n1: 500Mhz\n2: 2526Mhz\n").unwrap();
        assert_eq!(read_dpm_clocks(&clocks), (26, 2526));
        assert_eq!(parse_pcie_gen("16.0 GT/s PCIe"), Some(4));
        assert_eq!(parse_pcie_gen("8.0 GT/s PCIe"), Some(3));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn amd_sysfs_values_fill_gpu_stats() {
        let dir =
            std::env::temp_dir().join(format!("llm-visuals-amd-stats-test-{}", std::process::id()));
        let hwmon = dir.join("hwmon/hwmon0");
        std::fs::create_dir_all(&hwmon).unwrap();
        let write = |name: &str, value: &str| std::fs::write(dir.join(name), value).unwrap();
        write("device", "0x744c\n");
        write("gpu_busy_percent", "72\n");
        write("mem_busy_percent", "41\n");
        write("mem_info_vram_total", "25769803776\n");
        write("mem_info_vram_used", "17179869184\n");
        write("pp_dpm_sclk", "0: 500Mhz\n1: 2500Mhz *\n");
        write("pp_dpm_mclk", "0: 96Mhz *\n1: 1249Mhz\n");
        write("current_link_speed", "16.0 GT/s PCIe\n");
        write("current_link_width", "16\n");
        std::fs::write(hwmon.join("name"), "amdgpu\n").unwrap();
        std::fs::write(hwmon.join("temp1_input"), "55000\n").unwrap();
        std::fs::write(hwmon.join("power1_average"), "185000000\n").unwrap();
        std::fs::write(hwmon.join("power1_cap"), "0\n").unwrap();
        std::fs::write(hwmon.join("power1_cap_default"), "339000000\n").unwrap();
        std::fs::write(hwmon.join("pwm1"), "128\n").unwrap();
        std::fs::write(hwmon.join("pwm1_max"), "255\n").unwrap();

        let device = AmdDevice {
            hwmon: find_amd_hwmon(&dir),
            name: amd_name(&dir, 0),
            path: dir.clone(),
        };
        let stats = amd_stats(0, &device);
        assert_eq!(stats.name, "AMD GPU 0x744c");
        assert_eq!(stats.utilization_gpu, 72.0);
        assert_eq!(stats.utilization_mem, 41.0);
        assert_eq!(stats.mem_total_mb, 24_576);
        assert_eq!(stats.mem_used_mb, 16_384);
        assert_eq!(stats.clock_sm_mhz, 2500);
        assert_eq!(stats.clock_sm_max_mhz, 2500);
        assert_eq!(stats.clock_mem_mhz, 96);
        assert_eq!(stats.temperature, Some(55.0));
        assert_eq!(stats.power_watts, 185.0);
        assert_eq!(stats.power_max_watts, 339.0);
        assert!(stats.fan_pct.is_some_and(|fan| (fan - 50.2).abs() < 0.1));
        assert_eq!(stats.pcie_gen, 4);
        assert_eq!(stats.pcie_width, 16);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    #[test]
    #[ignore = "live check: run on a host with real GPUs"]
    fn collects_live_gpu_stats() {
        let stats = GpuBackend::detect(crate::nvml::NvmlSession::new())
            .collect()
            .expect("gpu monitor returned an error");
        for g in &stats {
            eprintln!(
                "gpu: idx={} name='{}' vram={}/{}MB util_gpu={} util_mem={} {}W/{}W temp={:?} clk={}/{}MHz",
                g.index, g.name, g.mem_used_mb, g.mem_total_mb, g.utilization_gpu,
                g.utilization_mem, g.power_watts, g.power_max_watts, g.temperature,
                g.clock_sm_mhz, g.clock_sm_max_mhz
            );
        }
        assert!(!stats.is_empty(), "no GPUs found by any backend");
    }

    #[test]
    #[ignore = "live xpu check: run on a host with Intel Arc GPUs"]
    fn collects_live_xpu_stats() {
        let stats = GpuMonitor::collect_xpu().expect("xpu gpu monitor returned an error");
        for g in &stats {
            eprintln!(
                "xpu gpu: idx={} name='{}' vram={}/{}MB util_gpu={} util_mem={} temp={:?} clk={}/{}MHz pcie={}/{}",
                g.index, g.name, g.mem_used_mb, g.mem_total_mb, g.utilization_gpu,
                g.utilization_mem, g.temperature, g.clock_sm_mhz, g.clock_sm_max_mhz,
                g.pcie_gen, g.pcie_width
            );
        }
        assert!(!stats.is_empty(), "no XPU GPUs found");
    }
}
