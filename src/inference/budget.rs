use crate::config::{ModelConfig, ServerConfig};
use anyhow::Context;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramBudgetPlan {
    pub n_ctx: u32,
    pub context_vram_bytes: u64,
    pub model_vram_on_gpu_bytes: u64,
    pub model_vram_total_bytes: u64,
    pub projector_vram_bytes: u64,
    pub mtp_vram_bytes: u64,
    pub total_gpu_vram_bytes: u64,
}

impl VramBudgetPlan {
    pub fn total_estimated_vram_bytes(&self) -> u64 {
        self.model_vram_on_gpu_bytes
            + self.projector_vram_bytes
            + self.mtp_vram_bytes
            + self.context_vram_bytes
    }
}

/// Splits a sharded GGUF file name such as `model-00002-of-00004.gguf` into its stem,
/// shard number and shard count. Returns `None` for any other name.
pub(crate) fn split_gguf_name(filename: &str) -> Option<(&str, u32, u32)> {
    let stem = filename.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (stem, index) = rest.rsplit_once('-')?;
    let digits = |text: &str| text.len() == 5 && text.bytes().all(|b| b.is_ascii_digit());
    if stem.is_empty() || !digits(index) || !digits(total) {
        return None;
    }
    Some((stem, index.parse().ok()?, total.parse().ok()?))
}

/// Size of the weights at `path`. For a split GGUF the path names the first shard and the
/// result is the sum of every shard beside it, because llama.cpp maps all of them; a
/// missing shard is an error so callers fall back to their parameter-based estimate.
pub fn model_weights_bytes(path: &str) -> std::io::Result<u64> {
    let path = std::path::Path::new(path);
    let size = std::fs::metadata(path)?.len();
    let Some((stem, 1, total)) = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(split_gguf_name)
    else {
        return Ok(size);
    };
    let dir = path.parent().unwrap_or_else(|| std::path::Path::new(""));
    let mut sum = 0;
    for index in 1..=total {
        sum += std::fs::metadata(dir.join(format!("{stem}-{index:05}-of-{total:05}.gguf")))?.len();
    }
    Ok(sum)
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;

    let b = bytes as f64;
    if b >= TB {
        format!("{:.2} TiB", b / TB)
    } else if b >= GB {
        format!("{:.2} GiB", b / GB)
    } else if b >= MB {
        format!("{:.2} MiB", b / MB)
    } else if b >= KB {
        format!("{:.2} KiB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

pub fn format_params(params: u64) -> String {
    let p = params as f64;
    if p >= 1_000_000_000.0 {
        let val = p / 1_000_000_000.0;
        if (val.fract() * 10.0).round() == 0.0 {
            format!("{:.0}B", val)
        } else {
            format!("{:.1}B", val)
        }
    } else if p >= 1_000_000.0 {
        let val = p / 1_000_000.0;
        if (val.fract() * 10.0).round() == 0.0 {
            format!("{:.0}M", val)
        } else {
            format!("{:.1}M", val)
        }
    } else if p >= 1_000.0 {
        format!("{:.0}K", p / 1_000.0)
    } else {
        format!("{}", params)
    }
}

pub fn format_tokens(tokens: u32) -> String {
    if tokens >= 1_000_000 {
        format!("{:.1}M tokens", tokens as f64 / 1_000_000.0)
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}K tokens", tokens / 1024)
    } else if tokens >= 1000 {
        format!("{:.1}K tokens", tokens as f64 / 1000.0)
    } else {
        format!("{} tokens", tokens)
    }
}

static TOTAL_GPU_VRAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();

pub fn detect_total_gpu_vram() -> Option<u64> {
    *TOTAL_GPU_VRAM.get_or_init(query_total_gpu_vram_uncached)
}

fn query_total_gpu_vram_uncached() -> Option<u64> {
    if let Ok(output) = crate::embedding::no_window(
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]),
    )
    .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(line) = text.lines().next() {
                if let Ok(mib) = line.trim().parse::<u64>() {
                    return Some(mib * 1024 * 1024);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Ok(bytes) = text.trim().parse::<u64>() {
                    return Some(bytes);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<u64>() {
                            return Some(kb * 1024);
                        }
                    }
                }
            }
        }
    }

    None
}

pub fn detect_used_gpu_vram() -> Option<u64> {
    let output = crate::embedding::no_window(
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]),
    )
    .output()
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mib: u64 = text.lines().next()?.trim().parse().ok()?;
    Some(mib * 1024 * 1024)
}

static TOTAL_SYSTEM_RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();

pub fn detect_total_system_ram() -> Option<u64> {
    *TOTAL_SYSTEM_RAM.get_or_init(query_total_system_ram_uncached)
}

fn query_total_system_ram_uncached() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) != 0 {
                return Some(status.ullTotalPhys);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Ok(bytes) = text.trim().parse::<u64>() {
                    return Some(bytes);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<u64>() {
                            return Some(kb * 1024);
                        }
                    }
                }
            }
        }
    }

    None
}

pub fn calculate_ram_budget(server: &ServerConfig) -> u64 {
    let total_ram = detect_total_system_ram().unwrap_or(32 * 1024 * 1024 * 1024);
    let ratio = server.ram_budget_ratio.clamp(0.01, 1.0);
    ((total_ram as f64) * ratio) as u64
}

fn detect_available_system_ram() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullAvailPhys)
    }
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kib = info
            .lines()
            .find_map(|line| line.strip_prefix("MemAvailable:"))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?;
        kib.checked_mul(1024)
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("vm_stat").output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let page_size = text
            .lines()
            .next()?
            .split_whitespace()
            .find_map(|word| word.parse::<u64>().ok())?;
        let free = text
            .lines()
            .find_map(|line| line.strip_prefix("Pages free:"))?
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()
            .ok()?;
        free.checked_mul(page_size)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    None
}

pub fn heuristic_model_params(model: &ModelConfig) -> u64 {
    if let Some(p) = model.total_params {
        if p > 0 {
            return p;
        }
    }

    let text = format!("{} {} {}", model.id, model.name, model.model_path).to_lowercase();
    if text.contains("70b") {
        70_000_000_000
    } else if text.contains("32b") {
        32_000_000_000
    } else if text.contains("27b") {
        27_000_000_000
    } else if text.contains("14b") {
        14_000_000_000
    } else if text.contains("9b") || text.contains("8b") {
        8_000_000_000
    } else if text.contains("7b") {
        7_000_000_000
    } else if text.contains("3b") || text.contains("4b") {
        3_500_000_000
    } else if text.contains("1.5b") || text.contains("1b") || text.contains("0.8b") {
        1_500_000_000
    } else {
        let file_size = model_weights_bytes(&model.model_path).unwrap_or(0);
        if file_size >= 12 * 1024 * 1024 * 1024 {
            32_000_000_000
        } else if file_size >= 5 * 1024 * 1024 * 1024 {
            27_000_000_000
        } else if file_size >= 2 * 1024 * 1024 * 1024 {
            7_000_000_000
        } else {
            1_500_000_000
        }
    }
}

pub fn estimate_total_layers(model: &ModelConfig) -> u32 {
    let params = heuristic_model_params(model);
    match params {
        p if p < 4_000_000_000 => 28,
        p if p < 10_000_000_000 => 32,
        p if p < 18_000_000_000 => 48,
        p if p < 36_000_000_000 => 64,
        p if p < 80_000_000_000 => 80,
        _ => 96,
    }
}

pub fn parse_cache_type_multiplier(args: &str, flag_long: &str, flag_short: &str) -> f64 {
    let value = super::engines::llama_server::cli_option(args, flag_long, flag_short);
    cache_type_multiplier(value)
}

fn cache_type_multiplier(value: Option<&str>) -> f64 {
    let clean = value.unwrap_or_default().to_ascii_lowercase();
    if clean.contains("q4_0") || clean.contains("q4_1") || clean.contains("iq4") {
        0.28
    } else if clean.contains("q5_0") || clean.contains("q5_1") {
        0.35
    } else if clean.contains("q8_0") || clean.contains("fp8") || clean.contains("f8") {
        0.53
    } else {
        1.0
    }
}

pub fn estimate_bytes_per_token(model: &ModelConfig) -> u64 {
    let extra_args = model
        .runtime
        .as_ref()
        .and_then(|r| r.extra_args.as_deref())
        .unwrap_or("");

    let params = heuristic_model_params(model);
    let base = match params {
        p if p < 2_000_000_000 => 16 * 1024,
        p if p < 10_000_000_000 => 32 * 1024,
        p if p < 35_000_000_000 => 64 * 1024,
        _ => 128 * 1024,
    };

    use super::engines::llama_server::{cli_option, default_kv_cache_type};
    use crate::config::EngineKind::{LlamaServer, LlamaServerPrism};
    let llama_default = match model.engine_plan().first() {
        Some(LlamaServer | LlamaServerPrism) => {
            default_kv_cache_type(cli_option(extra_args, "--flash-attn", "-fa"))
        }
        _ => None,
    };
    let k_mult =
        cache_type_multiplier(cli_option(extra_args, "--cache-type-k", "-ctk").or(llama_default));
    let v_mult =
        cache_type_multiplier(cli_option(extra_args, "--cache-type-v", "-ctv").or(llama_default));
    let quant_mult = (k_mult + v_mult) / 2.0;

    ((base as f64 * quant_mult).max(1024.0)) as u64
}

pub fn calculate_budget(model: &ModelConfig, _server: &ServerConfig) -> VramBudgetPlan {
    let total = detect_total_gpu_vram();
    calculate_budget_for_load(model, total)
}

pub(crate) fn calculate_budget_for_load(model: &ModelConfig, total: Option<u64>) -> VramBudgetPlan {
    let total_vram = total.unwrap_or(24 * 1024 * 1024 * 1024);

    let total_model_bytes = model_weights_bytes(&model.model_path).unwrap_or_else(|_| {
        if let (Some(params), Some(bpw)) = (model.total_params, model.bits_per_weight) {
            ((params as f64 * bpw) / 8.0) as u64
        } else {
            4 * 1024 * 1024 * 1024
        }
    });

    let gpu_layers = model.runtime.as_ref().map(|r| r.gpu_layers).unwrap_or(99);
    let total_layers = estimate_total_layers(model);
    let model_vram_on_gpu = if gpu_layers == 0 {
        0
    } else if gpu_layers >= total_layers || gpu_layers >= 90 {
        total_model_bytes
    } else {
        let offload_ratio = (gpu_layers as f64 / total_layers as f64).clamp(0.0, 1.0);
        ((total_model_bytes as f64) * (0.05 + 0.95 * offload_ratio)).min(total_model_bytes as f64)
            as u64
    };

    let projector_vram = if let Some(ref mmproj) = model.mmproj_path {
        std::fs::metadata(mmproj).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let mtp_vram = if let Some(ref mtp) = model.mtp_path {
        std::fs::metadata(mtp).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let n_ctx = model.effective_context_limit();
    let context_vram = if gpu_layers == 0 || kv_cache_on_cpu(model) {
        0
    } else {
        u64::from(n_ctx) * estimate_bytes_per_token(model)
    };

    VramBudgetPlan {
        n_ctx,
        context_vram_bytes: context_vram,
        model_vram_on_gpu_bytes: model_vram_on_gpu,
        model_vram_total_bytes: total_model_bytes,
        projector_vram_bytes: projector_vram,
        mtp_vram_bytes: mtp_vram,
        total_gpu_vram_bytes: total_vram,
    }
}

fn kv_cache_on_cpu(model: &ModelConfig) -> bool {
    model
        .runtime
        .as_ref()
        .and_then(|runtime| runtime.extra_args.as_deref())
        .is_some_and(|args| args.split_whitespace().any(|arg| arg == "--no-kv-offload"))
}

/// Select the runtime context once, before persisting the local catalog entry.
pub(crate) fn setup_context(
    model: &ModelConfig,
    server: &ServerConfig,
) -> anyhow::Result<(u32, bool)> {
    let native = crate::detect::read_gguf(std::path::Path::new(&model.model_path))
        .ok()
        .and_then(|header| header.context_length);
    let total_vram = detect_total_gpu_vram();
    let plan = calculate_budget_for_load(model, total_vram);
    let args = model
        .runtime
        .as_ref()
        .and_then(|runtime| runtime.extra_args.as_deref())
        .unwrap_or_default();
    let gpu_enabled = model
        .runtime
        .as_ref()
        .is_none_or(|runtime| runtime.gpu_layers > 0)
        && server.engine_backend.as_deref() != Some("cpu")
        && !std::env::var("RUNE_FORCE_CPU")
            .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        && !std::env::var("RUNE_ENGINE_BACKEND")
            .is_ok_and(|value| value.eq_ignore_ascii_case("cpu"));
    let flash = super::engines::llama_server::cli_option(args, "--flash-attn", "-fa");
    let scratch = if flash == Some("off") { 768 } else { 512 } * 1024 * 1024;
    let draft = if model.has_mtp() {
        1536 * 1024 * 1024
    } else {
        0
    };
    let overhead = plan.projector_vram_bytes + plan.mtp_vram_bytes + scratch + draft;
    let bytes_per_token = estimate_bytes_per_token(model);

    if let Some(maximum) = native
        && gpu_enabled
        && !kv_cache_on_cpu(model)
        && let Some((total, used)) = total_vram.zip(detect_used_gpu_vram())
    {
        let budget = (total as f64 * server.vram_budget_ratio.clamp(0.0, 1.0)) as u64;
        let remaining = budget
            .saturating_sub(used)
            .saturating_sub(plan.model_vram_on_gpu_bytes + overhead);
        let tokens = fit_context(remaining, bytes_per_token, Some(maximum));
        if tokens > 0 {
            return Ok((tokens, false));
        }
    }

    let available = detect_available_system_ram()
        .context("Cannot measure available RAM for model context setup")?;
    let remaining = available
        .min(calculate_ram_budget(server))
        .saturating_sub(plan.model_vram_total_bytes + overhead);
    let tokens = fit_context(remaining, bytes_per_token, native);
    anyhow::ensure!(
        tokens > 0,
        "Insufficient available RAM to set a context window for '{}'",
        model.id
    );
    Ok((tokens, true))
}

fn fit_context(remaining: u64, bytes_per_token: u64, maximum: Option<u32>) -> u32 {
    let fitting = remaining.checked_div(bytes_per_token).unwrap_or(0);
    fitting.min(u64::from(maximum.unwrap_or(u32::MAX))) as u32
}

#[derive(Debug, Clone, PartialEq)]
pub struct MachineSweetSpotVerdict {
    pub recommended_quantization: String,
    pub reason: String,
    pub fits_vram: bool,
    pub fits_ram: bool,
    pub estimated_memory_bytes: u64,
    pub is_sweet_spot: bool,
}

pub fn evaluate_machine_sweet_spot(
    params: u64,
    current_quant: &str,
    bits_per_weight: f64,
    context_tokens: u32,
    server: Option<&ServerConfig>,
) -> MachineSweetSpotVerdict {
    let total_vram = detect_total_gpu_vram();
    let total_ram = detect_total_system_ram().unwrap_or(16 * 1024 * 1024 * 1024);
    let ram_budget_ratio = server.map_or(0.20, |s| s.ram_budget_ratio);
    let ram_budget = (total_ram as f64 * ram_budget_ratio) as u64;

    let is_cpu_mode = server.and_then(|s| s.engine_backend.as_deref()) == Some("cpu")
        || std::env::var("RUNE_FORCE_CPU").is_ok()
        || std::env::var("RUNE_ENGINE_BACKEND").is_ok_and(|b| b.eq_ignore_ascii_case("cpu"))
        || total_vram.is_none();

    let weight_bytes = (params as f64 * bits_per_weight / 8.0) as u64;
    let kv_bytes = (context_tokens as u64).saturating_mul(if params > 20_000_000_000 {
        64 * 1024
    } else {
        32 * 1024
    });
    let total_estimated = weight_bytes.saturating_add(kv_bytes);
    let fits_ram = total_estimated <= ram_budget;

    if is_cpu_mode || total_vram.is_none() {
        let recommended = "Q4_K_M";
        let is_sweet_spot = current_quant.to_ascii_uppercase().contains("Q4") && fits_ram;
        let reason = if !fits_ram {
            format!(
                "Exceeds 20% system RAM limit ({:.1} GiB needed > {:.1} GiB budget). Choose smaller variant or tighter quant.",
                total_estimated as f64 / 1_073_741_824.0,
                ram_budget as f64 / 1_073_741_824.0
            )
        } else if is_sweet_spot {
            format!(
                "★ CPU Sweet Spot: Fits within 20% RAM limit ({:.1} GiB / {:.1} GiB budget) with high-efficiency integer vector decoding.",
                total_estimated as f64 / 1_073_741_824.0,
                ram_budget as f64 / 1_073_741_824.0
            )
        } else {
            format!(
                "Fits CPU RAM ({:.1} GiB / {:.1} GiB budget); Q4_K_M recommended for 2-3x faster CPU execution without RAM bloat.",
                total_estimated as f64 / 1_073_741_824.0,
                ram_budget as f64 / 1_073_741_824.0
            )
        };
        MachineSweetSpotVerdict {
            recommended_quantization: recommended.to_string(),
            reason,
            fits_vram: false,
            fits_ram,
            estimated_memory_bytes: total_estimated,
            is_sweet_spot,
        }
    } else {
        let vram = total_vram.unwrap_or(0);
        let usable_vram = (vram as f64 * 0.88) as u64;
        let fits_vram = total_estimated <= usable_vram;
        let vram_gib = vram as f64 / 1_073_741_824.0;

        let (recommended, is_sweet_spot, reason) = if !fits_vram {
            let rec = if (params as f64 * 3.5 / 8.0) as u64 <= usable_vram {
                "Q3_K_M"
            } else if (params as f64 * 2.5 / 8.0) as u64 <= usable_vram {
                "Q2_K"
            } else {
                "Smaller Model Variant"
            };
            (
                rec.to_string(),
                false,
                format!(
                    "Exceeds GPU VRAM ({:.1} GiB needed > {:.1} GiB usable). Requires {} or smaller variant to prevent OOM/CPU spillover.",
                    total_estimated as f64 / 1_073_741_824.0,
                    usable_vram as f64 / 1_073_741_824.0,
                    rec
                ),
            )
        } else {
            let rec = if params >= 25_000_000_000 {
                if vram_gib < 20.0 { "Q3_K_M" } else { "Q4_K_M" }
            } else if params >= 8_000_000_000 {
                if vram_gib < 10.0 { "Q3_K_M" } else { "Q4_K_M" }
            } else {
                "Q4_K_M"
            };

            let is_sweet = (rec == "Q3_K_M" && current_quant.to_ascii_uppercase().contains("Q3"))
                || (rec == "Q4_K_M" && current_quant.to_ascii_uppercase().contains("Q4"))
                || current_quant.to_ascii_uppercase().contains(rec);

            let text = if is_sweet {
                format!(
                    "★ Sweet Spot for your {:.0} GiB GPU: Fits VRAM ({:.1} GiB used) at 99%+ quality & peak decode speed with full context.",
                    vram_gib,
                    total_estimated as f64 / 1_073_741_824.0
                )
            } else {
                format!(
                    "Fits GPU VRAM ({:.1} GiB / {:.0} GiB); {} is the optimal sweet spot for your hardware.",
                    total_estimated as f64 / 1_073_741_824.0,
                    vram_gib,
                    rec
                )
            };
            (rec.to_string(), is_sweet, text)
        };

        MachineSweetSpotVerdict {
            recommended_quantization: recommended,
            reason,
            fits_vram,
            fits_ram,
            estimated_memory_bytes: total_estimated,
            is_sweet_spot,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_scales_correctly() {
        assert_eq!(format_bytes(500), "500 B");
        assert_eq!(format_bytes(2048), "2.00 KiB");
        assert_eq!(format_bytes(50 * 1024 * 1024), "50.00 MiB");
        assert_eq!(format_bytes(16 * 1024 * 1024 * 1024), "16.00 GiB");
    }

    #[test]
    fn format_params_compacts_nicely() {
        assert_eq!(format_params(27_000_000_000), "27B");
        assert_eq!(format_params(7_000_000_000), "7B");
        assert_eq!(format_params(300_000_000), "300M");
    }

    #[test]
    fn format_tokens_handles_k_and_m() {
        assert_eq!(format_tokens(8192), "8K tokens");
        assert_eq!(format_tokens(131072), "128K tokens");
        assert_eq!(format_tokens(1_000_000), "1.0M tokens");
    }

    #[test]
    fn setup_context_is_bounded_by_native_capacity_and_memory() {
        let bytes_per_token = 64 * 1024;
        assert_eq!(
            fit_context(20 * 1024 * 1024 * 1024, bytes_per_token, Some(262144)),
            262144
        );
        assert_eq!(
            fit_context(4 * 1024 * 1024 * 1024, bytes_per_token, Some(262144)),
            65536
        );
        assert_eq!(
            fit_context(4 * 1024 * 1024 * 1024, bytes_per_token, Some(1024)),
            1024
        );
        assert_eq!(fit_context(0, bytes_per_token, Some(32768)), 0);
    }

    #[test]
    fn parses_cache_quant_multipliers() {
        assert!(
            (parse_cache_type_multiplier("-ctk q4_0", "--cache-type-k", "-ctk") - 0.28).abs()
                < 1e-4
        );
        assert!(
            (parse_cache_type_multiplier("--cache-type-k=q8_0", "--cache-type-k", "-ctk") - 0.53)
                .abs()
                < 1e-4
        );
        assert!((parse_cache_type_multiplier("", "--cache-type-k", "-ctk") - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_evaluate_machine_sweet_spot_cpu_mode() {
        let server = ServerConfig {
            engine_backend: Some("cpu".to_string()),
            ram_budget_ratio: 0.20,
            ..Default::default()
        };

        let verdict = evaluate_machine_sweet_spot(873_000_000, "Q4_K_M", 4.5, 4096, Some(&server));
        assert!(verdict.fits_ram);
        assert!(!verdict.fits_vram);
        assert_eq!(verdict.recommended_quantization, "Q4_K_M");
        assert!(verdict.is_sweet_spot);
        assert!(verdict.reason.contains("CPU Sweet Spot"));
    }

    #[test]
    fn test_evaluate_machine_sweet_spot_gpu_fit() {
        let server = ServerConfig::default();
        let verdict =
            evaluate_machine_sweet_spot(9_400_000_000, "Q4_K_M", 4.5, 4096, Some(&server));
        assert_eq!(verdict.recommended_quantization, "Q4_K_M");
    }
}
