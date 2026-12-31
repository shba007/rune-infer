//! Live hardware readings of this machine for the dashboard's Monitor.
//!
//! A sampler thread runs only while someone is looking: it starts with the first
//! read and stops [`KEEP`] after the last one, so an unwatched worker does no work.
//! In a container the readings are what the container can see. With Docker Desktop
//! that is its virtual machine, which `container` tells the reader.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

const INTERVAL: Duration = Duration::from_secs(2);
/// How far back the charts reach, and how long sampling outlives its last reader.
const KEEP: Duration = Duration::from_secs(15 * 60);

/// What does not change while the worker runs.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export))]
pub(crate) struct Machine {
    pub(crate) cpu: Option<String>,
    pub(crate) cores: Option<usize>,
    pub(crate) threads: usize,
    pub(crate) container: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export))]
pub(crate) struct Gpu {
    pub(crate) name: String,
    pub(crate) load: Option<f64>,
    pub(crate) memory_used: Option<u64>,
    pub(crate) memory_total: Option<u64>,
    pub(crate) temperature: Option<f64>,
    pub(crate) power: Option<f64>,
    pub(crate) power_limit: Option<f64>,
    pub(crate) clock_mhz: Option<f64>,
    pub(crate) fan: Option<f64>,
    pub(crate) pcie: Option<String>,
}

/// One reading. Rates cover the time since the previous one, in bytes per second.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export))]
pub(crate) struct Sample {
    /// Unix time in milliseconds.
    pub(crate) at: i64,
    pub(crate) cpu: Option<f64>,
    /// CPU share and memory of the worker and its engines.
    pub(crate) own_cpu: Option<f64>,
    pub(crate) own_memory: Option<u64>,
    pub(crate) memory_used: Option<u64>,
    pub(crate) memory_total: Option<u64>,
    pub(crate) swap_used: Option<u64>,
    pub(crate) swap_total: Option<u64>,
    pub(crate) disk_read: Option<f64>,
    pub(crate) disk_write: Option<f64>,
    pub(crate) net_in: Option<f64>,
    pub(crate) net_out: Option<f64>,
    pub(crate) gpus: Vec<Gpu>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, rename = "Resources"))]
pub(crate) struct Report {
    pub(crate) machine: Machine,
    /// Load of each logical processor in the newest sample.
    pub(crate) threads: Vec<f64>,
    pub(crate) models_total: Option<u64>,
    pub(crate) models_free: Option<u64>,
    pub(crate) samples: Vec<Sample>,
}

struct Monitor {
    running: bool,
    read: Instant,
    report: Report,
    samples: VecDeque<Sample>,
}

static MONITOR: Mutex<Option<Monitor>> = Mutex::new(None);

/// The readings newer than `after` (Unix milliseconds). The first call only starts
/// the sampler: a rate needs two readings, so samples follow a moment later.
/// `models` is where weights are installed, whose drive is reported.
pub(crate) fn read(after: i64, models: Option<PathBuf>) -> Report {
    let mut slot = MONITOR.lock().unwrap_or_else(|e| e.into_inner());
    let monitor = slot.get_or_insert_with(|| Monitor {
        running: false,
        read: Instant::now(),
        report: Report::default(),
        samples: VecDeque::new(),
    });
    monitor.read = Instant::now();
    if !monitor.running {
        monitor.running = std::thread::Builder::new()
            .name("resources".into())
            .spawn(move || sample(models))
            .is_ok();
    }
    Report {
        samples: monitor
            .samples
            .iter()
            .filter(|sample| sample.at > after)
            .cloned()
            .collect(),
        ..monitor.report.clone()
    }
}

fn sample(models: Option<PathBuf>) {
    let machine = Machine {
        cpu: platform::cpu_name(),
        cores: platform::physical_cores(),
        threads: std::thread::available_parallelism().map_or(0, usize::from),
        container: Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists(),
    };
    // The folder itself may not exist before the first install.
    let models = models.and_then(|path| {
        path.ancestors()
            .find(|path| path.exists())
            .map(Path::to_path_buf)
    });
    let mut gpu_tool = true;
    let mut before = platform::counters();
    let mut taken = Instant::now();
    loop {
        std::thread::sleep(INTERVAL.saturating_sub(taken.elapsed()));
        let now = platform::counters();
        let seconds = taken.elapsed().as_secs_f64();
        taken = Instant::now();
        let (cpu, threads, own_cpu) = now.load_since(&before);
        let rate = |now: Option<u64>, before: Option<u64>| {
            Some(now?.saturating_sub(before?) as f64 / seconds.max(0.001))
        };
        let memory = platform::memory();
        let (models_total, models_free) = models
            .as_deref()
            .and_then(platform::disk_space)
            .map_or((None, None), |(total, free)| (Some(total), Some(free)));
        let sample = Sample {
            at: chrono::Utc::now().timestamp_millis(),
            cpu,
            own_cpu,
            own_memory: now.own_memory,
            memory_used: memory.used,
            memory_total: memory.total,
            swap_used: memory.swap_used,
            swap_total: memory.swap_total,
            disk_read: rate(now.disk_read, before.disk_read),
            disk_write: rate(now.disk_write, before.disk_write),
            net_in: rate(now.net_in, before.net_in),
            net_out: rate(now.net_out, before.net_out),
            gpus: if gpu_tool {
                gpus(&mut gpu_tool)
            } else {
                Vec::new()
            },
        };
        before = now;

        let mut slot = MONITOR.lock().unwrap_or_else(|e| e.into_inner());
        let Some(monitor) = slot.as_mut() else { return };
        let oldest = sample.at - KEEP.as_millis() as i64;
        monitor.samples.retain(|sample| sample.at > oldest);
        monitor.samples.push_back(sample);
        monitor.report = Report {
            machine: machine.clone(),
            threads,
            models_total,
            models_free,
            samples: Vec::new(),
        };
        if monitor.read.elapsed() > KEEP {
            *slot = None;
            return;
        }
    }
}

/// Counters that only grow, so that two readings give a rate.
#[derive(Default)]
struct Counters {
    /// Busy and total time of each logical processor.
    threads: Vec<(u64, u64)>,
    /// Processor time of this process and its descendants, by process, in the unit of `threads`.
    own: std::collections::HashMap<u32, u64>,
    own_memory: Option<u64>,
    disk_read: Option<u64>,
    disk_write: Option<u64>,
    net_in: Option<u64>,
    net_out: Option<u64>,
}

impl Counters {
    /// Machine load, load per logical processor and this program's share, in percent.
    fn load_since(&self, before: &Self) -> (Option<f64>, Vec<f64>, Option<f64>) {
        let steps: Vec<_> = self
            .threads
            .iter()
            .zip(&before.threads)
            .map(|(now, before)| {
                (
                    now.0.saturating_sub(before.0),
                    now.1.saturating_sub(before.1),
                )
            })
            .collect();
        let share = |part: u64, whole: u64| {
            (whole > 0).then(|| (part as f64 * 100.0 / whole as f64).clamp(0.0, 100.0))
        };
        let busy = steps.iter().map(|step| step.0).sum();
        let total = steps.iter().map(|step| step.1).sum();
        // An engine that just started counts from its first reading.
        let own = self
            .own
            .iter()
            .filter_map(|(id, time)| Some(time.saturating_sub(*before.own.get(id)?)))
            .sum();
        (
            share(busy, total),
            steps
                .iter()
                .map(|step| share(step.0, step.1).unwrap_or(0.0))
                .collect(),
            (!self.own.is_empty()).then(|| share(own, total)).flatten(),
        )
    }
}

#[derive(Default)]
struct Memory {
    used: Option<u64>,
    total: Option<u64>,
    swap_used: Option<u64>,
    swap_total: Option<u64>,
}

/// Processes descending from `root`, itself included. `parents` pairs each process with its parent.
#[cfg(any(windows, target_os = "linux", test))]
fn family(root: u32, parents: &[(u32, u32)]) -> Vec<u32> {
    let mut found = vec![root];
    let mut next = 0;
    while next < found.len() {
        let parent = found[next];
        for &(id, of) in parents {
            if of == parent && !found.contains(&id) {
                found.push(id);
            }
        }
        next += 1;
    }
    found
}

/// Clears `available` when the tool is missing, so that it is not looked for again.
fn gpus(available: &mut bool) -> Vec<Gpu> {
    let output = crate::embedding::no_window(std::process::Command::new("nvidia-smi").args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,\
         power.limit,clocks.sm,fan.speed,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ]))
    .output();
    match output {
        Ok(output) if output.status.success() => {
            parse_gpus(&String::from_utf8_lossy(&output.stdout))
        }
        Ok(_) => Vec::new(),
        Err(_) => {
            *available = false;
            Vec::new()
        }
    }
}

fn parse_gpus(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let fields: Vec<_> = line.split(',').map(str::trim).collect();
            let &[
                name,
                load,
                used,
                total,
                temperature,
                power,
                limit,
                clock,
                fan,
                generation,
                width,
            ] = fields.as_slice()
            else {
                return None;
            };
            // Readings a card does not support arrive as text such as "[N/A]".
            let number = |text: &str| text.parse::<f64>().ok();
            let mebibytes = |text: &str| number(text).map(|mib| (mib * 1_048_576.0) as u64);
            Some(Gpu {
                name: name.to_owned(),
                load: number(load),
                memory_used: mebibytes(used),
                memory_total: mebibytes(total),
                temperature: number(temperature),
                power: number(power),
                power_limit: number(limit),
                clock_mhz: number(clock),
                fan: number(fan),
                pcie: number(generation)
                    .zip(number(width))
                    .map(|(generation, width)| format!("PCIe {generation:.0}.0 x{width:.0}")),
            })
        })
        .collect()
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{Counters, Memory, family};
    use std::fs::read_to_string;

    pub(super) fn cpu_name() -> Option<String> {
        cpu_field("model name").map(str::to_owned)
    }

    pub(super) fn physical_cores() -> Option<usize> {
        cpu_field("cpu cores")?.parse().ok()
    }

    fn cpu_field(name: &str) -> Option<&'static str> {
        static INFO: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        INFO.get_or_init(|| read_to_string("/proc/cpuinfo").unwrap_or_default())
            .lines()
            .find(|line| line.starts_with(name))?
            .split_once(':')
            .map(|(_, value)| value.trim())
    }

    pub(super) fn memory() -> Memory {
        let info = read_to_string("/proc/meminfo").unwrap_or_default();
        let bytes = |name: &str| {
            info.lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|kib| kib * 1024)
        };
        let less = |total: Option<u64>, free: &str| Some(total?.saturating_sub(bytes(free)?));
        let (total, swap_total) = (bytes("MemTotal"), bytes("SwapTotal"));
        Memory {
            used: less(total, "MemAvailable"),
            total,
            swap_used: less(swap_total, "SwapFree"),
            swap_total,
        }
    }

    pub(super) fn disk_space(path: &std::path::Path) -> Option<(u64, u64)> {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
            return None;
        }
        let block = stat.f_frsize as u64;
        Some((stat.f_blocks as u64 * block, stat.f_bavail as u64 * block))
    }

    pub(super) fn counters() -> Counters {
        let mut counters = Counters {
            threads: read_to_string("/proc/stat")
                .unwrap_or_default()
                .lines()
                .filter(|line| line.starts_with("cpu") && !line.starts_with("cpu "))
                .map(processor)
                .collect(),
            ..Counters::default()
        };
        if let Ok(text) = read_to_string("/proc/diskstats") {
            let (mut read, mut written) = (0, 0);
            for fields in text
                .lines()
                .map(|l| l.split_whitespace().collect::<Vec<_>>())
            {
                // Whole disks only: partitions and layered devices repeat their traffic.
                let Some(&name) = fields.get(2) else { continue };
                if ["ram", "loop", "zram", "dm-", "md"]
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
                    || !std::path::Path::new("/sys/block").join(name).exists()
                {
                    continue;
                }
                let sectors = |at: usize| fields.get(at).and_then(|v| v.parse::<u64>().ok());
                read += sectors(5).unwrap_or(0) * 512;
                written += sectors(9).unwrap_or(0) * 512;
            }
            (counters.disk_read, counters.disk_write) = (Some(read), Some(written));
        }
        if let Ok(text) = read_to_string("/proc/net/dev") {
            let (received, sent) = network(&text);
            (counters.net_in, counters.net_out) = (Some(received), Some(sent));
        }

        let mut parents = Vec::new();
        for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
            let id = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u32>().ok());
            if let Some(id) = id
                && let Some(parent) = stat(id).and_then(|s| s.get(1)?.parse().ok())
            {
                parents.push((id, parent));
            }
        }
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(0) as u64;
        let mut memory = 0;
        for id in family(std::process::id(), &parents) {
            let Some(stat) = stat(id) else { continue };
            let ticks = |at: usize| stat.get(at).and_then(|v| v.parse::<u64>().ok());
            // User and system time are fields 14 and 15; `stat` starts at field 3.
            counters
                .own
                .insert(id, ticks(11).unwrap_or(0) + ticks(12).unwrap_or(0));
            let pages: Vec<u64> = read_to_string(format!("/proc/{id}/statm"))
                .unwrap_or_default()
                .split_whitespace()
                .filter_map(|v| v.parse().ok())
                .collect();
            // Mapped files are cache, which `memory` does not count as used either.
            if let [_, resident, shared, ..] = pages[..] {
                memory += resident.saturating_sub(shared) * page;
            }
        }
        counters.own_memory = Some(memory);
        counters
    }

    /// The fields after the name, which is in parentheses and may contain spaces.
    fn stat(id: u32) -> Option<Vec<String>> {
        let text = read_to_string(format!("/proc/{id}/stat")).ok()?;
        let (_, rest) = text.rsplit_once(')')?;
        Some(rest.split_whitespace().map(str::to_owned).collect())
    }

    fn processor(line: &str) -> (u64, u64) {
        // user nice system idle iowait irq softirq steal; guest time is already in user.
        let times: Vec<u64> = line
            .split_whitespace()
            .skip(1)
            .take(8)
            .filter_map(|v| v.parse().ok())
            .collect();
        let total = times.iter().sum::<u64>();
        let idle = times.get(3).unwrap_or(&0) + times.get(4).unwrap_or(&0);
        (total.saturating_sub(idle), total)
    }

    fn network(text: &str) -> (u64, u64) {
        text.lines()
            .filter_map(|line| line.split_once(':'))
            // Bridges and container links repeat the traffic of the real adapter.
            .filter(|(name, _)| {
                let name = name.trim();
                name != "lo"
                    && !["veth", "docker", "br-", "virbr"]
                        .iter()
                        .any(|prefix| name.starts_with(prefix))
            })
            .map(|(_, counts)| {
                let counts: Vec<u64> = counts
                    .split_whitespace()
                    .filter_map(|v| v.parse().ok())
                    .collect();
                (
                    counts.first().copied().unwrap_or(0),
                    counts.get(8).copied().unwrap_or(0),
                )
            })
            .fold((0, 0), |sum, next| (sum.0 + next.0, sum.1 + next.1))
    }

    #[cfg(test)]
    #[test]
    fn reads_processor_and_network_lines() {
        assert_eq!(processor("cpu0 10 1 5 80 4 0 0 0 7 0"), (16, 100));
        let text = "Inter-| Receive | Transmit\n face |bytes packets\n    lo: 9 1 0 0 0 0 0 0 9 1\n  \
                    eth0: 100 1 0 0 0 0 0 0 40 1\n veth1: 100 1 0 0 0 0 0 0 40 1\n";
        assert_eq!(network(text), (100, 40));
    }
}

#[cfg(windows)]
mod platform {
    use super::{Counters, Memory, family};
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE};

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    fn ticks(time: FILETIME) -> u64 {
        (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
    }

    pub(super) fn cpu_name() -> Option<String> {
        use windows_sys::Win32::System::Registry::{
            HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW,
        };
        let mut text = [0_u16; 128];
        let mut bytes = size_of::<[u16; 128]>() as u32;
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                wide(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0").as_ptr(),
                wide("ProcessorNameString").as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                text.as_mut_ptr().cast(),
                &mut bytes,
            )
        };
        let end = text.iter().position(|unit| *unit == 0)?;
        (status == 0).then(|| String::from_utf16_lossy(&text[..end]).trim().to_owned())
    }

    pub(super) fn physical_cores() -> Option<usize> {
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformation, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        };
        let mut bytes = 0;
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
        let count = bytes as usize / size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
        let mut entries: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> =
            vec![unsafe { zeroed() }; count];
        if unsafe { GetLogicalProcessorInformation(entries.as_mut_ptr(), &mut bytes) } == 0 {
            return None;
        }
        let cores = entries
            .iter()
            .filter(|entry| entry.Relationship == RelationProcessorCore)
            .count();
        (cores > 0).then_some(cores)
    }

    pub(super) fn memory() -> Memory {
        use windows_sys::Win32::System::ProcessStatus::{
            ENUM_PAGE_FILE_INFORMATION, K32EnumPageFilesW,
        };
        use windows_sys::Win32::System::SystemInformation::{
            GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
        };
        unsafe extern "system" fn add(
            sum: *mut core::ffi::c_void,
            file: *mut ENUM_PAGE_FILE_INFORMATION,
            _name: *const u16,
        ) -> i32 {
            let (sum, file) = unsafe { (&mut *sum.cast::<(u64, u64)>(), &*file) };
            sum.0 += file.TotalInUse as u64;
            sum.1 += file.TotalSize as u64;
            1
        }
        let mut memory = Memory::default();
        let mut status: MEMORYSTATUSEX = unsafe { zeroed() };
        status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            memory.used = Some(status.ullTotalPhys.saturating_sub(status.ullAvailPhys));
            memory.total = Some(status.ullTotalPhys);
        }
        let mut pages = (0_u64, 0_u64);
        if unsafe { K32EnumPageFilesW(Some(add), (&raw mut pages).cast()) } != 0 {
            let mut info: SYSTEM_INFO = unsafe { zeroed() };
            unsafe { GetSystemInfo(&mut info) };
            memory.swap_used = Some(pages.0 * u64::from(info.dwPageSize));
            memory.swap_total = Some(pages.1 * u64::from(info.dwPageSize));
        }
        memory
    }

    pub(super) fn disk_space(path: &std::path::Path) -> Option<(u64, u64)> {
        use std::os::windows::ffi::OsStrExt;
        let path: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let (mut free, mut total) = (0, 0);
        (unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                path.as_ptr(),
                &mut free,
                &mut total,
                std::ptr::null_mut(),
            )
        } != 0)
            .then_some((total, free))
    }

    pub(super) fn counters() -> Counters {
        let mut counters = Counters {
            threads: processors(),
            ..Counters::default()
        };
        if let Some((read, written)) = disks() {
            (counters.disk_read, counters.disk_write) = (Some(read), Some(written));
        }
        if let Some((received, sent)) = network() {
            (counters.net_in, counters.net_out) = (Some(received), Some(sent));
        }
        own_processes(&mut counters);
        counters
    }

    fn processors() -> Vec<(u64, u64)> {
        use windows_sys::Wdk::System::SystemInformation::{
            NtQuerySystemInformation, SystemProcessorPerformanceInformation,
        };
        use windows_sys::Win32::System::WindowsProgramming::SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION;
        const ROOM: usize = 256;
        let mut entries: Vec<SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION> =
            vec![unsafe { zeroed() }; ROOM];
        let mut bytes = 0;
        let status = unsafe {
            NtQuerySystemInformation(
                SystemProcessorPerformanceInformation,
                entries.as_mut_ptr().cast(),
                (ROOM * size_of::<SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION>()) as u32,
                &mut bytes,
            )
        };
        if status < 0 {
            return Vec::new();
        }
        entries.truncate(bytes as usize / size_of::<SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION>());
        entries
            .iter()
            .map(|entry| {
                // Kernel time includes idle time.
                let total = (entry.KernelTime + entry.UserTime).max(0) as u64;
                (total.saturating_sub(entry.IdleTime.max(0) as u64), total)
            })
            .collect()
    }

    fn own_processes(counters: &mut Counters) {
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
            TH32CS_SNAPPROCESS,
        };
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::{
            GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let mut parents = Vec::new();
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return;
            }
            let mut entry: PROCESSENTRY32W = zeroed();
            entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(snapshot, &mut entry);
            while more != 0 {
                parents.push((entry.th32ProcessID, entry.th32ParentProcessID));
                more = Process32NextW(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
        }
        let mut memory = 0;
        for id in family(std::process::id(), &parents) {
            unsafe {
                let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, id);
                if process.is_null() {
                    continue;
                }
                let mut times: [FILETIME; 4] = zeroed();
                let [created, exited, kernel, user] = &mut times;
                if GetProcessTimes(process, created, exited, kernel, user) != 0 {
                    counters.own.insert(id, ticks(times[2]) + ticks(times[3]));
                }
                let mut usage: PROCESS_MEMORY_COUNTERS = zeroed();
                let bytes = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
                if K32GetProcessMemoryInfo(process, &mut usage, bytes) != 0 {
                    memory += usage.WorkingSetSize as u64;
                }
                CloseHandle(process);
            }
        }
        counters.own_memory = Some(memory);
    }

    fn disks() -> Option<(u64, u64)> {
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        };
        use windows_sys::Win32::System::IO::DeviceIoControl;
        use windows_sys::Win32::System::Ioctl::{DISK_PERFORMANCE, IOCTL_DISK_PERFORMANCE};
        let mut sum = None;
        for disk in 0..16 {
            unsafe {
                // Counters need no access right, so this works without elevation.
                let device = CreateFileW(
                    wide(&format!(r"\\.\PhysicalDrive{disk}")).as_ptr(),
                    0,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                );
                if device == INVALID_HANDLE_VALUE {
                    continue;
                }
                let mut usage: DISK_PERFORMANCE = zeroed();
                let mut bytes = 0;
                if DeviceIoControl(
                    device,
                    IOCTL_DISK_PERFORMANCE,
                    std::ptr::null(),
                    0,
                    (&raw mut usage).cast(),
                    size_of::<DISK_PERFORMANCE>() as u32,
                    &mut bytes,
                    std::ptr::null_mut(),
                ) != 0
                {
                    let (read, written) = sum.get_or_insert((0, 0));
                    *read += usage.BytesRead.max(0) as u64;
                    *written += usage.BytesWritten.max(0) as u64;
                }
                CloseHandle(device);
            }
        }
        sum
    }

    fn network() -> Option<(u64, u64)> {
        use windows_sys::Win32::NetworkManagement::IpHelper::{
            FreeMibTable, GetIfEntry2, GetIfTable2Ex, MIB_IF_ROW2, MIB_IF_TABLE2,
            MibIfTableNormalWithoutStatistics,
        };
        let mut table: *mut MIB_IF_TABLE2 = std::ptr::null_mut();
        unsafe {
            // Statistics for the whole table can take seconds when one virtual adapter is
            // slow to answer, so they are read from the real adapters only.
            if GetIfTable2Ex(MibIfTableNormalWithoutStatistics, &mut table) != 0 || table.is_null()
            {
                return None;
            }
            let rows = std::slice::from_raw_parts(
                (&raw const (*table).Table).cast::<MIB_IF_ROW2>(),
                (*table).NumEntries as usize,
            );
            let mut sum = (0, 0);
            // The first flag marks real adapters; filters and tunnels repeat their traffic.
            for row in rows
                .iter()
                .filter(|row| row.InterfaceAndOperStatusFlags._bitfield & 1 != 0)
            {
                let mut adapter: MIB_IF_ROW2 = zeroed();
                adapter.InterfaceLuid = row.InterfaceLuid;
                if GetIfEntry2(&mut adapter) == 0 {
                    sum.0 += adapter.InOctets;
                    sum.1 += adapter.OutOctets;
                }
            }
            FreeMibTable(table.cast());
            Some(sum)
        }
    }
}

/// Elsewhere only memory is read.
#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    use super::{Counters, Memory};

    pub(super) fn cpu_name() -> Option<String> {
        None
    }

    pub(super) fn physical_cores() -> Option<usize> {
        None
    }

    pub(super) fn disk_space(_path: &std::path::Path) -> Option<(u64, u64)> {
        None
    }

    pub(super) fn counters() -> Counters {
        Counters::default()
    }

    pub(super) fn memory() -> Memory {
        let total = crate::inference::budget::detect_total_system_ram();
        let free = crate::inference::budget::detect_available_system_ram();
        Memory {
            used: total
                .zip(free)
                .map(|(total, free)| total.saturating_sub(free)),
            total,
            ..Memory::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_gpu_readings_are_left_out() {
        let gpus = parse_gpus(
            "NVIDIA GeForce RTX 5060 Ti, 8, 14292, 16311, 39.90, 20.18, 180.00, 2572, [N/A], 4, 8\n\
             broken line\n",
        );
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].memory_used, Some(14292 * 1_048_576));
        assert_eq!(gpus[0].pcie.as_deref(), Some("PCIe 4.0 x8"));
        assert_eq!(gpus[0].fan, None);
    }

    #[test]
    fn load_is_measured_between_two_readings() {
        let before = Counters {
            threads: vec![(100, 1000), (0, 1000)],
            own: [(1, 50)].into(),
            ..Counters::default()
        };
        let now = Counters {
            threads: vec![(200, 1200), (0, 1200)],
            // The second process started in between, so its earlier time is unknown.
            own: [(1, 90), (2, 500)].into(),
            ..Counters::default()
        };
        let (cpu, threads, own) = now.load_since(&before);
        assert_eq!(cpu, Some(25.0));
        assert_eq!(threads, [50.0, 0.0]);
        assert_eq!(own, Some(10.0));
        assert_eq!(Counters::default().load_since(&before).0, None);
    }

    #[test]
    fn family_follows_grandchildren_only() {
        let parents = [(2, 1), (3, 2), (4, 9), (1, 0)];
        assert_eq!(family(1, &parents), [1, 2, 3]);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn this_machine_reports_its_counters() {
        let counters = platform::counters();
        assert!(!counters.threads.is_empty());
        assert!(counters.own.contains_key(&std::process::id()));
        assert!(counters.own_memory.is_some_and(|bytes| bytes > 0));
        let memory = platform::memory();
        assert!(memory.used.unwrap() < memory.total.unwrap());
        assert!(platform::cpu_name().is_some());
    }
}
