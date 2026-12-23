//! What this machine can spare for a local model: free RAM and (NVIDIA) VRAM, and whether a model of a given size
//! fits. The app shows it next to the model picker and warns before a run that would page other programs out (a
//! game, an editor) instead of loading anyway.

use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Gpu {
    pub name: String,
    pub total_mb: u64,
    pub used_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Resources {
    pub ram_total_mb: u64,
    pub ram_available_mb: u64,
    /// NVIDIA GPUs (from `nvidia-smi`); empty when there are none or the tool is missing.
    pub gpus: Vec<Gpu>,
}

/// Where a model would run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case", tag = "fit")]
pub enum Fit {
    /// Fits in free VRAM.
    Gpu,
    /// Part of it runs from system RAM: slower, but it fits.
    Split { ram_mb: u64 },
    /// More than free VRAM and spare RAM together: loading it would page other programs out.
    TooBig { short_mb: u64 },
}

/// RAM kept free for everything else on the machine.
const RAM_RESERVE_MB: u64 = 2048;

impl Resources {
    pub fn read() -> Self {
        let mb = |bytes: u64| bytes / (1024 * 1024);
        let (ram_total_mb, ram_available_mb) = match sysinfo::System::new() {
            Ok(mut sys) => {
                sys.refresh_memory();
                (mb(sys.total_memory()), mb(sys.available_memory()))
            }
            Err(_) => (0, 0),
        };
        Self { ram_total_mb, ram_available_mb, gpus: nvidia_gpus() }
    }

    pub fn free_vram_mb(&self) -> u64 {
        self.gpus.iter().map(|g| g.total_mb.saturating_sub(g.used_mb)).max().unwrap_or(0)
    }

    /// Whether a model of `model_bytes` on disk fits in what's free now.
    pub fn fit(&self, model_bytes: u64) -> Fit {
        fit_in(model_bytes, self.free_vram_mb(), self.ram_available_mb.saturating_sub(RAM_RESERVE_MB))
    }

    /// Whether it fits this PC with nothing else running: its largest GPU's memory, then its RAM.
    pub fn fit_capacity(&self, model_bytes: u64) -> Fit {
        let vram = self.gpus.iter().map(|g| g.total_mb).max().unwrap_or(0);
        fit_in(model_bytes, vram, self.ram_total_mb.saturating_sub(RAM_RESERVE_MB))
    }
}

/// A model of `model_bytes` on disk needs about 10% more once loaded (context and buffers): on the GPU as far as it
/// fits, the rest from RAM.
fn fit_in(model_bytes: u64, vram_mb: u64, spare_ram_mb: u64) -> Fit {
    let need = model_bytes / (1024 * 1024) * 11 / 10;
    if need <= vram_mb {
        return Fit::Gpu;
    }
    let ram_needed = need - vram_mb;
    if ram_needed <= spare_ram_mb {
        Fit::Split { ram_mb: ram_needed }
    } else {
        Fit::TooBig { short_mb: ram_needed - spare_ram_mb }
    }
}

/// The memory this process holds in RAM, in MB (a speech worker's is its own: [`vodstudio_memory_mb`] adds it): on Windows its private working
/// set, which Task Manager shows (not memory it committed but never touched, as whisper.cpp's buffers and the GPU
/// libraries' writable parts are, nor library pages other processes share); its resident set elsewhere, and on
/// Windows before 11.
pub fn process_memory_mb() -> Option<u64> {
    memory_mb_of(None)
}

/// Workers this process started and waits on (speech recognition), by process id: part of VODStudio's memory.
static WORKERS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(vec![]);

/// A worker counted in [`vodstudio_memory_mb`] until this is dropped.
pub struct Counted(u32);

impl Drop for Counted {
    fn drop(&mut self) {
        WORKERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|pid| *pid != self.0);
    }
}

/// Counts worker process `pid` as part of VODStudio while the result lives.
pub fn count_worker(pid: u32) -> Counted {
    WORKERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(pid);
    Counted(pid)
}

/// VODStudio's memory, MB: this process's ([`process_memory_mb`]) and its workers'.
pub fn vodstudio_memory_mb() -> Option<u64> {
    let workers = WORKERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    Some(process_memory_mb()? + workers.into_iter().filter_map(|pid| memory_mb_of(Some(pid))).sum::<u64>())
}

/// A process's memory, MB (`None`: this one's), measured as [`process_memory_mb`] says.
fn memory_mb_of(pid: Option<u32>) -> Option<u64> {
    #[cfg(windows)]
    if let Some(bytes) = private_working_set(pid) {
        return Some(bytes / (1024 * 1024));
    }
    let pid = match pid {
        Some(pid) => sysinfo::Pid::from_u32(pid),
        None => sysinfo::get_current_pid().ok()?,
    };
    let mut sys = sysinfo::System::new().ok()?;
    let kind = sysinfo::ProcessRefreshKind::nothing().with_memory();
    sys.refresh_processes_specifics(sysinfo::ProcessesToUpdate::Some(&[pid]), false, kind);
    sys.process(pid).map(|p| p.memory() / (1024 * 1024))
}

/// A process's private working set, in bytes (`None`: this one's; Windows 11 and Server 2022 report it).
#[cfg(windows)]
fn private_working_set(pid: Option<u32>) -> Option<u64> {
    use std::ffi::c_void;
    /// PROCESS_MEMORY_COUNTERS_EX2.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        /// PeakWorkingSetSize to PrivateUsage.
        _sizes: [usize; 9],
        private_working_set: usize,
        _shared_commit: u64,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, cb: u32) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    // SAFETY: the current process's pseudo-handle needs no closing; another's is opened here, closed below.
    let process = match pid {
        None => unsafe { GetCurrentProcess() },
        Some(pid) => unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) },
    };
    if process.is_null() {
        return None;
    }
    let mut counters = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: `counters` is a PROCESS_MEMORY_COUNTERS_EX2 of the size given, which the call only writes into.
    let ok = unsafe { K32GetProcessMemoryInfo(process, &mut counters, counters.cb) } != 0;
    if pid.is_some() {
        // SAFETY: opened above and not used after.
        unsafe { CloseHandle(process) };
    }
    // Windows that doesn't know the field leaves it 0.
    (ok && counters.private_working_set > 0).then_some(counters.private_working_set as u64)
}

fn nvidia_gpus() -> Vec<Gpu> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // no console window
    }
    match cmd.output() {
        Ok(out) if out.status.success() => parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout)),
        _ => vec![],
    }
}

/// `name, total, used` per line (MiB, no units).
fn parse_nvidia_smi(csv: &str) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|line| {
            let mut parts = line.rsplitn(3, ',').map(str::trim);
            let used = parts.next()?.parse().ok()?;
            let total = parts.next()?.parse().ok()?;
            let name = parts.next()?.to_string();
            Some(Gpu { name, total_mb: total, used_mb: used })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_now_and_on_this_pc() {
        let gpu = Gpu { name: "gpu".into(), total_mb: 8192, used_mb: 7168 };
        let pc = Resources { ram_total_mb: 32768, ram_available_mb: 4096, gpus: vec![gpu] };
        let six_gb = 6 * 1024 * 1024 * 1024;
        // A game holds the GPU now; with nothing else running, the model fits it.
        assert!(matches!(pc.fit(six_gb), Fit::TooBig { .. }));
        assert_eq!(pc.fit_capacity(six_gb), Fit::Gpu);
        assert!(matches!(pc.fit_capacity(4 * six_gb), Fit::Split { .. }));
    }

    fn machine(vram_free: u64, ram_available: u64) -> Resources {
        let gpus = vec![Gpu { name: "GPU".into(), total_mb: 8192, used_mb: 8192 - vram_free }];
        Resources { ram_total_mb: 32768, ram_available_mb: ram_available, gpus }
    }

    #[test]
    fn fits() {
        const GB: u64 = 1024 * 1024 * 1024;
        assert_eq!(machine(6000, 16000).fit(5 * GB), Fit::Gpu);
        assert_eq!(machine(6000, 16000).fit(6 * GB), Fit::Split { ram_mb: 6758 - 6000 });
        assert_eq!(machine(6000, 9000).fit(19 * GB), Fit::TooBig { short_mb: 21401 - 6000 - (9000 - 2048) });
        let no_gpu = Resources { ram_total_mb: 16384, ram_available_mb: 12000, gpus: vec![] };
        assert_eq!(no_gpu.fit(4 * GB), Fit::Split { ram_mb: 4505 });
    }

    #[test]
    fn parses_nvidia_smi() {
        let gpus = parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564, 1200\nSome, GPU, 8192, 100\n");
        assert_eq!(gpus[0], Gpu { name: "NVIDIA GeForce RTX 4090".into(), total_mb: 24564, used_mb: 1200 });
        assert_eq!(gpus[1].name, "Some, GPU");
        assert!(parse_nvidia_smi("garbage").is_empty());
    }

    #[test]
    fn reads_this_machine() {
        let r = Resources::read();
        assert!(r.ram_total_mb > 0 && r.ram_available_mb <= r.ram_total_mb);
        let mine = process_memory_mb().unwrap();
        assert!(mine > 0 && mine < r.ram_total_mb, "{mine} MB");
    }
}
