//! Native driver calls cannot be cancelled in-process. Supervise required checks
//! separately from the shader warmup time limit; cache entries publish atomically.
use anyhow::{Context, Result};
use std::{fs::File, path::Path, process::{Child, ExitStatus}, thread, time::{Duration, Instant}};
use crate::supervise::{self, JOURNAL, Operation};
use vork_limits::{SETUP_STAGE_TIMEOUT, SETUP_SUPERVISOR_POLL};

// One byte per transition, in a dedicated journal shared by this executable
// and its worker. Progress output never enters the supervision protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage { Starting, CatalogueWait, Converter, Ffmpeg, Gpu, Tools, Warmup, Archive, PathArchive, Checkpoint, Reopen }

impl Stage {
    fn latest(path: &Path) -> Result<(usize, Self)> {
        let records = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((0, Self::Starting)),
            Err(e) => return Err(e.into()),
        };
        let Some(&code) = records.last() else { return Ok((0, Self::Starting)) };
        [Self::Starting, Self::CatalogueWait, Self::Converter, Self::Ffmpeg,
         Self::Gpu, Self::Tools, Self::Warmup, Self::Archive, Self::PathArchive, Self::Checkpoint, Self::Reopen].into_iter()
            .find(|stage| *stage as u8 == code).map(|stage| (records.len(), stage)).context("invalid setup stage")
    }
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Starting => "starting setup checks",
            Self::CatalogueWait => "waiting for shader catalogue setup",
            Self::Converter => "checking OpenVDB converter",
            Self::Ffmpeg => "checking FFmpeg",
            Self::Gpu => "opening GPU",
            Self::Reopen => "reopening GPU device",
            Self::Tools => "checking tools",
            Self::Warmup => "compiling shader pipelines",
            Self::Archive => "opening GPU pipeline archive",
            Self::PathArchive => "opening Path archive",
            Self::Checkpoint => "saving GPU pipeline archives",
        })
    }
}

static CACHE_WARNING: std::sync::Once = std::sync::Once::new();

pub fn report_cache_failure(entry: &Path, reason: &str) {
    CACHE_WARNING.call_once(|| {
        eprintln!("Warning: setup could not persist cache entry {} ({reason}). Check free space, write permissions and VORK_CACHE_BYTES, or point VORK_CACHE_DIR to a writable filesystem. Missing shaders will compile on demand.", entry.display());
    });
}

pub fn warmup_cache_incomplete() -> bool {
    CACHE_WARNING.is_completed()
}

pub fn stage(phase: Stage) -> Result<()> {
    if let Some(path) = std::env::var_os(JOURNAL) {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(std::path::PathBuf::from(path).join("setup-state"))?;
        file.write_all(&[phase as u8]).context("report setup stage")?;
    }
    Ok(())
}

pub fn bounded(all: bool, skip_warmup: bool, verbose: bool, gpu: Option<vork_render::GpuSelection>, stages: &[u32]) -> Result<()> {
    let extended = all || vork_render::selected_gpu().context(vork_render::failure::FailureKind::Device)? == Some(vork_render::GpuSelection::Cpu);
    let journal = supervise::Journal::new()?;
    let mut command = journal.command()?;
    command.args(["setup", "--warmup-worker"]);
    if let Some(index) = gpu { command.args(["--gpu", &index.to_string()]); }
    if all { command.arg("--all"); }
    if verbose { command.arg("--verbose"); }
    if skip_warmup { command.arg("--skip-warmup"); }
    for mode in stages { command.args(["--path-stage", &mode.to_string()]); }
    let mut child = command.spawn().context("start setup checks")?;
    let defer_checks = !all && !skip_warmup && stages.is_empty();
    let limit = if extended { SetupLimit::Extended }
        else if defer_checks { SetupLimit::Total }
        else { SetupLimit::PerStage };
    let outcome = wait_bounded(&mut child, &journal.path().join("setup-state"), SETUP_STAGE_TIMEOUT, limit)?;
    let (status, deadline) = match outcome {
        SetupOutcome::Exited(status) => (Some(status), None),
        SetupOutcome::Deadline(stage) => (None, Some(stage)),
    };
    let result = status.map(|status| supervise::check(status, journal.path(), Operation::Setup)).transpose()?;
    let capped = deadline.is_some_and(|stage| defer_checks || matches!(stage, Stage::Archive | Stage::PathArchive | Stage::Checkpoint | Stage::CatalogueWait)
        || (!all && stage == Stage::Warmup));
    if let Some(path) = std::env::var_os("VORK_SETUP_RECEIPT") {
        let denoiser = match std::fs::read_to_string(journal.path().join("gpu-denoiser")) {
            Ok(value) => Some(value.parse::<bool>()?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let receipt = serde_json::json!({
            "completed": result.is_some_and(|status| status.success()) && !journal.path().join("warmup-cache-incomplete").try_exists()?,
            "timed_out": deadline.is_some(), "stalled_stage": deadline.map(|s| s.to_string()), "warmup_capped": capped, "gpu_denoiser": denoiser,
        });
        std::fs::write(path, receipt.to_string())?;
    }
    if let Some(stage) = deadline.filter(|_| !capped) {
        anyhow::bail!("setup timed out while {stage} ({} s limit)", limit.timeout(stage, SETUP_STAGE_TIMEOUT).as_secs_f64());
    }
    if let Some(stage) = deadline {
        eprintln!("Warning: setup timed out while {stage}");
        output!("Setup stopped at its time limit. The rest will be prepared the first time it's needed.");
    }
    if let Some(status) = result.filter(|status| !status.success()) {
        // Preserve the worker’s diagnostic and typed CLI failure code.
        drop(journal);
        std::process::exit(supervise::exit_code(status));
    }
    Ok(())
}

#[derive(Debug)]
enum SetupOutcome { Exited(ExitStatus), Deadline(Stage) }

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetupLimit { Total, PerStage, Extended }

impl SetupLimit {
    fn timeout(self, stage: Stage, budget: Duration) -> Duration {
        if self == Self::Extended && stage == Stage::Warmup {
            vork_limits::SETUP_EXTENDED_WARMUP
        } else { budget }
    }
}

fn wait_bounded(child: &mut Child, path: &Path, budget: Duration, limit: SetupLimit) -> Result<SetupOutcome> {
    let mut start = Instant::now();
    let mut state = (0, Stage::Starting);
    loop {
        if let Some(status) = child.try_wait()? { return Ok(SetupOutcome::Exited(status)); }
        let next = Stage::latest(path).inspect_err(|_| { let _ = stop_at_deadline(child); })?;
        if next != state {
            state = next;
            if limit != SetupLimit::Total { start = Instant::now(); }
        }
        let stage = state.1;
        let timeout = limit.timeout(stage, budget);
        if start.elapsed() >= timeout {
            if let Some(status) = stop_at_deadline(child).context("stop setup at its time limit")? {
                return Ok(SetupOutcome::Exited(status));
            }
            return Ok(SetupOutcome::Deadline(stage));
        }
        thread::sleep(SETUP_SUPERVISOR_POLL);
    }
}

#[cfg(target_os = "linux")]
pub fn seed_probe(command: &mut std::process::Command, budget: Duration) -> std::io::Result<std::process::Output> {
    // Inherit stderr so a full pipe or a grandchild retaining its write end
    // cannot keep the worker blocked. The caller discards probe stdout.
    let mut child = command.stderr(std::process::Stdio::inherit()).spawn()?;
    let start = Instant::now();
    loop {
        if child.try_wait()?.is_some() { return child.wait_with_output(); }
        if start.elapsed() >= budget {
            if stop_at_deadline(&mut child)?.is_some() { return child.wait_with_output(); }
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "timed out probing the optional NVIDIA pipeline archive"));
        }
        thread::sleep(SETUP_SUPERVISOR_POLL);
    }
}

fn reap_terminated(child: &mut Child) -> std::io::Result<ExitStatus> {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? { return Ok(status); }
        if start.elapsed() >= Duration::from_secs(5) {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "setup worker failed to exit after termination"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::unix::process::ExitStatusExt;

    child.kill()?;
    let status = reap_terminated(child)?;
    // The worker may have exited between try_wait and kill.
    Ok((status.signal() != Some(9)).then_some(status))
}

// CLI exits are u8. Reserve an out-of-band code for supervisor termination.
#[cfg(any(windows, test))]
const WINDOWS_TIMEOUT_EXIT: u32 = 0x2000_0001;

#[cfg(any(windows, test))]
fn windows_deadline_status(code: u32) -> bool {
    code == WINDOWS_TIMEOUT_EXIT
}

#[cfg(any(windows, test))]
pub(crate) fn windows_abnormal_status(code: u32) -> bool {
    !windows_deadline_status(code) && code > u32::from(u8::MAX)
}

#[cfg(windows)]
fn stop_at_deadline(child: &mut Child) -> std::io::Result<Option<ExitStatus>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::Threading::TerminateProcess;

    // SAFETY: Child owns the process handle throughout the call.
    if unsafe { TerminateProcess(child.as_raw_handle(), WINDOWS_TIMEOUT_EXIT) } == 0 {
        let error = std::io::Error::last_os_error();
        return child.try_wait()?.map(Some).ok_or(error);
    }
    let status = reap_terminated(child)?;
    Ok((!status.code().is_some_and(|code| windows_deadline_status(code as u32))).then_some(status))
}

#[cfg(test)]
#[test]
fn only_supervisor_termination_is_a_windows_deferral() {
    assert!(windows_deadline_status(WINDOWS_TIMEOUT_EXIT));
    for code in [0, 4, 5, 7, 255, WINDOWS_TIMEOUT_EXIT] {
        assert!(!windows_abnormal_status(code));
    }
    for code in [256, 0x8000_0003, 0xc000_0005] {
        assert!(windows_abnormal_status(code));
    }
    for code in [0, 4, 5, 7, 0x8000_0003, 0xc000_0005] {
        assert!(!windows_deadline_status(code));
    }
}

#[cfg(all(test,unix))]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn another_background_worker_defers_to_the_active_catalogue() -> Result<()> {
        let root = tempfile::tempdir()?;
        let cache = root.path().join("driver.entry");
        let owner = File::create(cache.with_extension("setup-lock"))?;
        owner.lock()?;
        continue_catalogue(&cache)
    }

    #[test]
    fn entering_warmup_does_not_renew_the_personal_setup_budget() -> Result<()> {
        let root = tempfile::tempdir()?;
        let journal = root.path().join("setup-state");
        std::fs::write(&journal, [Stage::Gpu as u8])?;
        let transition = root.path().join("transition");
        std::fs::write(&transition, [Stage::Warmup as u8])?;
        let mut worker = Command::new("sh").args([
            "-c", "sleep 0.7 && cat \"$2\" >> \"$1\" && exec sleep 0.9", "sh",
        ]).arg(&journal).arg(transition).spawn()?;
        let result = wait_bounded(&mut worker, &journal, Duration::from_millis(1200), SetupLimit::Total)?;
        assert!(matches!(result, SetupOutcome::Deadline(stage) if stage == Stage::Warmup));
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn optional_seed_deadline_stops_only_the_probe() -> Result<()> {
        let error = seed_probe(Command::new("sh").args(["-c", "exec sleep 30"]), Duration::from_millis(5)).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        let next = seed_probe(Command::new("sh").args(["-c", "exit 7"]), Duration::from_secs(2))?;
        assert_eq!(next.status.code(), Some(7));
        Ok(())
    }

    #[test]
    fn exhaustive_setup_bounds_archive_waits_after_warmup() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("setup-state");
        std::fs::write(&path, [Stage::Warmup as u8, Stage::Archive as u8])?;
        let mut worker = Command::new("sh").args(["-c", "exec sleep 30"]).spawn()?;
        let outcome = wait_bounded(&mut worker, &path, Duration::from_millis(5), SetupLimit::Extended)?;
        assert!(matches!(outcome, SetupOutcome::Deadline(Stage::Archive)));
        Ok(())
    }

    #[test]
    fn catalogue_ownership_is_per_device_and_waits_expire() -> Result<()> {
        let root = tempfile::tempdir()?;
        let first = root.path().join("gpu-a.entry");
        let mut owner = Producer::default();
        owner.acquire(&first)?;
        let mut other = Producer::default();
        other.acquire(&root.path().join("gpu-b.entry"))?;
        let waiter = catalogue_lock(&first)?;
        assert!(crate::setup_component::wait_for_lock(&waiter, &first, Duration::from_millis(10)).is_err());
        drop(owner);
        waiter.try_lock()?;
        Ok(())
    }

    #[test]
    fn worker_death_is_not_an_optional_timeout() -> Result<()> {
        use std::os::unix::process::ExitStatusExt;
        let root = tempfile::tempdir()?;
        let path = root.path().join("setup-state");
        std::fs::write(&path, [Stage::Warmup as u8])?;
        let mut worker = Command::new("sh").args(["-c", "kill -9 $$"]).spawn()?;
        let outcome = wait_bounded(&mut worker, &path, Duration::from_secs(2), SetupLimit::Extended)?;
        assert!(matches!(outcome, SetupOutcome::Exited(status) if status.signal() == Some(9)));
        Ok(())
    }

    #[test]
    fn plain_setup_defers_at_any_stage() -> Result<()> {
        let path = std::env::temp_dir().join(format!("vork-setup-test-{}",std::process::id()));
        for stage in [Stage::Ffmpeg, Stage::Gpu, Stage::Tools, Stage::CatalogueWait, Stage::Warmup] {
            std::fs::write(&path,[stage as u8])?;
            let mut slow = Command::new("sh").args(["-c","exec sleep 30"]).spawn()?;
            let result = wait_bounded(&mut slow,&path,Duration::from_millis(5),SetupLimit::Total);
            assert!(matches!(result?, SetupOutcome::Deadline(actual) if actual == stage));
            assert!(slow.try_wait()?.is_some());
        }
        let mut failed = Command::new("sh").args(["-c","exit 7"]).spawn()?;
        assert!(matches!(wait_bounded(&mut failed,&path,Duration::from_secs(5),SetupLimit::Total)?, SetupOutcome::Exited(status) if status.code() == Some(7)));
        std::fs::remove_file(path)?;
        Ok(())
    }
}

pub(crate) fn request_catalogue(cache: &Path) -> Result<()> {
    let Some(journal) = std::env::var_os(JOURNAL) else { return Ok(()); };
    let request = (cache, vork_render::selected_gpu()?.map(|gpu| gpu.to_string()));
    std::fs::write(std::path::Path::new(&journal).join("catalogue"), serde_json::to_vec(&request)?)?;
    Ok(())
}

pub(crate) fn start_catalogue(journal: &Path) -> Result<()> {
    use std::process::{Command, Stdio};
    let path = journal.join("catalogue");
    let request = match std::fs::read(&path) {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    std::fs::remove_file(path)?;
    let (cache, gpu): (std::path::PathBuf, Option<String>) = serde_json::from_slice(&request)?;
    let log_path = cache.with_extension("setup-log");
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path)?;
    let mut command = Command::new(std::env::current_exe()?);
    command.env_remove(JOURNAL);
    command.arg("continue-shader-setup").arg(cache);
    if let Some(gpu) = gpu { command.arg("--gpu").arg(gpu); }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::{
            CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, IDLE_PRIORITY_CLASS,
        };
        command.creation_flags(
            CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | IDLE_PRIORITY_CLASS,
        );
    }
    let mut child = command.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log).spawn()?;
    eprintln!("Shader setup continues in the background. Progress: {}", log_path.display());
    // A session can outlive the compiler. Reap it and surface failures there.
    thread::spawn(move || match child.wait() {
        Ok(status) if status.success() => {}
        Ok(status) => eprintln!("Background shader setup exited with {status}. See {}", log_path.display()),
        Err(error) => eprintln!("Could not collect background shader setup: {error}"),
    });
    Ok(())
}

fn catalogue_lock(cache: &Path) -> std::io::Result<File> {
    if let Some(parent) = cache.parent() { std::fs::create_dir_all(parent)?; }
    std::fs::OpenOptions::new().create(true).truncate(false).write(true)
        .open(cache.with_extension("setup-lock"))
}

#[derive(Debug)]
pub struct ProducerUnavailable;

impl std::fmt::Display for ProducerUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("could not reserve the device pipeline cache")
    }
}

// This file identifies the active producer only. No cache store
// transaction or reader lock spans shader compilation.
#[derive(Default)]
pub struct Producer {
    owner: Option<File>,
    pub waited: bool,
}

impl Producer {
    pub fn acquire(&mut self, cache: &Path) -> Result<()> {
        stage(Stage::CatalogueWait)?;
        self.claim(cache).context(ProducerUnavailable)?;
        stage(Stage::Archive)
    }

    fn claim(&mut self, cache: &Path) -> Result<()> {
        let lock = catalogue_lock(cache)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                self.waited = true;
                eprintln!("Shader setup already running for {}", cache.display());
                crate::setup_component::wait_for_lock(&lock, cache, SETUP_STAGE_TIMEOUT)?;
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        self.owner = Some(lock);
        Ok(())
    }
}

// The reader validates a native library, so transport and file-lock
// deadlines alone cannot bound its installation.
pub fn install_usd(required: bool) -> Result<()> {
    let run = || -> Result<()> {
        let journal = supervise::Journal::new()?;
        let mut command = journal.command()?;
        command.args(["setup", "--usd"]);
        if !required { command.arg("--all"); }
        let mut child = command.spawn().context("start OpenUSD reader installation")?;
        match wait_bounded(&mut child, &journal.path().join("setup-state"), SETUP_STAGE_TIMEOUT, SetupLimit::Total)? {
            SetupOutcome::Deadline(_) => anyhow::bail!("timed out installing the OpenUSD reader"),
            SetupOutcome::Exited(status) => {
                let status = supervise::check(status, journal.path(), Operation::Setup)?;
                anyhow::ensure!(status.success(), "OpenUSD installation exited with {status}");
                Ok(())
            }
        }
    };
    if required { return run(); }
    if let Err(error) = run() { eprintln!("Warning: skipping OpenUSD reader: {error:#}"); }
    Ok(())
}

pub const DIRECT: &str = "VORK_DIRECT_SETUP";

pub fn supervise_direct() -> Result<()> {
    let journal = supervise::Journal::new()?;
    let mut child = journal.command()?.env(DIRECT, "1").args(std::env::args_os().skip(1)).spawn()?;
    match wait_bounded(&mut child, &journal.path().join("setup-state"), SETUP_STAGE_TIMEOUT, SetupLimit::Extended)? {
        SetupOutcome::Deadline(stage) => anyhow::bail!("setup worker timed out while {stage}"),
        SetupOutcome::Exited(status) => {
            let status = supervise::check(status, journal.path(), Operation::Setup)?;
            if !status.success() {
                drop(journal);
                std::process::exit(supervise::exit_code(status));
            }
            Ok(())
        }
    }
}

pub fn activity(activity: vork_render::SetupActivity) -> Result<()> {
    stage(match activity {
        vork_render::SetupActivity::Reopen => Stage::Reopen,
        vork_render::SetupActivity::Archive => Stage::Archive,
        vork_render::SetupActivity::Warmup => Stage::Warmup,
        vork_render::SetupActivity::PathArchive => Stage::PathArchive,
        vork_render::SetupActivity::Checkpoint => Stage::Checkpoint,
    })
}

pub fn admit(renderer: &vork_render::Renderer) -> Result<()> {
    renderer.resolve_setup_caches()?;
    stage(Stage::Warmup)
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, PartialEq, Eq)]
struct LinuxCpuMask {
    words: Vec<libc::c_ulong>,
}

#[cfg(target_os = "linux")]
impl LinuxCpuMask {
    const WORD_BITS: usize = libc::c_ulong::BITS as usize;
    const WORD_BYTES: usize = std::mem::size_of::<libc::c_ulong>();
    const DEFAULT_WORDS: usize =
        std::mem::size_of::<libc::cpu_set_t>().div_ceil(Self::WORD_BYTES);
    // Cap dynamic sched_getaffinity growth at 1 MiB (8,388,608 CPUs) so a
    // persistent EINVAL from the kernel or sandbox cannot loop extendedly.
    const MAX_WORDS: usize = (1024 * 1024) / Self::WORD_BYTES;

    fn zeroed(words: usize) -> Self {
        Self {
            words: vec![0; words.max(Self::DEFAULT_WORDS)],
        }
    }

    fn single(cpu: usize) -> Self {
        let word_index = cpu / Self::WORD_BITS;
        let mut mask = Self::zeroed(word_index + 1);
        mask.set(cpu);
        mask
    }

    fn set(&mut self, cpu: usize) {
        let word_index = cpu / Self::WORD_BITS;
        if word_index >= self.words.len() {
            self.words.resize(word_index + 1, 0);
        }
        self.words[word_index] |= (1 as libc::c_ulong) << (cpu % Self::WORD_BITS);
    }

    fn byte_len(&self) -> usize {
        self.words.len() * Self::WORD_BYTES
    }

    fn first_cpu(&self) -> Option<usize> {
        for (word_index, &word) in self.words.iter().enumerate() {
            if word != 0 {
                return Some(word_index * Self::WORD_BITS + word.trailing_zeros() as usize);
            }
        }
        None
    }

    #[cfg(test)]
    fn contains(&self, cpu: usize) -> bool {
        let word_index = cpu / Self::WORD_BITS;
        self.words
            .get(word_index)
            .is_some_and(|word| (word & ((1 as libc::c_ulong) << (cpu % Self::WORD_BITS))) != 0)
    }

    #[cfg(test)]
    fn count(&self) -> usize {
        self.words.iter().map(|word| word.count_ones() as usize).sum()
    }

    fn as_cpu_set_ptr(&self) -> *const libc::cpu_set_t {
        const {
            assert!(
                std::mem::align_of::<libc::c_ulong>() >= std::mem::align_of::<libc::cpu_set_t>()
            );
            assert!(
                Self::DEFAULT_WORDS * Self::WORD_BYTES >= std::mem::size_of::<libc::cpu_set_t>()
            );
        }
        self.words.as_ptr().cast::<libc::cpu_set_t>()
    }

    fn as_cpu_set_mut_ptr(&mut self) -> *mut libc::cpu_set_t {
        const {
            assert!(
                std::mem::align_of::<libc::c_ulong>() >= std::mem::align_of::<libc::cpu_set_t>()
            );
            assert!(
                Self::DEFAULT_WORDS * Self::WORD_BYTES >= std::mem::size_of::<libc::cpu_set_t>()
            );
        }
        self.words.as_mut_ptr().cast::<libc::cpu_set_t>()
    }
}

#[cfg(target_os = "linux")]
fn current_cpu() -> std::io::Result<usize> {
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu >= 0 {
        Ok(cpu as usize)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn current_thread_affinity_with(
    mut get_affinity: impl FnMut(&mut LinuxCpuMask) -> std::io::Result<()>,
) -> std::io::Result<LinuxCpuMask> {
    let mut words = LinuxCpuMask::DEFAULT_WORDS;
    loop {
        let mut mask = LinuxCpuMask::zeroed(words);
        match get_affinity(&mut mask) {
            Ok(()) => return Ok(mask),
            Err(error)
                if error.raw_os_error() == Some(libc::EINVAL)
                    && words < LinuxCpuMask::MAX_WORDS =>
            {
                words = (words * 2).min(LinuxCpuMask::MAX_WORDS);
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(target_os = "linux")]
fn current_thread_affinity() -> std::io::Result<LinuxCpuMask> {
    current_thread_affinity_with(|mask| unsafe {
        if libc::sched_getaffinity(0, mask.byte_len(), mask.as_cpu_set_mut_ptr()) == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    })
}

#[cfg(target_os = "linux")]
fn set_thread_affinity(mask: &LinuxCpuMask) -> std::io::Result<()> {
    let result = unsafe { libc::sched_setaffinity(0, mask.byte_len(), mask.as_cpu_set_ptr()) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn limit_catalogue_cpu_affinity_with(
    get_cpu: impl FnOnce() -> std::io::Result<usize>,
    get_affinity: impl FnOnce() -> std::io::Result<LinuxCpuMask>,
    mut set_affinity: impl FnMut(&LinuxCpuMask) -> std::io::Result<()>,
    mut report: impl FnMut(&str),
) {
    let cpu = match get_cpu() {
        Ok(cpu) => cpu,
        Err(getcpu_error) => match get_affinity() {
            Ok(inherited) => match inherited.first_cpu() {
                Some(cpu) => cpu,
                None => {
                    report(&format!(
                        "Could not limit background shader setup to one CPU: sched_getcpu failed ({getcpu_error}) and inherited affinity mask is empty"
                    ));
                    return;
                }
            },
            Err(affinity_error) => {
                report(&format!(
                    "Could not limit background shader setup to one CPU: sched_getcpu failed ({getcpu_error}) and sched_getaffinity failed ({affinity_error})"
                ));
                return;
            }
        },
    };
    let mask = LinuxCpuMask::single(cpu);
    if let Err(error) = set_affinity(&mask) {
        report(&format!(
            "Could not limit background shader setup to CPU {cpu}: {error}"
        ));
    }
}

#[cfg(target_os = "linux")]
fn limit_catalogue_cpu() {
    // Vulkan and Slang create their own compiler threads. Give their
    // common ancestor one idle-priority CPU before either pool exists.
    limit_catalogue_cpu_affinity_with(
        current_cpu,
        current_thread_affinity,
        set_thread_affinity,
        |message| eprintln!("{message}"),
    );
    unsafe {
        if libc::sched_setscheduler(0, libc::SCHED_IDLE, &libc::sched_param { sched_priority: 0 }) != 0 {
            eprintln!("Idle scheduling unavailable for background shader setup: {}", std::io::Error::last_os_error());
            libc::nice(10);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn catalogue_compiler_threads_inherit_foreground_cpu_protection() {
    // Linux applies these settings per thread. Keep the test runner on its
    // original CPUs and inspect a child like the ones the driver creates.
    thread::spawn(|| {
        let inherited = current_thread_affinity().unwrap();
        limit_catalogue_cpu();
        thread::spawn(move || {
            let affinity = current_thread_affinity().unwrap();
            assert_eq!(affinity.count(), 1);
            let pinned = affinity.first_cpu().unwrap();
            assert!(inherited.contains(pinned));
            assert_eq!(unsafe { libc::sched_getscheduler(0) }, libc::SCHED_IDLE);
        }).join().unwrap();
    }).join().unwrap();
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn linux_cpu_mask_handles_cpu_setsize_boundary_and_high_ids() {
    let fixed_size = std::mem::size_of::<libc::cpu_set_t>();
    let boundary = libc::CPU_SETSIZE as usize;

    for cpu in [0, 63, 64, boundary - 1, boundary, boundary + 1, 4096] {
        let mask = LinuxCpuMask::single(cpu);
        assert_eq!(mask.count(), 1);
        assert_eq!(mask.first_cpu(), Some(cpu));
        assert!(mask.contains(cpu));
        if cpu > 0 {
            assert!(!mask.contains(cpu - 1));
        }
        assert!(!mask.contains(cpu + 1));
        assert_eq!(mask.byte_len() % LinuxCpuMask::WORD_BYTES, 0);
        if cpu < boundary {
            assert_eq!(mask.byte_len(), fixed_size);
        } else {
            assert!(mask.byte_len() > fixed_size);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn linux_catalogue_affinity_handles_high_cpus_fallback_and_diagnostics() {
    let boundary = libc::CPU_SETSIZE as usize;

    // At and above CPU_SETSIZE, affinity is still applied with a grown bitset.
    for cpu in [boundary - 1, boundary, boundary + 73] {
        let mut applied = None;
        let mut diagnostics = Vec::new();
        limit_catalogue_cpu_affinity_with(
            || Ok(cpu),
            || panic!("sched_getaffinity should not run when sched_getcpu succeeds"),
            |mask| {
                applied = Some(mask.clone());
                Ok(())
            },
            |msg| diagnostics.push(msg.to_owned()),
        );
        let applied = applied.expect("sched_setaffinity must be invoked");
        assert_eq!(applied.count(), 1);
        assert_eq!(applied.first_cpu(), Some(cpu));
        assert!(diagnostics.is_empty());
    }

    // When sched_getcpu fails, fall back to sched_getaffinity (including grown masks > CPU_SETSIZE).
    let mut applied = None;
    let mut diagnostics = Vec::new();
    limit_catalogue_cpu_affinity_with(
        || Err(std::io::Error::from_raw_os_error(libc::ENOSYS)),
        || {
            current_thread_affinity_with(|mask| {
                if mask.byte_len() <= std::mem::size_of::<libc::cpu_set_t>() {
                    return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
                }
                mask.set(boundary);
                mask.set(boundary + 3);
                Ok(())
            })
        },
        |mask| {
            applied = Some(mask.clone());
            Ok(())
        },
        |msg| diagnostics.push(msg.to_owned()),
    );
    let applied = applied.expect("fallback must still apply one-CPU affinity");
    assert_eq!(applied.count(), 1);
    assert_eq!(applied.first_cpu(), Some(boundary));
    assert!(!applied.contains(boundary + 3));
    assert!(diagnostics.is_empty());

    // When both sched_getcpu and sched_getaffinity fail, diagnose both errors instead of silently skipping.
    let mut set_called = false;
    let mut diagnostics = Vec::new();
    limit_catalogue_cpu_affinity_with(
        || Err(std::io::Error::from_raw_os_error(libc::ENOSYS)),
        || Err(std::io::Error::from_raw_os_error(libc::EPERM)),
        |_| {
            set_called = true;
            Ok(())
        },
        |msg| diagnostics.push(msg.to_owned()),
    );
    assert!(!set_called);
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].contains("sched_getcpu"));
    assert!(diagnostics[0].contains("sched_getaffinity"));
    assert!(diagnostics[0].contains(&std::io::Error::from_raw_os_error(libc::ENOSYS).to_string()));
    assert!(diagnostics[0].contains(&std::io::Error::from_raw_os_error(libc::EPERM).to_string()));

    // When sched_getcpu fails and the inherited mask is empty, diagnose explicitly.
    let mut set_called = false;
    let mut diagnostics = Vec::new();
    limit_catalogue_cpu_affinity_with(
        || Err(std::io::Error::from_raw_os_error(libc::ENOSYS)),
        || Ok(LinuxCpuMask::zeroed(LinuxCpuMask::DEFAULT_WORDS)),
        |_| {
            set_called = true;
            Ok(())
        },
        |msg| diagnostics.push(msg.to_owned()),
    );
    assert!(!set_called);
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].contains("sched_getcpu"));
    assert!(diagnostics[0].contains("empty"));

    // When sched_setaffinity fails for a high CPU ID, diagnose the CPU ID and syscall error.
    let mut diagnostics = Vec::new();
    limit_catalogue_cpu_affinity_with(
        || Ok(boundary),
        || panic!("sched_getaffinity should not run when sched_getcpu succeeds"),
        |_| Err(std::io::Error::from_raw_os_error(libc::EPERM)),
        |msg| diagnostics.push(msg.to_owned()),
    );
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].contains(&format!("CPU {boundary}")));
    assert!(diagnostics[0].contains(&std::io::Error::from_raw_os_error(libc::EPERM).to_string()));
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn linux_affinity_query_stops_on_non_einval_and_caps_growth() {
    let mut attempts = 0;
    let err = current_thread_affinity_with(|_| {
        attempts += 1;
        Err(std::io::Error::from_raw_os_error(libc::EPERM))
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EPERM));
    assert_eq!(attempts, 1);

    let mut last_words = 0;
    let err = current_thread_affinity_with(|mask| {
        last_words = mask.words.len();
        Err(std::io::Error::from_raw_os_error(libc::EINVAL))
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    assert_eq!(last_words, LinuxCpuMask::MAX_WORDS);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn linux_catalogue_affinity_fallback_pins_real_thread_when_getcpu_fails() {
    thread::spawn(|| {
        let inherited = current_thread_affinity().unwrap();
        let expected_cpu = inherited.first_cpu().unwrap();
        let mut diagnostics = Vec::new();
        limit_catalogue_cpu_affinity_with(
            || Err(std::io::Error::from_raw_os_error(libc::ENOSYS)),
            current_thread_affinity,
            set_thread_affinity,
            |msg| diagnostics.push(msg.to_owned()),
        );
        assert!(diagnostics.is_empty(), "unexpected diagnostics: {diagnostics:?}");
        let pinned = current_thread_affinity().unwrap();
        assert_eq!(pinned.count(), 1);
        assert_eq!(pinned.first_cpu(), Some(expected_cpu));
    })
    .join()
    .unwrap();
}

#[cfg(any(windows, test))]
fn pick_single_cpu_mask(process_mask: usize, current_cpu: u32) -> usize {
    let current_bit = usize::checked_shl(1, current_cpu).unwrap_or(0);
    if (process_mask & current_bit) != 0 {
        current_bit
    } else {
        process_mask & process_mask.wrapping_neg()
    }
}

#[cfg(windows)]
fn limit_catalogue_cpu() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessorNumber, GetProcessAffinityMask, SetPriorityClass,
        SetProcessAffinityMask, IDLE_PRIORITY_CLASS,
    };
    // Vulkan and Slang create their own compiler threads. Give their common
    // process one idle-priority CPU before either pool exists so background
    // compilation cannot starve foreground renders or process teardown.
    unsafe {
        let process = GetCurrentProcess();
        if SetPriorityClass(process, IDLE_PRIORITY_CLASS) == 0 {
            eprintln!(
                "Idle scheduling unavailable for background shader setup: {}",
                std::io::Error::last_os_error()
            );
        }
        let (mut process_mask, mut system_mask) = (0usize, 0usize);
        if GetProcessAffinityMask(process, &mut process_mask, &mut system_mask) != 0
            && process_mask != 0
        {
            let single_cpu = pick_single_cpu_mask(process_mask, GetCurrentProcessorNumber());
            if SetProcessAffinityMask(process, single_cpu) == 0 {
                eprintln!(
                    "Could not limit background shader setup to one CPU: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn single_cpu_mask_picks_one_allowed_processor() {
    assert_eq!(pick_single_cpu_mask(0b1010, 1), 0b0010);
    assert_eq!(pick_single_cpu_mask(0b1010, 3), 0b1000);
    assert_eq!(pick_single_cpu_mask(0b1010, 0), 0b0010);
    assert_eq!(pick_single_cpu_mask(0b1010, usize::BITS), 0b0010);
    assert_eq!(pick_single_cpu_mask(0, 0), 0);
}

#[cfg(all(test, windows))]
#[test]
fn catalogue_compiler_threads_inherit_foreground_cpu_protection() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessorNumber, GetPriorityClass, GetProcessAffinityMask,
        IDLE_PRIORITY_CLASS,
    };

    const CHILD: &str = "VORK_TEST_WINDOWS_CATALOGUE_CPU_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let (mut inherited_mask, mut system_mask) = (0usize, 0usize);
        assert_ne!(
            unsafe {
                GetProcessAffinityMask(GetCurrentProcess(), &mut inherited_mask, &mut system_mask)
            },
            0
        );
        limit_catalogue_cpu();
        thread::spawn(move || unsafe {
            let process = GetCurrentProcess();
            assert_eq!(GetPriorityClass(process), IDLE_PRIORITY_CLASS);
            let (mut process_mask, mut system_mask) = (0usize, 0usize);
            assert_ne!(
                GetProcessAffinityMask(process, &mut process_mask, &mut system_mask),
                0
            );
            assert_eq!(process_mask.count_ones(), 1);
            assert_eq!(process_mask & !inherited_mask, 0);
            assert_eq!(1usize << GetCurrentProcessorNumber(), process_mask);
        })
        .join()
        .unwrap();
        return;
    }

    // Windows applies priority class and affinity process-wide. Run the check
    // in a child so the rest of the test runner keeps its original CPUs.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "setup::catalogue_compiler_threads_inherit_foreground_cpu_protection",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .status()
        .unwrap();
    assert!(
        status.success(),
        "Windows catalogue CPU protection child failed: {status}"
    );
}

pub(crate) fn continue_catalogue(cache: &Path) -> Result<()> {
    stage(Stage::CatalogueWait)?;
    let lock = catalogue_lock(cache)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(()),
        Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    limit_catalogue_cpu();
    let progress = crate::progress::Monitor::start(vork_slang::progress::Phase::Setup("background shader setup"));
    stage(Stage::Gpu)?;
    let renderer = vork_render::Renderer::new_for_setup(None, &mut |path| {
        anyhow::ensure!(path == cache, "background device cache differs from the rendered device");
        stage(Stage::Archive)
    }, activity)?;
    admit(&renderer)?;
    let Some(pending) = renderer.native_catalogue_cache() else { progress.finish(); return Ok(()); };
    anyhow::ensure!(pending == cache, "background device cache differs from the rendered device");
    eprintln!("Warming common shader catalogue");
    renderer.continue_native_catalogue()?;
    progress.finish();
    eprintln!("Common shader catalogue ready");
    Ok(())
}
