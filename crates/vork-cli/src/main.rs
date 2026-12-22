//! Unstable, internal: all Rust APIs in this crate are free to change.

#![cfg_attr(not(test), deny(clippy::print_stderr))]

// All command output is fallible; the process boundary treats a closed consumer as success.
macro_rules! output {
    ($($arg:tt)*) => { crate::output::line(format_args!($($arg)*))? };
}
mod output;
mod update_notice;

mod constants;
mod init;
mod skills;
mod gpu_diagnostics;
mod progress;
mod interrupt;
mod setup;
mod component_source;
mod setup_component;
mod setup_vdb;
mod setup_usd;
#[cfg(any(target_os = "linux", target_os = "macos", windows))]
mod setup_seed;
mod supervise;
mod help;
mod std_command;
mod scene_writer;
mod session;
mod ask;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::{io::Write, path::PathBuf};
use vork_render::shot::{Output, Shot};
#[derive(Parser)]
#[command(
    name = "vork",
    bin_name = "vork",
    about = "Retained GPU renderer for declarative 3D shots",
    version = env!("VORK_VERSION"),
    disable_help_subcommand = true,
    help_template = "{after-help}",
    after_help = root_help(false)
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Take {
    /// Read committed simulation events as JSON Lines.
    Events { file: PathBuf, #[arg(long)] generation: String, #[arg(long)] solver: String },
    /// Export a take as Alembic geometry and OpenVDB fields.
    ///
    /// Supports triangle, point, implicit-field and sparse-volume outputs.
    /// Refuses archives containing instance outputs (rigid bodies or
    /// counted-particle instances) or curve outputs; play those from the
    /// native .vtake archive.
    Export { file: PathBuf, #[arg(long)] output: PathBuf },
    /// Publish evaluated simulation outputs over the scene clock.
    Publish {
        scene: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Record every rigid solver tick for retiming and simulation analysis.
        #[arg(long)]
        ticks: bool,
    },
}
#[derive(Subcommand)]
enum Command {
    /// List incomplete frame indices in an inclusive sequence range as JSON.
    Status {
        output: PathBuf,
        #[arg(long, default_value_t = 0)]
        frame_start: u32,
        #[arg(long)]
        frame_end: u32,
    },
    /// Publish evaluated simulation outputs.
    #[command(after_help = help_text(help::TAKE))]
    Take { #[command(subcommand)] command: Take },
    /// Create a small offline project ready to render.
    Init(init::Args),
    #[command(hide = true)]
    ContinueShaderSetup {
        cache: PathBuf,
        #[arg(long)]
        gpu: Option<vork_render::GpuSelection>,
    },
    /// Install the bundled vork skill for Claude Code and Codex.
    #[command(verbatim_doc_comment)]
    Skills(skills::Args),
    /// Install OpenVDB support, check GPU and tools, and warm common pipelines.
    ///
    /// Setup may download a matching pipeline cache from the release.
    /// An OpenVDB download failure warns and setup continues. --all installs
    /// the OpenUSD reader after GPU setup and only warns if that fails;
    /// --usd alone installs just the reader and fails if it cannot.
    /// Required checks and warmup failures exit nonzero. The default hardware
    /// warmup can defer compilation at its time limit and still exit successfully.
    Setup {
        /// Also warm every bundled program/profile and built-in descriptor.
        #[arg(long)]
        all: bool,
        /// Install the prebuilt OpenUSD reader.
        #[arg(long)]
        usd: bool,
        /// Check tools without warming shaders; renders compile on demand.
        #[arg(long, conflicts_with = "all")]
        skip_warmup: bool,
        /// Include raw encoder probe diagnostics.
        #[arg(long)]
        verbose: bool,
        #[arg(long, hide = true)]
        warmup_worker: bool,
        /// Record catalogue coverage while preparing a release donor.
        #[arg(long, hide = true, requires = "warmup_worker", conflicts_with_all = ["all", "skip_warmup", "path_stage"])]
        record_seed_coverage: bool,
        /// Warm only the selected built-in path stages.
        #[arg(long, hide = true, conflicts_with_all = ["all", "skip_warmup"])]
        path_stage: Vec<u32>,
        /// Hardware GPU index in PCI bus order, or cpu for software rendering; default the high-performance GPU. Also VORK_GPU.
        #[arg(long, value_name = "N|cpu")]
        gpu: Option<vork_render::GpuSelection>,
    },
    /// Compile portable release shaders without opening a GPU driver.
    #[command(hide = true)]
    PrepareReleaseShaders {
        scenes: Vec<PathBuf>,
    },
    /// Check whether the selected Vulkan device accepts packaged pipeline seeds.
    #[cfg(target_os = "linux")]
    #[command(hide = true)]
    ProbePipelineSeeds {
        #[arg(long)]
        fetch: bool,
        #[arg(long)]
        require_pair: bool,
        #[arg(long, hide = true, conflicts_with_all = ["require_pair", "fetch", "print_key", "donor"])]
        prefer_archive: bool,
        #[arg(long, hide = true, conflicts_with_all = ["require_pair", "fetch", "prefer_archive", "donor"])]
        print_key: bool,
        #[arg(long, hide = true, conflicts_with_all = ["require_pair", "fetch", "prefer_archive", "print_key"])]
        donor: bool,
        #[arg(long, hide = true)]
        gpu_memory_mib: Option<std::num::NonZeroU32>,
        #[arg(long)]
        gpu: Option<vork_render::GpuSelection>,
    },
    /// List the external inputs declared by bundled library programs.
    #[command(hide = true)]
    ReleaseLibraryInputs,
    /// Print content identities for release catalogue and donor preparation.
    #[command(hide = true)]
    ReleaseCacheInputs {
        #[arg(long, requires = "target")]
        receipt: Option<PathBuf>,
        #[arg(long, requires = "receipt")]
        target: Option<String>,
        #[arg(long, conflicts_with_all = ["receipt", "target", "portable"])]
        capture: bool,
        #[arg(long, conflicts_with_all = ["receipt", "target", "capture"])]
        portable: bool,
    },
    /// Standard-library JSON fragments.
    Std(std_command::Args),
    /// Add a fixed-tick simulation to a scene.
    Sim {
        builder: String,
        /// The whole request as inline JSON, a file path (relative resource paths resolve against its folder), or - for stdin (relative resource paths resolve against the current folder). Its scene field is a JSON object.
        argument: String,
        /// Write the {result, scene} reply with paths rebased once relative to FILE's folder and any buffer sidecars beside it. Save scene as its own JSON file in the same directory to render.
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, hide = true, conflicts_with = "output")]
        inline: bool,
    },
    /// Write scene JSON with relative resources and packed binary buffers.
    WriteScene {
        argument: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        base_dir: Option<PathBuf>,
    },
    #[command(hide = true)]
    Geo(std_command::GeoArgs),
    #[cfg(feature = "internal-meshcheck")]
    #[command(hide = true)]
    Meshcheck { fragment: PathBuf, geometry: Option<String> },
    /// Read scene values without rendering.
    Ask(ask::Args),
    /// Topic reference.
    Help {
        topic: Option<String>,
        /// Exact generated field path, when topic is field.
        field: Option<String>,
        /// Include generated fields and complete stage declarations.
        #[arg(long)]
        all: bool,
    },
    /// Keep the GPU and the installed scene alive between renders: open, render and close requests as JSON lines on stdin, replies on stdout; edit by opening the whole document again (vork help render).
    Session {
        /// Hardware GPU index in PCI bus order, or cpu for software rendering; default the high-performance GPU. Also VORK_GPU.
        #[arg(long, value_name = "N|cpu")]
        gpu: Option<vork_render::GpuSelection>,
        /// GPU memory vork plans within, in MiB (default: device headroom). Driver-internal and third-party scratch memory can exceed this budget.
        #[arg(long, value_name = "MIB")]
        gpu_memory_mib: Option<std::num::NonZeroU32>,
    },
    /// Validate scene installation without opening a GPU or rendering.
    Check {
        /// Scene JSON path, or - to read stdin (paths relative to the current directory).
        scene: PathBuf,
        /// Also generate portable shaders for the scene and profile on this platform.
        #[arg(long)]
        shaders: bool,
        /// Render settings profile; default std/final.
        #[arg(long)]
        profile: Option<String>,
        #[arg(long = "set", value_name = "KEY=VALUE", value_parser = setting)]
        set: Vec<(String, serde_json::Value)>,
    },
    /// Export evaluated triangles and optional native animation to glTF 2.0.
    Export {
        scene: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        root: Option<String>,
        #[arg(long)]
        at: Option<vork_time::Clock>,
        /// Inclusive source frame range; omitted endpoint uses the scene boundary.
        #[arg(long, conflicts_with = "at")]
        frame_start: Option<u32>,
        #[arg(long, conflicts_with = "at")]
        frame_end: Option<u32>,
        /// Acknowledge one named export loss; repeat for multiple issue codes.
        #[arg(long = "allow-loss")]
        allow_losses: Vec<String>,
    },
    /// Render scene JSON to MP4, MOV, PNG stills or sequences, multilayer EXR frames, or audio-only WAV.
    Render {
        /// Scene JSON path.
        scene: PathBuf,
        /// Comma-separated channels; default color; all selects controls and every declared AOV.
        #[arg(
            long = "channels",
            value_name = "CHANNELS",
            value_delimiter = ',',
            value_parser = channel
        )]
        outputs: Vec<String>,
        /// Path or JSON {"file":"still.png","display":"sRGB"}; repeat for simultaneous outputs. Path shorthand defaults to sRGB.
        #[arg(long, required = true, value_parser = parse_destination)]
        out: Vec<vork_scene::v2::OutputDestination>,
        /// Blender ImageFormatSettings.exr_codec; default zip.
        #[arg(long, default_value = "zip")]
        exr_codec: vork_render::ExrCodec,
        /// PNG colour bits per component; default 8.
        #[arg(long, default_value = "8", value_name = "8|16")]
        png_depth: vork_render::PngDepth,
        /// Select the still time in seconds for PNG, directory or EXR outputs. A world can also output the whole clip as video.
        #[arg(long, conflicts_with_all = ["frame_start", "frame_end"])]
        at: Option<vork_time::Clock>,
        /// First frame to render (absolute index, inclusive; default the clip's first frame, 0).
        #[arg(long)]
        frame_start: Option<usize>,
        /// Last frame to render (absolute index, inclusive; default the clip's last frame). Output frame numbers stay absolute; video contains just the range.
        #[arg(long)]
        frame_end: Option<usize>,
        /// Render settings profile: a library profile (std/previs, std/final, std/path) or a profile file; default std/final.
        #[arg(long, value_name = "LIB/NAME|FILE")]
        profile: Option<String>,
        /// Render-call fields: resolution (WxH), fps, seed, samples, denoise. Repeatable KEY=VALUE.
        #[arg(long = "set", value_name = "KEY=VALUE", value_parser = setting, help = format!("Render-call fields: {}. Repeatable KEY=VALUE. Use WxH for resolution and JSON values or a bare camera name.", vork_scene::CallOverrides::KEYS.join(", ")))]
        set: Vec<(String, serde_json::Value)>,
        /// Write movies without sound; audio-driven animation still uses the scene audio.
        #[arg(long)]
        no_audio: bool,
        /// Write the chunk export identity for a full MP4 or WAV. MP4 and WAV ranges include it automatically.
        #[arg(long, conflicts_with = "at")]
        export_identity: bool,
        /// Skip PNG compression/writes; retain GPU rendering and mapped readback.
        #[arg(long, hide = true, requires = "diagnostics")]
        no_write: bool,
        /// Keep pixels on GPU; no PNG output or pixel readback.
        #[arg(long, hide = true, requires = "diagnostics")]
        gpu_only: bool,
        /// Write the completion report for this invocation to a new file.
        #[arg(long, hide = true)]
        report_file: Option<PathBuf>,
        /// Memory snapshots and non-finite pixel counts beside the timings every written render reports; default false.
        #[arg(long)]
        diagnostics: bool,
        /// Hardware GPU index in PCI bus order, or cpu for software rendering; default the high-performance GPU. Also VORK_GPU. On a multi-GPU machine,
        /// run one render per GPU, each a disjoint --frame-start/--frame-end chunk of one frame folder or EXR sequence: renders share a
        /// folder unless two would write the same frame or sidecar.
        #[arg(long, value_name = "N|cpu")]
        gpu: Option<vork_render::GpuSelection>,
        /// GPU memory vork plans within, in MiB (default: device headroom). Driver-internal and third-party scratch memory can exceed this budget.
        #[arg(long, value_name = "MIB")]
        gpu_memory_mib: Option<std::num::NonZeroU32>,
    },
}
fn channel(value: &str) -> Result<String, String> {
    if value != "all" { value.parse::<Output>().map_err(|e| e.to_string())?; }
    Ok(value.to_owned())
}
fn render_channels(outputs: Vec<String>, out: &[vork_scene::v2::OutputDestination]) -> Result<Vec<Output>> {
    let wav = out.iter().all(|p| !p.as_os_str().to_string_lossy().ends_with(std::path::is_separator)
        && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")));
    if wav && !outputs.is_empty() {
        return Err(anyhow::anyhow!("WAV does not accept --channels").context(vork_render::failure::FailureKind::Usage));
    }
    if outputs.is_empty() { return Ok(if wav { Vec::new() } else { vec![Output::Color] }); }
    if outputs == ["all"] { return Ok(Vec::new()); }
    outputs.iter().map(|s| s.parse()).collect::<Result<Vec<Output>, _>>()
        .map_err(|e| anyhow::anyhow!(e).context(vork_render::failure::FailureKind::Usage))
}
fn main() -> std::process::ExitCode {
    #[cfg(windows)]
    if let Err(error) = protect_standard_handles() {
        let _ = writeln!(std::io::stderr(), "Could not configure standard handle inheritance: {error}");
        return std::process::ExitCode::FAILURE;
    }
    #[cfg(target_os = "linux")]
    raise_file_descriptor_limit();
    if update_notice::worker_entry() { return std::process::ExitCode::SUCCESS; }
    // Reading, planning and dropping a scene still recurse. Give the entire command
    // an independent stack before it reads input, regardless of inherited limits.
    // Stay on this OS thread on Unix: a separate command thread delayed startup.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let result = stacker::grow(vork_scene::LOAD_STACK_BYTES, run);
    // stacker's Windows fiber commits the whole budget up front. A scene thread
    // reserves it instead, preserving the shallow-command memory cost.
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let result = match vork_scene::scene_thread().name("vork".into()).spawn(run) {
        Ok(command) => command.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
        Err(error) => Err(anyhow::Error::new(error).context("start the command thread")),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) if output::broken_pipe(&error) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "Error: {}", output::diagnostic(&error));
            if error.is::<vork_render::failure::GpuLost>() { vork_render::shot::exit_gpu_lost(); }
            if !error.is::<ask::AskDiagnostic>() && vork_render::failure::suggests_setup(&error) { let _ = writeln!(std::io::stderr(), "Run `vork setup` for this machine’s GPU and tools report."); }
            std::process::ExitCode::from(vork_render::failure::exit_code(&error))
        }
    }
}

#[cfg(target_os = "linux")]
const NO_PACKAGED_PIPELINE_CACHE: i32 = 42;

#[cfg(target_os = "linux")]
const SETUP_PIPELINE_CACHE_PROBED: &str = "--setup-pipeline-cache-probed";

#[cfg(target_os = "linux")]
fn setup_probe_restart(command: &mut std::process::Command) {
    command.arg(SETUP_PIPELINE_CACHE_PROBED);
}

#[cfg(target_os = "linux")]
fn take_setup_probe_marker(args: &mut std::iter::Peekable<impl Iterator<Item = std::ffi::OsString>>) -> bool {
    args.next_if(|arg| arg == SETUP_PIPELINE_CACHE_PROBED).is_some()
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn setup_probe_marker_is_not_inherited_by_children() {
    let mut restart = std::process::Command::new("vork");
    setup_probe_restart(&mut restart);
    assert_eq!(restart.get_envs().count(), 0);
    restart.arg("setup");
    let mut args = restart.get_args().map(std::ffi::OsStr::to_owned).peekable();
    assert!(take_setup_probe_marker(&mut args));
    assert_eq!(args.next().unwrap(), "setup");
    assert!(args.next().is_none());
}

#[cfg(target_os = "linux")]
fn should_probe_packaged_pipeline_cache(fetch: bool, driver_cache_explicit: bool, setup_restarted: bool) -> bool {
    !driver_cache_explicit || (fetch && !setup_restarted)
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn setup_probes_even_with_an_explicit_driver_cache() {
    assert!(should_probe_packaged_pipeline_cache(true, true, false));
    assert!(!should_probe_packaged_pipeline_cache(false, true, false));
    assert!(should_probe_packaged_pipeline_cache(false, false, false));
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn successful_setup_probes_once_across_restart() {
    let setup_probe_count = |driver_explicit| {
        usize::from(should_probe_packaged_pipeline_cache(true, driver_explicit, false))
            + usize::from(!driver_explicit && should_probe_packaged_pipeline_cache(true, true, true))
    };
    assert_eq!(setup_probe_count(false), 1);
    assert_eq!(setup_probe_count(true), 1);
}

#[cfg(target_os = "linux")]
fn prefer_packaged_pipeline_cache(gpu: Option<vork_render::GpuSelection>, gpu_memory_mib: Option<std::num::NonZeroU32>, fetch: bool, setup_restarted: bool) {
    use std::{env, os::unix::process::CommandExt, process::{Command, Stdio}};

    const DRIVER_CACHE: &str = "__GL_SHADER_DISK_CACHE";
    // The proprietary NVIDIA Vulkan driver requires its control device.
    // Skip probing on hosts without it, including AMD-only installations.
    let driver_cache_explicit = env::var_os(DRIVER_CACHE).is_some();
    if !should_probe_packaged_pipeline_cache(fetch, driver_cache_explicit, setup_restarted)
        || std::fs::metadata("/dev/nvidiactl").is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    {
        return;
    }
    let Ok(binary) = env::current_exe().and_then(|path| path.canonicalize()) else { return; };
    if !(fetch && vork_render::disk_cache::cloud_seed_base().is_some())
        && !vork_render::disk_cache::has_local_pipeline_seed(&binary)
    {
        return;
    }
    // Probe with the same adapter selection and writable-cache view as the
    // worker. The probe checks driver admission before restarting the worker.
    let mut probe = Command::new(&binary);
    supervise::tie_to_parent(&mut probe);
    probe.arg("probe-pipeline-seeds").stdin(Stdio::null()).stdout(Stdio::null());
    if let Some(gpu) = gpu { probe.args(["--gpu", &gpu.to_string()]); }
    if let Some(mib) = gpu_memory_mib { probe.arg("--gpu-memory-mib").arg(mib.to_string()); }
    if fetch {
        // Setup can warm missing stages from a partial donor.
        probe.arg("--fetch");
    } else {
        probe.arg("--prefer-archive");
    }
    let mut run = || match if fetch {
        // Setup cannot lose the rest of its required checks to an optional
        // seed probe. Its own deadline includes downloads and driver admission.
        setup::seed_probe(&mut probe, setup_seed::PROBE_BUDGET)
    } else { probe.output() } {
        Ok(result) if result.status.success() => {
            let _ = write!(std::io::stderr(), "{}", String::from_utf8_lossy(&result.stderr));
            Some(true)
        }
        Ok(result) if result.status.code() == Some(NO_PACKAGED_PIPELINE_CACHE) => {
            let _ = write!(std::io::stderr(), "{}", String::from_utf8_lossy(&result.stderr));
            Some(false)
        }
        Ok(result) => {
            let _ = writeln!(std::io::stderr(), "warning: NVIDIA pipeline cache probe exited with {}: {}",
                result.status, String::from_utf8_lossy(&result.stderr).trim());
            None
        }
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "warning: could not complete the NVIDIA pipeline cache probe: {error}");
            None
        }
    };
    let memo = (!fetch).then(|| setup_seed::ProbeMemo::new(&binary, gpu, gpu_memory_mib)).flatten();
    let admitted = match memo {
        Some(memo) => memo.admit(run),
        None => run(),
    };
    if admitted != Some(true) { return; }
    if driver_cache_explicit { return; }
    // The NVIDIA driver misses compiled entries when it opens the prepared
    // Vulkan cache with its implicit disk cache enabled. Set the environment
    // before the loader starts, keeping this process's PID and output streams.
    // Remove this workaround once the default driver setting hits the same
    // prepared entries on the supported NVIDIA release drivers.
    let mut args = env::args_os();
    let invoked_as = args.next().unwrap_or_else(|| binary.clone().into_os_string());
    let mut restart = Command::new(&binary);
    restart.arg0(invoked_as).env(DRIVER_CACHE, "0");
    if fetch {
        setup_probe_restart(&mut restart);
    }
    let error = restart.args(args).exec();
    let _ = writeln!(std::io::stderr(), "warning: could not prefer the packaged Vulkan pipeline cache: {error}");
}

#[cfg(target_os = "linux")]
fn raise_file_descriptor_limit() {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // The inherited hard limit bounds an unprivileged soft-limit increase.
    // Sandboxes may refuse setrlimit, in which case the inherited limit stays.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0 && limit.rlim_cur < limit.rlim_max {
            limit.rlim_cur = limit.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &limit);
        }
    }
}

#[cfg(windows)]
fn protect_standard_handles() -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{
        GetHandleInformation, HANDLE_FLAG_INHERIT, SetHandleInformation,
    };

    // std::process::Command duplicates the streams it explicitly passes to a
    // child (including Stdio::inherit) as temporary inheritable handles, then
    // calls CreateProcessW with bInheritHandles = TRUE. Clear HANDLE_FLAG_INHERIT
    // on our own standard handles so redirected or detached children (such as
    // continue-shader-setup and the background update worker) never inherit
    // caller pipes or redirected files.
    for handle in [
        std::io::stdin().as_raw_handle(),
        std::io::stdout().as_raw_handle(),
        std::io::stderr().as_raw_handle(),
    ] {
        if handle.is_null() {
            continue;
        }
        let mut flags = 0;
        if unsafe { GetHandleInformation(handle, &mut flags) } == 0 {
            continue;
        }
        if (flags & HANDLE_FLAG_INHERIT) != 0
            && unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(all(test, windows))]
mod windows_handle_tests {
    use std::{
        fs::{File, OpenOptions},
        io::{Read, Write},
        os::windows::fs::OpenOptionsExt,
        path::Path,
        process::{Command, Stdio},
        sync::mpsc,
        time::{Duration, Instant},
    };

    const ROLE: &str = "VORK_TEST_WINDOWS_STDIO_ROLE";
    const LOG: &str = "VORK_TEST_WINDOWS_STDIO_LOG";
    const DONE: &str = "VORK_TEST_WINDOWS_STDIO_DONE";

    fn run_role(test_name: &str) -> std::io::Result<bool> {
        match std::env::var(ROLE).as_deref() {
            Ok("inherited") => {
                println!("inherited-stdout");
                eprintln!("inherited-stderr");
                Ok(true)
            }
            Ok("descendant") => {
                // Stay alive until the parent closes or writes to stdin.
                let mut byte = [0u8; 1];
                let _ = std::io::stdin().read(&mut byte);
                if let Some(done) = std::env::var_os(DONE) {
                    let _ = std::fs::write(done, b"done");
                }
                Ok(true)
            }
            Ok("intermediate") => {
                super::protect_standard_handles()?;
                // Explicit and default Stdio::inherit children must still reach caller stdio.
                let status = Command::new(std::env::current_exe()?)
                    .args(["--exact", test_name, "--nocapture"])
                    .env(ROLE, "inherited")
                    .status()?;
                assert!(status.success(), "inherited child failed: {status}");

                let log_path = std::env::var_os(LOG).expect("missing descendant log path");
                let log = OpenOptions::new().create(true).append(true).open(log_path)?;
                // Redirected detached descendant like continue-shader-setup.
                Command::new(std::env::current_exe()?)
                    .args(["--exact", test_name, "--nocapture"])
                    .env(ROLE, "descendant")
                    .stdin(Stdio::inherit())
                    .stdout(log.try_clone()?)
                    .stderr(log)
                    .spawn()?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn wait_for_file(path: &Path, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while !path.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        path.exists()
    }

    #[test]
    fn redirected_descendant_releases_caller_pipes() -> std::io::Result<()> {
        const TEST: &str = "windows_handle_tests::redirected_descendant_releases_caller_pipes";
        if run_role(TEST)? {
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        let log_path = dir.path().join("child.log");
        let done_path = dir.path().join("descendant.done");
        let mut intermediate = Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"])
            .env(ROLE, "intermediate")
            .env(LOG, &log_path)
            .env(DONE, &done_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut input = intermediate.stdin.take().unwrap();
        assert!(intermediate.wait()?.success());

        let (send, receive) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let _ = send.send(intermediate.wait_with_output());
        });
        let output = receive.recv_timeout(Duration::from_secs(5));
        let descendant_alive = !done_path.exists();
        let release = input.write_all(b"x");
        drop(input);
        reader.join().unwrap();
        let _ = wait_for_file(&done_path, Duration::from_secs(5));

        let output = output.expect("redirected descendant held a caller output pipe open")?;
        assert!(descendant_alive, "descendant exited before pipe EOF check");
        release?;
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("inherited-stdout"),
            "inherited child stdout was lost: {:?}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("inherited-stderr"),
            "inherited child stderr was lost: {:?}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    #[test]
    fn redirected_descendant_releases_caller_output_files() -> std::io::Result<()> {
        const TEST: &str = "windows_handle_tests::redirected_descendant_releases_caller_output_files";
        if run_role(TEST)? {
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        let stdout_path = dir.path().join("caller-stdout.log");
        let stderr_path = dir.path().join("caller-stderr.log");
        let log_path = dir.path().join("child.log");
        let done_path = dir.path().join("descendant.done");

        let stdout_file = File::create(&stdout_path)?;
        let stderr_file = File::create(&stderr_path)?;
        let mut intermediate = Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"])
            .env(ROLE, "intermediate")
            .env(LOG, &log_path)
            .env(DONE, &done_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file))
            .spawn()?;
        let mut input = intermediate.stdin.take().unwrap();
        assert!(intermediate.wait()?.success());

        // Exclusive open fails with ERROR_SHARING_VIOLATION if the live descendant
        // inherited either caller output file handle.
        let descendant_alive = !done_path.exists();
        let stdout_exclusive = OpenOptions::new().write(true).share_mode(0).open(&stdout_path);
        let stderr_exclusive = OpenOptions::new().write(true).share_mode(0).open(&stderr_path);
        let release = input.write_all(b"x");
        drop(input);
        let _ = wait_for_file(&done_path, Duration::from_secs(5));

        assert!(descendant_alive, "descendant exited before file handle check");
        stdout_exclusive.expect("redirected descendant held caller stdout file handle open");
        stderr_exclusive.expect("redirected descendant held caller stderr file handle open");
        release?;
        assert!(std::fs::read_to_string(&stdout_path)?.contains("inherited-stdout"));
        assert!(std::fs::read_to_string(&stderr_path)?.contains("inherited-stderr"));
        Ok(())
    }
}

impl Command {
    fn checks_tools_only(&self) -> bool {
        matches!(self, Self::Setup { skip_warmup: true, .. })
    }
}

#[test]
fn setup_worker_checks_tools_only_when_warmup_is_skipped() {
    for (extra, checks_only) in [(vec!["--skip-warmup"], true), (vec![], false), (vec!["--all"], false)] {
        let args = Args::try_parse_from(["vork", "setup", "--warmup-worker"].into_iter().chain(extra)).unwrap();
        assert_eq!(args.command.checks_tools_only(), checks_only);
    }
}

#[test]
fn release_cache_inputs_portable_flag_and_payload() {
    let args = Args::try_parse_from(["vork", "release-cache-inputs", "--portable"]).unwrap();
    assert!(matches!(args.command, Command::ReleaseCacheInputs { portable: true, capture: false, receipt: None, target: None }));
    assert!(Args::try_parse_from(["vork", "release-cache-inputs", "--portable", "--capture"]).is_err());
    let payload = vork_render::disk_cache::portable_cache_inputs();
    let portable = payload["portable"].as_str().expect("portable string");
    assert!(portable.starts_with("vork-portable-catalogue-v1/") && portable.ends_with('/'));
    let hex = &portable["vork-portable-catalogue-v1/".len()..portable.len() - 1];
    assert_eq!(hex.len(), 64);
    assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(payload["native_protocol"].as_str(), Some("v2"));
}

fn run() -> Result<()> {
    #[cfg(any(windows, target_os = "macos"))]
    if supervise::worker() { supervise::lifetime::bind()?; }
    let entry = std::time::SystemTime::now();
    let start = std::time::Instant::now();
    #[cfg(target_os = "linux")]
    let (parsed, setup_restarted) = {
        let mut args = std::env::args_os().peekable();
        let invoked_as = args.next();
        // The private first argument belongs to this exec only.
        let setup_restarted = take_setup_probe_marker(&mut args);
        (Args::try_parse_from(invoked_as.into_iter().chain(args)), setup_restarted)
    };
    #[cfg(not(target_os = "linux"))]
    let parsed = Args::try_parse();
    let Args { command } = match parsed {
        Ok(args) => args,
        Err(error) => {
            let code = error.exit_code();
            if error.use_stderr() { let _ = error.print(); }
            else { error.print().map_err(output::error)?; }
            std::process::exit(code);
        }
    };
    if let Command::Status { output, frame_start, frame_end } = &command {
        let incomplete = vork_render::incomplete_frames(output, *frame_start..=*frame_end)?;
        let mut writer = std::io::BufWriter::new(std::io::stdout().lock());
        writer.write_all(br#"{"incomplete":["#).map_err(output::error)?;
        for (position, index) in incomplete.enumerate() {
            if position > 0 { writer.write_all(b",").map_err(output::error)?; }
            write!(writer, "{index}").map_err(output::error)?;
        }
        writer.write_all(b"]}\n").and_then(|_| writer.flush()).map_err(output::error)?;
        return Ok(());
    }
    // Direct package builders and detached catalogue jobs have no
    // foreground supervisor. Re-exec before any driver probing.
    if !supervise::worker() && matches!(command,
        Command::ContinueShaderSetup { .. } | Command::Setup { warmup_worker: true, .. })
    {
        return setup::supervise_direct();
    }
    let gpu_memory_mib = match &command {
        Command::Render { gpu_memory_mib, .. } | Command::Session { gpu_memory_mib, .. } => *gpu_memory_mib,
        #[cfg(target_os = "linux")]
        Command::ProbePipelineSeeds { gpu_memory_mib, .. } => *gpu_memory_mib,
        _ => None,
    };
    if let Some(mib) = gpu_memory_mib { vork_render::set_gpu_memory_budget(mib); }
    #[cfg(target_os = "linux")]
    if let Command::ProbePipelineSeeds { gpu, require_pair, prefer_archive, print_key, donor, fetch, .. } = command {
        if let Some(gpu) = gpu { vork_render::select_gpu(gpu); }
        if print_key {
            return match vork_render::Renderer::pipeline_cache_key()? {
                Some(key) => {
                    output!("{key}");
                    Ok(())
                }
                None => std::process::exit(NO_PACKAGED_PIPELINE_CACHE),
            };
        }
        if donor {
            if gpu.or_else(|| vork_render::selected_gpu().ok().flatten()) != Some(vork_render::GpuSelection::Cpu) {
                gpu_diagnostics::retry_with_egl()?;
                prefer_packaged_pipeline_cache(gpu, gpu_memory_mib, false, setup_restarted);
            }
            return if vork_render::Renderer::probe_donor_pipeline_cache()? {
                Ok(())
            } else {
                std::process::exit(NO_PACKAGED_PIPELINE_CACHE);
            };
        }
        let mut downloaded = None;
        let prepare = |key: &str, dir: &std::path::Path| {
            downloaded = setup_seed::prepare(key, dir);
        };
        use vork_render::PipelineSeedProbe;
        let probe = if require_pair { PipelineSeedProbe::ReleasePair }
            else if prefer_archive { PipelineSeedProbe::DriverCacheMode }
            else { PipelineSeedProbe::Available };
        return match vork_render::Renderer::probe_packaged_pipeline_seeds(probe, fetch.then_some(prepare))? {
            Some(admission) => {
                use vork_render::PipelineSeedAdmission::*;
                let reason = match admission {
                    GeneralDonor | QueuedPathDonor => "packaged donor",
                    LocalCoveringDonor => "local cache covering packaged donor",
                };
                output!("NVIDIA pipeline cache admitted: {reason}");
                if let Some(record) = setup_seed::admission_record(downloaded, admission) {
                    let _ = writeln!(std::io::stderr(), "vork-setup: {record}");
                }
                Ok(())
            }
            None => std::process::exit(NO_PACKAGED_PIPELINE_CACHE),
        };
    }
    #[cfg(target_os = "linux")]
    if supervise::worker() || matches!(command, Command::Setup { warmup_worker: true, .. }) {
        let gpu = match &command {
            Command::Setup { warmup_worker: true, gpu, .. } | Command::Session { gpu, .. } => Some(*gpu),
            Command::Render { gpu, out, .. } if out.iter().any(|destination| {
                let file = &destination.file;
                file.as_os_str().as_encoded_bytes().ends_with(b"/")
                    || !file.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
            }) => Some(*gpu),
            _ => None,
        };
        if let Some(gpu) = gpu
            && gpu.or_else(|| vork_render::selected_gpu().ok().flatten()) != Some(vork_render::GpuSelection::Cpu)
        {
            let setup = matches!(command, Command::Setup { .. });
            gpu_diagnostics::retry_with_egl()?;
            if !command.checks_tools_only() {
                prefer_packaged_pipeline_cache(gpu, gpu_memory_mib, setup, setup_restarted);
            }
        }
    }
    let notify = !matches!(command, Command::ContinueShaderSetup { .. } | Command::Skills(_) | Command::Ask(_) | Command::WriteScene { .. } | Command::ReleaseCacheInputs { .. } | Command::ReleaseLibraryInputs);
    let result = run_command(command, entry, start);
    if notify { update_notice::after_command(); }
    result
}
fn run_command(command: Command, entry: std::time::SystemTime, start: std::time::Instant) -> Result<()> {
    if let Command::Take { command: Take::Events { file, generation, solver } } = &command {
        let archive = vork_take::Reader::open(file, generation)?;
        for row in archive.events(solver)? {
            output!("{}", serde_json::to_string(&row?)?);
        }
        return Ok(());
    }
    if let Command::ContinueShaderSetup { cache, gpu } = &command {
        if let Some(index) = gpu { vork_render::select_gpu(*index); }
        return setup::continue_catalogue(cache);
    }
    if let Command::Take { command: Take::Export { file, output } } = &command {
        return vork_take::interchange::export(file, output);
    }
    if let Command::Take { command: Take::Publish { scene, output, ticks } } = &command {
        #[cfg(target_os = "linux")]
        prefer_packaged_pipeline_cache(None, None, false, false);
        vork_take::Writer::check_destination(output)?;
        let result = vork_render::Renderer::new()?.publish_take_with_ticks(scene, output, *ticks)?;
        crate::output::json(&result)?;
        return Ok(());
    }
    if let Command::Skills(args) = &command {
        return args.run();
    }
    if matches!(command, Command::Render { .. }) && !supervise::worker() {
        return supervise::render();
    }
    if matches!(command, Command::Render { diagnostics: true, .. }) {
        vork_slang::progress::line(format!(
            "cli_entry_unix_ns: {}; cli_parse_ms: {:.3}",
            entry.duration_since(std::time::UNIX_EPOCH)?.as_nanos(),
            start.elapsed().as_secs_f64() * 1000.
        ));
    }
    if let Command::Setup { gpu: Some(index), .. } | Command::Render { gpu: Some(index), .. } = &command {
        vork_render::select_gpu(*index);
    }
    if let Command::PrepareReleaseShaders { scenes } = &command {
        let settings = ["std/final", "std/path"].map(|name| vork_scene::Profile::load(name)?.resolve(&Default::default()));
        let [raster, path] = settings;
        return vork_render::Renderer::prepare_release_shaders(scenes, &[raster?, path?]);
    }
    if let Command::ReleaseCacheInputs { capture, portable, receipt, target } = &command {
        if *capture {
            output!("{}", vork_render::disk_cache::capture_release_capabilities()?);
            return Ok(());
        }
        if *portable {
            output!("{}", vork_render::disk_cache::portable_cache_inputs());
            return Ok(());
        }
        let (path, target) = receipt.as_deref().zip(target.as_deref())
            .context("native catalogue pending target capability receipt; submit for worker admission")?;
        output!("{}", vork_render::disk_cache::release_cache_inputs(path, target)?);
        return Ok(());
    }
    if let Command::ReleaseLibraryInputs = &command {
        use vork_scene::libraries::{LIBRARIES, ProgramImage};
        let source = std::env::var_os("VORK_RELEASE_LIBRARY_SOURCE").map(PathBuf::from);
        let inputs: std::collections::BTreeSet<_> = LIBRARIES.iter()
            .flat_map(|library| library.images)
            .filter_map(|data| match data.image {
                ProgramImage::File(path) => Some(path.to_owned()),
                ProgramImage::Embedded(_) => None,
            })
            .chain(vork_scene::libraries::std_json_inputs(source.as_deref())?)
            .collect();
        output!("{}", serde_json::to_string(&inputs)?);
        return Ok(());
    }
    if let Command::Setup { all, usd, skip_warmup, verbose, warmup_worker, gpu, path_stage, record_seed_coverage } = &command {
        // Supervise required checks even when warming is skipped.
        if !warmup_worker {
            if *usd && supervise::worker() {
                if !*all { return setup_usd::install(); }
                setup_usd::install_for_setup();
                return Ok(());
            }
            if *usd && !*all { return setup::install_usd(true); }
            setup::bounded(*all, *skip_warmup, *verbose, *gpu, path_stage)?;
            // GPU setup never waits on the optional USD reader. An explicit
            // --usd still fails the command; --all alone only warns.
            if *all { setup::install_usd(*usd)?; }
            return Ok(());
        }
        // Direct package workers require complete archives on every backend,
        // including Metal where there is no Vulkan coverage ledger.
        let direct = std::env::var_os(setup::DIRECT).is_some();
        let require_cache = direct || *record_seed_coverage;
        if supervise::worker() && !direct {
            setup::stage(setup::Stage::Converter)?;
            setup_vdb::install_for_setup()?;
        }
        if !skip_warmup {
            vork_render::disk_cache::observe_entry_write_failures(setup::report_cache_failure);
        }
        output!("vork {}", env!("VORK_VERSION"));
        output!("OS: {} ({})", std::env::consts::OS, std::env::consts::ARCH);
        setup::stage(setup::Stage::Ffmpeg)?;
        match std::process::Command::new("ffmpeg").arg("-version").output() {
            Ok(output) if output.status.success() => {
                if let Some(version) = String::from_utf8_lossy(&output.stdout).lines().next() {
                    output!("FFmpeg version: {version}");
                }
            }
            _ => output!("FFmpeg version: unavailable"),
        }
        // Cache admission may defer the rest of warmup. Validate the required
        // compiler first. Slang memoizes this live check for the tool report,
        // which publishes the same result to the device's admission ledger.
        setup::stage(setup::Stage::Tools)?;
        vork_slang::Compiler::discover().version()
            .context("setup tools failed: Slang")
            .context(vork_render::failure::FailureKind::Setup)?;
        let progress = progress::Monitor::start(vork_slang::progress::Phase::Setup("opening GPU and checking tools"));
        setup::stage(setup::Stage::Gpu)?;
        let _creation_events = supervise::events(std::env::var_os("VORK_SETUP_CREATION_EVENTS").is_some())?;
        #[cfg(any(target_os = "macos", windows))]
        let prepare_seed: Option<fn(&str, &std::path::Path)> = Some(|key, dir| { setup_seed::prepare(key, dir); });
        #[cfg(not(any(target_os = "macos", windows)))]
        let prepare_seed = None;
        let prepare_seed = if command.checks_tools_only() { None } else { prepare_seed };
        let mut producer = setup::Producer::default();
        let opened = vork_render::Renderer::new_for_setup(prepare_seed, &mut |path| {
            if !skip_warmup { producer.acquire(path)?; }
            Ok(())
        }, setup::activity);
        if let Err(error) = &opened && error.is::<setup::ProducerUnavailable>() && !require_cache {
            eprintln!("Warning: skipping shader setup: {error:#}. Missing pipelines will compile on demand.");
            if let Some(path) = std::env::var_os(supervise::JOURNAL) {
                std::fs::write(std::path::PathBuf::from(path).join("warmup-cache-incomplete"), b"")?;
            }
            return Ok(());
        }
        let renderer = opened.map_err(|error| {
            // Prefer concrete loader failures to the renderer's generic container hint.
            let error = match gpu_diagnostics::report() {
                Some(problems) => error.context(format!("GPU initialization failed. {problems}")),
                None => error,
            };
            let _ = writeln!(std::io::stderr(), "GPU: {error:#}");
            let _ = writeln!(std::io::stderr(), "See the platform-specific device diagnostic above for the features this adapter lacks. A container needs host graphics-driver libraries and device access; Docker does not provide a GPU on its own. On your own NVIDIA Linux machine, use the Docker runtime: docs/REMOTE-GPU.md. Scene authoring and `vork help` work without a GPU.");
            error.context(vork_render::failure::FailureKind::Device)
        })?;
        let device_s = start.elapsed().as_secs_f64();
        let tools_start = std::time::Instant::now();
        setup::stage(setup::Stage::Tools)?;
        if !skip_warmup {
            renderer.prepare_path_cache();
        }
        let gpu_denoiser = renderer.setup_report_verbose(&mut std::io::stdout().lock(), *verbose).map_err(|error| {
            if error.downcast_ref::<std::io::Error>().is_some() { output::context(error) }
            else { error.context(vork_render::failure::FailureKind::Setup) }
        })?;
        if let Some(path) = std::env::var_os(supervise::JOURNAL) {
            std::fs::write(std::path::PathBuf::from(path).join("gpu-denoiser"), gpu_denoiser.to_string())?;
        }
        let tools_s = tools_start.elapsed().as_secs_f64();
        if *skip_warmup {
            progress.finish();
            output!("Shader warmup skipped; rendering will compile pipelines on demand.");
            return Ok(());
        }
        setup::admit(&renderer)?;

        let warm_start = std::time::Instant::now();
        vork_slang::progress::phase(vork_slang::progress::Phase::Setup("warming shaders and driver pipelines"), 0);
        let warmup = if *record_seed_coverage {
            renderer.install_release_seed()
        } else if path_stage.is_empty() {
            if producer.waited && !*all && renderer.native_catalogue_cache().is_none() && cfg!(any(target_os = "linux", windows)) {
                progress.finish();
                return Ok(());
            }
            renderer.install_setup(if *all { vork_render::SetupTier::All } else { vork_render::SetupTier::Common })
        } else {
            renderer.warm_path_stages(path_stage)
        };
        if let Err(error) = warmup {
            if require_cache || !error.is::<vork_render::disk_cache::PersistenceFailure>() {
                return Err(error);
            }
            setup::report_cache_failure(&vork_render::disk_cache::cache_root(), &format!("{error:#}"));
        }
        progress.finish();
        output!("Setup phases: device {:.3} s; tools {:.3} s; shaders/cache {:.3} s", device_s, tools_s, warm_start.elapsed().as_secs_f64());
        if setup::warmup_cache_incomplete() {
            anyhow::ensure!(!require_cache, "setup worker could not persist the complete shader cache");
            if let Some(path) = std::env::var_os(supervise::JOURNAL) {
                std::fs::write(std::path::PathBuf::from(path).join("warmup-cache-incomplete"), b"")?;
            }
            output!("Shader setup finished with incomplete cache persistence in {:.3} s", start.elapsed().as_secs_f64());
        } else {
            output!("Shader setup completed in {:.3} s", start.elapsed().as_secs_f64());
        }
        return Ok(());
    }
    if let Command::Help { topic, field, all } = &command {
        return help::run(topic.as_deref(), field.as_deref(), *all);
    }
    if let Command::Init(args) = &command {
        return args.run();
    }
    if let Command::Sim { builder, argument, output, inline } = &command {
        let cwd = std::env::current_dir()?;
        let (mut request, argument_file) =
            std_command::evaluate_argument_with_path("sim", builder, argument, |input| {
                vork_std::sim::parse_request(builder, input)
            })
            .map_err(vork_render::failure::scene)?;
        let source_base = scene_writer::source_base(&cwd, argument_file.as_deref())
            .map_err(vork_render::failure::scene)?;
        if argument_file.is_none()
            && let Some(path) = output.as_deref()
        {
            scene_writer::check_piped_base_ambiguity(
                &mut request.scene,
                &cwd,
                path,
                "Stdin (-) and inline JSON resolve relative paths against the current directory. If this scene came from an earlier --output reply, pass a request file inside its folder, run from that folder, or chain stdout replies without --output until the final step; otherwise fix the missing path relative to the current directory.",
            )
            .map_err(vork_render::failure::scene)?;
        }
        let mut staged = vork_std::sim::evaluate_parsed(builder, request, &source_base)
            .map_err(vork_render::failure::scene)?;
        if *inline {
            let mut response = staged.into_inline();
            vork_render::validate_sim_builder(builder, &response, &source_base)
                .map_err(vork_render::failure::scene)?;
            scene_writer::relocate_to_cwd(
                response.get_mut("scene").expect("simulation builder reply"),
                &source_base,
                &cwd,
            )
            .map_err(vork_render::failure::scene)?;
            std_command::write_builder(response, output.as_deref(), true, true)?;
        } else {
            let mut packed_counts = std::collections::BTreeMap::new();
            let mut staged_words = std::collections::BTreeMap::new();
            for (name, buffer) in &mut staged.buffers {
                let row_bytes = buffer.row_bytes();
                let (count, words) = buffer
                    .pack_words()
                    .with_context(|| format!("buffer scene.buffers.{name}"))
                    .context(vork_render::failure::FailureKind::BufferValue)
                    .map_err(vork_render::failure::scene)?;
                let words = std::sync::Arc::new(words);
                // Free the wider f64/u64 builder rows immediately for buffers that
                // will be written to binary sidecars, keeping peak RAM minimal at 1M+.
                if row_bytes >= vork_limits::MIN_SCENE_BUFFER_SIDECAR_BYTES {
                    buffer.rows = None;
                }
                packed_counts.insert(name.clone(), (count, row_bytes, words.clone()));
                staged_words.insert(name.clone(), words);
            }
            vork_render::validate_sim_builder_staged(
                builder,
                &staged.response,
                &staged_words,
                &source_base,
            )
            .map_err(vork_render::failure::scene)?;
            drop(staged_words);
            let bytes = scene_writer::write_sim(
                staged,
                packed_counts,
                output.as_deref(),
                &source_base,
            )
            .map_err(vork_render::failure::scene)?;
            if let Some(bytes) = bytes {
                output!("{}", std::str::from_utf8(&bytes)?);
            }
        }
        return Ok(());
    }
    if let Command::WriteScene { argument, output, base_dir } = &command {
        let (mut scene, argument_file) =
            std_command::evaluate_argument_with_path("write-scene", "", argument, |input| {
                Ok(serde_json::from_str(input)?)
            })
            .map_err(vork_render::failure::scene)?;
        let base = if let Some(base_dir) = base_dir.as_deref() {
            std::path::absolute(base_dir)?
        } else {
            let cwd = std::env::current_dir()?;
            let source_base = scene_writer::source_base(&cwd, argument_file.as_deref())
                .map_err(vork_render::failure::scene)?;
            if argument_file.is_none() {
                scene_writer::check_piped_base_ambiguity(
                    &mut scene,
                    &cwd,
                    output,
                    "Stdin (-) and inline JSON resolve relative paths against the current directory unless --base-dir is set. Pass --base-dir <DIR> or a scene file path in that directory, or fix the missing path relative to the current directory.",
                )
                .map_err(vork_render::failure::scene)?;
            }
            source_base
        };
        scene_writer::write(scene, Some(output), &base, false)
            .map_err(vork_render::failure::scene)?;
        return Ok(());
    }
    #[cfg(feature = "internal-meshcheck")]
    if let Command::Meshcheck { fragment, geometry } = &command {
        output!("{}", serde_json::to_string(&vork_render::meshcheck::check_fragment(fragment, geometry.as_deref())?)?);
        return Ok(());
    }
    if let Command::Geo(args) = &command { return args.run(); }
    if let Command::Std(args) = &command {
        return args.run();
    }
    if let Command::Ask(args) = &command {
        return args.run();
    }
    if let Command::Session { gpu, .. } = command {
        return session::run(gpu);
    }
    if let Command::Check { scene, profile, shaders, set } = &command {
        let profile = vork_scene::Profile::load(profile.as_deref().unwrap_or(vork_scene::DEFAULT_PROFILE))
            .map_err(|error| error.context(vork_render::failure::FailureKind::Usage))?;
        let call = vork_scene::CallOverrides::resolve(set.iter().cloned())
            .map_err(|error| error.context(vork_render::failure::FailureKind::Usage))?;
        vork_render::Renderer::check_with_overrides(scene, &profile, *shaders, &call)?;
        output!("Scene checked successfully");
        return Ok(());
    }
    if let Command::Export { scene, out, root, at, frame_start, frame_end, allow_losses } = &command {
        let report = vork_render::export::Export {scene:scene.clone(),out:out.clone(),root:root.clone(),at:at.clone(),frame_start:*frame_start,frame_end:*frame_end,allow_losses:allow_losses.clone(),vork_version:env!("VORK_VERSION").to_owned()}.run()?;
        output!("Exported {} meshes to {}; report: {}", report["counts"]["meshes"], out.display(), out.with_extension("export.json").display());
        for issue in report["issues"].as_array().into_iter().flatten() {let _ = writeln!(std::io::stderr(), "WARNING {} at {}: {}; {}",issue["code"],issue["source"],issue["dropped"],issue["remediation"]);}
        return Ok(());
    }
    let progress = progress::Monitor::start(vork_slang::progress::Phase::Render("Render: loading scene"));
    let diagnostics = matches!(command, Command::Render { diagnostics: true, .. });
    // This command owns the process and its stderr: with --diagnostics every
    // shader compile and driver pipeline is queued there as it begins and ends.
    let _creation_events = supervise::events(diagnostics)?;
    let (rendered, out, report_file) = match command {
        Command::Render {
            scene: scene_path, outputs, out, exr_codec, png_depth, at, frame_start, frame_end,
            profile, set, no_audio, export_identity, no_write, gpu_only, diagnostics, report_file, ..
        } => {
            let outputs = render_channels(outputs, &out)?;
            let stop = interrupt::install()?;
            let rendered = Shot {
                stop: stop.map(|flag| flag as std::sync::Arc<dyn vork_render::shot::StopSignal>),
                scene: scene_path,
                outputs,
                out: out.clone(),
                resolution: None,
                settings: set.into_iter().collect(),
                at, frame_start, frame_end, no_audio, no_write, gpu_only, diagnostics, exr_codec, png_depth,
                export_identity,
                build_version: Some(env!("VORK_VERSION")),
                edit: None,
                ..Default::default()
            }.render_cli_with_profile(profile.as_deref().unwrap_or(vork_scene::DEFAULT_PROFILE))?;
            (rendered, out, report_file)
        }
        _ => unreachable!(),
    };
    if diagnostics {
        vork_slang::progress::line(format!(
            "cli_render_return_ms: {:.3}",
            start.elapsed().as_secs_f64() * 1000.
        ));
    }
    progress.finish();
    let report = &rendered.report;
    if let Some(path) = report_file {
        let mut file = std::fs::File::create_new(&path)
            .with_context(|| format!("create render invocation report {}", path.display()))?;
        serde_json::to_writer(&mut file, report)
            .with_context(|| format!("write render invocation report {}", path.display()))?;
    }
    output!(
        "Rendered {} frames in {:.3}s; outputs: {}",
        report["frames"],
        report["wall_ms"].as_f64().unwrap() / 1000.,
        out.iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    if let Some(sidecars) = report["sidecars"].as_array().filter(|paths| !paths.is_empty()) {
        output!("Sidecars: {}", sidecar_paths(sidecars));
    }
    let exposures = report["exposure"].as_array().map_or(&[][..], Vec::as_slice);
    for row in exposures {
        let line = exposure_line(&row["exposure"]);
        if exposures.len() == 1 { output!("{line}"); } else { output!("{}: {line}", row["output"].as_str().unwrap_or_default()); }
    }
    for warning in report["warnings"].as_array().into_iter().flatten() {
        if warning["code"].as_str().is_some_and(vork_render::warning_receipt_line) {
            if let Some(reason) = warning["dropped"].as_str() { output!("WARNING: {reason}"); }
        }
    }
    // These warnings already carry their complete guidance in one visible line.
    if let Some(summary) = vork_render::warning_summary_line(
        report["warnings"].as_array().map_or(&[][..], Vec::as_slice),
    ) {
        let _ = writeln!(std::io::stderr(), "\n{summary}");
    }
    if let Some(line) = interruption_line(report, &out.iter().map(|d|d.file.clone()).collect::<Vec<_>>()) { let _ = writeln!(std::io::stderr(), "{line}"); }
    // Shot::render has joined file writers, finished muxing and written reports.
    // Process exit reaps input decoders and finishes the pipeline-cache save
    // before reclaiming GPU resources without driver teardown.
    std::io::stdout().flush().map_err(output::error)?;
    let _ = std::io::stderr().flush();
    if report["interrupted"] != true && let Some(cache) = rendered.native_catalogue_cache() {
        if let Err(error) = setup::request_catalogue(cache) {
            eprintln!("Could not schedule background shader setup: {error:#}");
        }
    }
    rendered.exit_process()
}

fn parse_destination(value: &str) -> Result<vork_scene::v2::OutputDestination, String> {
    value.parse()
}

fn sidecar_paths(paths: &[serde_json::Value]) -> String {
    let paths = paths.iter().filter_map(serde_json::Value::as_str);
    // Windows joins can preserve forward slashes from the user-supplied parent.
    #[cfg(windows)]
    let paths = paths.map(|path| path.replace('/', "\\"));
    paths.collect::<Vec<_>>().join(", ")
}

fn interruption_line(report: &serde_json::Value, paths: &[PathBuf]) -> Option<String> {
    if report["interrupted"] != true { return None; }
    Some(if report["sidecars"].as_array().is_some_and(|paths| !paths.is_empty()) {
        format!("Interrupted: saved {} frame(s) to {}; output files closed cleanly. Exiting 130.", report["frames"], paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "))
    } else {
        format!("Interrupted after {} rendered frame(s); no output files were written. Exiting 130.", report["frames"])
    })
}

/// Parse values only after resolving their writable schema field.
fn setting(text: &str) -> Result<(String, serde_json::Value), String> {
    vork_scene::CallOverrides::parse(text).map_err(|error| error.to_string())
}

/// `exposure: 12% clipped, 3% near-black, mean 0.41`; a clip adds each worst frame. A picture no view made
/// (a canvas of authored display colours) has no clipped share and the line leaves it out.
fn exposure_line(e: &serde_json::Value) -> String {
    if e["coverage"].as_f64() == Some(0.) {
        return "exposure: undefined (no covered pixels)".into();
    }
    fn percent(share: f64) -> String {
        match share * 100. {
            0. => "0%".into(),
            100. => "100%".into(),
            p if p < 0.1 => "<0.1%".into(),
            p if p > 99.9 => ">99.9%".into(),
            p if p < 10. || p >= 99.5 => format!("{p:.1}%"),
            p => format!("{p:.0}%"),
        }
    }
    let share = |key: &str| e[key].as_f64().unwrap_or(0.);
    let clip = e["frames"].as_u64().unwrap_or(1) > 1;
    let part = |key: &str, label: &str| {
        let worst = &e[format!("worst_{key}")];
        let mut text = format!("{} {label}", percent(share(key)));
        if clip {
            text += &format!(" (worst {} at frame {})", percent(worst["share"].as_f64().unwrap_or(0.)), worst["frame"]);
        }
        text
    };
    let covered = if e["coverage"].as_f64().is_some_and(|a| a < 1.) { " of covered pixels" } else { "" };
    let clipped = if e["clipped"].is_null() { String::new() } else { part("clipped", "clipped") + ", " };
    let mean = share("mean");
    let mean = if mean > 0. && mean < 0.01 { "<0.01".into() } else { format!("{mean:.2}") };
    format!("exposure: {clipped}{}, mean {mean}{covered}", part("near_black", "near-black"))
}

fn help_text(document: &str) -> String {
    let example_markers = std::env::var_os("VORK_HELP_EXAMPLE_MARKERS").is_some_and(|value| value == "1");
    let mut visible = true;
    document
        .lines()
        .filter(|line| {
            if let Some(member) = line.strip_prefix("<!-- member ").and_then(|s| s.strip_suffix(" -->")) {
                visible = vork_scene::v2::experimental::visible(member);
                return false;
            }
            if *line == "<!-- /member -->" {
                visible = true;
                return false;
            }
            visible
        })
        .filter(|line| {
            !line.starts_with("<!--")
                || (example_markers
                    && ["<!-- help-example ", "<!-- /help-example -->", "<!-- help-reference -->",
                        "<!-- /help-reference -->"].iter().any(|marker| line.starts_with(marker)))
        })
        .map(|line| format!("{line}\n"))
        .collect()
}
fn root_help(all: bool) -> String {
    let text = include_str!("../../../docs/help/index.md");
    let summary = text.split_once("<!-- all -->").map_or(text, |(summary, _)| summary);
    let document = if all { text } else { summary };
    if let Some((api, _)) = help::full_reference()
        && let Some((before, rest)) = document.split_once("<!-- generated-api:start -->")
        && let Some((_, after)) = rest.split_once("<!-- generated-api:end -->")
    {
        return help_text(&format!("{before}{api}{after}"));
    }
    help_text(document)
}
fn topic_for_line(line: &str) -> Option<&'static str> {
    // Tagged camera/light fields live directly on the node. Their discriminator,
    // rather than a fictitious object prefix, owns the focused help topic.
    let name = line.split_once(':').map_or(line, |(name, _)| name);
    if name.ends_with(" (camera)") || line.starts_with("node [type=\"camera\"]:") {
        return Some("cameras");
    }
    if name.ends_with(" (light)") || line.starts_with("node [type=\"light\"]:") {
        return Some("lights");
    }
    if name.strip_prefix(help::TERRAIN_TOPIC).is_some_and(|path| path.starts_with('.')) {
        return Some(help::TERRAIN_TOPIC);
    }
    if let Some((library, _)) = name.split_once('/') {
        if let Some(library) = vork_scene::libraries::library(library) { return Some(library.name); }
    }
    let area = line.split(['.', ':', ' ']).next()?;
    Some(match area {
        "scene" | "names" | "paths" | "structure" | "coordinates" => "contract",
        "node" | "composition" | "run" => "nodes",
        "paint" => "paint",
        "camera" | "asset" => "cameras",
        "light" | "lights" => "lights",
        "material" | "normal" => "materials",
        "geometry" => "geometry",
        "buffer" => "buffers",
        "image" => "images",
        "program" | "simulation" => "programs",
        "animation" => "animation",
        "settings" | "profile" => "profiles",
        "render" | "colour" => "render",
        "output" => "outputs",
        "compositor" => "compositor",
        _ => return None,
    })
}
#[cfg(test)]
mod help_tests {
    use super::*;

    #[test]
    fn meshcheck_requires_internal_feature() {
        let parsed = Args::try_parse_from(["vork", "meshcheck", "fragment.json"]);
        #[cfg(feature = "internal-meshcheck")]
        assert!(matches!(parsed.unwrap().command, Command::Meshcheck { .. }));
        #[cfg(not(feature = "internal-meshcheck"))]
        assert_eq!(parsed.err().unwrap().kind(), clap::error::ErrorKind::InvalidSubcommand);
    }

    #[test]
    fn command_help_hides_document_markers() {
        use clap::CommandFactory;

        fn check(command: &clap::Command) {
            let help = command.clone().render_long_help().to_string();
            assert!(!help.contains("<!--"), "raw help marker in {}", command.get_name());
            for subcommand in command.get_subcommands() {
                check(subcommand);
            }
        }

        if std::env::var_os("VORK_HELP_EXAMPLE_MARKERS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            check(&Args::command());
        }
    }

    #[test]
    fn release_seed_warmup_is_a_worker_only_selector() {
        let args = ["vork", "setup", "--warmup-worker", "--record-seed-coverage"];
        assert!(Args::try_parse_from(["vork", "setup", "--record-seed-coverage"]).is_err());
        assert!(matches!(Args::try_parse_from(args).unwrap().command,
            Command::Setup { record_seed_coverage: true, .. }));
        for conflicting in [&["--all"][..], &["--skip-warmup"], &["--path-stage", "55"]] {
            assert!(Args::try_parse_from(args.into_iter().chain(conflicting.iter().copied())).is_err());
        }
    }

    #[test]
    fn destination_json_uses_fallible_parser_not_path_conversion() {
        let descriptor=r#"{"file":"hdr.png","display":"Rec.2100-PQ"}"#;
        let Command::Render {out,..}=Args::try_parse_from(["vork","render","s.json","--out",descriptor,"--out","sdr.png"]).unwrap().command else {panic!()};
        assert_eq!(out[0].file,PathBuf::from("hdr.png"));
        assert_eq!(out[0].display_target(),vork_scene::v2::OutputDisplay::Rec2100Pq);
        assert_eq!(out[1].display_target(),vork_scene::v2::OutputDisplay::Srgb);
        assert!(Args::try_parse_from(["vork","render","s.json","--out",r#"{"file":"x.png","display":"PQ"}"#]).is_err());
    }
    #[test]
    fn benchmark_flags_require_diagnostics() {
        for flag in ["--no-write", "--gpu-only"] {
            let args = ["vork", "render", "scene.json", "--out", "still", flag];
            let error = Args::try_parse_from(args).err().expect("diagnostics is required");
            assert_eq!(error.kind(), clap::error::ErrorKind::MissingRequiredArgument);
            assert!(Args::try_parse_from(args.into_iter().chain(["--diagnostics"])).is_ok());
        }
    }

    #[test]
    fn channels_default_to_color_and_preserve_explicit_selections() {
        for (flags, expected) in [
            (vec![], vec![Output::Color]),
            (vec!["--channels", "all"], vec![]),
            (vec!["--channels", "color,aov:heat"], vec![Output::Color, Output::Aov("heat".into())]),
        ] {
            let mut args = vec!["vork", "render", "scene.json", "--out", "still"];
            args.extend(flags);
            let Command::Render { outputs, out, .. } = Args::try_parse_from(args).unwrap().command else { panic!() };
            assert_eq!(render_channels(outputs, &out).unwrap(), expected);
        }
    }

    #[test]
    fn wav_has_no_picture_channel_default() {
        for flags in [vec![], vec!["--channels", "color"], vec!["--channels", "all"]] {
            let mut args = vec!["vork", "render", "scene.json", "--out", "sound.wav"];
            args.extend(&flags);
            let Command::Render { outputs, out, .. } = Args::try_parse_from(args).unwrap().command else { panic!() };
            let channels = render_channels(outputs, &out);
            if flags.is_empty() { assert_eq!(channels.unwrap(), vec![]); }
            else { assert!(channels.is_err()); }
        }
        assert_eq!(render_channels(vec![], &["frames.wav/".into()]).unwrap(), vec![Output::Color]);
    }

    #[test]
    fn setup_and_render_take_a_gpu_index() {
        for args in [vec!["vork", "setup", "--gpu", "cpu"], vec!["vork", "render", "s.json", "--out", "a.png", "--gpu", "cpu"]] {
            let command = Args::try_parse_from(args).unwrap().command;
            assert!(matches!(command, Command::Setup { gpu: Some(vork_render::GpuSelection::Cpu), .. } | Command::Render { gpu: Some(vork_render::GpuSelection::Cpu), .. }));
        }
        let Command::Render { gpu, .. } = Args::try_parse_from(["vork", "render", "s.json", "--out", "a.mp4", "--gpu", "1"]).unwrap().command else { panic!() };
        assert_eq!(gpu, Some(vork_render::GpuSelection::Hardware(1)));
        let Command::Setup { gpu, .. } = Args::try_parse_from(["vork", "setup", "--gpu", "3"]).unwrap().command else { panic!() };
        assert_eq!(gpu, Some(vork_render::GpuSelection::Hardware(3)));
        assert!(Args::try_parse_from(["vork", "setup", "--gpu", "-1"]).is_err());
        #[cfg(target_os = "linux")]
        {
            let Command::ProbePipelineSeeds { print_key, .. } = Args::try_parse_from(["vork", "probe-pipeline-seeds", "--print-key"]).unwrap().command else { panic!() };
            assert!(print_key);
            assert!(Args::try_parse_from(["vork", "probe-pipeline-seeds", "--print-key", "--prefer-archive"]).is_err());
            let Command::ProbePipelineSeeds { donor, .. } = Args::try_parse_from(["vork", "probe-pipeline-seeds", "--donor"]).unwrap().command else { panic!() };
            assert!(donor);
            for conflicting in ["--print-key", "--prefer-archive", "--fetch", "--require-pair"] {
                assert!(Args::try_parse_from(["vork", "probe-pipeline-seeds", "--donor", conflicting]).is_err());
            }
        }
    }

    #[test]
    fn export_animation_range_is_separate_from_snapshot_time() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["vork", "export", "scene.json", "--out", "walk.glb"];
            args.extend_from_slice(flags); Args::try_parse_from(args)
        };
        let Command::Export { frame_start, frame_end, .. } = parse(&["--frame-start", "12", "--frame-end", "48"]).unwrap().command else { panic!() };
        assert_eq!((frame_start, frame_end), (Some(12), Some(48)));
        for flags in [["--at", "1/24", "--frame-start", "0"], ["--at", "0", "--frame-end", "24"]] {
            assert!(parse(&flags).is_err());
        }
    }
    #[test]
    fn profiles_and_explicit_settings_parse() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["vork", "render", "scene.json", "--out", "still"];
            args.extend_from_slice(flags);
            Args::try_parse_from(args)
        };
        let Command::Render { profile, set, .. } = parse(&["--profile", "std/draft", "--set", "seed=7", "--set", "samples=8", "--set", "denoise=true"]).unwrap().command
        else { panic!() };
        assert_eq!(profile.as_deref(), Some("std/draft"));
        assert_eq!(set, [("seed".to_string(), serde_json::json!(7)), ("samples".to_string(), serde_json::json!(8)), ("denoise".to_string(), serde_json::json!(true))]);
        let Command::Render { set: seq_set, .. } = parse(&["--set", "denoise=sequence"]).unwrap().command else { panic!() };
        assert_eq!(seq_set, [("denoise".to_string(), serde_json::json!("sequence"))]);
        assert!(parse(&["--set", "samples"]).err().unwrap().to_string().contains("expected KEY=VALUE"));
        for value in ["0", "-1", "4097", "1.5", "null", "true"] {
            let error = parse(&["--set", &format!("samples={value}")]).err().unwrap().to_string();
            assert!(error.contains("samples"), "{error}");
        }
    }
    #[test]
    fn unknown_render_setting_names_supported_overrides_and_profiles() {
        let error = Args::try_parse_from([
            "vork", "render", "scene.json", "--out", "still", "--set", "sampls=8",
        ]).err().unwrap().to_string();
        assert!(error.contains("sampls") && error.contains("allowed fields: resolution, fps, seed, samples, denoise, camera"), "{error}");
        for profile in ["std/previs", "std/final", "std/path"] {
            assert!(error.contains(profile), "{error}");
        }
    }
    #[test]
    fn frame_range_is_blender_start_end_and_excludes_at() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["vork", "render", "scene.json", "--out", "frames/"];
            args.extend_from_slice(flags);
            Args::try_parse_from(args)
        };
        let Command::Render { frame_start, frame_end, .. } = parse(&["--frame-start", "3", "--frame-end", "7"]).unwrap().command
        else { panic!() };
        assert_eq!((frame_start, frame_end), (Some(3), Some(7)));
        assert!(parse(&["--set", "frame_start=3"]).is_err());
        assert!(parse(&["--set", "frame_end=7"]).is_err());
        assert!(parse(&["--at", "1", "--frame-start", "3"]).is_err());
        assert!(parse(&["--at", "1", "--frame-end", "3"]).is_err());
        assert!(parse(&["--frame-start", "-1"]).is_err());
    }
    #[test]
    fn root_lists_the_help_surface() {
        use clap::CommandFactory;
        let root = root_help(false);
        assert_eq!(
            Args::command().render_long_help().to_string().trim(),
            root.trim()
        );
        let full = root_help(true);
        let root_lines = full
            .lines()
            .filter(|line| !line.is_empty())
            .collect::<std::collections::BTreeSet<_>>();
        for document in [
            help::REFERENCE,
            include_str!("../../../docs/help/outputs.md"),
            include_str!("../../../docs/help/errors.md"),
            include_str!("../../../docs/help/camera-json.md"),
            include_str!("../../vork-std/src/help.txt"),
        ] {
            for line in help_text(document).lines().filter(|line| !line.is_empty()) {
                assert!(
                    !root_lines.contains(line),
                    "duplicate root/topic line: {line}"
                );
            }
        }
        for library in vork_scene::libraries::LIBRARIES {
            assert_eq!(constants::HELP_TOPICS.contains(&library.name), library.listed, "library {}", library.name);
        }
        assert!(include_str!("../../../docs/help/programs.md").contains("vork help blender --all"));
        for topic in constants::HELP_TOPICS {
            assert!(
                root.split(|c: char| !(c.is_alphanumeric() || c == '-'))
                    .any(|token| token == *topic),
                "unlisted topic {topic}"
            );
        }
    }
    #[test]
    fn camera_json_topic_covers_emitted_fields() {
        let mut camera = vork_render::CameraRecord::default();
        camera.k = Some([[0.; 3]; 3]);
        camera.dist = Some([0.;5]);
        camera.orthographic = Some(vork_render::Orthographic { height: 1., width: Some(2.) });
        let object = serde_json::to_value(camera).unwrap();
        let documented = include_str!("../../../docs/help/camera-json.md")
            .lines()
            .filter_map(|line| line.split_once(": ").map(|(name, _)| name))
            .filter(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.'))
            .collect::<std::collections::BTreeSet<_>>();
        let emitted = object
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .chain(["frames", "frame_start", "version", "fps"])
            .collect::<std::collections::BTreeSet<_>>();
        let roots = documented
            .into_iter()
            .filter(|name| !name.contains('.'))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(emitted, roots);
    }
    #[test]
    fn flat_tagged_fields_retain_their_focused_topics() {
        assert_eq!(topic_for_line("node.material (camera): material-name"), Some("cameras"));
        assert_eq!(topic_for_line("node.energy (light): number"), Some("lights"));
        assert_eq!(topic_for_line("node.geometry (mesh): geometry-name"), Some("nodes"));
        assert_eq!(topic_for_line("node [type=\"camera\"]: flat sibling fields"), Some("cameras"));
    }

    #[test]
    fn every_reference_line_has_a_focused_topic() {
        for line in help::REFERENCE
            .lines()
            .filter(|line| line.contains(": "))
        {
            let topic =
                topic_for_line(line).unwrap_or_else(|| panic!("unassigned help line: {line}"));
            assert!(
                constants::HELP_TOPICS.contains(&topic) || topic == help::TERRAIN_TOPIC,
                "{line}"
            );
        }
    }
}

#[cfg(test)]
mod exposure_tests {
    use super::*;
    #[test]
    fn coverage_labels_and_empty_exposure() {
        let mut e = serde_json::json!({"coverage": 1., "clipped": 0., "near_black": 0., "mean": 0.5});
        assert_eq!(exposure_line(&e), "exposure: 0% clipped, 0% near-black, mean 0.50");
        e["coverage"] = serde_json::json!(0.1);
        assert_eq!(exposure_line(&e), "exposure: 0% clipped, 0% near-black, mean 0.50 of covered pixels");
        e["clipped"] = serde_json::Value::Null;
        assert_eq!(exposure_line(&e), "exposure: 0% near-black, mean 0.50 of covered pixels");
        e["coverage"] = serde_json::json!(0.);
        assert_eq!(exposure_line(&e), "exposure: undefined (no covered pixels)");
    }

    #[test]
    fn sparse_white_text_is_distinct_from_a_black_frame() {
        // Exposure receipts from small white text on an opaque black canvas.
        let mut e = serde_json::json!({"coverage": 1., "clipped": null,
            "near_black": 0.9962323506673177, "mean": 0.0029322605507046567});
        assert_eq!(exposure_line(&e), "exposure: 99.6% near-black, mean <0.01");
        e["near_black"] = serde_json::json!(0.9994430541992188);
        e["mean"] = serde_json::json!(0.00035903033088235297);
        assert_eq!(exposure_line(&e), "exposure: >99.9% near-black, mean <0.01");
        e["near_black"] = serde_json::json!(1.);
        e["mean"] = serde_json::json!(0.);
        assert_eq!(exposure_line(&e), "exposure: 100% near-black, mean 0.00");
    }
}

#[cfg(test)]
mod interruption_tests {
    use super::*;
    #[test]
    fn sidecars_use_native_display_separators() {
        let paths = [
            serde_json::json!(r"C:/relqual/with space\still.png.meta.json"),
            serde_json::json!(r"\\server\share/out\000000-000047.timings.json"),
        ];
        #[cfg(windows)]
        let expected = r"C:\relqual\with space\still.png.meta.json, \\server\share\out\000000-000047.timings.json";
        #[cfg(not(windows))]
        let expected = r"C:/relqual/with space\still.png.meta.json, \\server\share/out\000000-000047.timings.json";
        assert_eq!(sidecar_paths(&paths), expected);
    }

    #[test]
    fn interruption_reports_saved_files_without_claiming_no_write_outputs() {
        let paths = [PathBuf::from("my shot/frames")];
        let mut report = serde_json::json!({"interrupted":true,"frames":3,"sidecars":[]});
        let text = interruption_line(&report, &paths).unwrap();
        assert!(text.contains("no output files were written"));
        assert!(!text.contains("saved"));
        report["sidecars"] = serde_json::json!(["my shot/frames/meta.json"]);
        assert!(interruption_line(&report, &paths).unwrap().contains("saved 3 frame(s) to my shot/frames"));
        report["interrupted"] = false.into();
        assert!(interruption_line(&report, &paths).is_none());
    }
}
