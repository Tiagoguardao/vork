//! Unstable, internal: all Rust APIs in this crate are free to change.
//!
//! One ordered encoder per output. Input textures must be submitted on the supplied queue,
//! single-sampled RGBA8/BGRA8, with COPY_SRC usage. Indices begin at zero.
// Windows has only the portable pipe sink.
#![cfg_attr(
    not(any(target_os = "linux", target_os = "macos")),
    allow(irrefutable_let_patterns)
)]
use std::io::Write as _;
mod constants;
mod ffmpeg;
mod rate;
mod yuv;
pub use rate::validate_video_rate;
pub use ffmpeg::{probe_video_clock_capabilities, validate_video_clock, validate_video_clock_capabilities};
pub mod gpu_memory;
mod pipe;
pub use vork_time::Time;
use anyhow::{Context, Result, ensure};
use constants::*;
use vork_limits::encode::{MAX_GOP_FRAMES, MAX_SOFTWARE_CRF};
use std::{
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

/// A frame beyond a working device's limits (not a setup failure).
#[derive(Debug)]
pub struct DeviceLimit(pub String);
impl std::fmt::Display for DeviceLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for DeviceLimit {}

fn is_prores(path: &Path) -> bool {
    path.extension().is_some_and(|s| s.eq_ignore_ascii_case("mov"))
}

/// Check external video dependencies before device startup or scene installation.
/// Native macOS video does not need FFmpeg. PNG/EXR callers need no check.
/// Returns the dependency report for the persistent timing-capability identity.
pub fn validate_video_output(path: &Path) -> Result<Vec<u8>> {
    if cfg!(target_os = "macos") { return Ok(Vec::new()); }
    let mov = is_prores(&path);
    if mov { return require_ffmpeg_encoder("prores_ks"); }
    // Linux native NVENC still requires FFmpeg as a muxer. Windows needs a
    // usable software fallback even if its FFmpeg advertises NVENC.
    if cfg!(target_os = "windows") { return require_ffmpeg_encoder("libx264"); }
    let output = vork_inputs::tool_output("ffmpeg", &["-version"])
        .with_context(|| format!("video output needs ffmpeg on PATH: {FFMPEG_REQUIREMENT}"))?;
    ensure!(output.status.success(), "ffmpeg on PATH is unusable: {FFMPEG_REQUIREMENT}");
    let mut identity = output.stdout;
    identity.extend_from_slice(&output.stderr);
    Ok(identity)
}

/// The colour primaries of the display-encoded frames an encoder is given, which its stream names. Every
/// backend converts with the BT.709 matrix to limited range and tags the BT.709 transfer, as for sRGB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Primaries {
    /// sRGB pictures: BT.709 primaries.
    #[default]
    Bt709,
    /// Display P3 pictures: P3 primaries at D65 (SMPTE EG 432-1).
    DisplayP3,
}
impl Primaries {
    /// The ITU-T H.273 ColourPrimaries code, as H.264 VUI carries it.
    pub fn h273(self) -> u32 {
        match self { Self::Bt709 => 1, Self::DisplayP3 => 12 }
    }
    /// FFmpeg's name for the primaries.
    pub fn ffmpeg(self) -> &'static str {
        match self { Self::Bt709 => "bt709", Self::DisplayP3 => "smpte432" }
    }
}
/// H.264 output policy, translated by each backend without changing defaults.
#[derive(Clone, Copy, Debug)]
pub struct EncodeSettings {
    /// The primaries of the frames' display; the stream is tagged with them.
    pub primaries: Primaries,
    /// Emit encoder stage timings when CLI diagnostics are enabled.
    pub diagnostics: bool,
    /// Hardware bitrate target in bits per second (NVENC/VideoToolbox).
    pub hardware_bitrate: u32,
    /// Maximum keyframe spacing in seconds, shared by hardware and software.
    pub gop_seconds: u32,
    /// Software libx264 quality: 0 (lossless) through 51 (lowest quality).
    pub software_crf: u8,
}
impl Default for EncodeSettings {
    fn default() -> Self {
        Self {
            primaries: Primaries::default(),
            diagnostics: false,
            hardware_bitrate: HARDWARE_BITRATE,
            gop_seconds: GOP_SECONDS,
            software_crf: SOFTWARE_CRF,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Backend {
    Auto,
    Readback,
    HardwareReadback,
}
/// Handles belong to one device. Auto uses native Metal on macOS, Vulkan/CUDA NVENC on NVIDIA
/// Linux adapters, ffmpeg NVENC after readback on Windows, and portable readback (libx264 at
/// its quality target) on other Linux adapters and when hardware encoding is unavailable.
pub struct DeviceInfo {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub backend: Backend,
}
fn staged_video_name(prores: bool) -> &'static str {
    if prores { "video.mov" } else { "video.mp4" }
}
pub struct Encoder {
    health: gpu_memory::DeviceHealth,
    gpu: DeviceInfo,
    width: u32,
    height: u32,
    path: PathBuf,
    next: u64,
    sink: Sink,
    backend_name: String,
    closed: bool,
    staging: Option<tempfile::TempDir>,
    #[cfg(target_os = "linux")]
    diagnostics: bool,
}
/// Sink resources owned by one graph ring entry, never by the encoder queue.
/// Install once, record its copy after rendering, then push and release in order.
pub struct Surface {
    pub texture: Option<wgpu::Texture>,
    readback: Option<wgpu::Buffer>,
    conversion: Option<std::sync::Arc<yuv::Conversion>>,
    pixels: Vec<u8>,
    returned: std::sync::mpsc::Sender<std::result::Result<Vec<u8>, String>>,
    completed: std::sync::Mutex<std::sync::mpsc::Receiver<std::result::Result<Vec<u8>, String>>>,
    in_flight: bool,
    pipe_wait_ms: f64,
    submitted: Option<u64>,
    #[cfg(target_os = "linux")]
    nvidia: Option<nvidia::Surface>,
}
impl Surface {
    /// Host wall time reclaiming the previous pipe payload in the last push.
    pub fn pipe_wait_ms(&self) -> f64 {
        self.pipe_wait_ms
    }

    /// Record the portable sink's conversion and copy in the frame's command buffer.
    pub fn record_copy(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Texture) {
        if let Some(buffer) = &self.readback {
            if let Some(conversion) = &self.conversion {
                conversion.record(encoder, source, buffer);
                return;
            }
            let stride = (source.width() * 4).div_ceil(COPY_ROW_ALIGNMENT as u32)
                * COPY_ROW_ALIGNMENT as u32;
            encoder.copy_texture_to_buffer(
                source.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: None,
                    },
                },
                source.size(),
            );
        }
    }
}
enum Sink {
    #[cfg(target_os = "linux")]
    Nvidia(nvidia::Session),
    Pipe {
        conversion: Option<std::sync::Arc<yuv::Conversion>>,
        child: Child,
        input: Option<pipe::Writer>,
        stderr: Option<pipe::Diagnostics>,
    },
    #[cfg(target_os = "macos")]
    Metal(native::Session),
}
/// Device-independent output preparation can overlap GPU device creation.
/// Linux native initialization waits for the rendering device.
/// Dropping an unfinished preparation cancels and reclaims its native session.
pub struct PreparedEncoder {
    backend: Backend,
    width: u32,
    height: u32,
    fps: Time,
    settings: EncodeSettings,
    path: PathBuf,
    gop_frames: u32,
    fallback_codec: std::sync::OnceLock<&'static str>,
    #[cfg(target_os = "macos")]
    metal: Option<native::Session>,
    #[cfg(target_os = "linux")]
    nvidia: std::sync::OnceLock<Option<nvidia::Prepared>>,
}
impl PreparedEncoder {
    #[cfg(target_os = "linux")]
    fn prepare_nvidia(&self, device: &wgpu::Device, health: &gpu_memory::DeviceHealth) -> Result<bool> {
        health.check()?;
        let available = matches!(self.backend, Backend::Auto)
            && !is_prores(&self.path)
            && nvidia::is_adapter(device)
            && self.nvidia.get_or_init(|| {
                // NVIDIA's Vulkan ICD can enter CUDA during vkCreateDevice.
                // Wait for the rendering device before calling cuInit ourselves.
                match nvidia::Prepared::new(&health.session) {
                    Ok(prepared) => Some(prepared),
                    Err(error) => {
                        if !health.session.is_lost() { let _ = writeln!(std::io::stderr(), "GPU NVENC unavailable; using readback: {error:#}"); }
                        None
                    }
                }
            }).is_some();
        health.check()?;
        Ok(available)
    }

    /// Validate the selected FFmpeg codec and clock before replacing existing output.
    /// Native sessions do not need a readback codec unless attachment fails.
    /// Supply the rendering device for Linux hardware selection; software-only
    /// preparation and native macOS preparation need no device.
    pub fn validate_fallback(&self, frames: u64, device: Option<&wgpu::Device>) -> Result<()> {
        self.validate_fallback_with_health(frames, device, &Default::default())
    }

    pub fn validate_fallback_with_health(&self, frames: u64, device: Option<&wgpu::Device>, health: &gpu_memory::DeviceHealth) -> Result<()> {
        health.check()?;
        if let Some(device) = device { validate_device(device, self.width, self.height)?; }
        #[cfg(target_os = "macos")]
        if self.metal.is_some() { return Ok(()); }
        #[cfg(target_os = "linux")]
        if let Some(device) = device && self.prepare_nvidia(device, health)? {
            ffmpeg::validate_mux_rate(self.fps)?;
            return ffmpeg::validate_fallback_clock(self.fps, frames, &self.path);
        }
        if self.fallback_codec.get().is_none() {
            let codec = readback_codec(self.backend, self.width, self.height, &self.path, device, health)?;
            let _ = self.fallback_codec.set(codec);
        }
        ffmpeg::validate_fallback_clock(self.fps, frames, &self.path)
    }
    /// Attach the prepared output to the device used for rendering its frames.
    /// `frames` is the selected clip length, used to preflight FFmpeg movie timing.
    pub fn open(
        self,
        device: wgpu::Device,
        queue: wgpu::Queue,
        frames: u64,
        ring_depth: usize,
    ) -> Result<Encoder> {
        self.open_with_health(Default::default(), device, queue, frames, ring_depth)
    }

    pub fn open_with_health(self, health: gpu_memory::DeviceHealth, device: wgpu::Device,
        queue: wgpu::Queue, frames: u64, ring_depth: usize) -> Result<Encoder> {
        health.check()?;
        ensure!(
            ring_depth > 0 && ring_depth <= u32::MAX as usize,
            "invalid ring depth"
        );
        validate_device(&device, self.width, self.height)?;
        let prores = is_prores(&self.path);
        ensure!(
            !(prores && matches!(self.backend, Backend::HardwareReadback)),
            "HardwareReadback is not supported for MOV; use Auto for native Mac ProRes or Readback for software ProRes"
        );
        #[cfg(target_os = "linux")]
        let use_nvidia = self.prepare_nvidia(&device, &health)?;
        let Self {
            backend,
            width,
            height,
            fps,
            settings,
            path,
            gop_frames,
            fallback_codec,
            #[cfg(target_os = "macos")]
            metal,
            #[cfg(target_os = "linux")]
            nvidia,
        } = self;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let staging = tempfile::Builder::new().prefix(".vork-video-").tempdir_in(parent)
            .with_context(|| format!("prepare video output {}", path.display()))?;
        let staged_output = staging.path().join(staged_video_name(prores));
        let gpu = DeviceInfo {
            device,
            queue,
            backend,
        };
        #[cfg(target_os = "linux")]
        if let Some(prepared) = nvidia.into_inner().flatten().filter(|_| use_nvidia) {
            match nvidia::Session::open(
                &gpu,
                health.clone(),
                prepared,
                width,
                height,
                fps,
                frames,
                settings.hardware_bitrate,
                gop_frames,
                settings.primaries.h273(),
                &staged_output,
                ring_depth,
            ) {
                Ok(session) => {
                    let _ = writeln!(std::io::stderr(), "Video encoder: native NVENC (GPU); FFmpeg muxing");
                    return Ok(Encoder {
                        health,
                        gpu,
                        width,
                        height,
                        path,
                        next: 0,
                        sink: Sink::Nvidia(session),
                        backend_name: "native-nvenc".into(),
                        closed: false,
                        staging: Some(staging),
                        #[cfg(target_os = "linux")]
                        diagnostics: settings.diagnostics,
                    });
                }
                Err(error) => {
                    health.observe_error(&error);
                    health.check()?;
                    if error.is::<wgpu::PollError>() { return Err(error); }
                    let _ = writeln!(std::io::stderr(), "GPU NVENC unavailable; using readback: {error:#}");
                }
            }
        }
        #[cfg(target_os = "macos")]
        if let Some(mut session) = metal {
            session.monitor(health.session.clone());
            match session.attach(&staged_output) {
                Ok(()) => {
                    return Ok(Encoder {
                        health,
                        gpu,
                        width,
                        height,
                        path,
                        next: 0,
                        sink: Sink::Metal(session),
                        backend_name: "native-videotoolbox".into(),
                        closed: false,
                        staging: Some(staging),
                        #[cfg(target_os = "linux")]
                        diagnostics: settings.diagnostics,
                    });
                }
                Err(error) => {
                    health.observe_error(&error);
                    health.check()?;
                    { let _ = writeln!(std::io::stderr(), "VideoToolbox output unavailable; using software encoding: {error:#}"); }
                }
            }
        }
        health.check()?;
        rate::validate_ffmpeg_rate(fps, &path)?;
        let codec = match fallback_codec.into_inner() {
            Some(codec) => codec,
            None => readback_codec(gpu.backend, width, height, &path, Some(&gpu.device), &health)?,
        };
        let conversion = if codec == "libx264" {
            yuv::Conversion::new(&gpu.device, width, height).map(std::sync::Arc::new)
        } else {
            None
        };
        let format = if conversion.is_some() { ffmpeg::Input::Yuv420p } else { ffmpeg::Input::Rgba };
        let _ = writeln!(std::io::stderr(), "Video encoder: FFmpeg {codec} ({} readback)", format.pixel_format());
        let mut child = ffmpeg::readback_command(width, height, fps, frames, settings, codec, format, gop_frames, &staged_output)?
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("start ffmpeg from PATH: {FFMPEG_REQUIREMENT}"))?;
        let input = match pipe::Writer::new(child.stdin.take().context("missing ffmpeg stdin")?) {
            Ok(writer) => Some(writer),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("start encoder pipe writer");
            }
        };
        let stderr =
            match pipe::Diagnostics::new(child.stderr.take().context("missing ffmpeg stderr")?) {
                Ok(stderr) => Some(stderr),
                Err(error) => {
                    let _ = child.kill();
                    drop(input);
                    let _ = child.wait();
                    return Err(error).context("start ffmpeg stderr reader");
                }
            };
        Ok(Encoder {
            health,
            gpu,
            width,
            height,
            path,
            next: 0,
            sink: Sink::Pipe {
                conversion,
                child,
                input,
                stderr,
            },
            backend_name: format!("ffmpeg-{codec}"),
            closed: false,
            staging: Some(staging),
                        #[cfg(target_os = "linux")]
                        diagnostics: settings.diagnostics,
        })
    }
}
/// Test FFmpeg's NVENC against the installed driver, using the same initialization
/// probe for setup and output selection. Native Linux NVENC has a separate ABI.
pub fn probe_ffmpeg_nvenc(width: u32, height: u32) -> Result<()> {
    probe_ffmpeg_nvenc_with_health(width, height, &Default::default())
}

fn probe_ffmpeg_nvenc_with_health(width: u32, height: u32, health: &gpu_memory::DeviceHealth) -> Result<()> {
    health.check()?;
    // Driver limits depend on the requested dimensions, including at 8K.
    let output = vork_inputs::tool_command("ffmpeg")
        .args(["-v", "error", "-nostdin", "-f", "lavfi", "-i",
            &format!("color=size={width}x{height}"),
            "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"])
        .stdin(Stdio::null()).output().context("start FFmpeg NVENC probe")?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut first_status = None;
    // FFmpeg can try more than one adapter. Observe each NVENC diagnostic even
    // when a later adapter succeeds. The subprocess exposes the code only here.
    for line in stderr.lines().filter(|line| line.starts_with("[h264_nvenc @")) {
        if let Some((_, detail)) = line.split_once(" failed: ")
            && let Some((description, _)) = detail.split_once(')')
            && let Some((_, number)) = description.rsplit_once(" (")
            && let Ok(code) = number.parse::<i32>()
        {
            let status = gpu_memory::NativeStatus::Nvenc(code);
            health.session.observe_native(status);
            health.check()?;
            first_status.get_or_insert(status);
        }
    }
    if !output.status.success() {
        let message = format!("FFmpeg h264_nvenc initialization failed ({}): {}", output.status, stderr.trim());
        if let Some(status) = first_status {
            return Err(anyhow::Error::new(status).context(message));
        }
        anyhow::bail!(message);
    }
    Ok(())
}

fn readback_codec(backend: Backend, width: u32, height: u32, path: &Path, device: Option<&wgpu::Device>, health: &gpu_memory::DeviceHealth) -> Result<&'static str> {
    #[cfg(not(target_os = "linux"))]
    let _ = device;
    #[cfg(target_os = "macos")]
    let _ = (width, height);
    health.check()?;
    let prores = is_prores(&path);
    #[allow(unused_mut)]
    let mut codec = if prores { "prores_ks" } else { "libx264" };
    #[cfg(target_os = "macos")]
    if !prores && matches!(backend, Backend::HardwareReadback) {
        codec = "h264_videotoolbox";
    }
    // FFmpeg hardware H.264 follows the rendering adapter and encodes at a fixed bitrate. Only
    // NVIDIA has it; every other adapter's MP4 is libx264 at its quality target (CRF).
    #[cfg(target_os = "linux")]
    if !prores && !matches!(backend, Backend::Readback) {
        if nvidia::is_adapter(device.context("hardware H.264 selection requires the rendering device")?) {
            match probe_ffmpeg_nvenc_with_health(width, height, health) {
                // The probe initialised the encoder; listing FFmpeg's encoders again only costs a process.
                Ok(()) => return Ok("h264_nvenc"),
                Err(error) => {
                    health.check()?;
                    ensure!(!matches!(backend, Backend::HardwareReadback), "hardware H.264 unavailable: {error:#}");
                    let _ = writeln!(std::io::stderr(), "Hardware H.264 unavailable; using software libx264: {error:#}");
                }
            }
        } else {
            ensure!(
                !matches!(backend, Backend::HardwareReadback),
                "hardware H.264 unavailable: Linux hardware readback needs an NVIDIA rendering adapter"
            );
        }
    }
    #[cfg(windows)]
    if !prores && !matches!(backend, Backend::Readback) {
        match probe_ffmpeg_nvenc_with_health(width, height, health) {
            Ok(()) => codec = "h264_nvenc",
            Err(error) => {
                health.check()?;
                ensure!(!matches!(backend, Backend::HardwareReadback), "{error:#}");
                let _ = writeln!(std::io::stderr(), "FFmpeg NVENC unavailable; using software libx264: {error:#}");
            }
        }
    }
    require_ffmpeg_encoder(codec)?;
    Ok(codec)
}

// Check before opening the rawvideo pipe so codec errors retain their cause.
fn require_ffmpeg_encoder(codec: &str) -> Result<Vec<u8>> {
    let output = vork_inputs::tool_output("ffmpeg", &["-encoders"])
        .with_context(|| format!("query ffmpeg encoders: {FFMPEG_REQUIREMENT}"))?;
    validate_ffmpeg_encoder(output.status.success(), &output.stdout, codec)?;
    // The banner includes the runtime library versions as well as the build.
    let mut identity = output.stderr;
    identity.extend_from_slice(&output.stdout);
    Ok(identity)
}

fn validate_ffmpeg_encoder(success: bool, listing: &[u8], codec: &str) -> Result<()> {
    ensure!(
        success,
        "query ffmpeg encoders failed: {FFMPEG_REQUIREMENT}"
    );
    let listing = String::from_utf8_lossy(listing);
    ensure!(
        listing.lines().any(|line| {
            let mut fields = line.split_whitespace();
            fields.next().is_some_and(|flags| flags.starts_with('V'))
                && fields.next() == Some(codec)
        }),
        "ffmpeg encoder {codec} unavailable: {FFMPEG_REQUIREMENT}"
    );
    Ok(())
}

#[cfg(test)]
mod encoder_capability_tests {
    use super::*;

    #[test]
    fn checks_the_selected_video_encoder_before_streaming() {
        let listing = b"Encoders:\r\n V..... = Video\r\n V....D h264_nvenc NVIDIA NVENC H.264 encoder\r\n V....D libx264 H.264 encoder\r\n VFS... prores_ks Apple ProRes\r\n";
        for codec in ["h264_nvenc", "libx264", "prores_ks"] {
            validate_ffmpeg_encoder(true, listing, codec).unwrap();
        }
        for (success, listing, codec) in [
            (
                true,
                b" V....D h264_nvenc NVIDIA NVENC\n".as_slice(),
                "libx264",
            ),
            (true, b" V....D libx264 H.264\n".as_slice(), "prores_ks"),
            (
                true,
                b" A..... libx264 wrong media type\n".as_slice(),
                "libx264",
            ),
            (
                true,
                b" V....D libx264_extra wrong name\n".as_slice(),
                "libx264",
            ),
            (false, listing.as_slice(), "libx264"),
        ] {
            let error = validate_ffmpeg_encoder(success, listing, codec).unwrap_err();
            assert!(error.to_string().contains(FFMPEG_REQUIREMENT), "{error:#}");
        }
    }
}

fn validate_device(device: &wgpu::Device, width: u32, height: u32) -> Result<()> {
    validate_device_limits(&device.limits(), width, height)
}

fn validate_device_limits(limits: &wgpu::Limits, width: u32, height: u32) -> Result<()> {
    ensure!(
        width <= limits.max_texture_dimension_2d && height <= limits.max_texture_dimension_2d,
        gpu_memory::device_limit("encoder texture dimensions", format_args!("{width}x{height}"), format_args!("max_texture_dimension_2d={}", limits.max_texture_dimension_2d), "reduce the output resolution or use a GPU with larger texture limits")
    );
    let padded = (width as u64 * 4).div_ceil(COPY_ROW_ALIGNMENT) * COPY_ROW_ALIGNMENT;
    ensure!(
        padded * height as u64 <= limits.max_buffer_size,
        gpu_memory::device_limit("encoder readback", format_args!("{} bytes at {width}x{height}", padded * height as u64), format_args!("max_buffer_size={} bytes", limits.max_buffer_size), "reduce the output resolution or use a GPU with a larger buffer limit")
    );
    Ok(())
}
impl Encoder {
    /// Stable identity of the encoder selected for this output.
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Open an output for a selected clip of `frames` frames.
    pub fn open(
        gpu: DeviceInfo,
        width: u32,
        height: u32,
        fps: Time,
        settings: EncodeSettings,
        path: impl AsRef<Path>,
        frames: u64,
        ring_depth: usize,
    ) -> Result<Self> {
        Self::prepare(gpu.backend, width, height, fps, settings, path)?
            .open(gpu.device, gpu.queue, frames, ring_depth)
    }
    /// Prepare CPU/native codec resources without creating or truncating output.
    /// Device validation and file creation happen in PreparedEncoder::open.
    pub fn prepare(
        backend: Backend,
        width: u32,
        height: u32,
        fps: Time,
        settings: EncodeSettings,
        path: impl AsRef<Path>,
    ) -> Result<PreparedEncoder> {
        ensure!(
            width > 0
                && height > 0
                && width % 2 == 0
                && height % 2 == 0,
            "dimensions must be positive/even"
        );
        validate_video_rate(fps, path.as_ref())?;
        if !matches!(backend, Backend::Auto) {
            rate::validate_ffmpeg_rate(fps, path.as_ref())?;
        }
        ensure!(settings.gop_seconds > 0,
            "keyframe interval is zero; set gop_seconds to a positive duration in seconds");
        let gop_frames = (fps.exact()
            * vork_time::exact::Rational::from_integer(settings.gop_seconds.into()))
            .ceil()
            .to_integer();
        ensure!(gop_frames <= MAX_GOP_FRAMES.into(),
            "keyframe interval exceeds {MAX_GOP_FRAMES} frames; shorten EncodeSettings::gop_seconds in Rust or lower the scene frame rate (render.fps or --set fps=VALUE)");
        let gop_frames = u32::try_from(gop_frames)?;
        ensure!(
            settings.hardware_bitrate > 0 && settings.software_crf <= MAX_SOFTWARE_CRF,
            "bitrate must be positive; software CRF must be 0..{MAX_SOFTWARE_CRF}"
        );
        let path = path.as_ref().to_owned();
        #[cfg(target_os = "linux")]
        {
            let output = vork_inputs::tool_output("ffmpeg", &["-version"])
                .context("Linux video output needs ffmpeg on PATH, including MP4 with native NVENC (ffmpeg muxes H.264). Install it with: sudo apt install ffmpeg")?;
            ensure!(output.status.success(), "ffmpeg on PATH is unusable; install ffmpeg (sudo apt install ffmpeg). Linux MP4 needs ffmpeg even with NVENC");
        }
        #[cfg(target_os = "macos")]
        let metal = if matches!(backend, Backend::Auto) {
            match native::Session::prepare(
                width,
                height,
                fps,
                settings.hardware_bitrate,
                gop_frames,
                is_prores(&path),
                settings.primaries,
            ) {
                Ok(session) => Some(session),
                Err(error) => {
                    let _ = writeln!(std::io::stderr(), "VideoToolbox unavailable; using software encoding: {error:#}");
                    None
                }
            }
        } else {
            None
        };
        Ok(PreparedEncoder {
            backend,
            width,
            height,
            fps,
            settings,
            path,
            gop_frames,
            fallback_codec: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            metal,
            #[cfg(target_os = "linux")]
            nvidia: std::sync::OnceLock::new(),
        })
    }
    /// Consume the next ring entry in frame order. The caller owns sink staging;
    /// `submission` is the render submission that recorded this surface's copy.
    pub fn push(
        &mut self,
        index: u64,
        texture: wgpu::Texture,
        surface: &mut Surface,
        submission: &wgpu::SubmissionIndex,
    ) -> Result<()> {
        self.health.check()?;
        ensure!(!self.closed, "encoder closed");
        ensure!(
            index == self.next,
            "expected frame {}, got {index}",
            self.next
        );
        ensure!(
            texture.width() == self.width
                && texture.height() == self.height
                && texture.depth_or_array_layers() == 1
                && texture.sample_count() == 1
                && texture.dimension() == wgpu::TextureDimension::D2,
            "texture dimensions/sample count mismatch"
        );
        ensure!(
            matches!(
                texture.format(),
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
            ),
            "expected RGBA8Unorm/BGRA8Unorm texture"
        );
        ensure!(
            texture.usage().contains(wgpu::TextureUsages::COPY_SRC),
            "COPY_SRC required"
        );
        ensure!(
            surface.submitted.is_none(),
            "release the ring entry before resubmitting it"
        );
        if let Err(error) = self.feed(&texture, surface, submission) {
            self.closed = true;
            self.health.observe_error(&error);
            self.health.check()?;
            return Err(error);
        }
        surface.submitted = Some(index);
        self.next += 1;
        Ok(())
    }
    pub fn uses_pixel_readback(&self) -> bool {
        match &self.sink {
            #[cfg(target_os = "linux")]
            Sink::Nvidia(_) => false,
            Sink::Pipe { .. } => true,
            #[cfg(target_os = "macos")]
            Sink::Metal(_) => false,
        }
    }
    /// Push can arm a GPU completion callback without waiting for the submission.
    /// Callers may hand off before reading frame results, but must still validate
    /// every frame before finishing the output and release each surface before reuse.
    pub fn uses_completion_handoff(&self) -> bool {
        #[cfg(target_os = "macos")]
        if let Sink::Metal(_) = &self.sink {
            return true;
        }
        false
    }
    /// Acquire a native encoder surface for rendering, if this backend supports it.
    fn acquire_output(&mut self) -> Result<Option<wgpu::Texture>> {
        self.health.check()?;
        ensure!(!self.closed, "encoder closed");
        #[cfg(target_os = "macos")]
        if let Sink::Metal(session) = &mut self.sink {
            // SAFETY: this surface is allocated by this encoder on the same Metal device.
            // The encoder retains its CV objects through GPU completion and compression;
            // the imported HAL texture holds its own native texture retain.
            unsafe {
                let device = self
                    .gpu
                    .device
                    .as_hal::<wgpu::hal::api::Metal>()
                    .context("native encoder requires a Metal device")?;
                let admission = device.admit_memory(Some("encoder IOSurface"), ||
                    (u64::from(self.width) * 4).next_multiple_of(256) * u64::from(self.height))?;
                let raw =
                    session
                        .acquire(objc2::rc::Retained::as_ptr(device.raw_device())
                            as *mut std::ffi::c_void)?;
                drop(admission);
                let raw = objc2::rc::Retained::<
                    objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>,
                >::retain(raw.cast())
                .context("native output texture is null")?;
                let size = wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                };
                let texture = wgpu::hal::metal::Device::texture_from_raw(
                    raw,
                    wgpu::TextureFormat::Bgra8Unorm,
                    objc2_metal::MTLTextureType::Type2D,
                    1,
                    1,
                    size.into(),
                );
                return Ok(Some(
                    self.gpu
                        .device
                        .create_texture_from_hal::<wgpu::hal::api::Metal>(
                            texture,
                            &wgpu::TextureDescriptor {
                                label: Some("encoder IOSurface"),
                                size,
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: wgpu::TextureFormat::Bgra8Unorm,
                                usage: wgpu::TextureUsages::TEXTURE_BINDING
                                    | wgpu::TextureUsages::COPY_SRC
                                    | if self
                                        .gpu
                                        .device
                                        .features()
                                        .contains(wgpu::Features::BGRA8UNORM_STORAGE)
                                    {
                                        wgpu::TextureUsages::STORAGE_BINDING
                                    } else {
                                        wgpu::TextureUsages::empty()
                                    },
                                view_formats: &[],
                            },
                        ),
                ));
            }
        }
        Ok(None)
    }
    /// Allocate the sink's part of a graph ring entry before rendering begins.
    pub fn create_surface(&mut self) -> Result<Surface> {
        let (returned, completed) = std::sync::mpsc::channel();
        let conversion = match &self.sink {
            Sink::Pipe { conversion, .. } => conversion.clone(),
            #[cfg(target_os = "linux")]
            Sink::Nvidia(_) => None,
            #[cfg(target_os = "macos")]
            Sink::Metal(_) => None,
        };
        let readback = self.uses_pixel_readback().then(|| {
            let size = if conversion.is_some() {
                yuv::Conversion::size(self.width, self.height)
            } else {
                (u64::from(self.width) * 4).div_ceil(COPY_ROW_ALIGNMENT)
                    * COPY_ROW_ALIGNMENT * u64::from(self.height)
            };
            self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ring encoder staging"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        #[cfg(target_os = "linux")]
        let nvidia = if let Sink::Nvidia(session) = &mut self.sink {
            Some(session.create_surface()?)
        } else {
            None
        };
        Ok(Surface {
            texture: self.acquire_output()?,
            pixels: Vec::with_capacity(readback.as_ref().map_or(0, |buffer| buffer.size() as usize)),
            readback,
            conversion,
            returned,
            completed: std::sync::Mutex::new(completed),
            in_flight: false,
            pipe_wait_ms: 0.,
            submitted: None,
            #[cfg(target_os = "linux")]
            nvidia,
        })
    }
    /// Release native GPU consumers before ring reuse. Portable pipe payloads
    /// are independent of staging and are reclaimed at the next push.
    pub fn release(&mut self, index: u64, surface: &mut Surface) -> Result<()> {
        self.health.check()?;
        ensure!(
            surface.submitted == Some(index),
            "ring entry does not contain frame {index}"
        );
        #[cfg(target_os = "linux")]
        if let Sink::Nvidia(session) = &mut self.sink {
            session.release(
                index,
                surface
                    .nvidia
                    .as_mut()
                    .context("missing NVENC ring surface")?,
            )?;
        }
        #[cfg(target_os = "macos")]
        if let Sink::Metal(session) = &mut self.sink {
            let texture = surface.texture.as_ref().context("missing ring surface")?;
            let raw = native::texture(texture)?;
            session.wait(objc2::rc::Retained::as_ptr(&raw) as *mut std::ffi::c_void)?;
        }
        surface.submitted = None;
        Ok(())
    }
    fn feed(&mut self, texture: &wgpu::Texture, surface: &mut Surface, submission: &wgpu::SubmissionIndex) -> Result<()> {
        #[cfg(target_os = "linux")]
        if let Sink::Nvidia(session) = &mut self.sink {
            return session.push(
                &self.gpu,
                texture,
                self.next,
                surface
                    .nvidia
                    .as_mut()
                    .context("missing NVENC ring surface")?,
            );
        }
        #[cfg(target_os = "macos")]
        if let Sink::Metal(session) = &mut self.sink {
            ensure!(
                texture
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "Metal encoding requires TEXTURE_BINDING usage"
            );
            // Flush deferred queue.write_texture/write_buffer uploads before native access.
            self.gpu.queue.submit([]);
            self.health.check()?;
            // Both render and conversion use this queue: conversion precedes render-slot reuse.
            // Retain each native texture separately: overlapping as_hal guards can
            // deadlock behind a canvas worker waiting to destroy another resource.
            // SAFETY: the queue guard keeps this device's native queue alive through submission.
            let queue = unsafe { self.gpu.queue.as_hal::<wgpu::hal::api::Metal>() }
                .context("Auto requires a Metal queue")?;
            let raw = native::texture(texture)?;
            let surface = surface
                .texture
                .as_ref()
                .context("VideoToolbox requires an installed ring surface")?;
            let destination = native::texture(surface)?;
            return session.push(
                objc2::rc::Retained::as_ptr(&raw) as *mut std::ffi::c_void,
                objc2::rc::Retained::as_ptr(&destination) as *mut std::ffi::c_void,
                queue.as_raw() as *const _ as *mut std::ffi::c_void,
                self.next,
            );
        }
        // The pipe owns packed host pixels, not the staging buffer. Reclaim
        // them only after the successor render has been submitted, so pipe
        // backpressure cannot idle the GPU before ring reuse.
        let wait = std::time::Instant::now();
        if surface.in_flight {
            surface.pixels = surface
                .completed
                .get_mut()
                .unwrap()
                .recv()
                .context("encoder pipe writer stopped")?
                .map_err(anyhow::Error::msg)?;
            surface.in_flight = false;
        }
        surface.pipe_wait_ms = wait.elapsed().as_secs_f64() * 1000.;
        let buffer = surface
            .readback
            .as_ref()
            .context("portable encoding requires ring readback storage")?;
        let stride =
            (self.width * 4).div_ceil(COPY_ROW_ALIGNMENT as u32) * COPY_ROW_ALIGNMENT as u32;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.health.wait(&self.gpu.device, &self.gpu.queue, submission.clone())?;
        rx.recv()??;
        let result = (|| -> Result<()> {
            let view = buffer.get_mapped_range(..);
            let Sink::Pipe { input, .. } = &mut self.sink else {
                unreachable!()
            };
            let input = input.as_mut().context("closed encoder")?;
            let mut packed = std::mem::take(&mut surface.pixels);
            let row_bytes = self.width as usize * 4;
            if surface.conversion.is_some() {
                yuv::Conversion::pack(&view, self.width, self.height, &mut packed);
            } else if texture.format() == wgpu::TextureFormat::Bgra8Unorm {
                // Pack and swizzle together so the pipe payload is written once.
                packed.resize(row_bytes * self.height as usize, 0);
                for (source, destination) in view.chunks_exact(stride as usize)
                    .zip(packed.chunks_exact_mut(row_bytes))
                {
                    let (source, _) = source[..row_bytes].as_chunks::<4>();
                    let (destination, _) = destination.as_chunks_mut::<4>();
                    for (&[blue, green, red, alpha], pixel) in source.iter().zip(destination) {
                        *pixel = [red, green, blue, alpha];
                    }
                }
            } else {
                packed.clear();
                if stride as usize == row_bytes {
                    packed.extend_from_slice(&view);
                } else {
                    for row in view.chunks_exact(stride as usize) {
                        packed.extend_from_slice(&row[..row_bytes]);
                    }
                }
            }
            input.send(packed, surface.returned.clone())?;
            surface.in_flight = true;
            Ok(())
        })();
        buffer.unmap();
        if result.is_err() {
            if let Sink::Pipe {
                child,
                input,
                stderr,
                ..
            } = &mut self.sink
            {
                pipe::finish(child, input, stderr)?;
            }
        }
        result
    }
    /// Finish every frame and mux the file, retaining native/GPU ownership until
    /// this encoder is dropped. No further frames or finish calls are accepted.
    /// Drop hardware encoders before std::process::exit/libc exit; only _exit
    /// may skip their drop without running driver exit hooks.
    pub fn finish(&mut self) -> Result<PathBuf> {
        self.finish_with(|_| Ok(()))
    }

    /// Finish the video, allowing a caller to mux its soundtrack before publication.
    #[doc(hidden)]
    pub fn finish_with(&mut self, finalize: impl FnOnce(&Path) -> Result<()>) -> Result<PathBuf> {
        self.health.check()?;
        ensure!(!self.closed, "encoder closed");
        ensure!(self.next > 0, "no frames");
        self.closed = true;
        match &mut self.sink {
            #[cfg(target_os = "linux")]
            Sink::Nvidia(session) => session.finish(self.diagnostics)?,
            Sink::Pipe {
                child,
                input,
                stderr,
                ..
            } => pipe::finish(child, input, stderr)?,
            #[cfg(target_os = "macos")]
            Sink::Metal(session) => session.finish()?,
        }
        let staging = self.staging.take().expect("open encoder owns its staging directory");
        let staged = staging.path().join(staged_video_name(is_prores(&self.path)));
        finalize(&staged)?;
        std::fs::rename(staged, &self.path).context("publish completed video")?;
        Ok(self.path.clone())
    }
}
#[cfg(target_os = "linux")]
mod nvidia;
impl Drop for Encoder {
    fn drop(&mut self) {
        if let Sink::Pipe {
            child,
            input,
            stderr,
            ..
        } = &mut self.sink
        {
            let _ = child.kill();
            let _ = pipe::finish(child, input, stderr);
        }
    }
}
#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use objc2::Message;
    use std::{
        ffi::{CString, c_void},
        os::unix::ffi::OsStrExt,
    };

    /// Keep native ownership without holding wgpu's device-wide destruction lock
    /// across another texture lookup or a VideoToolbox wait.
    pub(super) fn texture(texture: &wgpu::Texture) -> Result<objc2::rc::Retained<
        objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>,
    >> {
        // SAFETY: the HAL guard protects the handle until retain takes ownership;
        // the caller keeps the wgpu texture live through native submission.
        let raw = unsafe { texture.as_hal::<wgpu::hal::api::Metal>() }
            .context("native encoding requires a live Metal texture")?;
        Ok(raw.raw_handle().retain())
    }
    unsafe extern "C" {
        fn enc_prepare(
            w: u32,
            h: u32,
            fps_num: u32,
            fps_den: u32,
            bitrate: u32,
            gop_frames: u32,
            prores: bool,
            primaries: u32,
            status: *mut i32,
        ) -> *mut c_void;
        fn enc_monitor(ctx: *mut c_void, loss: *mut c_void);
        fn enc_visit_error(ctx: *mut c_void, out: *mut c_void,
            visit: unsafe extern "C" fn(*mut c_void, *const std::ffi::c_char, i64));
        fn enc_attach(ctx: *mut c_void, path: *const i8) -> i32;
        fn enc_acquire(ctx: *mut c_void, device: *mut c_void) -> *mut c_void;
        fn enc_push(
            ctx: *mut c_void,
            texture: *mut c_void,
            destination: *mut c_void,
            queue: *mut c_void,
            index: u64,
        ) -> i32;
        fn enc_wait(ctx: *mut c_void, texture: *mut c_void) -> i32;
        fn enc_finish(ctx: *mut c_void) -> i32;
        fn enc_drop(ctx: *mut c_void);
    }
    pub struct Session(*mut c_void);
    // SAFETY: VideoToolbox/CoreVideo/AVAssetWriter objects are not thread-affine.
    // Ownership moves exclusively; all calls require &mut Session, and native
    // teardown drains the private handoff/writer queues before releasing objects.
    unsafe impl Send for Session {}
    impl Session {
        pub fn prepare(
            w: u32,
            h: u32,
            fps: Time,
            bitrate: u32,
            gop_frames: u32,
            prores: bool,
            primaries: Primaries,
        ) -> Result<Self> {
            let mut status = 0;
            let ptr = unsafe { enc_prepare(w, h, fps.numerator() as u32, fps.denominator() as u32, bitrate, gop_frames, prores, primaries.h273(), &mut status) };
            if status != 0 { return Err(gpu_memory::NativeStatus::VideoToolbox(status).into()); }
            ensure!(!ptr.is_null(), "native VideoToolbox initialization failed");
            Ok(Self(ptr))
        }
        pub fn monitor(&mut self, loss: gpu_memory::SessionLoss) {
            // The completion block can outlive this Rust owner on terminal shutdown.
            unsafe { enc_monitor(self.0, Box::into_raw(Box::new(loss)).cast()) }
        }

        fn status(&self, operation: &str, status: i32) -> Result<()> {
            if status == 0 { return Ok(()); }
            unsafe extern "C" fn visit(out: *mut c_void, domain: *const std::ffi::c_char, code: i64) {
                let domain = unsafe { std::ffi::CStr::from_ptr(domain) }.to_string_lossy().into_owned();
                unsafe { *out.cast::<Option<gpu_memory::AppleError>>() = Some(gpu_memory::AppleError { domain, code }) };
            }
            let mut detail: Option<gpu_memory::AppleError> = None;
            unsafe { enc_visit_error(self.0, std::ptr::from_mut(&mut detail).cast(), visit) };
            if let Some(error) = detail {
                return Err(anyhow::Error::new(error).context(format!("native {operation}")));
            }
            anyhow::bail!("native {operation} failed: {status}");
        }
        pub fn attach(&mut self, path: &Path) -> Result<()> {
            let path = CString::new(path.as_os_str().as_bytes())?;
            let status = unsafe { enc_attach(self.0, path.as_ptr()) };
            self.status("output creation", status)
        }
        pub fn acquire(&mut self, device: *mut c_void) -> Result<*mut c_void> {
            let raw = unsafe { enc_acquire(self.0, device) };
            if raw.is_null() { self.status("output surface allocation", -1)?; }
            Ok(raw)
        }
        pub fn wait(&mut self, texture: *mut c_void) -> Result<()> {
            let status = unsafe { enc_wait(self.0, texture) };
            self.status("ring release", status)
        }
        pub fn push(
            &mut self,
            texture: *mut c_void,
            destination: *mut c_void,
            queue: *mut c_void,
            index: u64,
        ) -> Result<()> {
            let s = unsafe { enc_push(self.0, texture, destination, queue, index) };
            self.status("encode", s)
        }
        pub fn finish(&mut self) -> Result<()> {
            let s = unsafe { enc_finish(self.0) };
            self.status("finish", s)
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            unsafe { enc_drop(self.0) }
        }
    }
}

#[cfg(test)]
mod keyframe_interval_tests {
    use super::*;

    #[test]
    fn invalid_keyframe_intervals_report_recovery_before_codec_setup() {
        let over_limit = "keyframe interval exceeds 2147483647 frames; shorten EncodeSettings::gop_seconds in Rust or lower the scene frame rate (render.fps or --set fps=VALUE)";
        for (gop_seconds, expected) in [
            (0, "keyframe interval is zero; set gop_seconds to a positive duration in seconds"),
            (100_000_000, over_limit),
            (200_000_000, over_limit),
        ] {
            let settings = EncodeSettings { gop_seconds, ..EncodeSettings::default() };
            let result = Encoder::prepare(Backend::Auto, 16, 16, Time::integer(24), settings, "clip.mp4");
            assert_eq!(result.err().expect("invalid keyframe interval").to_string(), expected);
        }
    }
}

#[cfg(test)]
mod device_limit_tests {
    use super::*;
    #[test]
    fn device_refusals_report_demand_limit_and_recovery() {
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = 16;
        limits.max_buffer_size = 256;
        for (w, h, demand, limit) in [(17, 8, "17x8", "max_texture_dimension_2d=16"), (8, 2, "512 bytes", "max_buffer_size=256")] {
            let error = validate_device_limits(&limits, w, h).unwrap_err();
            assert!(error.is::<DeviceLimit>());
            let message = error.to_string();
            for expected in [demand, limit, "reduce the output resolution", "vork help limits"] {
                assert!(message.contains(expected), "{message}");
            }
        }
        validate_device_limits(&limits, 8, 1).unwrap();
    }
}

#[cfg(all(test, target_os = "macos"))]
mod metal_interop_tests {
    use super::*;
    use objc2_metal::MTLTexture;

    #[test]
    #[ignore = "requires a Metal GPU"]
    fn native_texture_ownership_releases_the_device_destruction_lock() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("native interop ownership"),
            size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let other = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concurrent canvas destruction"), size: 16,
            usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: false,
        });
        let retained = native::texture(&texture).unwrap();
        let (done, completed) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            other.destroy();
            done.send(()).unwrap();
        });
        completed.recv_timeout(std::time::Duration::from_secs(5))
            .expect("native texture ownership must not pin wgpu's destruction read lock");
        worker.join().unwrap();
        let destination = native::texture(&texture).unwrap();
        texture.destroy();
        assert_eq!(retained.width(), 8);
        assert_eq!(destination.height(), 8);
    }
}
