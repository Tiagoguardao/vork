//! Hold the opened file across atomic replacement. Each consumer has its own
//! logical position, including when an open file has lost its last name.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
};

/// An open file's native identity, or a per-open identity on filesystems that
/// cannot supply one. In that case a new live capture always adopts its new handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaBinding {
    File { volume: u64, index: u128 },
    Open(u64),
}

impl MediaBinding {
    pub fn from_file(file: &File, metadata: &std::fs::Metadata) -> Self {
        if let Some((volume, index)) = vork_inputs::file_identity(file, metadata) {
            return Self::File { volume, index };
        }
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_OPEN: AtomicU64 = AtomicU64::new(0);
        Self::Open(NEXT_OPEN.fetch_add(1, Ordering::Relaxed))
    }
}

/// Stream facts extracted from the first video track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoStream {
    pub codec_name: Option<String>,
    pub pix_fmt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub time_base: Option<String>,
    pub duration: Option<String>,
    pub avg_frame_rate: Option<String>,
    pub color_space: Option<String>,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub attached_pic: bool,
    pub alpha_mode: bool,
    pub rotation: Option<i64>,
    pub frame_cropping: bool,
}

/// Stream facts extracted from the first audio track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioStream {
    pub codec_name: Option<String>,
    pub time_base: Option<String>,
    pub channels: Option<u32>,
}

/// The first video and audio streams selected by the pixel reader and mixer.
pub struct Streams {
    pub video: Option<VideoStream>,
    pub audio: Option<AudioStream>,
    pub format_duration: Option<String>,
    #[cfg(vork_avformat)]
    pub(crate) video_parameters: Option<crate::native::VideoParameters>,
    clean_aperture: Mutex<Option<ApertureFrame>>,
    pub portable_crop_unknown: bool,
}

#[derive(Clone)]
pub struct ApertureFrame {
    pub size: [u32; 2],
    pub pixel_format: String,
    pub has_container_crop: Option<bool>,
}

impl Streams {
    pub(crate) fn new(
        video: Option<VideoStream>,
        audio: Option<AudioStream>,
        format_duration: Option<String>,
    ) -> Self {
        Self {
            video,
            audio,
            format_duration,
            #[cfg(vork_avformat)]
            video_parameters: None,
            clean_aperture: Mutex::default(),
            portable_crop_unknown: false,
        }
    }

    /// Only the pixel decoder can measure some container crops. Keep its
    /// successful dimensions and pixel format. A later reader can retry a failure.
    pub fn clean_aperture(&self, measure: impl FnOnce() -> Option<ApertureFrame>)
        -> Option<ApertureFrame>
    {
        let mut aperture = self.clean_aperture.lock().unwrap();
        if aperture.is_none() {
            *aperture = measure();
        }
        aperture.clone()
    }

    /// Borrow the optional native decoder setup for the duration of its open.
    pub fn video_parameters(&self) -> *const std::ffi::c_void {
        #[cfg(vork_avformat)]
        if let Some(params) = &self.video_parameters {
            return params.as_ptr();
        }
        std::ptr::null()
    }

    pub fn video(&self) -> Result<&VideoStream> {
        self.video.as_ref().context("video width missing")
    }

    pub fn video_size(&self) -> Result<[u32; 2]> {
        let video = self.video()?;
        Ok([video.width.context("video width missing")?,
            video.height.context("video height missing")?])
    }
}

/// The selected pixel tool's build and runtime library capabilities.
pub(crate) struct PixelTool {
    pub(crate) versions: (u32, u32),
    #[cfg(vork_avformat)]
    pub(crate) configuration: String,
}

pub(crate) fn pixel_tool() -> Option<&'static PixelTool> {
    static PIXEL_TOOL: OnceLock<Option<PixelTool>> = OnceLock::new();
    PIXEL_TOOL.get_or_init(|| {
        let output = crate::decoder_output(&["-version"]).ok()?;
        if !output.status.success() {
            return None;
        }
        let versions = String::from_utf8_lossy(&output.stdout);
        let version = |library: &str| {
            let line = versions.lines().find_map(|line| line.strip_prefix(library))?;
            let (_, runtime) = line.split_once('/')?;
            let mut parts = runtime.trim().split('.').map(|part| part.trim().parse::<u8>().ok());
            let (major, minor, patch) = (parts.next()??, parts.next()??, parts.next()??);
            Some(u32::from_be_bytes([0, major, minor, patch]))
        };
        Some(PixelTool {
            versions: (version("libavformat")?, version("libavcodec")?),
            #[cfg(vork_avformat)]
            configuration: versions.lines()
                .find_map(|line| line.trim_start().strip_prefix("configuration: "))?
                .to_owned(),
        })
    }).as_ref()
}

#[derive(Default)]
struct Inspection {
    streams: Option<Arc<Streams>>,
    #[cfg(vork_avformat)]
    native_selected: bool,
    #[cfg(vork_avformat)]
    native: Option<crate::native::Inspection>,
    clock: Option<Arc<crate::PictureIndex>>,
    first_pts: Option<i64>,
}

pub struct MediaRevision {
    binding: MediaBinding,
    original: PathBuf,
    private: Option<Arc<vork_inputs::PrivateInput>>,
    file: Arc<File>,
    signal: Option<vork_inputs::FileSignal>,
    inspection: Mutex<Inspection>,
}

#[cfg(unix)]
impl std::os::fd::AsFd for MediaRevision {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.file.as_fd()
    }
}

/// A cursor over the held regular file. Unix dup shares an offset, so Rust
/// readers use pread. Windows ReOpenFile gives each reader a new file object.
pub struct MediaReader {
    file: File,
    offset: u64,
}
impl Read for MediaReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(&self.file, buf, self.offset)?;
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(&self.file, buf, self.offset)?;
        #[cfg(not(any(unix, windows)))]
        let n = {
            self.file.seek(SeekFrom::Start(self.offset))?;
            self.file.read(buf)?
        };
        self.offset += n as u64;
        Ok(n)
    }
}
impl Seek for MediaReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.offset = match pos {
            SeekFrom::Start(pos) => Some(pos),
            SeekFrom::Current(delta) => self.offset.checked_add_signed(delta),
            SeekFrom::End(delta) => self.file.metadata()?.len().checked_add_signed(delta),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.offset)
    }
}

impl MediaRevision {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        Self::open_named(path, path)
    }

    /// Private revision files can supply the descriptor, but only the live
    /// author-visible binding may reach a decoder, a verifier or a diagnostic.
    pub fn open_named(backing: &Path, path: &Path) -> Result<Arc<Self>> {
        if let Some(snapshot) = vork_inputs::ExportBytes::current() {
            return Self::from_snapshot(path, snapshot.private_file(path)?);
        }
        Self::from_backing(backing, path)
    }

    fn from_backing(backing: &Path, path: &Path) -> Result<Arc<Self>> {
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::*;
            options.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE);
        }
        // Opening a FIFO for reading must not block admission before fstat.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NONBLOCK);
        }
        let mut file = options
            .open(backing)
            .with_context(|| format!("open media {}", path.display()))?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file(),
            "{} is not a regular file; restore a readable regular file or correct its path",
            path.display()
        );
        // A list with relative entries can fail before ffprobe emits format_name:
        // its first member would be opened relative to the descriptor path.
        let mut signature = Vec::new();
        (&mut file).take(20).read_to_end(&mut signature)?;
        file.rewind()?;
        let binding = MediaBinding::from_file(&file, &metadata);
        let file = Arc::new(file);
        let revision = Self {
            binding,
            original: path.into(),
            private: None,
            inspection: Mutex::default(),
            signal: vork_inputs::FileSignal::held(path, file.clone()),
            file,
        };
        if signature == b"ffconcat version 1.0" {
            revision.check_format("concat")?;
        } else if signature.starts_with(b"#EXTM3U") {
            revision.check_format("hls")?;
        }
        Ok(Arc::new(revision))
    }

    /// Supply seekable decoder input without giving it the authored path.
    pub fn from_snapshot(path: &Path, backing: Arc<vork_inputs::PrivateInput>) -> Result<Arc<Self>> {
        let mut revision = Self::from_backing(&backing.path, path)?;
        let held = Arc::get_mut(&mut revision).expect("new revision has one owner");
        held.signal = None;
        held.private = Some(backing);
        Ok(revision)
    }

    /// A scene pins one regular file for all consumers of a media revision.
    pub fn check_format(&self, names: &str) -> Result<()> {
        if let Some(list) = names.split(',').find(|n| matches!(*n, "concat" | "hls")) {
            anyhow::bail!(
                "{} is a {list} media list; one descriptor cannot pin its member files. Export a self-contained media file and use that file instead",
                self.original.display()
            );
        }
        Ok(())
    }

    pub fn original(&self) -> &Path {
        &self.original
    }

    /// Identity of the file object behind the live descriptor. While the descriptor
    /// is held, replacing its name cannot recycle the old object's identity.
    pub fn signal(&self) -> Option<&vork_inputs::FileSignal> { self.signal.as_ref() }

    pub fn binding(&self) -> MediaBinding { self.binding }

    pub fn reader(&self) -> io::Result<MediaReader> {
        #[cfg(unix)]
        let file = self.file.try_clone()?;
        #[cfg(not(unix))]
        let file = self.independent_file()?;
        Ok(MediaReader { file, offset: 0 })
    }

    /// An independently seekable file for a native or external decoder.
    pub fn independent_file(&self) -> io::Result<File> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                if let Ok(file) = File::open(format!("/proc/self/fd/{}", self.file.as_raw_fd())) {
                    return Ok(file);
                }
            }
            // Opening /dev/fd on Darwin is a dup. Open the vnode by name and
            // check the resulting handle against the still-live pin instead.
            let pin = self.file.metadata()?;
            #[cfg(target_os = "macos")]
            let by_id = PathBuf::from(format!("/.vol/{}/{}", pin.dev(), pin.ino()));
            let names = [
                self.private.as_ref().map_or(self.original.as_path(), |copy| copy.path.as_path()),
                #[cfg(target_os = "macos")]
                &by_id,
            ];
            for name in names {
                use std::os::unix::fs::OpenOptionsExt;
                if let Ok(file) = File::options()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(name)
                {
                    let other = file.metadata()?;
                    if (pin.dev(), pin.ino()) == (other.dev(), other.ino()) {
                        return Ok(file);
                    }
                }
            }
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "{} was replaced after the scene opened it; reopen the scene",
                    self.original.display()
                ),
            ))
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::{AsRawHandle, FromRawHandle};
            use windows_sys::Win32::{
                Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE},
                Storage::FileSystem::*,
            };
            let handle = unsafe {
                ReOpenFile(
                    self.file.as_raw_handle(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            Ok(unsafe { File::from_raw_handle(handle) })
        }
        #[cfg(not(any(unix, windows)))]
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this platform has no held media handle route",
        ))
    }

    /// Metadata follows this pin through admission, installation and queries.
    pub fn streams(&self) -> Result<Arc<Streams>> {
        let mut state = self.inspection.lock().unwrap();
        self.inspect_streams(&mut state)
    }

    fn inspect_streams(&self, state: &mut Inspection) -> Result<Arc<Streams>> {
        if let Some(streams) = &state.streams {
            return Ok(streams.clone());
        }
        #[cfg(vork_avformat)]
        if crate::native::available()
            && let Some(mut native) = crate::native::Inspection::open(self, None)?
        {
            let streams = Arc::new(native.streams(self)?);
            state.native_selected = true;
            if streams.video.is_some() {
                state.native = Some(native);
            }
            state.streams = Some(streams.clone());
            return Ok(streams);
        }
        let streams = Arc::new(self.external_streams()?);
        state.streams = Some(streams.clone());
        Ok(streams)
    }

    pub(crate) fn external_streams(&self) -> Result<Streams> {
        let fields = concat!(
            "stream=codec_type,codec_name,pix_fmt,width,height,time_base,duration,avg_frame_rate,",
            "color_transfer,color_primaries,color_space,channels:stream_tags=alpha_mode:",
            "stream_side_data=side_data_type,rotation:stream_disposition=attached_pic:format=format_name,duration"
        );
        let mut cmd = crate::tool_command("ffprobe");
        cmd.args(["-v", "error", "-show_library_versions", "-show_entries", fields, "-of", "json"]);
        let output = self.attach(&mut cmd)?.output()
            .map_err(|e| crate::process::launch_error(cmd.get_program(), e))?;
        ensure!(output.status.success(), "cannot probe {}: {}", self.original.display(),
            String::from_utf8_lossy(&output.stderr).trim());
        let probe: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        let format = probe["format"]["format_name"].as_str().unwrap_or("");
        self.check_format(format)?;
        let all = probe["streams"].as_array().context("media has no streams")?;
        let first = |kind: &str| all.iter().find(|s| s["codec_type"] == kind);
        let text = |v: &serde_json::Value| v.as_str().map(str::to_owned);
        let color = |v: &serde_json::Value| v.as_str().filter(|s| *s != "unknown").map(str::to_owned);
        let duration = |v: &serde_json::Value| v.as_str().filter(|s| *s != "N/A").map(str::to_owned);
        let video = first("video").map(|s| {
            let side_data = s["side_data_list"].as_array().map(Vec::as_slice).unwrap_or_default();
            VideoStream {
                codec_name: text(&s["codec_name"]),
                pix_fmt: text(&s["pix_fmt"]),
                width: s["width"].as_u64().and_then(|v| u32::try_from(v).ok()),
                height: s["height"].as_u64().and_then(|v| u32::try_from(v).ok()),
                time_base: text(&s["time_base"]),
                duration: duration(&s["duration"]),
                avg_frame_rate: text(&s["avg_frame_rate"]),
                color_space: color(&s["color_space"]),
                color_transfer: color(&s["color_transfer"]),
                color_primaries: color(&s["color_primaries"]),
                attached_pic: s["disposition"]["attached_pic"].as_u64() == Some(1),
                alpha_mode: s["tags"].as_object().is_some_and(|tags| {
                    tags.iter().any(|(k, v)| k.eq_ignore_ascii_case("alpha_mode") && v == "1")
                }),
                rotation: side_data.iter().find_map(|side| side["rotation"].as_i64()),
                frame_cropping: side_data.iter().any(|side| side["side_data_type"] == "Frame Cropping"),
            }
        });
        let audio = first("audio").map(|s| AudioStream {
            codec_name: text(&s["codec_name"]),
            time_base: text(&s["time_base"]),
            channels: s["channels"].as_u64().and_then(|v| u32::try_from(v).ok()),
        });
        let mut streams = Streams::new(
            video,
            audio,
            duration(&probe["format"]["duration"]),
        );
        // If independently installed tools disagree, an older FFprobe can
        // omit crop metadata that the pixel decoder will apply.
        if streams.video.is_some() && format.split(',').any(|name| matches!(name, "mov" | "matroska")) {
            let probe_version = |library: &str| {
                probe["library_versions"].as_array()?.iter()
                    .find(|entry| entry["name"] == library)?["version"].as_u64()
            };
            const FRAME_CROPPING: u32 = u32::from_be_bytes([0, 61, 10, 100]);
            streams.portable_crop_unknown = pixel_tool().is_some_and(|tool| {
                let (format, codec) = tool.versions;
                codec >= FRAME_CROPPING && (probe_version("libavformat") != Some(format.into())
                    || probe_version("libavcodec") != Some(codec.into()))
            });
        }
        Ok(streams)
    }

    /// Retain only the soundtrack origin until a picture reader needs the index.
    pub fn first_picture_pts(&self) -> Result<i64> {
        let mut state = self.inspection.lock().unwrap();
        if let Some(index) = &state.clock {
            return Ok(index.first_pts());
        }
        if let Some(pts) = state.first_pts {
            return Ok(pts);
        }
        let streams = self.inspect_streams(&mut state)?;
        let picture = self.first_picture(&mut state, &streams)?;
        state.first_pts = Some(picture.pts);
        Ok(picture.pts)
    }

    fn first_picture(&self, _state: &mut Inspection, _streams: &Streams) -> Result<crate::Picture> {
        use crate::Probe;
        #[cfg(vork_avformat)]
        if let Some(mut cursor) = self.native_cursor(_state, _streams, None)? {
            return cursor.next()?.context("video has no displayed frames");
        }
        let command = Probe::command(self, "frame=best_effort_timestamp", None)?;
        Probe::spawn(command)?.next()?.context("video has no displayed frames")
    }

    /// Each pixel reader has a private decoder cursor but shares the exact clock.
    pub fn picture_index(&self) -> Result<Arc<crate::PictureIndex>> {
        let mut state = self.inspection.lock().unwrap();
        if let Some(index) = &state.clock && !index.failed() {
            return Ok(index.clone());
        }
        let streams = self.inspect_streams(&mut state)?;
        let size = streams.video_size()?;
        let raster = cfg!(target_os = "macos").then_some(size);
        let index = Arc::new(crate::PictureIndex::open(self.index_reader(&mut state, &streams, raster)?)?);
        state.clock = Some(index.clone());
        Ok(index)
    }

    fn index_reader(
        &self,
        _state: &mut Inspection,
        _streams: &Streams,
        raster: Option<[u32; 2]>,
    ) -> Result<crate::PictureReader> {
        use crate::{PictureReader, Probe};
        #[cfg(vork_avformat)]
        if let Some(cursor) = self.native_cursor(_state, _streams, raster)? {
            return Ok(PictureReader::Native(crate::native::PictureReader::start(cursor)?));
        }
        Ok(PictureReader::External(Probe::spawn(Probe::pictures(self, raster)?)?))
    }

    #[cfg(vork_avformat)]
    fn native_cursor(
        &self,
        state: &mut Inspection,
        streams: &Streams,
        raster: Option<[u32; 2]>,
    ) -> Result<Option<crate::native::PictureCursor>> {
        if !state.native_selected {
            return Ok(None);
        }
        let native = match state.native.take() {
            Some(native) => native,
            None => crate::native::Inspection::open(self, Some(streams))?
                .context("probe displayed video frames failed: native media inspection is unavailable")?,
        };
        Ok(Some(native.pictures(raster)?))
    }

    /// Set stdin and append the decoder input operand (after -i for FFmpeg).
    pub fn input<'a>(&self, command: &'a mut Command) -> Result<&'a mut Command> {
        self.attach(command)
    }

    pub(crate) fn attach<'a>(&self, command: &'a mut Command) -> Result<&'a mut Command> {
        let file = self.independent_file()?;
        command.stdin(Stdio::from(file));
        #[cfg(unix)]
        if Path::new("/dev/fd").is_dir() {
            return Ok(command.arg("/dev/fd/0"));
        }
        require_fd_protocol(command.get_program())?;
        command.arg("fd:");
        Ok(command)
    }
}

// FFmpeg and FFprobe may come from different installations. Cache successful
// input-protocol probes for each executable on the current search path.
fn has_fd_input(protocols: &str) -> bool {
    protocols
        .split_once("Input:")
        .and_then(|(_, s)| s.split("Output:").next())
        .is_some_and(|inputs| inputs.lines().any(|l| l.trim() == "fd"))
}

fn require_fd_protocol(program: &std::ffi::OsStr) -> Result<()> {
    let output = vork_inputs::tool_output(program, &["-hide_banner", "-protocols"])
        .map_err(|e| crate::process::launch_error(program, e))?;
    let protocols = String::from_utf8_lossy(&output.stdout);
    ensure!(
        output.status.success() && has_fd_input(&protocols),
        "{} lacks the fd: input protocol; install an FFmpeg build with fd input support",
        program.to_string_lossy()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fd_must_be_an_input_protocol() {
        assert!(has_fd_input(
            "Supported file protocols:\r\nInput:\r\n  fd\r\nOutput:\r\n  pipe\r\n"
        ));
        assert!(!has_fd_input("Input:\n  pipe\nOutput:\n  fd\n"));
        assert!(!has_fd_input("Input:\n  fdisk\nOutput:\n"));
    }

    #[test]
    fn transport_stream_discovers_tracks_added_by_a_later_program_map() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let segment = |name: &str, inputs: &[&str], options: &[&str]| -> Result<Vec<u8>> {
            let path = dir.path().join(name);
            let status = vork_inputs::tool_command("ffmpeg")
                .args(["-v", "error"])
                .args(inputs)
                .args(["-c:a", "mp2", "-c:v", "libx264", "-threads", "1"])
                .args(options)
                .args(["-f", "mpegts"])
                .arg(&path)
                .status()?;
            ensure!(status.success(), "create MPEG-TS segment {name}");
            Ok(std::fs::read(path)?)
        };
        let audio = ["-f", "lavfi", "-i", "sine=r=48000"];
        let video = ["-f", "lavfi", "-i", "testsrc2=s=160x96:r=25"];
        let single = ["-t", "2"];
        let later = ["-t", "3", "-map", "0", "-map", "1", "-tables_version", "1",
            "-mpegts_flags", "+initial_discontinuity", "-output_ts_offset", "2"];
        let a = segment("a.ts", &audio, &single)?;
        let v = segment("v.ts", &video, &single)?;
        let av = segment("av.ts", &[audio, video].concat(), &later)?;
        let va = segment("va.ts", &[video, audio].concat(), &later)?;

        let late_audio = dir.path().join("late-audio.ts");
        std::fs::write(&late_audio, [v, va].concat())?;
        let streams = MediaRevision::open(&late_audio)?.streams()?;
        let audio = streams.audio.as_ref().context("missing late audio")?;
        assert_eq!(audio.codec_name.as_deref(), Some("mp2"));
        assert_eq!(audio.channels, Some(1));

        let late_video = dir.path().join("late-video.ts");
        std::fs::write(&late_video, [a, av].concat())?;
        let revision = MediaRevision::open(&late_video)?;
        let streams = revision.streams()?;
        assert_eq!(streams.video_size()?, [160, 96]);
        assert_eq!(streams.video()?.avg_frame_rate.as_deref(), Some("25/1"));
        assert_eq!(revision.first_picture_pts()?, revision.picture_index()?.first_pts());
        Ok(())
    }

    #[test]
    fn audio_first_movie_headers_do_not_start_the_picture_clock() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("audio-first.mov");
        let status = Command::new("ffmpeg").args([
            "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
            "-f", "lavfi", "-i", "color=s=32x16:r=4", "-t", "1",
            "-map", "0:a:0", "-map", "1:v:0", "-c:a", "pcm_s16le", "-c:v", "libx264",
            "-threads", "1",
        ]).arg(&path).status()?;
        ensure!(status.success(), "create audio-first movie");
        let revision = MediaRevision::open(&path)?;
        let streams = revision.streams()?;
        assert_eq!(streams.audio.as_ref().unwrap().channels, Some(1));
        assert_eq!(streams.video_size()?, [32, 16]);
        assert!(revision.inspection.lock().unwrap().clock.is_none());
        let origin = revision.first_picture_pts()?;
        assert!(revision.inspection.lock().unwrap().clock.is_none());
        assert_eq!(revision.first_picture_pts()?, origin);
        let clock = revision.picture_index()?;
        assert_eq!(clock.pts(0)?, Some(origin));
        assert_eq!(revision.first_picture_pts()?, origin);
        assert!(Arc::ptr_eq(&clock, &revision.picture_index()?));
        assert!(clock.pts(3)?.is_some());
        assert!(clock.pts(4)?.is_none());
        Ok(())
    }

    #[test]
    fn relative_lists_are_rejected_before_opening_members() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (format, contents) in [
            ("concat", "ffconcat version 1.0\nfile relative.mp4\n"),
            (
                "hls",
                "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\nrelative.ts\n#EXT-X-ENDLIST\n",
            ),
        ] {
            let path = dir.path().join("renamed.mov");
            std::fs::write(&path, contents)?;
            let err = MediaRevision::open(&path)
                .err()
                .context("accepted list")?
                .to_string();
            for expected in [path.to_str().unwrap(), format, "member files"] {
                assert!(err.contains(expected), "{err}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_private_backing_cannot_become_the_decoder_name() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let backing = dir.path().join("private-copy");
        let name = dir.path().join("plate.mp4");
        std::fs::write(&backing, b"ffconcat version 1.0\nfile relative.mp4\n")?;
        let error = MediaRevision::open_named(&backing, &name).err().context("accepted playlist")?;
        assert!(error.to_string().contains(name.to_str().unwrap()));
        assert!(!error.to_string().contains("private-copy"));
        Ok(())
    }

    #[test]
    fn independent_live_opens_own_separate_inspections() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let live = dir.path().join("plate.mp4");
        let alias = dir.path().join("alias.mp4");
        let changed = dir.path().join("changed.mp4");
        let create = |path: &Path, input: &str| -> Result<()> {
            let status = Command::new("ffmpeg").args([
                "-v", "error", "-f", "lavfi", "-i", input,
                "-frames:v", "3", "-c:v", "libx264", "-threads", "1",
            ]).arg(path).status()?;
            ensure!(status.success(), "create movie");
            Ok(())
        };
        create(&live, "testsrc2=s=32x16:r=4")?;
        std::fs::hard_link(&live, &alias)?;
        let first = MediaRevision::open(&live)?;
        let second = MediaRevision::open(&alias)?;
        let index = first.picture_index()?;
        assert_eq!(first.original(), live);
        assert_eq!(second.original(), alias);
        assert!(!Arc::ptr_eq(&first.streams()?, &second.streams()?));
        assert!(!Arc::ptr_eq(&index, &second.picture_index()?));

        create(&changed, "testsrc2=s=16x32:r=4")?;
        #[cfg(windows)]
        std::fs::remove_file(&live)?;
        std::fs::rename(&changed, &live)?;
        let replaced = MediaRevision::open(&live)?;
        assert_ne!(first.binding(), replaced.binding());
        assert_eq!(first.streams()?.video_size()?, [32, 16]);
        assert_eq!(replaced.streams()?.video_size()?, [16, 32]);
        assert!(!Arc::ptr_eq(&index, &replaced.picture_index()?));
        Ok(())
    }

    #[test]
    fn successful_header_retry_does_not_publish_under_the_failed_input() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let movie = dir.path().join("valid.mp4");
        let status = Command::new("ffmpeg").args([
            "-v", "error", "-f", "lavfi", "-i", "color=s=32x16",
            "-frames:v", "1", "-c:v", "libx264", "-threads", "1",
        ]).arg(&movie).status()?;
        ensure!(status.success(), "create movie");
        let live = dir.path().join("plate.mp4");
        std::fs::write(&live, b"invalid")?;
        let revision = MediaRevision::open(&live)?;
        assert!(revision.streams().is_err());
        std::fs::write(&live, std::fs::read(movie)?)?;
        assert_eq!(revision.streams()?.video_size()?, [32, 16]);
        std::fs::write(&live, b"invalid")?;
        assert!(MediaRevision::open(&live)?.streams().is_err());
        Ok(())
    }

    #[test]
    fn held_readers_have_independent_offsets_after_replacement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let live = dir.path().join("file");
        let next = dir.path().join("next");
        std::fs::write(&live, b"original")?;
        let pin = MediaRevision::open(&live)?;
        let mut first = pin.reader()?;
        first.seek(SeekFrom::Start(3))?;
        std::fs::write(&next, b"replaced")?;
        std::fs::rename(&next, &live)?;
        let mut second = pin.reader()?;
        let mut text = String::new();
        second.read_to_string(&mut text)?;
        assert_eq!(text, "original");
        text.clear();
        first.read_to_string(&mut text)?;
        assert_eq!(text, "ginal");
        Ok(())
    }
}
