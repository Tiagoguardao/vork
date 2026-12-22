//! Display-frame media selection, adapted from an earlier portable
//! decoder: timestamp/keyframe lookup, sequential raw-frame pipe, indexed backwards
//! seeks. No clip is decoded into an unbounded in-memory frame collection.
use std::io::Write as _;
use anyhow::{Context, Result, ensure};
use vork_limits::MAX_SEQUENCE_FIELD_DIGITS;
use vork_time::exact::{Germ, Rational, decimal};
use std::{path::{Path, PathBuf}, process::Command, sync::{Arc, Mutex}};

pub(crate) mod frame_worker;
use frame_worker::FrameWorker;

pub fn is_media(path: &Path) -> bool {
    is_sequence(path) || vork_scene::v2::is_movie_path(path)
}

/// Whether `path` names a frame sequence pattern with at least one matching frame on disk.
pub fn has_sequence_frame(path: &Path) -> bool {
    is_sequence(path) && sequence_matches(path).is_ok_and(|frames| !frames.is_empty())
}

pub(crate) use vork_scene::v2::is_sequence_path as is_sequence;

pub enum Source {
    Sequence { files:Vec<PathBuf>, fps:Option<vork_time::Time>, inputs: crate::asset_revision::SourceFiles },
    Video(Video),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameColor {
    Surface,
    Light,
    CanvasGraph,
}

type PathMap<T> = Arc<std::sync::Mutex<std::collections::BTreeMap<PathBuf, T>>>;

/// An admission maps author-visible names to held sources. File revisions carry
/// their stream facts and picture clocks into queries, installs and verified reopens.
#[derive(Clone, Default)]
pub struct Opened {
    pub(crate) files: crate::asset_revision::SourceFiles,
    pub(crate) paint_sources: crate::canvas_images::Sources,
    previous: Option<PathMap<Arc<vork_media::MediaRevision>>>,
    sources: PathMap<Source>,
    sequence_names: PathMap<PathBuf>,
    sequence_pins: PathMap<Result<Source, String>>,
    soundtracks: PathMap<Option<Arc<vork_audio::Source>>>,
    revisions: PathMap<Arc<vork_media::MediaRevision>>,
    export_revisions: Arc<Mutex<std::collections::BTreeMap<(PathBuf, [u8; 32]), Arc<vork_media::MediaRevision>>>>,
    /// Export-admitted takes pinned directly by open file handle (zero temp copy).
    take_pins: PathMap<vork_take::Reader>,
    export_takes: Arc<Mutex<std::collections::BTreeMap<(PathBuf, [u8; 32]), vork_take::Reader>>>,
    /// Non-export takes keyed by MediaRevision pointer.
    takes: Arc<Mutex<Vec<(Arc<vork_media::MediaRevision>, vork_take::Reader)>>>,
}
impl Opened {
    pub(crate) fn pins(&self) -> Self {
        Self {
            files: self.files.clone(),
            paint_sources: self.paint_sources.clone(),
            revisions: self.revisions.clone(),
            export_revisions: self.export_revisions.clone(),
            soundtracks: self.soundtracks.clone(),
            sequence_pins: self.sequence_pins.clone(),
            take_pins: self.take_pins.clone(),
            export_takes: self.export_takes.clone(),
            takes: self.takes.clone(),
            ..Default::default()
        }
    }
    pub(crate) fn handles_current(&self) -> bool {
        self.revisions.lock().unwrap().iter().all(|(path, pin)| pin.signal().is_some_and(|s| s.current(path)))
    }

    /// A new admission adopts only the unchanged generations it actually opens.
    pub(crate) fn next(&self) -> Self {
        Self { previous: Some(self.revisions.clone()), paint_sources: self.paint_sources.next(), ..Default::default() }
    }

    pub(crate) fn pin_sequence(&self, path: &Path, source: Result<Source, String>) -> Result<()> {
        self.sequence_pins.lock().unwrap().insert(self.files.key(path)?, source);
        Ok(())
    }

    pub(crate) fn sequence_files(&self, path: &Path) -> Result<Vec<PathBuf>> {
        if let Some(source) = self.sequence_pins.lock().unwrap().get(&self.files.key(path)?) {
            return match source {
                Ok(source) => Ok(source.files().to_vec()),
                Err(error) => Err(anyhow::anyhow!("{error}")),
            };
        }
        if self.files.export.is_some() {
            let mut pins = self.sequence_pins.lock().unwrap();
            let entry = pins.entry(self.files.key(path)?).or_insert_with(||
                Source::open_sequence(path, self.files.clone()).map_err(|error| format!("{error:#}")));
            return entry.as_ref().map(|source| source.files().to_vec()).map_err(|error| anyhow::anyhow!("{error}"));
        }
        sequence_in(path, &Default::default())
    }

    pub(crate) fn revision(&self, path: &Path) -> Result<Arc<vork_media::MediaRevision>> {
        let key = self.files.key(path)?;
        let mut revisions = self.revisions.lock().unwrap();
        if let Some(known) = revisions.get(&key) { return Ok(known.clone()); }
        let file = self.files.source(path);
        let target = file.media_name(key.clone()).with_context(|| format!("open media {}", file.name.display()))?;
        if let Some(inputs) = &self.files.export {
            // Aliases can share a decoder only for the revision captured under
            // each spelling. A rename between the two admissions can split them.
            let backing = inputs.private_file(path)?;
            let identity = (target.clone(), *inputs.digest(path)?.as_bytes());
            let mut pinned = self.export_revisions.lock().unwrap();
            let revision = match pinned.entry(identity) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::btree_map::Entry::Vacant(entry) =>
                    entry.insert(vork_media::MediaRevision::from_snapshot(&target, backing)?).clone(),
            };
            revisions.insert(key, revision.clone());
            return Ok(revision);
        }
        let revision = match revisions.get(&target) {
            Some(known) => known.clone(),
            None => {
                let previous = self.previous.as_ref().and_then(|revisions| {
                    let revision = revisions.lock().unwrap().get(&target)?.clone();
                    if !revision.signal().is_some_and(|signal| signal.current(&target)) { return None; }
                    Some(revision)
                });
                match previous { Some(pin) => pin, None => file.open_media(&target)? }
            }
        };
        revisions.insert(target, revision.clone());
        revisions.insert(key, revision.clone());
        Ok(revision)
    }
    /// The take archive pinned at `path`, its index parsed once per pinned
    /// revision. Every spelling that pins the same revision shares the reader.
    pub(crate) fn take(&self, path: &Path) -> Result<vork_take::Reader> {
        if let Some(inputs) = &self.files.export {
            let key = self.files.key(path)?;
            if let Some(reader) = self.take_pins.lock().unwrap().get(&key) {
                return Ok(reader.clone());
            }
            let file = self.files.source(path);
            let target = file.media_name(key.clone())
                .with_context(|| format!("open take {}", file.name.display()))?;
            let pinned = inputs.pinned_file(path)?;
            let identity = (target, *inputs.digest(path)?.as_bytes());
            let mut export_takes = self.export_takes.lock().unwrap();
            let reader = match export_takes.entry(identity) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let reader = vork_take::Reader::from_shared_file(pinned)?;
                    entry.insert(reader.clone());
                    reader
                }
            };
            self.take_pins.lock().unwrap().insert(key, reader.clone());
            return Ok(reader);
        }
        let revision = self.revision(path)?;
        let mut takes = self.takes.lock().unwrap();
        if let Some((_, reader)) = takes.iter().find(|(pinned, _)| Arc::ptr_eq(pinned, &revision)) {
            return Ok(reader.clone());
        }
        let reader = vork_take::Reader::from_file(revision.independent_file()?)?;
        takes.push((revision, reader.clone()));
        Ok(reader)
    }
    pub(crate) fn has_take(&self, path: &Path) -> Result<bool> {
        let key = self.files.key(path)?;
        Ok(self.take_pins.lock().unwrap().contains_key(&key)
            || self.revisions.lock().unwrap().contains_key(&key))
    }
    /// Take indexes parsed, and export revisions/takes pinned, by this admission.
    #[cfg(test)]
    pub(crate) fn take_counts(&self) -> (usize, usize) {
        let parsed = self.takes.lock().unwrap().len() + self.export_takes.lock().unwrap().len();
        let export_pins = self.export_revisions.lock().unwrap().len() + self.export_takes.lock().unwrap().len();
        (parsed, export_pins)
    }
    pub(crate) fn optional_audio(&self, path: &Path) -> Result<Option<Arc<vork_audio::Source>>> {
        let revision = self.revision(path)?;
        let mut sounds = self.soundtracks.lock().unwrap();
        // Export admissions can capture different revisions under two aliases
        // of the same original filename.
        let key = if self.files.export.is_some() { self.files.key(path)? } else { revision.original().to_owned() };
        if let Some(source) = sounds.get(&key) { return Ok(source.clone()); }
        let source = vork_audio::Source::open_revision(revision)?.map(Arc::new);
        sounds.insert(key, source.clone());
        Ok(source)
    }
    pub(crate) fn audio(&self, path: &Path) -> Result<Arc<vork_audio::Source>> {
        self.optional_audio(path)?.context("audio: file has no audio stream")
    }
    pub(crate) fn held(&self, path: &Path) -> Result<Option<Arc<vork_media::MediaRevision>>> {
        Ok(self.revisions.lock().unwrap().get(&self.files.key(path)?).cloned())
    }
    pub(crate) fn file_version(&self, path: &Path) -> Result<crate::asset_revision::FileVersion> {
        if let Some(files) = &self.files.export {
            return Ok(crate::asset_revision::FileVersion {
                target: self.files.key(path)?, content: files.digest(path)?, binding: None,
            });
        }
        let Some(revision) = self.held(path)? else {
            return Ok(crate::asset_revision::FileVersion::read(path)?);
        };
        let mut hash = blake3::Hasher::new();
        hash.update_reader(revision.reader()?)?;
        Ok(crate::asset_revision::FileVersion { target: revision.original().to_owned(), content: hash.finalize(), binding: Some(revision.binding()) })
    }
    pub(crate) fn movie_info(&self, path: &Path) -> Result<serde_json::Value> {
        let revision = self.revision(path)?;
        MovieHeader::read(&revision)?.info()
    }
    pub(super) fn read<T>(&self, path: &Path, with: impl FnOnce(&Source) -> Result<T>) -> Result<T> {
        let revision = if is_sequence(path) {
            if self.files.export.is_some() { self.sequence_files(path)?; }
            if let Some(sequence) = self.sequence_pins.lock().unwrap().get(&self.files.key(path)?) {
                return match sequence {
                    Ok(sequence) => with(sequence),
                    Err(error) => Err(anyhow::anyhow!("{error}")),
                };
            }
            None
        } else { Some(self.revision(path)?) };
        let key = match &revision {
            Some(pin) => pin.original().to_owned(),
            None => {
                let spelling = self.files.key(path)?;
                let mut names = self.sequence_names.lock().unwrap();
                if let Some(key) = names.get(&spelling) { key.clone() } else {
                    let parent = spelling.parent().context("sequence needs a directory")?.canonicalize()?;
                    let key = parent.join(spelling.file_name().context("sequence needs a pattern")?);
                    names.insert(spelling, key.clone());
                    key
                }
            }
        };
        let mut sources = self.sources.lock().unwrap();
        if !sources.contains_key(&key) {
            let source = if let Some(revision) = revision {
                let remedy = || format!("movie {}; restore a playable movie and install ffmpeg/ffprobe on PATH", path.display());
                let header = MovieHeader::read(&revision).with_context(remedy)?;
                let source = Source::Video(Video::from_header(revision, &header).with_context(remedy)?);
                // Only this reader uses the fallback. Let the next reader measure it again.
                if header.unresolved_aperture() { return with(&source); }
                source
            } else { Source::open(&key)? };
            sources.insert(key.clone(), source);
        }
        with(&sources[&key])
    }
    /// The source at `path` as this open read it, with decoding state of its own.
    pub(crate) fn source(&self, path: &Path) -> Result<Source> {
        self.read(path, |source| Ok(source.fresh()))
    }
    /// Canvas paints and compositor inputs both enter the working-space conversion as SDR sRGB.
    pub(crate) fn canvas_source(&self, path: &Path, explicit: Option<vork_scene::v2::ColorSpace>) -> Result<Source> {
        self.read(path, |source| Ok(source.canvas_copy(source.canvas_maps_hdr(explicit))))
    }
    pub(crate) fn picture_span(&self, path: &Path, fps: vork_time::Time) -> Result<PictureSpan> {
        self.read(path, |source| match source {
            Source::Video(video) => Ok(video.picture_span(fps)),
            Source::Sequence {..} => anyhow::bail!("a sequence has no soundtrack"),
        })
    }
    /// That source's own length ([`Source::length`]).
    pub(crate) fn length(&self, path: &Path, fps: vork_time::Time) -> Result<Rational> {
        self.read(path, |source| source.length(fps))
    }
}

impl Source {
    /// What was read from disk, without this value's decoding state.
    pub(super) fn fresh(&self) -> Self {
        match self {
            Self::Sequence {files,fps,inputs} => Self::Sequence {files:files.clone(),fps:*fps,inputs:inputs.clone()},
            Self::Video(video) => Self::Video(video.fresh()),
        }
    }
    pub(super) fn canvas_maps_hdr(&self, explicit: Option<vork_scene::v2::ColorSpace>) -> bool {
        explicit.is_none() && matches!(self, Self::Video(video) if video.is_hdr())
    }
    pub(super) fn canvas_copy(&self, map_hdr: bool) -> Self {
        let mut source = self.fresh();
        if let Self::Video(video) = &mut source { video.map_hdr = map_hdr; }
        source
    }
    /// Files owned by this opened source, including every discovered sequence frame.
    pub fn files(&self) -> &[PathBuf] {
        match self {
            Self::Sequence {files,..} => files,
            Self::Video(video) => std::slice::from_ref(&video.path),
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        if is_sequence(path) {
            return Self::open_sequence(path, Default::default());
        }
        Ok(Self::Video(Video::open(path).with_context(||format!("movie {}; restore a playable movie and install ffmpeg/ffprobe on PATH",path.display()))?))
    }

    fn open_sequence(path: &Path, inputs: crate::asset_revision::SourceFiles) -> Result<Self> {
        let files = sequence_in(path, &inputs)?;
        let fps=if files[0].extension().is_some_and(|e|e.eq_ignore_ascii_case("exr")) {
            exr::meta::MetaData::read_from_unbuffered(inputs.source(&files[0]).open_regular()?,false)?.headers[0].own_attributes.frames_per_second
                .map(|(n,d)|vork_time::Time::new(n.into(),d.into())).transpose().context("EXR sequence framesPerSecond must be positive")?
        } else {None};
        ensure!(fps.is_none_or(|fps|fps > vork_time::Time::ZERO),"EXR sequence framesPerSecond must be positive");
        Ok(Self::Sequence {files,fps,inputs})
    }
    /// Natural canvas paint size, without decoding a frame before the device's limits are known.
    pub(crate) fn dimensions(&self) -> Result<[u32; 2]> {
        match self {
            Self::Video(video) => Ok(video.size),
            Self::Sequence { files, inputs, .. } => {
                let path = &files[0];
                let (width, height) = inputs.source(path).dimensions(true)
                    .with_context(||format!("read sequence frame {}", path.display()))?;
                Ok([width, height])
            }
        }
    }
    pub(crate) fn prepare_gpu(&mut self, r: &crate::Renderer) {
        if let Self::Video(video)=self {
            // A Linux FFmpeg subprocess cannot inspect or retry an NVDEC reference.
            // Only the in-process reader may enable NVIDIA decode on this platform.
            let hardware = !cfg!(target_os = "linux") && video.alpha_decoder.is_none() && video.container_crop.is_none()
                && r.adapter_info.vendor == crate::constants::NVIDIA_VENDOR_ID;
            if hardware != video.hardware { video.session = None; }
            video.hardware = hardware;
            #[cfg(vork_nvdecode)]
            {
                video.loss = r.errors.health().session.clone();
                let nvidia = unsafe { r.device.as_hal::<wgpu::hal::api::Vulkan>() }
                    .and_then(|hal| crate::footage_nvidia::device_uuid(&hal).ok()).map(|uuid| (uuid, r.device.clone()));
                if nvidia != video.nvidia {
                    video.deep = None;
                    video.nvidia = nvidia;
                }
            }
        }
    }
    /// The content's own length in seconds: frames over the rate for a sequence; for a
    /// movie the stream's declared duration, else the displayed span plus one mean frame.
    pub(crate) fn length(&self,fps:vork_time::Time)->Result<Rational> {
        match self {
            Self::Sequence {files,fps:source_fps,..} => {
                let rate = source_fps.unwrap_or(fps).exact();
                Ok(Rational::from_integer(files.len().into())/rate)
            }
            Self::Video(video) => {
                if let Some(duration)=&video.duration {return Ok(duration.clone());}
                Ok(video.picture_span(fps).through(None)?.0)
            }
        }
    }
    pub fn timeline(&self,fps:vork_time::Time)->Result<Vec<vork_time::Clock>> {
        self.map_timeline(fps, |time| Ok(time.to_string().parse()?))
    }
    /// All identity consumers, including timeline generation, use these same
    /// boundaries. The decoder receives the selected integer, never a rounded time.
    pub(crate) fn frame_index_exact(&self, time:&Germ, fps:vork_time::Time)->Result<usize> {
        match self {
            Self::Sequence {files,fps:source_fps,..} => {
                let rate = source_fps.unwrap_or(fps).exact();
                Ok(time.scale(&rate).floor_clamped(0,i64::try_from(files.len()-1)?)? as usize)
            }
            Self::Video(video) => video.frame_index(time),
        }
    }
    #[cfg(test)]
    fn exact_timeline(&self, fps:vork_time::Time)->Result<Vec<Germ>> {
        self.map_timeline(fps, |time| Ok(Germ::point(time)))
    }
    fn map_timeline<T>(&self, fps:vork_time::Time, convert: impl Fn(Rational) -> Result<T>)->Result<Vec<T>> {
        Ok(match self {
            Self::Sequence {files,fps:source_fps,..} => {
                let rate = source_fps.unwrap_or(fps).exact();
                (0..files.len()).map(|n|convert(Rational::from_integer(n.into())/&rate)).collect::<Result<_>>()?
            }
            Self::Video(video) => {
                let origin = Rational::from_integer(video.index.pts(0)?.context("missing first picture")?.into());
                let mut times = Vec::new();
                let mut previous = None;
                video.index.visit_timestamps(|pts| {
                    if previous != Some(pts) {
                        times.push(convert((Rational::from_integer(pts.into()) - &origin) * &video.timebase)?);
                        previous = Some(pts);
                    }
                    Ok(())
                })?;
                times
            }
        })
    }
    pub(crate) fn frame_exact(&mut self,time:&Germ,fps:vork_time::Time,max_side:u32)->Result<image::DynamicImage> {
        let _decode = moda_engine::prof::span("canvas.input_decode");
        let index=self.frame_index_exact(time,fps)?;
        self.frame_at_index(index, max_side)
    }
    pub(crate) fn frame_at_index(&mut self, index:usize, max_side:u32)->Result<image::DynamicImage> {
        match self {
            Self::Sequence {files,inputs,..} => {
                let path=&files[index];
                inputs.source(path).with_bytes(|bytes| crate::texture_source::decode(path,bytes,max_side))
                    .with_context(||format!("decode sequence frame {}; restore a valid frame or re-export the sequence",path.display()))
            }
            Self::Video(video) => video.frame_at(index,max_side),
        }
    }
    /// The frame at `time` with its colour in `upload`, the encoding the caller uploads
    /// (`texture_source::decode_color`): `explicit` is the image's declared space; without it a sequence
    /// frame's own description decides, and footage's stream tags. `light`: the image is light
    /// (an environment), and a colour that conversion carries outside the upload's gamut is limited to it
    /// (`texture_source::decode_light`).
    pub(crate) fn frame_color_exact(&mut self,time:&Germ,fps:vork_time::Time,max_side:u32,explicit:Option<vork_scene::v2::ColorSpace>,upload:vork_scene::v2::WorkingColorSpace,light:bool)->Result<image::DynamicImage> {
        let policy = if light { FrameColor::Light } else { FrameColor::Surface };
        self.frame_with_color(time, fps, max_side, explicit, upload, policy)
    }

    fn frame_with_color(
        &mut self, time: &Germ, fps: vork_time::Time, max_side: u32,
        explicit: Option<vork_scene::v2::ColorSpace>, upload: vork_scene::v2::WorkingColorSpace,
        policy: FrameColor,
    ) -> Result<image::DynamicImage> {
        let _decode = moda_engine::prof::span("canvas.input_decode");
        let index = self.frame_index_exact(time, fps)?;
        self.frame_color_at(index, max_side, explicit, upload, policy)
    }

    fn frame_color_at(
        &mut self, index: usize, max_side: u32, explicit: Option<vork_scene::v2::ColorSpace>,
        upload: vork_scene::v2::WorkingColorSpace, policy: FrameColor,
    ) -> Result<image::DynamicImage> {
        match self {
            Self::Sequence { files, inputs, .. } => {
                use crate::texture_source::{decode_canvas_graph, decode_color, decode_light};
                let path = &files[index];
                let decode = match policy {
                    FrameColor::Surface => decode_color,
                    FrameColor::Light => decode_light,
                    FrameColor::CanvasGraph => decode_canvas_graph,
                };
                inputs.source(path).with_bytes(|bytes| decode(path, bytes, max_side, explicit, upload))
                    .with_context(|| format!("decode sequence frame {}", path.display()))
            }
            Self::Video(video) => {
                let Some(source) = video.color_encoding(explicit)? else {
                    return video.frame_at(index, max_side);
                };
                // A decoded video frame has no negative samples of its own.
                let frame=crate::texture_source::convert_image(video.frame_at(index,max_side)?,source,upload);
                Ok(if policy == FrameColor::Light { crate::texture_source::limit_to_gamut(frame) } else { frame })
            }
        }
    }
    pub(crate) fn identity(&self)->Result<blake3::Hash> {
        let mut hash=blake3::Hasher::new();
        match self {
            Self::Sequence {files,inputs,..} => for file in files {
                hash.update(inputs.source(file).digest()?.as_bytes());
            },
            Self::Video(video) => {
                let mut part = blake3::Hasher::new();
                part.update_reader(video.revision.reader()?)?;
                hash.update(part.finalize().as_bytes());
            }
        }
        Ok(hash.finalize())
    }
    pub fn frame(&mut self,time:impl Into<vork_time::Request>,fps:vork_time::Time,max_side:u32)->Result<image::DynamicImage> {
        self.frame_exact(&time.into().exact()?,fps,max_side)
    }

}

#[derive(Debug)]
pub(crate) struct SequenceFrame(PathBuf);

impl std::fmt::Display for SequenceFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sequence frame {}: restore a readable image file or correct the pattern", self.0.display())
    }
}

/// The frames on disk that the sequence pattern `path` names, by frame number, from
/// `entries` of its directory.
fn sequence_frames<'a>(path: &Path, entries: impl IntoIterator<Item = &'a PathBuf>) -> Result<std::collections::BTreeMap<u64, PathBuf>> {
    let name = path.file_name().context("sequence needs a filename")?.to_str().context("sequence filename must be UTF-8")?;
    let start = name.find('%').context("sequence pattern missing %")?;
    let tail = &name[start+1..];
    let end = tail.find('d').context("sequence pattern must use %d or %04d")?;
    let digits = &tail[..end];
    ensure!(digits.is_empty() || (digits.starts_with('0') && digits[1..].chars().all(|c| c.is_ascii_digit())), "sequence pattern must use %d or %04d");
    let width = if digits.is_empty() {0} else {digits.parse::<usize>()?};
    ensure!(width <= MAX_SEQUENCE_FIELD_DIGITS, "sequence field width exceeds {MAX_SEQUENCE_FIELD_DIGITS} digits");
    let prefix = &name[..start];
    let suffix = &tail[end+1..];
    ensure!(!suffix.contains('%'), "sequence must have one frame field");
    let mut frames = std::collections::BTreeMap::new();
    for entry in entries {
        let Some(file) = entry.file_name().and_then(|name| name.to_str()) else { continue };
        let Some(number) = file.strip_prefix(prefix).and_then(|n| n.strip_suffix(suffix)) else {continue};
        if number.is_empty() || !number.chars().all(|c| c.is_ascii_digit()) {continue;}
        let index = number.parse::<u64>()?;
        if format!("{index:0width$}") != number {continue;}
        frames.insert(index, entry.to_owned());
    }
    Ok(frames)
}

fn sequence_parent(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// Every file on disk now that the sequence pattern `path` names, as the loader
/// matches them, without checking that they form a sequence it can read. An error
/// when the pattern or its directory cannot be read; none when the directory is absent.
pub(crate) fn sequence_matches(path: &Path) -> Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(sequence_parent(path)) {
        Ok(entries) => entries.map(|entry| entry.map(|entry| entry.path())).collect::<std::io::Result<Vec<_>>>(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => Err(error),
    }.with_context(|| format!("list the frames of {}", path.display()))?;
    Ok(sequence_frames(path, &entries)?.into_values().collect())
}

fn sequence_in(path: &Path, inputs: &crate::asset_revision::SourceFiles) -> Result<Vec<PathBuf>> {
    let parent = sequence_parent(path);
    let entries = match &inputs.export {
        Some(snapshot) => snapshot.directory(parent)?,
        None => std::fs::read_dir(parent)?.map(|entry| entry.map(|entry| entry.path())).collect::<std::io::Result<Vec<_>>>()?.into(),
    };
    let frames = sequence_frames(path, entries.iter())?;
    ensure!(!frames.is_empty(), "sequence {} has no frames", path.display());
    let mut missing = Vec::new();
    let mut previous = *frames.first_key_value().unwrap().0;
    for &index in frames.keys().skip(1) {
        if index > previous+1 {
            missing.push(if index == previous+2 {format!("{}",previous+1)} else {format!("{}..{}",previous+1,index-1)});
        }
        previous = index;
    }
    let mut errors = Vec::new();
    if !missing.is_empty() {
        errors.push(anyhow::anyhow!("sequence {} missing frames: {}; restore the missing frames or correct the pattern", path.display(), missing.join(", ")));
    }
    for frame in frames.values() {
        let admitted = match &inputs.export {
            Some(snapshot) => snapshot.admit_reopenable(frame),
            None => inputs.source(frame).open_regular().map(|_| ()),
        };
        if let Err(error) = admitted {
            errors.push(anyhow::Error::new(error).context(SequenceFrame(frame.clone())));
        }
    }
    vork_scene::v2::diagnostics::joined(errors)?;
    Ok(frames.into_values().collect())
}

pub(super) use vork_media::{DecoderProcess, stop_decoders_for_exit};

pub(super) mod pixels;
use pixels::PixelInput;
struct Session { _child: DecoderProcess, input: PixelInput, next: usize }
pub struct Video {
    pub(super) path: PathBuf,
    pub(super) revision: Arc<vork_media::MediaRevision>,
    pub(super) opaque: bool,
    pub(super) alpha_decoder: Option<&'static str>,
    pub(super) map_hdr: bool,
    transfer: String,
    matrix_unspecified: bool,
    primaries: String,
    pub(super) index: Arc<vork_media::PictureIndex>,
    timebase: Rational,
    /// The stream's declared duration in seconds, when the container states one.
    duration: Option<Rational>,
    last_request: Option<usize>,
    #[cfg(test)]
    decoded: usize,
    pub(super) size: [u32;2],
    /// A known or unresolved container aperture requires the software reader.
    /// A successful measurement records that reader's raster and pixel format.
    pub(super) container_crop: Option<ContainerCrop>,
    session: Option<Session>,
    pub(super) hardware: bool,
    #[cfg(vork_nvdecode)]
    nvidia: Option<([u8; 16], wgpu::Device)>,
    #[cfg(vork_nvdecode)]
    pub(super) loss: crate::failure::SessionLoss,
    #[cfg(vork_nvdecode)]
    deep: Option<crate::footage_nvidia::DeepReader>,
    frames: std::collections::VecDeque<(usize, Arc<image::DynamicImage>)>,
}
#[derive(Clone)]
pub(super) enum ContainerCrop {
    Cropped(vork_media::ApertureFrame),
    Unresolved(Option<vork_media::ApertureFrame>),
}

impl ContainerCrop {
    fn picture(&self) -> Option<&vork_media::ApertureFrame> {
        match self {
            Self::Cropped(picture) => Some(picture),
            Self::Unresolved(picture) => picture.as_ref(),
        }
    }
}

/// Undeclared movie length. Until EOF the last observed PTS gives a lower
/// bound. Only EOF determines the old last-frame hold (one mean frame).
pub(crate) struct PictureSpan {
    index: Arc<vork_media::PictureIndex>,
    timebase: Rational,
    fps: vork_time::Time,
}

fn displayed_by(time: &Germ, pts: i64, origin: i64, tick: &Rational) -> bool {
    let delta = Rational::from_integer(pts.into()) - Rational::from_integer(origin.into());
    time.compare_point(&(delta * tick)).is_ge()
}

impl PictureSpan {

    pub(crate) fn through(&self, until: Option<&Germ>) -> Result<(Rational, bool)> {
        let (first, last, count, complete) = self.index.span_through(|pts, origin|
            until.is_none_or(|time| displayed_by(time, pts, origin, &self.timebase)))?;
        let span = (Rational::from_integer(last.into()) - Rational::from_integer(first.into())) * &self.timebase;
        if !complete { return Ok((span, false)); }
        let frame = if count > 1 { &span / Rational::from_integer((count-1).into()) }
            else { decimal(&self.fps.to_string())?.recip() };
        Ok((span + frame, true))
    }
}

/// Facts available without opening a picture index.
struct MovieHeader {
    streams: Arc<vork_media::Streams>,
    size: [u32; 2],
    rotation: Option<i64>,
    crop: Option<ContainerCrop>,
    alpha_decoder: Option<&'static str>,
}

impl MovieHeader {
    fn read(revision: &vork_media::MediaRevision) -> Result<Self> {
        let path = revision.original();
        let streams = revision.streams().map_err(|error| {
            if error.is::<std::io::Error>() {
                error.context("video inputs require ffprobe and ffmpeg on PATH")
            } else {
                error.context(format!("probe video {}", path.display()))
            }
        })?;
        let stream = streams.video()?;
        let size = streams.video_size()?;
        let codec = stream.codec_name.as_deref().unwrap_or("");
        // Matroska carries VPx alpha in BlockAdditional. The default software and hardware
        // decoders report only the colour plane's pixel format, even on an alpha track.
        let alpha_decoder = match (codec, stream.alpha_mode) {
            ("vp9", true) => Some("libvpx-vp9"),
            ("vp8", true) => Some("libvpx"),
            _ => None,
        };
        let rotation = stream.rotation;
        let signalled_crop = stream.frame_cropping;
        let crop = if signalled_crop || streams.portable_crop_unknown {
            let probe_frame = || Video::cropped_frame(revision, alpha_decoder);
            match streams.clean_aperture(|| probe_frame().or_else(probe_frame)) {
                Some(frame) if signalled_crop || frame.has_container_crop == Some(true) =>
                    Some(ContainerCrop::Cropped(frame)),
                Some(frame) if frame.size == size && frame.has_container_crop == Some(false) =>
                    None,
                picture => Some(ContainerCrop::Unresolved(picture)),
            }
        } else {
            None
        };
        let header = Self { streams, size, rotation, crop, alpha_decoder };
        if header.unresolved_aperture() {
            let [width, height] = header.display_size(None);
            crate::warnings::approximated("movie_clean_aperture", serde_json::json!({"movie":path}),
                format!("FFmpeg could not measure the clean aperture; using the {width}x{height} stream size may stretch the picture"));
        }
        Ok(header)
    }

    fn unresolved_aperture(&self) -> bool {
        matches!(&self.crop, Some(ContainerCrop::Unresolved(None)))
    }

    fn display_size(&self, frame_rotation: Option<i32>) -> [u32; 2] {
        if let Some(frame) = self.crop.as_ref().and_then(ContainerCrop::picture) { return frame.size; }
        let [w, h] = self.size;
        if frame_rotation.map(i64::from).or(self.rotation).is_some_and(|angle| angle.rem_euclid(180) == 90) {
            [h, w]
        } else { [w, h] }
    }

    fn info(&self) -> Result<serde_json::Value> {
        let [width, height] = self.display_size(None);
        let stream = self.streams.video()?;
        let duration: f64 = stream.duration.as_deref()
            .or_else(|| self.streams.format_duration.as_deref())
            .context("ask: movie has no duration")?.parse()?;
        let fps: vork_time::Time = stream.avg_frame_rate.as_deref().context("ask: movie has no frame rate")?.parse()?;
        ensure!(duration.is_finite() && duration >= 0. && fps > vork_time::Time::ZERO,
            "ask: movie timing is invalid; check it with ffprobe");
        Ok(serde_json::json!({"width":width,"height":height,"duration":duration,"fps":fps}))
    }
}

impl Video {
    pub(crate) fn color_encoding(
        &self, explicit: Option<vork_scene::v2::ColorSpace>,
    ) -> Result<Option<vork_scene::v2::WorkingColorSpace>> {
        use vork_scene::v2::{ColorSpace as C,WorkingColorSpace as S};
        // The stream's own tags (ffprobe's names), when the image declares no space. HDR transfers and
        // wide primaries are not decoded yet and refuse. Every other SDR tag (BT.709, BT.601, sRGB, or
        // none) is read as sRGB, as Blender and browsers read video; linear light is read as linear.
        Ok(Some(match explicit {
            Some(C::NonColor) => return Ok(None),
            Some(C::Srgb) => S::Srgb, Some(C::DisplayP3) => S::DisplayP3, Some(C::LinearRec709) => S::LinearRec709,
            Some(C::LinearRec2020) => S::LinearRec2020, Some(C::ACEScg) => S::ACEScg,
            None if self.map_hdr => S::Srgb,
            None => {
                let tagged=|what:&str|crate::texture_source::declared_colour(format!("footage {} is tagged {what}",self.path.display()));
                if self.is_hdr() {return Err(tagged("PQ or HLG, which is not decoded yet"));}
                match self.primaries.as_str() {
                    "smpte432" => return Err(tagged("Display P3 (smpte432): \"Display P3\" reads the tagged colours")),
                    "bt2020" => return Err(tagged("Rec.2020 (bt2020), which is not read yet")),
                    "smpte431" => return Err(tagged("DCI-P3 (smpte431), which is not read yet")),
                    _ => {}
                }
                if self.transfer=="linear" {S::LinearRec709} else {S::Srgb}
            }
        }))
    }
    fn is_hdr(&self) -> bool {
        matches!(self.transfer.as_str(), "smpte2084" | "arib-std-b67")
    }
    /// The probed stream again, with no decoder session and nothing decoded.
    fn fresh(&self) -> Self {
        Self {
            path: self.path.clone(), revision: self.revision.clone(), opaque: self.opaque,
            alpha_decoder: self.alpha_decoder, map_hdr: self.map_hdr,
            transfer: self.transfer.clone(), primaries: self.primaries.clone(), matrix_unspecified: self.matrix_unspecified,
            index: self.index.clone(), timebase: self.timebase.clone(), duration: self.duration.clone(),
            size: self.size, container_crop: self.container_crop.clone(),
            last_request: None, session: None, hardware: false, frames: Default::default(),
            #[cfg(vork_nvdecode)] nvidia: None,
            #[cfg(vork_nvdecode)] loss: Default::default(),
            #[cfg(vork_nvdecode)] deep: None,
            #[cfg(test)] decoded: 0,
        }
    }
    fn frame_index(&self,time:&Germ)->Result<usize> {
        movie_frame_index(&self.index, &self.timebase, time)
    }
    fn picture_span(&self, fps: vork_time::Time) -> PictureSpan {
        PictureSpan { index: self.index.clone(), timebase: self.timebase.clone(), fps }
    }
    fn open(path: &Path) -> Result<Self> {
        Self::open_revision(vork_media::MediaRevision::open(path)?)
    }
    pub(super) fn open_revision(revision: Arc<vork_media::MediaRevision>) -> Result<Self> {
        let header = MovieHeader::read(&revision)?;
        Self::from_header(revision, &header)
    }
    fn from_header(revision: Arc<vork_media::MediaRevision>, header: &MovieHeader) -> Result<Self> {
        let stream = header.streams.video()?;
        let (numerator,denominator)=stream.time_base.as_deref().context("video time base missing")?.split_once('/').context("invalid video time base")?;
        let timebase=decimal(&format!("{numerator}/{denominator}"))?;
        ensure!(timebase > Rational::from_integer(0.into()), "video time base must be positive");
        let duration=stream.duration.as_deref().and_then(|text|decimal(text).ok()).filter(|d|d>&Rational::from_integer(0.into()));
        ensure!(header.size.iter().all(|&n|n>0), "video has no displayed frames");
        let index = revision.picture_index()?;
        // Validate the first display interval during video admission. A soundtrack
        // only needs the origin and can open a movie with a single readable frame.
        index.pts(1)?;
        let opaque = vork_media::opaque_stream(stream.codec_name.as_deref().unwrap_or(""), stream.pix_fmt.as_deref().unwrap_or(""));
        let size = header.display_size(index.first_rotation());
        let matrix_unspecified = stream.color_space.is_none();
        Ok(Self {
            path: revision.original().into(), revision, opaque, alpha_decoder: header.alpha_decoder, map_hdr: false,
            transfer: stream.color_transfer.as_deref().unwrap_or("").into(),
            primaries: stream.color_primaries.as_deref().unwrap_or("").into(), matrix_unspecified,
            index, timebase, duration, size, container_crop: header.crop.clone(), last_request: None, session: None, hardware: false,
            #[cfg(vork_nvdecode)] nvidia: None,
            #[cfg(vork_nvdecode)] loss: Default::default(),
            #[cfg(vork_nvdecode)] deep: None,
            frames: Default::default(), #[cfg(test)] decoded: 0,
        })
    }
    #[cfg(test)]
    fn frame(&mut self, time: f64, max_side:u32) -> Result<image::DynamicImage> {
        ensure!(self.size.iter().all(|&n|n<=max_side), crate::gpu_memory::device_limit(format_args!("video {}", self.path.display()), format_args!("{}x{}", self.size[0], self.size[1]), format_args!("max_texture_dimension_2d={max_side}"), "resize the source video or use a GPU with larger texture limits"));
        let index = self.frame_index(&Germ::point(vork_time::Clock::from(time).exact()))?;
        self.frame_at(index,max_side)
    }
    pub(super) fn pixel_anchor(&self, index: usize, next: usize) -> Result<Option<(usize, i64)>> {
        if index == next || !pixels::can_stamp_seek() { return Ok(None); }
        Ok(self.index.seek_anchor(index)?.filter(|(i, _)| *i != 0))
    }
    fn decoder_command(alpha_decoder: Option<&str>, hardware: bool) -> Command {
        let mut command=vork_media::tool_command("ffmpeg");
        command.args(["-v","error","-nostdin","-nostats","-copyts"]);
        if !hardware {
            // Preserve the signalled left crop even when its first pixel is not
            // SIMD-aligned. Otherwise FFmpeg rounds down the offset before scaling.
            command.args(["-flags", "+unaligned"]);
        }
        if let Some(decoder) = alpha_decoder {
            command.args(["-c:v:0", decoder]);
        } else if hardware {
            command.args(["-hwaccel", "auto"]);
        }
        command
    }

    fn cropped_frame(
        revision: &vork_media::MediaRevision,
        alpha_decoder: Option<&str>,
    ) -> Option<vork_media::ApertureFrame> {
        let mut command = Self::decoder_command(alpha_decoder, false);
        revision.input(command.args(["-hide_banner", "-v", "info", "-i"])).ok()?;
        let probe = command.args(["-map", "0:v:0", "-frames:v", "1", "-vf", "showinfo=checksum=0",
            "-c:v", "wrapped_avframe", "-f", "null", "-"]).output().ok()?;
        if !probe.status.success() { return None; }
        let log = String::from_utf8_lossy(&probe.stderr);
        let frame = log.lines().filter(|line| line.starts_with("[Parsed_showinfo_"))
            .filter_map(|line| line.split_once("] n:")).map(|(_, fields)| fields)
            .find(|fields| fields.split_whitespace().next() == Some("0"))?;
        let field = |key: &str| frame.split_whitespace().find_map(|field| field.strip_prefix(key));
        let (w, h) = field("s:")?.split_once('x')?;
        let size = [w.parse().ok()?, h.parse().ok()?];
        let format = field("fmt:")?;
        if size.contains(&0) || format.is_empty()
            || !format.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return None;
        }
        // The selected pixel tool dumps the first input video's container side
        // data before mapping it. Dimensions alone cannot rule out an offset.
        let mut input_video = log.lines().map(str::trim_start)
            .take_while(|line| !line.starts_with("Stream mapping:"))
            .skip_while(|line| !(line.starts_with("Stream #0:") && line.contains(": Video: ")));
        let has_container_crop = input_video.next().map(|_| {
            input_video.take_while(|line| !line.starts_with("Stream #") && !line.starts_with("Output #"))
                .any(|line| line.split_once(':').is_some_and(|(label, _)| label.eq_ignore_ascii_case("Frame cropping")))
        });
        Some(vork_media::ApertureFrame {
            size,
            pixel_format: format.to_owned(),
            has_container_crop,
        })
    }

    fn command(&self, anchor: Option<(usize, i64)>, canvas_filter: Option<&str>, hardware: bool, pipes: &vork_media::PixelPipes) -> Result<Command> {
        let mut command = Self::decoder_command(self.alpha_decoder, hardware);
        if let Some((_,time))=anchor {
            // Ask the demuxer for the key at this absolute timestamp. Round
            // up to avoid asking for the previous GOP on a fractional microsecond.
            // With copyts, FFmpeg's accurate-seek trim can apply the movie's
            // start offset again. Inspect the actual landing PTS ourselves.
            let micros=(Rational::from_integer(time.into())*&self.timebase*Rational::from_integer(1_000_000.into())).ceil().to_integer().to_string();
            let (sign,digits)=micros.strip_prefix('-').map_or(("",micros.as_str()),|s|("-",s));
            let digits=format!("{digits:0>7}");
            let seek=format!("{sign}{}.{}",&digits[..digits.len()-6],&digits[digits.len()-6..]);
            command.args(["-noaccurate_seek","-seek_timestamp","1","-ss",&seek]);
            pixels::seek_input(&mut command);
        }
        self.revision.input(command.arg("-i"))?.args(["-map","0:v:0","-an","-sn","-fps_mode","passthrough"]);
        // Tone-map in float before the existing RGBA64 -> canvas rounding and association.
        // zscale reads the frame's transfer, primaries, matrix and range. For a bare HDR
        // transfer tag, use BT.2100 primaries and non-constant-luminance YCbCr.
        let mapped = self.map_hdr.then(|| {
            // Slice boundaries change zscale's reconstruction of subsampled chroma.
            // Use one whole-picture reconstruction; the following RGB filters can tile.
            let mut filter = String::from("zscale=t=linear:npl=100:threads=1");
            // Approximate gamma applies the HLG display power per channel instead of to scene luma.
            if self.transfer == "arib-std-b67" { filter.push_str(":agamma=0"); }
            if self.primaries.is_empty() || self.primaries == "unknown" { filter.push_str(":pin=2020"); }
            if self.matrix_unspecified { filter.push_str(":min=2020_ncl"); }
            filter.push_str(",format=gbrapf32le,zscale=p=709,tonemap=clip:desat=0,zscale=t=iec61966-2-1:m=gbr:r=full");
            if let Some(round) = canvas_filter {
                filter.push(',');
                filter.push_str(round);
            }
            filter
        });
        let colour = mapped.as_deref().or(canvas_filter);
        // Keep the cropped picture on its native planes until after the aperture
        // is applied. Negotiating RGB first changes odd subsampled crop edges.
        let crop_filter = self.container_crop.as_ref().and_then(ContainerCrop::picture).map(|frame| {
            let mut filter = format!("format={}", frame.pixel_format);
            if let Some(colour) = colour { filter.push(','); filter.push_str(colour); }
            filter
        });
        pixels::configure(&mut command, &self.timebase, crop_filter.as_deref().or(colour), anchor.is_some(), pipes.records_url());
        #[cfg(windows)]
        command.args(["-y", "-flush_packets", "1"]);
        // A seek can open on a resized keyframe. Rawvideo needs one fixed stride.
        command.args(["-s:v", &format!("{}x{}", self.size[0], self.size[1])]);
        command.args(["-f","rawvideo","-pix_fmt",if canvas_filter.is_some() {"rgba"} else {"rgba64le"},pipes.pixels_url()]);
        Ok(command)
    }
    pub(super) fn start_pixels(&self, anchor: Option<(usize, i64)>, filter: Option<&str>, hardware: bool)
        -> Result<(DecoderProcess, PixelInput, usize)> {
        let mut landing = anchor.filter(|_| pixels::can_stamp_seek());
        loop {
            let pipes = vork_media::PixelPipes::new().context("create movie output pipes")?;
            let command = self.command(landing, filter, hardware, &pipes)?;
            let (child, input, stamps) = pipes.start(command).context("start movie decoder")?;
            let next = landing.map_or(0, |(ordinal, _)| ordinal);
            let mut pixels = PixelInput::new(Box::new(input), stamps, &self.index, next, landing.is_some())?;
            if landing.is_some() && !pixels.check_landing()? {
                drop(child);
                self.index.reject_anchor(next)?;
                landing = self.index.seek_anchor(next)?.filter(|(i, _)| *i > 0 && *i < next);
                continue;
            }
            return Ok((child, pixels, next));
        }
    }
    pub(super) fn check_limit(&self, max_side:u32) -> Result<()> {
        ensure!(self.size.iter().all(|&n|n<=max_side), crate::gpu_memory::device_limit(format_args!("video {}", self.path.display()), format_args!("{}x{}", self.size[0], self.size[1]), format_args!("max_texture_dimension_2d={max_side}"), "resize the source video or use a GPU with larger texture limits"));
        Ok(())
    }
    fn frame_at(&mut self,index:usize,max_side:u32)->Result<image::DynamicImage> {
        self.frame_publication(index,max_side).map(Arc::unwrap_or_clone)
    }

    /// The decoder and every retained canvas interpretation share one immutable raster.
    pub(crate) fn frame_publication(&mut self,index:usize,max_side:u32)->Result<Arc<image::DynamicImage>> {
        self.check_limit(max_side)?;
        #[cfg(vork_nvdecode)]
        if let Some((uuid, gpu)) = self.nvidia.clone() {
            if let Some((_, frame)) = self.frames.iter().find(|(i, _)| *i == index) {
                return Ok(frame.clone());
            }
            let loss = self.loss.clone();
            let result = loss.native(|| self.deep.take().map_or_else(
                || crate::footage_nvidia::DeepReader::open(self, uuid, &gpu), Ok
            ).and_then(|mut reader| {
                let image = reader.frame(self, index)?;
                self.deep = Some(reader);
                Ok(image)
            }));
            match result {
                Ok(image) => {
                    let image = Arc::new(image);
                    self.frames.push_back((index, image.clone()));
                    while self.frames.len() > crate::constants::FOOTAGE_DECODE_FRAMES { self.frames.pop_front(); }
                    return Ok(image);
                }
                Err(error) => {
                    loss.check()?;
                    self.nvidia = None;
                    let _ = writeln!(std::io::stderr(), "movie {} frame {index}: using software decoder ({error:#})", self.path.display());
                }
            }
        }
        let mut result = self.read_frame_at(index, false);
        if result.as_ref().is_err_and(|e| e.is::<pixels::WrongLanding>()) {
            self.session = None;
            result = self.read_frame_at(index, true);
        }
        match result {
            Err(error) if self.hardware => {
                self.hardware = false;
                self.session = None;
                let _ = writeln!(std::io::stderr(), "movie {} frame {index}: retrying with software decode ({error:#})", self.path.display());
                self.read_frame_at(index, true)
            }
            other => other,
        }
    }
    fn read_frame_at(&mut self,index:usize,from_start:bool)->Result<Arc<image::DynamicImage>> {
        let previous=self.last_request.replace(index);
        if let Some((_,frame)) = self.frames.iter().find(|(cached,_)|*cached==index) {return Ok(frame.clone());}
        // For a reverse walk retain the next predicted request too. The existing
        // bounded frame owner holds those two frames, not the whole decoded GOP.
        let preceding=previous.filter(|&p|p>index).map(|p|index.saturating_sub(p-index));
        let anchor = if from_start { None } else { self.pixel_anchor(index, self.session.as_ref().map_or(0, |s| s.next))? };
        let start=anchor.map_or(0,|(i,_)|i);
        // A forward jump also seeks when its keyframe is beyond the live pipe.
        if self.session.as_ref().is_none_or(|s|s.next>index || s.next<start) {
            self.session = None;
            let (child, input, next) = self.start_pixels(anchor, None, self.hardware)?;
            self.session = Some(Session {_child:child,input,next});
        }
        // A read can consume a partial frame before failing. Retain the pipe
        // only after a complete request; every error drops and reaps it so the
        // next uncached request restarts at its keyframe with aligned pixels.
        let mut session = self.session.take().unwrap();
        let mut bytes = vec![0; self.size[0] as usize * self.size[1] as usize * 8];
        let mut result=None;
        while session.next<=index {
            session.input.read_frame(&mut bytes).with_context(||format!("decode video {} frame {}; restore or re-encode the movie",self.path.display(),session.next))?;
            #[cfg(test)] {self.decoded+=1;}
            if session.next==index || preceding==Some(session.next) {
                let pixels=bytes.chunks_exact(2).map(|b|u16::from_le_bytes([b[0],b[1]])).collect();
                let image=Arc::new(image::DynamicImage::ImageRgba16(image::ImageBuffer::from_raw(self.size[0],self.size[1],pixels).context("video frame size")?));
                if session.next==index {result=Some(image.clone());}
                self.frames.push_back((session.next,image));
                while self.frames.len()>crate::constants::FOOTAGE_DECODE_FRAMES {self.frames.pop_front();}
            }
            session.next+=1;
        }
        let image=result.context("video frame missing")?;
        self.session=Some(session);
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;
    #[test]
    fn oversized_video_reports_dimensions_limit_and_remedy_before_decode() -> Result<()> {
        let root=tempfile::tempdir()?;
        let path=root.path().join("source.mp4");
        ensure!(Command::new("ffmpeg").args(["-v","error","-f","lavfi","-i","color=s=32x16","-frames:v","1"]).arg(&path).status()?.success(), "create video");
        let mut video = Video::open(&path)?;
        for error in [video.frame(0., 8).unwrap_err(), video.frame_at(0, 8).unwrap_err()] {
            let message = error.to_string();
            for expected in ["source.mp4", "32x16", "max_texture_dimension_2d=8", "resize the source video", "vork help limits"] {
                assert!(message.contains(expected), "{message}");
            }
        }
        assert!(video.session.is_none());
        assert!(video.last_request.is_none());
        Ok(())
    }

    fn clean_aperture_fixture(dir: &Path) -> Result<()> {
        // Uncompressed YCbCr MOV has a full-raster clap atom. Adjust only its
        // eight rational components to place a 56x42 aperture at (6, 2).
        let encoded = Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i",
            "testsrc2=s=64x48", "-frames:v", "1", "-pix_fmt", "uyvy422", "-c:v", "rawvideo"])
            .arg(dir.join("full.mov")).status()?;
        ensure!(encoded.success(), "create clean aperture fixture");
        let mut mov = std::fs::read(dir.join("full.mov"))?;
        let start = mov.windows(8).position(|b| b == b"\x00\x00\x00\x28clap").context("MOV clean aperture atom")? + 8;
        for (field, value) in mov[start..start+32].chunks_exact_mut(4).zip([56i32, 1, 42, 1, 2, 1, -1, 1]) {
            field.copy_from_slice(&value.to_be_bytes());
        }
        std::fs::write(dir.join("aperture.mov"), mov)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn movie_opens_with_ffprobe_alone() -> Result<()> {
        const CHILD: &str = "VORK_TEST_FFPROBE_ALONE";
        if let Some(dir) = std::env::var_os(CHILD) {
            let opened = Opened::default();
            let path = Path::new(&dir).join("aperture.mov");
            assert_eq!(opened.source(&Path::new(&dir).join("full.mov"))?.dimensions()?, [64, 48]);
            assert_eq!(opened.source(&path)?.dimensions()?, [64, 48]);
            // Restore FFmpeg in the same open. A failed probe must not freeze the stream size.
            std::os::unix::fs::symlink(std::env::var_os("VORK_TEST_RESTORE_FFMPEG").unwrap(), Path::new(&dir).join("ffmpeg"))?;
            let recovered = opened.source(&path)?;
            assert_eq!(recovered.dimensions()?, Source::open(&path)?.dimensions()?);
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        clean_aperture_fixture(dir.path())?;
        let tool = |name: &str| -> Result<PathBuf> {
            std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).map(|dir| dir.join(name))
                .find(|path| path.is_file()).with_context(|| format!("find {name}"))?.canonicalize().map_err(Into::into)
        };
        std::os::unix::fs::symlink(tool("ffprobe")?, dir.path().join("ffprobe"))?;
        // Exercise a source installation without the packaged tools.
        let executable = dir.path().join("reader-test");
        std::fs::copy(std::env::current_exe()?, &executable)?;
        ensure!(Command::new(executable).args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, dir.path()).env("PATH", dir.path()).env("VORK_TEST_RESTORE_FFMPEG", tool("ffmpeg")?).status()?.success(), "open without ffmpeg");
        Ok(())
    }

    #[test]
    fn software_movie_keeps_the_decoders_clean_aperture() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("aperture.mov");
        clean_aperture_fixture(dir.path())?;

        // A reporting probe uses the decoder's natural output. When an older
        // FFprobe omits the aperture, retain the 64x48 stream size it reported.
        let probe = vork_media::tool_command("ffprobe").args(["-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream_side_data=side_data_type", "-of", "json"]).arg(&path).output()?;
        ensure!(probe.status.success(), "read fixture side data");
        let reported = String::from_utf8(probe.stdout)?.contains("Frame Cropping");
        let mut reference = vork_media::tool_command("ffmpeg");
        reference.args(["-v", "error", "-i"]).arg(&path);
        if !reported { reference.args(["-s:v", "64x48"]); }
        let reference = reference.args(["-map", "0:v:0", "-frames:v", "1", "-pix_fmt", "rgba64le", "-f", "rawvideo", "-"]).output()?;
        ensure!(reference.status.success(), "decode clean aperture reference");
        let mut video = Video::open(&path)?;
        #[cfg(any(vork_nvdecode, vork_vtdecode))]
        if reported {
            assert!(crate::footage_device::admit(&video).unwrap_err().to_string().contains("container clean aperture"));
        }
        let frame = video.frame_at(0, 64)?.into_rgba16();
        let extent = match reference.stdout.len() {
            n if n == 56*42*8 => (56, 42),
            n if n == 64*48*8 => (64, 48),
            n => anyhow::bail!("unexpected clean aperture reference of {n} bytes"),
        };
        if cfg!(target_os = "linux") && std::env::current_exe()?.parent().unwrap().join("vork-media").is_dir() {
            assert_eq!(extent, (56, 42), "packaged MOV decoder must honor clap");
        }
        let scene = vork_scene::Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2, "composition":{"space":"2d"}, "nodes":[], "images":{"plate":{"file":"aperture.mov"}}
        }))?)?;
        let info = crate::ask::scene(scene, dir.path(), &serde_json::json!([{"image":"plate","read":"info"}]))?;
        assert_eq!((info[0]["width"].as_u64(), info[0]["height"].as_u64()),
            (Some(u64::from(extent.0)), Some(u64::from(extent.1))), "ask displayed size");
        assert_eq!(frame.dimensions(), extent);
        assert!(frame.as_raw().iter().zip(reference.stdout.chunks_exact(2))
            .all(|(&v, b)| v == u16::from_le_bytes([b[0], b[1]])), "clean aperture pixels");
        Ok(())
    }

    #[test]
    fn software_movie_applies_the_exact_left_crop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("cropped.mp4");
        let encoded = Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i",
            "testsrc2=size=320x192:rate=24", "-frames:v", "6", "-threads", "2", "-c:v", "libx264",
            "-bsf:v", "h264_metadata=crop_left=4:crop_top=4"]).arg(&path).status()?;
        ensure!(encoded.success(), "encode offset crop");
        let raw = Command::new("ffmpeg").args(["-v", "error", "-apply_cropping", "0", "-i"])
            .arg(&path).args(["-vf", "crop=316:188:4:4:exact=1", "-pix_fmt", "rgba64le",
                "-f", "rawvideo", "-"]).output()?;
        let mut video = Video::open(&path)?;
        assert_eq!(video.size, [316, 188]);
        let stride = 316 * 188 * 8;
        ensure!(raw.status.success() && raw.stdout.len() == 6 * stride, "uncropped movie reference");
        for i in [0, 5, 2] {
            let frame = video.frame_at(i, 320)?.into_rgba16();
            let reference = raw.stdout[i * stride..(i + 1) * stride].chunks_exact(2);
            assert!(frame.as_raw().iter().zip(reference)
                .all(|(&v, b)| v == u16::from_le_bytes([b[0], b[1]])), "crop at frame {i}");
        }
        Ok(())
    }

    #[test]
    fn exact_nominal_playback_and_timeline_share_boundaries()->Result<()> {
        for (scene_rate, embedded) in [("24", None), ("24", Some("30000/1001")), ("60000/1001", None)] {
            let fps = scene_rate.parse()?;
            let source_fps = embedded.map(str::parse).transpose()?;
            let nominal_rate = source_fps.unwrap_or(fps);
            let source=Source::Sequence {files:vec![PathBuf::new();107893],fps:source_fps,inputs:Default::default()};
            assert_eq!(source.length(fps)?, vork_time::Request::Frame(107893, nominal_rate).exact()?.value().clone());
            let timeline=source.exact_timeline(fps)?;
            for (n,time) in timeline.iter().enumerate() {
                let nominal=vork_time::Request::Frame(n as u32,nominal_rate).exact()?;
                assert_eq!(time,&nominal);
                assert_eq!(source.frame_index_exact(&nominal,fps)?,n);
                if n>0 {
                    assert_eq!(source.frame_index_exact(&Germ::left(time.value().clone()),fps)?,n-1);
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore="requires a real GPU and pinned Slang"]
    fn sequence_compositor_samples_its_own_extent_and_updates_with_the_clock()->Result<()> {
        let r = crate::test_renderer()?;
        let root=std::env::temp_dir().join(format!("vork-footage-compositor-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let first=image::RgbaImage::from_fn(8,4,|x,_|image::Rgba(if x<4 {[255,0,0,255]} else {[0,255,0,255]}));
        first.save(root.join("1001.png"))?;
        image::RgbaImage::from_pixel(8,4,image::Rgba([0,0,255,255])).save(root.join("1002.png"))?;
        let input:crate::Scene=serde_json::from_value(serde_json::json!({"version":2,
            "composition":{"space":"3d","compositor":["comp"]},"render":{"resolution":[4,2],"fps":24,"motion_blur":{"shutter":1,"position":"end"},"settings":{"samples":4,"integrator":"path","denoiser":null}},
            "images":{"plate":{"file":"%04d.png"}},
            "programs":{"plate":{"source":"import vork; struct Inputs {Image plate;}; float4 composite(CompositeContext c,Inputs i) {return compositor_sample(i.plate,c.uv);}"}},
            "materials":{"comp":{"program":"plate","inputs":{"plate":{"image":"plate"}}}},
            "nodes":[{"type":"camera"}]}))?;
        let scene=r.install(input,&root)?;
        let mut slot=scene.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        let outputs=crate::ReadbackOutputs {float:crate::FloatOutputs {color:true,..Default::default()},..Default::default()};
        slot.submit_outputs(&scene,&r,0.,outputs)?;
        let first=slot.collect(&r)?.linear_rgba.unwrap();
        assert_eq!(first[0],[1.,0.,0.,1.]);assert_eq!(first[3],[0.,1.,0.,1.]);
        slot.submit_outputs(&scene,&r,1./24.,outputs)?;
        assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().all(|p|*p==[0.,0.,1.,1.]));
        // The same media clock also drives the World, without a compositor.
        let environment:crate::Scene=serde_json::from_value(serde_json::json!({"version":2,
            "render":{"resolution":[4,2],"fps":24,"settings":{"samples":1}},
            "images":{"plate":{"file":"%04d.png"}},
            "materials":{"environment_image":{"program":"std/environment_image","inputs":{"image":{"image":"plate"}}}},
            "nodes":[{"type":"camera"},{"type":"light","shape":"environment","material":"environment_image","energy":1}]}))?;
        let environment=r.install(environment,&root)?;
        let mut world=environment.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        world.submit_outputs(&environment,&r,0.,outputs)?;
        let first=world.collect(&r)?.linear_rgba.unwrap();
        assert!(first.iter().any(|p|p[0]>0. || p[1]>0.));
        world.submit_outputs(&environment,&r,1./24.,outputs)?;
        for p in world.collect(&r)?.linear_rgba.unwrap() {assert!(p[0].abs()<0.001 && p[1].abs()<0.001 && (p[2]-1.).abs()<0.001,"retimed World: {p:?}");}
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn aborted_recording_rejects_all_slots_until_reinstall() -> Result<()> {
        // Both early per-sample uploads and late compositor reads can abort an
        // exposure after retained keys advance. Exercise streaming and batching.
        let r = crate::Renderer::new()?;
        let root = std::env::temp_dir().join(format!("vork-aborted-recording-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        for name in ["a", "b"] {
            for (frame, color) in [(0, [255, 0, 0, 255]), (1, [0, 0, 255, 255])] {
                image::RgbaImage::from_pixel(4, 4, image::Rgba(color))
                    .save(root.join(format!("{name}{frame}.png")))?;
            }
        }
        for early in [false, true] {
            for samples in [1, 2] {
                let mut input = serde_json::json!({"version":2,
                    "composition":{"space":"3d","compositor":["comp"]},"render":{"resolution":[4,4],"fps":24,"settings":{"samples":samples,"integrator":"path","denoiser":null}},
                    "images":{"a":{"file":"a%d.png"},"b":{"file":"b%d.png"}},
                    "programs":{"plate":{"source":"import vork; struct Inputs {Image a; Image b;}; float4 composite(CompositeContext c, Inputs i) {return 0.5*(compositor_sample(i.a,c.uv)+compositor_sample(i.b,c.uv));}"}},
                    "materials":{"comp":{"program":"plate","inputs":{"a":{"image":"a"},"b":{"image":"b"}}}},
                    "nodes":[{"type":"camera","name":"camera"}]});
                if early {
                    if samples == 2 {
                        input["render"]["motion_blur"] = serde_json::json!({"shutter":1});
                    }
                    input["images"]["capture"] = serde_json::json!({"composition":{"compositor":["capture_mix"]},"render":{
                        "camera":"camera","resolution":[4,4]
                    }});
                    input["materials"]["capture_mix"] = input["materials"]["comp"].clone();
                    input["programs"]["capture_copy"] = serde_json::json!({"source":"import vork; struct Inputs {Image capture;}; float4 composite(CompositeContext c, Inputs i) {return compositor_sample(i.capture,c.uv);}"});
                    input["materials"]["comp"] = serde_json::json!({"program":"capture_copy","inputs":{"capture":{"image":"capture"}}});
                }
                let input: crate::Scene = serde_json::from_value(input)?;
                let scene = r.install(input.clone(), &root)?;
                assert!(scene.footage.values().all(|source| source.per_sample == early));
                let mut slot = scene.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                let mut other = scene.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                assert_eq!(!slot.image_views.is_empty(), early, "early abort covers moved capture owners");
                let outputs = crate::ReadbackOutputs { float: crate::FloatOutputs {color:true,..Default::default()},..Default::default() };
                slot.submit_outputs(&scene, &r, 0., outputs)?;
                assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().all(|p| *p == [1.,0.,0.,1.]));
                other.submit_outputs(&scene, &r, 0., outputs)?;
                std::fs::rename(root.join("b1.png"), root.join("b1.hidden"))?;
                let failure = slot.submit_outputs(&scene, &r, 1./24., outputs).unwrap_err();
                std::fs::rename(root.join("b1.hidden"), root.join("b1.png"))?;
                assert_eq!(failure.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::NotFound);
                if early && samples == 2 {
                    assert_eq!(slot.view.sample_index, 1, "one streaming sample submitted before the abort");
                }
                let queued = other.collect(&r).err().expect("queued publication must be refused");
                assert!(format!("{queued:#}").contains("publication invalidated"),
                    "aborted recording must discard queued images: {queued:#}");
                for target in [&mut slot, &mut other] {
                    let retry = target.submit_outputs(&scene, &r, 1./24., outputs);
                    assert!(retry.is_err(), "aborted recording admitted another submission (early={early}, samples={samples})");
                    let error = format!("{:#}", retry.unwrap_err());
                    assert!(error.contains("reinstall") && error.contains(&failure.root_cause().to_string()), "{error}");
                }
                let mut fresh = scene.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                assert!(fresh.submit_outputs(&scene, &r, 1./24., outputs).is_err());
                // Reinstallation is the explicit recovery boundary; the renderer
                // remains usable and restored sources must publish the new frame.
                let clean = r.install(input, &root)?;
                let mut recovered = clean.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                recovered.submit_outputs(&clean, &r, 2./24., outputs)?;
                assert!(recovered.collect(&r)?.linear_rgba.unwrap().iter().all(|p| *p == [0.,0.,1.,1.]));
            }
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires a real GPU and pinned Slang"]
    fn aborted_first_tlas_recording_cannot_be_reused() -> Result<()> {
        let r = crate::Renderer::new()?;
        let root = std::env::temp_dir().join(format!("vork-aborted-tlas-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        std::fs::write(root.join("geometry.bin"), include_bytes!("../tests/fixtures/geometry.bin"))?;
        image::RgbaImage::from_pixel(4, 4, image::Rgba([0u8,0,255,255])).save(root.join("plate0.png"))?;
        let mut input: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
        input["render"]["resolution"] = serde_json::json!([32,24]);
        input["render"]["settings"] = serde_json::json!({"samples":1,"integrator":"raster","denoiser":null});
        input["composition"]["space"] = "3d".into(); input["composition"]["compositor"] = serde_json::json!(["comp"]);
        input["images"] = serde_json::json!({"plate":{"file":"plate%d.png"}});
        input["programs"] = serde_json::json!({"plate":{"source":"import vork; struct Inputs {Image plate;}; float4 composite(CompositeContext c, Inputs i) {return 0.5*(compositor_sample(c.uv)+compositor_sample(i.plate,c.uv));}"}});
        input["materials"]["comp"] = serde_json::json!({"program":"plate","inputs":{"plate":{"image":"plate"}}});
        let input = vork_scene::v2::from_test_value(input)?;
        let scene = r.install(input, &root)?;
        assert!(!scene.footage["plate"].per_sample);
        let mut slot = scene.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        assert_eq!(slot.rays.as_ref().expect("ray-shadow scene").builds, 0);
        std::fs::rename(root.join("plate0.png"), root.join("plate.hidden"))?;
        let error = slot.submit(&scene, &r, 0.).unwrap_err();
        std::fs::rename(root.join("plate.hidden"), root.join("plate0.png"))?;
        assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::NotFound);
        assert_eq!(slot.rays.as_ref().unwrap().builds, 1, "the first TLAS build was recorded before the abort");
        let retry = slot.submit(&scene, &r, 0.);
        assert!(retry.is_err(), "retry admitted a recorded-but-unsubmitted TLAS");
        let error = format!("{:#}", retry.unwrap_err());
        assert!(error.contains("reinstall"), "{error}");
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn image_clock_uses_track_layers_for_reverse_hold_and_loop() -> Result<()> {
        let scene:crate::Scene=serde_json::from_value(serde_json::json!({"version":2,"images":{"plate":{"file":"plate.mp4"}},"nodes":[{"type":"camera"}],
            "animation":[{"loop":true,"tracks":[{"path":["images","plate","time"],"keys":[[0,2],[1,1],[2,1],[3,0]]}]}]}))?;
        let plan=crate::animation::Plan::compile(&scene,Path::new("."))?;
        for (time,expected) in [(0.,2.),(0.5,1.5),(1.5,1.),(2.5,0.5),(3.5,1.5)] {
            let mut samples=plan.samples();plan.sample_into(time,&mut samples);
            let request=vork_time::Request::Numeric(time).exact()?;
            assert!((plan.image_time_exact(&samples,&request,"plate",request.clone())?.numeric()?-expected).abs()<1e-5);
        }
        Ok(())
    }
    #[test]
    fn failed_video_reads_restart_at_the_same_request() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-footage-recovery-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let path=root.join("source.mp4");
        let status=Command::new("ffmpeg").args(["-v","error","-y","-f","lavfi","-i","testsrc2=size=16x16:rate=6:duration=2",
            "-c:v","libx264","-g","6","-keyint_min","6","-sc_threshold","0"]).arg(&path).status()?;
        ensure!(status.success(),"make recovery video fixture");
        let expected=Command::new("ffmpeg").args(["-v","error","-i"]).arg(&path)
            .args(["-fps_mode","passthrough","-f","rawvideo","-pix_fmt","rgba64le","pipe:1"]).output()?;
        ensure!(expected.status.success(),"decode recovery reference");
        let frame_bytes=16*16*8;
        // Model a decoder ending before a frame, inside a frame, or after
        // complete frames, on both forward and reverse requests. The data
        // demuxer copies the exact prefix into a real child stdout pipe.
        for (request,previous) in [(0,None),(4,None),(4,Some(5)),(10,None),(10,Some(11))] {
            for length in [0,frame_bytes/2,2*frame_bytes,2*frame_bytes+frame_bytes/2,4*frame_bytes,4*frame_bytes+frame_bytes/2] {
                if length/frame_bytes>request {continue;}
                let mut source=Video::open(&path)?;
                source.last_request=previous;
                let start=source.index.anchor(request)?.map_or(0,|(i,_)|i);
                assert_eq!(start,if request>=6 {6} else {0});
                let truncated=root.join("truncated.raw");
                std::fs::write(&truncated,&expected.stdout[start*frame_bytes..start*frame_bytes+length])?;
                let mut command=Command::new("ffmpeg");
                command.args(["-v","error","-f","data","-i"]).arg(&truncated)
                    .args(["-map","0:0","-c","copy","-f","data","pipe:1"])
                    .stdout(Stdio::piped());
                let child=DecoderProcess::start(command)?;
                let stdout=child.stdout();
                let (send, stamps) = std::sync::mpsc::channel();
                for i in start..=request {
                    let pts = source.index.pts(i)?.unwrap();
                    send.send(vork_media::PictureStamp::Displayed(pts))?;
                }
                let input = PixelInput::from_parts(Box::new(stdout), stamps, source.index.clone(), start, None);
                source.session=Some(Session {_child:child,input,next:start});
                let error=source.frame_at(request,32).unwrap_err();
                let failed_frame=start+length/frame_bytes;
                assert!(error.to_string().contains(&format!("frame {failed_frame}")),"{error:#}");
                assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(),std::io::ErrorKind::UnexpectedEof);
                assert!(source.session.is_none(),"failed decoder must be closed");
                assert!(source.frames.iter().all(|(index,_)|*index<failed_frame),"never cache a partial frame");
                // Retry the identical position without clearing state or seeking.
                let actual=source.frame_at(request,32)?.to_rgba16();
                let bytes:Vec<_>=actual.as_raw().iter().flat_map(|v|v.to_le_bytes()).collect();
                assert_eq!(bytes,expected.stdout[request*frame_bytes..(request+1)*frame_bytes]);
                assert_eq!(source.session.as_ref().unwrap().next,request+1);
            }
        }
        // An opened reader owns its source even when the authored name goes away.
        let mut source=Video::open(&path)?;
        let saved=root.join("saved.mp4");
        std::fs::rename(&path,&saved)?;
        assert!(Video::open(&path).is_err());
        let actual=source.frame_at(0,32)?.to_rgba16();
        let bytes:Vec<_>=actual.as_raw().iter().flat_map(|v|v.to_le_bytes()).collect();
        assert_eq!(bytes,expected.stdout[..frame_bytes]);
        drop(source);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn indexed_video_seeks_preserve_frames_and_bound_reverse_work() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-footage-index-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let path=root.join("long.mp4");
        let status=Command::new("ffmpeg").args(["-v","error","-y","-f","lavfi","-i","testsrc2=size=16x16:rate=30:duration=20",
            "-c:v","libx264","-g","30","-keyint_min","30","-sc_threshold","0","-bf","3","-output_ts_offset","7"]).arg(&path).status()?;
        ensure!(status.success(),"make long-GOP video fixture");
        let expected=Command::new("ffmpeg").args(["-v","error","-i"]).arg(&path)
            .args(["-fps_mode","passthrough","-f","rawvideo","-pix_fmt","rgba64le","pipe:1"]).output()?;
        ensure!(expected.status.success(),"decode video reference");
        let mut source=Video::open(&path)?;
        let mut requests:Vec<_>=(500..600).rev().collect();
        requests.extend([5,590,60,450,300,0,599,599,10]);
        for index in requests {
            let before=source.decoded;
            let request=Germ::point((Rational::from_integer(source.index.pts(index)?.unwrap().into())-Rational::from_integer(source.index.pts(0)?.unwrap().into()))*&source.timebase);
            assert_eq!(source.frame_index(&request)?,index);
            let actual=source.frame_at(source.frame_index(&request)?,32)?.to_rgba16();
            let bytes:Vec<_>=actual.as_raw().iter().flat_map(|v|v.to_le_bytes()).collect();
            assert_eq!(bytes,&expected.stdout[index*16*16*8..(index+1)*16*16*8],"seek frame {index}");
            assert!(source.decoded-before<=30,"seek {index} decoded {} frames",source.decoded-before);
            assert!(source.frames.len()<=crate::constants::FOOTAGE_DECODE_FRAMES);
        }
        drop(source);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn video_timestamps_hold_reverse_and_autorotate() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-footage-video-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        for (name,color) in [("red",[255,0,0]),("green",[0,255,0]),("blue",[0,0,255])] {
            image::RgbImage::from_pixel(8,4,image::Rgb(color)).save(root.join(format!("{name}.png")))?;
        }
        std::fs::write(root.join("frames.txt"),"file 'red.png'\nduration 0.04\nfile 'green.png'\nduration 0.16\nfile 'blue.png'\nduration 0.08\nfile 'blue.png'\n")?;
        let video=root.join("vfr.mp4");
        let status=Command::new("ffmpeg").current_dir(&root).args(["-v","error","-y","-f","concat","-safe","0","-i","frames.txt","-fps_mode","vfr","-c:v","libx264","-pix_fmt","yuv444p"]).arg(&video).status()?;
        ensure!(status.success(),"make VFR video fixture");
        let mut source=Video::open(&video)?;
        source.frame(0.,16)?;source.frame(0.04,16)?;
        let next=source.session.as_ref().unwrap().next;
        source.frame(0.,16)?;source.frame(0.04,16)?;
        assert_eq!(source.session.as_ref().unwrap().next,next,"shuffled shutter samples retain the decoder session");
        let mut pts = Vec::new();
        source.index.visit_timestamps(|t| { pts.push(t); Ok(()) })?;
        assert!(pts.windows(3).any(|t| t[1]-t[0] != t[2]-t[1]));
        for (time,channel) in [(0.,0),(0.039,0),(0.04,1),(0.08,1),(0.19,1),(10.,2),(0.,0)] {
            let pixel=source.frame(time,16)?.to_rgb8()[(0,0)];
            assert!(pixel[channel]>240,"at {time}: {pixel:?}");
        }
        let offset=root.join("offset.mp4");
        let status=Command::new("ffmpeg").args(["-v","error","-y","-itsoffset","3","-i"]).arg(&video).args(["-c","copy"]).arg(&offset).status()?;
        ensure!(status.success(),"make edit-list video fixture");
        let mut shifted=Video::open(&offset)?;
        assert_eq!(shifted.frame_index(&Germ::point(decimal("0")?))?,0);
        assert!(shifted.frame(0.08,16)?.to_rgb8()[(0,0)][1]>240);
        drop(shifted);
        let rotated=root.join("rotated.mp4");
        let status=Command::new("ffmpeg").args(["-v","error","-y","-display_rotation","90","-i"]).arg(&video).args(["-c","copy"]).arg(&rotated).status()?;
        ensure!(status.success(),"make rotated video fixture");
        let mut rotated=Video::open(&rotated)?;
        let frame=rotated.frame(0.,16)?;assert_eq!((frame.width(),frame.height()),(4,8));
        drop(rotated);drop(source);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn exr_sequence_clock_uses_first_header_and_rejects_invalid_rates() -> Result<()> {
        use exr::prelude::*;
        let root=std::env::temp_dir().join(format!("vork-exr-clock-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let write=|index,rate| -> Result<()> {
            let attributes=LayerAttributes {frames_per_second:rate,..Default::default()};
            let channels=SpecificChannels::rgb(|_:Vec2<usize>|(index as f32,0f32,0f32));
            Image::from_layer(Layer::new((1,1),attributes,Encoding::SMALL_LOSSLESS,channels)).write().to_file(root.join(format!("{index:04}.exr")))?;
            Ok(())
        };
        // A later header cannot change the sequence's clock.
        write(2,Some((120,1)))?;
        for rate in [Some((2,1)),None] {
            write(1,rate)?;
            let mut source=Source::open(&root.join("%04d.exr"))?;
            let fps=if rate.is_some() {2.} else {24.};
            assert_eq!(source.timeline(vork_time::Time::integer(24))?.iter().map(|t|t.as_f32()).collect::<Vec<_>>(),vec![0.,1./fps]);
            assert_eq!(source.frame_index_exact(&vork_time::Request::Numeric(0.04).exact()?,vork_time::Time::integer(24))?,0);
            assert_eq!(source.frame_index_exact(&vork_time::Request::Numeric(0.04).exact()?,vork_time::Time::integer(48))?,usize::from(rate.is_none()));
            for render_fps in [vork_time::Time::integer(24),vork_time::Time::integer(48)] {
                for time in [-1.,0.,0.04,0.5,100.,0.] {
                    let expected=1.+source.frame_index_exact(&vork_time::Request::Numeric(time).exact()?,render_fps)? as f32;
                    assert_eq!(source.frame(time,render_fps,16)?.to_rgb32f()[(0,0)][0],expected);
                }
                for (index,time) in source.timeline(render_fps)?.into_iter().enumerate() {assert_eq!(source.frame_index_exact(&vork_time::Request::from(&time).exact()?,render_fps)?,index);}
            }
        }
        for rate in [(0,1),(1,0),(-1,1)] {
            write(1,Some(rate))?;
            let error=Source::open(&root.join("%04d.exr")).err().context("invalid EXR rate accepted")?;
            assert!(format!("{error:#}").contains("framesPerSecond must be positive"),"{error:#}");
        }
        std::fs::remove_dir_all(root)?;Ok(())
    }

    #[test]
    fn canvas_graph_frame_uses_upright_axes_and_keeps_float_colour() -> Result<()> {
        use vork_scene::v2::WorkingColorSpace;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frame1.png");
        let mut png = png::Info::with_size(2, 1);
        png.color_type = png::ColorType::Rgb;
        // Big-endian TIFF with the orientation tag set to 6 (90° clockwise).
        png.exif_metadata = Some(std::borrow::Cow::Borrowed(
            b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0",
        ));
        let mut writer = png::Encoder::with_info(std::fs::File::create(&path)?, png)?.write_header()?;
        writer.write_chunk(png::chunk::ChunkType(*b"cICP"), &[12, 13, 0, 1])?;
        writer.write_image_data(&[255, 0, 0, 0, 0, 255])?;
        writer.finish()?;

        let mut source = Source::open(&dir.path().join("frame%d.png"))?;
        let time = vork_time::Request::Numeric(0.).exact()?;
        let fps = vork_time::Time::integer(24);
        let frame = source.frame_with_color(&time, fps, 2, None, WorkingColorSpace::Srgb, FrameColor::CanvasGraph)?;
        assert_eq!([frame.width(), frame.height()], source.dimensions()?);
        assert_eq!([frame.width(), frame.height()], [1, 2]);
        let pixels = frame.into_rgba32f();
        let red = pixels.get_pixel(0, 0).0;
        let blue = pixels.get_pixel(0, 1).0;
        assert!(red[0] > 1. && red[1] < 0., "{red:?}");
        assert!(blue[2] > 1. && blue[0].abs() < 1e-5, "{blue:?}");
        assert!(source.frame_with_color(&time, fps, 1, None, WorkingColorSpace::Srgb, FrameColor::CanvasGraph).is_err());
        Ok(())
    }

    #[test]
    fn sequence_field_width_accepts_limit_and_refuses_one_more() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let width = MAX_SEQUENCE_FIELD_DIGITS;
        let frame = dir.path().join(format!("{:0width$}.png", 1));
        std::fs::write(&frame, [])?;
        assert_eq!(sequence_in(&dir.path().join(format!("%0{width}d.png")), &Default::default())?, [frame]);
        let error = sequence_in(&dir.path().join(format!("%0{}d.png", width + 1)), &Default::default()).unwrap_err();
        assert_eq!(error.to_string(), format!("sequence field width exceeds {width} digits"));
        Ok(())
    }

    #[test]
    fn sequences_start_at_first_disk_frame_hold_ends_and_reject_holes() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-footage-sequence-{}",std::process::id()));
        std::fs::create_dir_all(&root)?;
        let dir = root.as_path();
        for n in [1001,1002] {
            image::RgbaImage::from_pixel(1,1,image::Rgba([(n-1000) as u8,0,0,255])).save(dir.join(format!("{n:04}.png")))?;
        }
        let mut source = Source::open(&dir.join("%04d.png"))?;
        for (time,expected) in [(-1.,1),(0.,1),(0.041,1),(1./24.,2),(100.,2)] {
            assert_eq!(source.frame(time,vork_time::Time::integer(24),16)?.to_rgba8()[ (0,0) ][0],expected);
        }
        std::fs::rename(dir.join("1002.png"),dir.join("1004.png"))?;
        let error = Source::open(&dir.join("%04d.png")).err().unwrap().to_string();
        assert!(error.contains("1002..1003"),"{error}");
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}

pub(crate) mod movie_upload;

/// One resident texture, updated in encoder order so several shutter samples
/// can coexist in one command submission.
pub(crate) struct Installed {
    pub name: String,
    pub time: Option<vork_time::Clock>,
    pub per_sample: bool,
    pub final_compositor: bool,
    pub view: wgpu::TextureView,
    file: Option<FileInput>,
    /// A picture of a canvas node (`images.X.render.root` names a 2D composition): drawn by Moda's engine at the
    /// node's local time instead of read from a file.
    pub canvas: Option<crate::canvas_world::Picture>,
    texture: wgpu::Texture,
    movie: Option<movie_upload::Conversion>,
    mips: crate::materials::MipChain,
}

enum UploadSource {
    Movie {
        index: Arc<vork_media::PictureIndex>,
        timebase: Rational,
        reader: Mutex<Option<FrameWorker<wgpu::Buffer>>>,
        color: movie_upload::Color,
        rows_per_binding: u32,
    },
    Sequence(Mutex<Source>),
}

fn movie_frame_index(index: &vork_media::PictureIndex, timebase: &Rational, time: &Germ) -> Result<usize> {
    index.select(|pts, origin| displayed_by(time, pts, origin, timebase))
}

/// The shared input and its validated extent. Each render lane has its own resident texture.
#[derive(Clone)]
pub(crate) struct FileInput {
    source: Arc<UploadSource>,
    upload: Upload,
}

#[derive(Clone, Copy)]
struct Upload {
    size: wgpu::Extent3d,
    max_side: u32,
    encoding: vork_scene::v2::WorkingColorSpace,
    policy: FrameColor,
    color_space: Option<vork_scene::v2::ColorSpace>,
}

fn stage_movie_rows(device: &wgpu::Device, pitch: u32, rgba: &image::ImageBuffer<image::Rgba<u16>, Vec<u16>>) -> wgpu::Buffer {
        let _stage = moda_engine::prof::span("footage.stage");
        let pitch = pitch as usize;
        let row_bytes = rgba.width() as usize * 8;
        let pixels: &[u8] = bytemuck::cast_slice(rgba.as_raw());
        crate::gpu_memory::buffer_init_with(device, "decoded movie upload", pitch * rgba.height() as usize,
            wgpu::BufferUsages::STORAGE, crate::upload::CHUNK_BYTES / pitch * pitch, |start, data| {
                let first = start / pitch * row_bytes;
                let len = data.len() / pitch * row_bytes;
                let pixels = &pixels[first..first + len];
                if row_bytes == pitch {
                    data.copy_from_slice(pixels);
                } else {
                    for (row, pixels) in pixels.chunks_exact(row_bytes).enumerate() {
                        let offset = row * pitch;
                        data.slice(offset..offset + row_bytes).copy_from_slice(pixels);
                    }
                }
            })
}

impl Upload {
    fn pitch(self) -> u32 {
        (self.size.width * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
    }

    fn read(self, source: &mut Source, index: usize) -> Result<image::DynamicImage> {
        let _decode = moda_engine::prof::span("canvas.input_decode");
        source.frame_color_at(index, self.max_side, self.color_space, self.encoding, self.policy)
    }

    fn stage_movie(self, device: &wgpu::Device, frame: image::DynamicImage) -> Result<wgpu::Buffer> {
        ensure!(frame.width() == self.size.width && frame.height() == self.size.height,
            "media frame dimensions changed; re-export every frame at the same resolution");
        let image::DynamicImage::ImageRgba16(rgba) = frame else {
            anyhow::bail!("movie decoder did not supply its RGBA16 intermediate");
        };
        Ok(stage_movie_rows(device, self.pitch(), &rgba))
    }

    fn stage(self, device: &wgpu::Device, frame: image::DynamicImage) -> Result<wgpu::Buffer> {
        ensure!(frame.width() == self.size.width && frame.height() == self.size.height,
            "media frame dimensions changed; re-export every frame at the same resolution");
        let _stage = moda_engine::prof::span("footage.stage");
        let rgba = frame.into_rgba32f();
        let pitch = self.pitch() as usize;
        let linearize = self.policy == FrameColor::Surface && !self.encoding.is_linear();
        let row_values = self.size.width as usize * 4;
        let mut packed = vec![[0u8; 2]; row_values];
        let staging = crate::gpu_memory::buffer_init_with(device, "footage upload", pitch * self.size.height as usize,
            wgpu::BufferUsages::COPY_SRC, crate::upload::CHUNK_BYTES / pitch * pitch, |start, data| {
                let first = start / pitch * row_values;
                let len = data.len() / pitch * row_values;
                for (row, pixels) in rgba.as_raw()[first..first + len].chunks_exact(row_values).enumerate() {
                    for (i, (&value, output)) in pixels.iter().zip(&mut packed).enumerate() {
                        let value = if linearize && i % 4 != 3 { crate::texture_source::decode_srgb(value) } else { value };
                        *output = crate::texture_source::media_half(value).to_bits().to_le_bytes();
                    }
                    let offset = row * pitch;
                    data.slice(offset..offset + row_values * 2).copy_from_slice(bytemuck::cast_slice(&packed));
                }
            });
        Ok(staging)
    }
}

impl FileInput {
    fn index(&self, time: &Germ, fps: vork_time::Time) -> Result<usize> {
        match self.source.as_ref() {
            UploadSource::Movie { index, timebase, .. } => movie_frame_index(index, timebase, time),
            UploadSource::Sequence(source) => source.lock().unwrap().frame_index_exact(time, fps),
        }
    }

    fn staging(&self, device: &wgpu::Device, index: usize) -> Result<wgpu::Buffer> {
        match self.source.as_ref() {
            UploadSource::Movie { reader, .. } => {
                let _wait = moda_engine::prof::span("footage.wait");
                reader.lock().unwrap().as_mut().context("movie input already finished")?.frame(index)
            }
            UploadSource::Sequence(source) => self.upload.stage(device, self.upload.read(&mut source.lock().unwrap(), index)?),
        }
    }
}

impl Installed {
    /// End external input work while the completed shot still owns GPU resources.
    pub(crate) fn finish(&mut self) {
        if let Some(file) = &self.file && let UploadSource::Movie { reader, .. } = file.source.as_ref() {
            reader.lock().unwrap().take();
        }
    }
    /// The texture a canvas's picture is drawn into each frame: its size, scene-linear with associated alpha.
    pub(crate) fn canvas(r:&crate::Renderer,name:&str,picture:crate::canvas_world::Picture)->Result<Self> {
        let [width,height]=picture.size();
        let size=wgpu::Extent3d {width,height,depth_or_array_layers:1};
        let texture=crate::gpu_memory::texture(&r.device,&wgpu::TextureDescriptor {
            label:Some("canvas picture"),size,mip_level_count:32-width.max(height).leading_zeros(),sample_count:1,
            dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba16Float,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats:&[],
        });
        let (pipelines,sampler)=crate::materials::mip_resources(r);
        let mips=crate::materials::MipChain::new(&r.device,&texture,None,&pipelines[2],sampler);
        Ok(Self {name:name.into(),time:None,per_sample:true,final_compositor:false,view:texture.create_view(&Default::default()),texture,movie:None,mips,file:None,canvas:Some(picture)})
    }
    /// A world's media image: scene-linear texels.
    pub(crate) fn new(r:&crate::Renderer,name:&str,path:&Path,time:Option<vork_time::Clock>,srgb:bool,color_space:Option<vork_scene::v2::ColorSpace>,fps:vork_time::Time,opened:&Opened)->Result<Self> {
        Self::from_source(r,name,opened.source(path)?,time,crate::texture_source::upload(srgb),FrameColor::Surface,color_space,fps)
    }
    pub(crate) fn from_canvas_source(
        r: &crate::Renderer, name: &str, source: Source, time: Option<vork_time::Clock>,
        working: vork_scene::v2::WorkingColorSpace, color_space: Option<vork_scene::v2::ColorSpace>, fps: vork_time::Time,
    ) -> Result<Self> {
        Self::from_source(r, name, source, time, working, FrameColor::CanvasGraph, color_space, fps)
    }

    /// The decoded first upload supplies the resident extent. For a canvas graph these are the displayed axes.
    fn from_source(
        r: &crate::Renderer, name: &str, mut source: Source, time: Option<vork_time::Clock>,
        upload: vork_scene::v2::WorkingColorSpace, color_policy: FrameColor,
        color_space: Option<vork_scene::v2::ColorSpace>, fps: vork_time::Time,
    ) -> Result<Self> {
        source.prepare_gpu(r);
        let instant=time.as_ref().map(vork_time::Request::from).unwrap_or(vork_time::Request::Numeric(0.)).exact()?;
        let max_side = r.device.limits().max_texture_dimension_2d;
        let (first, frame, color) = (|| {
            let _decode = moda_engine::prof::span("canvas.input_decode");
            let first = source.frame_index_exact(&instant, fps)?;
            let (frame, color) = match &mut source {
                Source::Video(video) => {
                    let color = movie_upload::Color::new(video.color_encoding(color_space)?, upload, color_policy);
                    (video.frame_at(first, max_side)?, Some(color))
                }
                Source::Sequence { .. } => (
                    source.frame_color_at(first, max_side, color_space, upload, color_policy)?, None,
                ),
            };
            Ok((first, frame, color))
        })().map_err(|error| crate::texture_source::for_image(error, name))?;
        let upload = Upload {
            size: wgpu::Extent3d { width: frame.width(), height: frame.height(), depth_or_array_layers: 1 },
            max_side, encoding: upload, policy: color_policy, color_space,
        };
        let source = match &source {
            Source::Video(video) => {
                let rows_per_binding = movie_upload::rows_per_binding(
                    &r.device.limits(), upload.pitch(), upload.size.height,
                ).map_err(|error| crate::texture_source::for_image(error, name))?;
                let index = video.index.clone();
                let available = index.clone();
                let timebase = video.timebase.clone();
                let device = r.device.clone();
                let mut first_frame = Some(frame);
                let reader = FrameWorker::spawn(
                    "movie texture", Some(first), None,
                    move |index| {
                        let Source::Video(video) = &mut source else { unreachable!() };
                        let frame = first_frame.take().map_or_else(|| {
                            let _decode = moda_engine::prof::span("canvas.input_decode");
                            video.frame_at(index, upload.max_side)
                        }, Ok)?;
                        upload.stage_movie(&device, frame)
                    },
                    move |index| available.pts(index).is_ok_and(|pts| pts.is_some()),
                )?;
                UploadSource::Movie { index, timebase, reader: Mutex::new(Some(reader)), color: color.unwrap(), rows_per_binding }
            }
            Source::Sequence { .. } => UploadSource::Sequence(Mutex::new(source)),
        };
        let file = FileInput { source: Arc::new(source), upload };
        Ok(Self::from_file(r, name, time, &file))
    }

    pub(crate) fn file_input(&self) -> FileInput {
        self.file.as_ref().expect("a file input").clone()
    }

    /// A private upload texture for this lane. The lanes share prepared frames.
    pub(crate) fn from_file(r: &crate::Renderer, name: &str, time: Option<vork_time::Clock>, file: &FileInput) -> Self {
        let size = file.upload.size;
        let color = match file.source.as_ref() {
            UploadSource::Movie { color, rows_per_binding, .. } => Some((*color, *rows_per_binding)),
            UploadSource::Sequence(_) => None,
        };
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT;
        if color.is_some() {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let texture=crate::gpu_memory::texture(&r.device,&wgpu::TextureDescriptor {
            label:Some("footage image"),size,mip_level_count:32-size.width.max(size.height).leading_zeros(),sample_count:1,
            dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba16Float,
            usage,
            view_formats:&[],
        });
        let (pipelines,sampler)=crate::materials::mip_resources(r);
        let mips=crate::materials::MipChain::new(&r.device,&texture,None,&pipelines[2],sampler);
        let movie = color.map(|(color, rows_per_binding)| {
            movie_upload::Conversion::new(r, &texture, color, file.upload.pitch(), rows_per_binding)
        });
        Self {name:name.into(),time,per_sample:true,final_compositor:false,view:texture.create_view(&Default::default()),
            texture,movie,mips,file:Some(file.clone()),canvas:None}
    }
    /// Resolve a canvas's owning node before either sample or compositor publication.
    pub(crate) fn canvas_instant(&self,s:&crate::InstalledScene,samples:&crate::animation::Samples,request:&Germ)->Result<Option<Germ>> {
        let picture=self.canvas.as_ref().expect("canvas picture");
        let node=s.nodes.iter().position(|n|n.node.name==picture.node())
            .with_context(||format!("image {}: canvas node {:?} is not installed",self.name,picture.node()))?;
        s.animation.canvas_picture_instant(samples,request,&self.name,node)
    }
    /// Decoded media has source frames; a canvas has a continuous, sided local instant.
    /// Absence is a publication too, distinct from both a picture and an invalidated key.
    pub(crate) fn sample_key(&self,time:Option<&Germ>,fps:vork_time::Time)->Result<Vec<u8>> {
        let Some(time)=time else {return Ok(vec![0])};
        let mut key=Vec::new();
        match &self.file {
            Some(file)=>{
                key.push(1);
                key.extend_from_slice(&(file.index(time, fps)? as u64).to_le_bytes());
            }
            None=>{
                key.push(2);
                if let Some(samples) = self.canvas.as_ref().and_then(|picture| picture.sample_budget()) {
                    key.extend_from_slice(&samples.to_le_bytes());
                }
                time.append_key(&mut key);
            }
        }
        Ok(key)
    }
    /// `errors` is the owning frame's shader diagnostics: a canvas picture's view reports a non-finite result
    /// there, so the frame refuses it where it is collected and the picture needs no read-back of its own.
    pub(crate) fn encode(&self,r:&crate::Renderer,encoder:&mut wgpu::CommandEncoder,time:Option<&Germ>,fps:vork_time::Time,errors:Option<&wgpu::Buffer>)->Result<Option<crate::canvas::FramePaintErrors>> {
        let Some(time)=time else {
            for mip in 0..self.texture.mip_level_count() {
                let view=self.texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level:mip,mip_level_count:Some(1),..Default::default()
                });
                let _pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label:Some("absent canvas picture"),
                    color_attachments:&[Some(wgpu::RenderPassColorAttachment {
                        view:&view,resolve_target:None,depth_slice:None,
                        ops:wgpu::Operations {load:wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),store:wgpu::StoreOp::Store},
                    })],..Default::default()
                });
            }
            return Ok(None);
        };
        if let Some(picture)=&self.canvas {
            let level_zero=self.texture.create_view(&wgpu::TextureViewDescriptor {mip_level_count:Some(1),..Default::default()});
            let paints = picture.encode(r,encoder,&vork_time::Request::Exact(time.clone()),&level_zero,errors)?;
            self.mips.encode(encoder,None);
            return Ok(paints);
        }
        let file = self.file.as_ref().expect("a file source");
        let index = file.index(time, fps)?;
        let staging = file.staging(&r.device, index)
            .map_err(|error| crate::texture_source::for_image(error, &self.name))?;
        // Publish at the sample that consumes the picture. A queue write would
        // publish future pictures too early when several shutter samples share a submit.
        if let Some(movie) = &self.movie {
            movie.encode(&r.device, encoder, &staging);
        } else {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0, bytes_per_row: Some(file.upload.pitch()), rows_per_image: Some(self.texture.height()),
                    },
                },
                self.texture.as_image_copy(),
                self.texture.size(),
            );
        }
        self.mips.encode(encoder,None);
        Ok(None)
    }
}

#[cfg(test)]
mod oracle;
