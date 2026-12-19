//! Host observations for a kept request. The reader that produces a value also
//! owns the operation that can reproduce it. An unscoped one-shot reads live.
use std::{
    any::{Any, type_name},
    cell::RefCell,
    collections::BTreeMap,
    fmt,
    hash::{Hash, Hasher},
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

/// Preserve native errors (including errno) and Rust errors with custom messages.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ReadError {
    raw: Option<i32>,
    kind: io::ErrorKind,
    message: String,
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        Self {
            raw: e.raw_os_error(),
            kind: e.kind(),
            message: e.to_string(),
        }
    }
}
impl ReadError {
    pub fn error(&self) -> io::Error {
        match self.raw {
            Some(code) => io::Error::from_raw_os_error(code),
            None => io::Error::new(self.kind, self.message.clone()),
        }
    }
}

#[cfg(windows)]
fn windows_file_identity(file: &std::fs::File) -> io::Result<Option<(u64, u128)>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
    };
    let mut info = FILE_ID_INFO::default();
    // SAFETY: the live file owns the handle and info is a writable,
    // correctly sized FILE_ID_INFO for the requested information class.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut info).cast(),
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let index = u128::from_le_bytes(info.FileId.Identifier);
    Ok((index != 0).then_some((info.VolumeSerialNumber, index)))
}

/// An open file's OS-level `(volume, file_index)` identity, or `None` when the
/// filesystem cannot supply a nonzero identity.
pub fn file_identity(file: &std::fs::File, metadata: &std::fs::Metadata) -> Option<(u64, u128)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = file;
        (metadata.ino() != 0).then_some((metadata.dev(), metadata.ino().into()))
    }
    #[cfg(windows)]
    {
        let _ = metadata;
        windows_file_identity(file).ok().flatten()
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, metadata);
        None
    }
}

/// Resolve `path` (following symlinks) to its OS-level `(volume, file_index)`
/// identity. Returns `Ok(None)` when `path` does not exist or its filesystem
/// supplies no nonzero identity; other I/O errors are propagated.
pub fn path_file_identity(path: &Path) -> io::Result<Option<(u64, u128)>> {
    let identity: io::Result<Option<(u64, u128)>> = (|| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let metadata = std::fs::metadata(path)?;
            Ok((metadata.ino() != 0).then_some((metadata.dev(), metadata.ino().into())))
        }
        #[cfg(windows)]
        {
            let file = std::fs::File::open(path)?;
            windows_file_identity(&file)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = std::fs::metadata(path)?;
            Ok(None)
        }
    })();
    match identity {
        Ok(id) => Ok(id),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

#[derive(Clone, Debug)]
pub struct FileSignal {
    file: Arc<std::fs::File>,
    witness: FileWitness,
}

/// A receipt keeps only the binding proved by the completed read. The change
/// tick must have ended before the read began. Even reuse of the same inode
/// after that point creates a new ctime, regardless of a restored mtime.
#[derive(Clone, Debug)]
pub struct FileWitness {
    target: PathBuf,
    version: FileStat,
    observed_ns: i128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStat {
    device: u64,
    inode: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}
const SECOND_NS: i128 = 1_000_000_000;

impl FileStat {
    fn proof_after_ns(&self) -> i128 {
        // Infer precision from this inode, including ext filesystems with old
        // inode formats. Whole-second stamps are ambiguous (FAT has a two-second
        // tick). Even fractional stamps can come from a coarse kernel clock.
        let granularity = if self.modified.1 == 0 || self.changed.1 == 0 {
            2 * SECOND_NS
        } else {
            SECOND_NS
        };
        let (sec, nsec) = self.modified.max(self.changed);
        i128::from(sec) * SECOND_NS + i128::from(nsec) + granularity
    }

    fn read(meta: std::fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            (meta.ino() != 0 && (meta.is_file() || meta.is_dir())).then(|| Self {
                device: meta.dev(), inode: meta.ino(), size: meta.size(),
                modified: (meta.mtime(), meta.mtime_nsec()), changed: (meta.ctime(), meta.ctime_nsec()),
            })
        }
        #[cfg(not(unix))]
        { let _ = meta; None }
    }
}
impl FileSignal {
    pub fn open(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let target = path.canonicalize().ok()?;
            FileStat::read(target.metadata().ok()?)?;
            let file = std::fs::File::options().read(true).custom_flags(libc::O_NONBLOCK).open(&target).ok()?;
            Self::held(&target, Arc::new(file))
        }
        #[cfg(not(unix))]
        { let _ = path; None }
    }
    pub fn held(path: &Path, file: Arc<std::fs::File>) -> Option<Self> {
        // Sample before collecting metadata and reading the value. Waiting in
        // between looks cannot make an earlier ambiguous observation conclusive.
        let elapsed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?;
        let observed_ns = i128::try_from(elapsed.as_nanos()).ok()?;
        let version = FileStat::read(file.metadata().ok()?)?;
        Some(Self { file, witness: FileWitness { target: path.canonicalize().ok()?, version, observed_ns } })
    }
    fn into_witness(self) -> Option<FileWitness> {
        self.matches_file().then_some(self.witness)
    }
    fn matches_file(&self) -> bool {
        self.file.metadata().ok().and_then(FileStat::read) == Some(self.witness.version)
    }
    pub fn target(&self) -> &Path { &self.witness.target }
    pub fn file(&self) -> &std::fs::File { &self.file }
    pub fn refreshed(&self, path: &Path) -> Option<Self> {
        let next = Self::held(&self.witness.target, self.file.clone())?;
        next.witness.matches_binding(path).then_some(next)
    }
    pub fn current(&self, path: &Path) -> bool {
        self.matches_file() && self.witness.current(path)
    }
    /// Identify a racily clean file binding for a host-local cache. Re-observe
    /// the path before reusing the cached value.
    pub fn binding_stamp(&self, path: &Path) -> Option<blake3::Hash> {
        if !self.current(path) {
            return None;
        }
        let mut hash = blake3::Hasher::new();
        hash.update(self.witness.target.as_os_str().as_encoded_bytes());
        let FileStat { device, inode, size, modified, changed } = self.witness.version;
        for field in [device, inode, size] {
            hash.update(&field.to_le_bytes());
        }
        for (seconds, nanos) in [modified, changed] {
            hash.update(&seconds.to_le_bytes());
            hash.update(&nanos.to_le_bytes());
        }
        Some(hash.finalize())
    }
}

impl FileWitness {
    pub fn current(&self, path: &Path) -> bool {
        self.observed_ns > self.version.proof_after_ns() && self.matches_binding(path)
    }
    fn matches_binding(&self, path: &Path) -> bool {
        path.metadata().ok().and_then(FileStat::read) == Some(self.version)
            && path.canonicalize().is_ok_and(|target| target == self.target)
    }
}

pub trait Query: Send + Sync + 'static {
    type Value: Clone + Eq + Hash + Send + Sync;
    fn key(&self) -> &Path;
    fn read(&self) -> io::Result<Self::Value>;
    fn signal(&self) -> Option<FileSignal> { None }
    fn read_bound(&self, _signal: Option<&FileSignal>) -> io::Result<Self::Value> {
        self.read()
    }
    fn unchanged(&self, signal: &FileWitness, _value: &Self::Value) -> bool {
        signal.current(self.key())
    }

}

type Key = (&'static str, PathBuf);
trait Witness: Any + Send + Sync {
    fn agrees(&self, other: &dyn Witness) -> bool;
    fn current(&self) -> bool;
    fn live_hash(&self, hash: &mut Stamp);
    fn as_any(&self) -> &dyn Any;
}
struct Observation<Q: Query> {
    query: Q,
    signal: Mutex<Option<FileWitness>>,
    result: Result<Q::Value, ReadError>,
}
impl<Q: Query> Witness for Observation<Q> {
    fn agrees(&self, other: &dyn Witness) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|observed| self.result == observed.result)
    }
    fn current(&self) -> bool {
        self.with_live_result(|live| live == &self.result)
    }
    fn live_hash(&self, hash: &mut Stamp) {
        self.with_live_result(|live| live.hash(hash))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
impl<Q: Query> Observation<Q> {
    fn with_live_result<T>(&self, visit: impl FnOnce(&Result<Q::Value, ReadError>) -> T) -> T {
        let mut signal = self.signal.lock().unwrap();
        if signal.as_ref().zip(self.result.as_ref().ok())
            .is_some_and(|(signal, value)| self.query.unchanged(signal, value)) {
            return visit(&self.result);
        }
        let candidate = self.query.signal();
        let result = self.query.read_bound(candidate.as_ref()).map_err(ReadError::from);
        if result == self.result {
            *signal = candidate.and_then(FileSignal::into_witness).filter(|signal| result.as_ref().is_ok_and(|value| self.query.unchanged(signal, value)));
        }
        visit(&result)
    }
}
struct Stamp(blake3::Hasher);
impl Hasher for Stamp {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
    fn finish(&self) -> u64 {
        u64::from_le_bytes(self.0.finalize().as_bytes()[..8].try_into().unwrap())
    }
}

#[derive(Clone, Default)]
pub struct Receipt(Arc<Mutex<BTreeMap<Key, Arc<dyn Witness>>>>, Option<ExportBytes>);

/// Per-export inputs, either retained or verified against their admitted digest.
#[derive(Clone, Default)]
pub struct ExportBytes(Arc<Mutex<ByteInputs>>);

#[derive(Default)]
struct ByteInputs {
    sealed: bool,
    assets: std::collections::BTreeSet<PathBuf>,
    canonical: BTreeMap<PathBuf, Option<PathBuf>>,
    kinds: BTreeMap<PathBuf, Option<bool>>,
    directories: BTreeMap<PathBuf, Result<Arc<[PathBuf]>, ReadError>>,
    files: BTreeMap<PathBuf, Result<Retained, ReadError>>,
    non_regular: std::collections::BTreeSet<PathBuf>,
    reopen_sizes: BTreeMap<PathBuf, u64>,
    retained_reopenable: usize,
    digests: BTreeMap<PathBuf, blake3::Hash>,
    pinned: BTreeMap<PathBuf, PinnedFile>,
    private: BTreeMap<PathBuf, Arc<PrivateInput>>,
    decoded_only: std::collections::BTreeSet<PathBuf>,
    /// Captures of streamed files kept for a later reader of the same export.
    captures: BTreeMap<(PathBuf, std::any::TypeId), Arc<Mutex<Option<Arc<dyn std::any::Any + Send + Sync>>>>>,
}

/// A file's bytes kept by an export. A sequence member kept only to be cheap
/// to reopen is charged to the reopenable budget, and the charge leaves with
/// the bytes, whatever reader drops them.
#[derive(Clone)]
struct Retained {
    bytes: Arc<[u8]>,
    reopenable: bool,
}

impl ByteInputs {
    /// Drop a file's kept bytes, returning any charge to the reopenable budget.
    fn release(&mut self, key: &Path) {
        if let Some(Ok(Retained { bytes, reopenable: true })) = self.files.remove(key) {
            self.retained_reopenable -= bytes.len();
        }
    }

    /// Release a decoder's reopenable backing only if it is still the kept
    /// one: another reader may have released or replaced it meanwhile.
    fn release_kept(&mut self, key: &Path, bytes: &Arc<[u8]>) {
        if matches!(self.files.get(key), Some(Ok(kept)) if kept.reopenable && Arc::ptr_eq(&kept.bytes, bytes)) {
            self.release(key);
        }
    }
}

/// What a decoder made from one stream of a file, with the digest of the
/// whole file, which the stream's owner computed or verified.
#[derive(Debug)]
pub struct Streamed<T> {
    pub value: T,
    pub digest: blake3::Hash,
}

static PRIVATE_DIRS: std::sync::LazyLock<Mutex<std::collections::BTreeSet<PathBuf>>> =
    std::sync::LazyLock::new(Mutex::default);

/// A descriptor-based decoder can open this private name after the author
/// replaces or removes the input. The directory lives as long as any reader.
pub struct PrivateInput {
    _dir: tempfile::TempDir,
    pub path: PathBuf,
}

impl PrivateInput {
    fn new(directory: tempfile::TempDir, path: PathBuf) -> Self {
        PRIVATE_DIRS.lock().unwrap_or_else(|error| error.into_inner()).insert(directory.path().to_path_buf());
        Self { _dir: directory, path }
    }
}

impl Drop for PrivateInput {
    fn drop(&mut self) {
        PRIVATE_DIRS.lock().unwrap_or_else(|error| error.into_inner()).remove(self._dir.path());
    }
}

/// Remove live private export directories before a direct process exit
/// (`_exit` / `std::process::exit`) that skips Rust destructors.
pub fn remove_private_inputs_for_exit() {
    let dirs: Vec<_> = std::mem::take(&mut *PRIVATE_DIRS.lock().unwrap_or_else(|error| error.into_inner()))
        .into_iter()
        .collect();
    for dir in dirs {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PinnedStamp {
    size: u64,
    #[cfg(unix)]
    modified: (i64, i64),
    #[cfg(not(unix))]
    modified: Option<std::time::SystemTime>,
}

impl PinnedStamp {
    fn of(metadata: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self { size: metadata.len(), modified: (metadata.mtime(), metadata.mtime_nsec()) }
        }
        #[cfg(not(unix))]
        {
            Self { size: metadata.len(), modified: metadata.modified().ok() }
        }
    }
}

#[derive(Clone)]
struct PinnedFile {
    file: Arc<std::fs::File>,
    stamp: PinnedStamp,
}

struct PositionalReader {
    file: Arc<std::fs::File>,
    offset: u64,
}

impl io::Read for PositionalReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            #[cfg(unix)]
            let result = std::os::unix::fs::FileExt::read_at(&*self.file, buf, self.offset);
            #[cfg(windows)]
            let result = std::os::windows::fs::FileExt::seek_read(&*self.file, buf, self.offset);
            #[cfg(not(any(unix, windows)))]
            let result = {
                use io::Seek;
                let mut file = &*self.file;
                file.seek(io::SeekFrom::Start(self.offset))?;
                file.read(buf)
            };
            match result {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Ok(count) => {
                    self.offset += count as u64;
                    return Ok(count);
                }
                Err(error) => return Err(error),
            }
        }
    }
}

fn open_pinned_regular_file(path: &Path) -> io::Result<std::fs::File> {
    if !path.metadata()?.is_file() { return Err(not_regular(path)); }
    let mut options = std::fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ};
        // Omit FILE_SHARE_WRITE so in-place writes are rejected while pinned.
        options.share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() { return Err(not_regular(path)); }
    Ok(file)
}

fn hash_pinned_file(path: &Path, file: &Arc<std::fs::File>) -> io::Result<(PinnedStamp, blake3::Hash)> {
    use io::Read;
    let before = PinnedStamp::of(&file.metadata()?);
    let mut reader = PositionalReader { file: file.clone(), offset: 0 };
    let mut hash = blake3::Hasher::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    let after = PinnedStamp::of(&file.metadata()?);
    if reader.offset != before.size || after != before {
        return Err(io::Error::other(format!("input changed during export: {}", path.display())));
    }
    Ok((after, hash.finalize()))
}

fn read_pinned_verified<T, E: From<io::Error>>(
    path: &Path, pinned: &PinnedFile, digest: blake3::Hash, scratch: &mut [u8],
    consume: impl FnOnce(&mut dyn io::Read, u64, &mut [u8]) -> Result<T, E>,
) -> Result<T, E> {
    use io::Read;
    let changed = || io::Error::other(format!("input changed during export: {}", path.display()));
    let size = pinned.stamp.size;
    if PinnedStamp::of(&pinned.file.metadata()?) != pinned.stamp {
        return Err(changed().into());
    }
    let mut source = PositionalReader { file: pinned.file.clone(), offset: 0 };
    let mut reader = HashingReader { source: (&mut source).take(size), hash: blake3::Hasher::new() };
    let result = consume(&mut reader, size, scratch);
    drain(&mut reader, scratch)?;
    if reader.source.limit() != 0 || reader.hash.finalize() != digest
        || source.read(&mut scratch[..1])? != 0
        || PinnedStamp::of(&pinned.file.metadata()?) != pinned.stamp
    {
        return Err(changed().into());
    }
    result
}

fn copy_hashed(mut input: impl io::Read, mut output: impl io::Write) -> io::Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0; 65536];
    loop {
        let count = match input.read(&mut buffer) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 { return Ok(hash.finalize()); }
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
    }
}

fn not_regular(path: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput,
        format!("{} is not a regular file; restore a readable regular file or correct its path", path.display()))
}

/// The pathname check avoids opening special devices. On Unix the descriptor
/// check and nonblocking open also cover replacement between check and open.
pub fn open_regular_file(path: &Path) -> io::Result<std::fs::File> {
    if !path.metadata()?.is_file() { return Err(not_regular(path)); }
    let mut options = std::fs::File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() { return Err(not_regular(path)); }
    Ok(file)
}

struct HashingReader<R> {
    source: R,
    hash: blake3::Hasher,
}

impl<R: io::Read> io::Read for HashingReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.source.read(bytes)?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
}

fn drain(reader: &mut dyn io::Read, scratch: &mut [u8]) -> io::Result<()> {
    loop {
        match reader.read(scratch) {
            Ok(0) => return Ok(()),
            Ok(_) => (),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
            Err(error) => return Err(error),
        }
    }
}

fn reopen_verified<T, E: From<io::Error>>(
    path: &Path, size: u64, digest: blake3::Hash, scratch: &mut [u8],
    consume: impl FnOnce(&mut dyn io::Read, u64, &mut [u8]) -> Result<T, E>,
) -> Result<T, E> {
    use io::Read;
    let changed = || io::Error::other(format!("input changed during export: {}", path.display()));
    let mut file = open_regular_file(path).map_err(|error| io::Error::other(format!("{}: {error}", changed())))?;
    if file.metadata()?.len() != size {
        return Err(changed().into());
    }
    let mut reader = HashingReader { source: (&mut file).take(size), hash: blake3::Hasher::new() };
    let result = consume(&mut reader, size, scratch);
    // The decoder may stop at the end of a selected range. Verify the rest
    // before releasing its result, and check for growth past the read limit.
    drain(&mut reader, scratch)?;
    if reader.source.limit() != 0 || reader.hash.finalize() != digest ||
        file.read(&mut scratch[..1])? != 0 {
        return Err(changed().into());
    }
    result
}

impl fmt::Debug for ExportBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inputs = self.0.lock().unwrap();
        f.debug_struct("ExportBytes").field("sealed", &inputs.sealed)
            .field("paths", &inputs.digests.len()).finish_non_exhaustive()
    }
}

// An identified CLI invocation owns its process. Any worker that enters an
// authored-file loader without inheriting a receipt still gets this reader.
static COMMAND_INPUTS: std::sync::OnceLock<Mutex<Option<ExportBytes>>> = std::sync::OnceLock::new();

pub struct ExportCommand { _private: () }

impl ExportCommand {
    pub fn enter() -> io::Result<Self> {
        let mut owner = COMMAND_INPUTS.get_or_init(Default::default).lock().unwrap();
        if owner.is_some() { return Err(io::Error::other("an identified command already owns this process")); }
        *owner = Some(ExportBytes::default());
        Ok(Self { _private: () })
    }
}

impl Drop for ExportCommand {
    fn drop(&mut self) { COMMAND_INPUTS.get().unwrap().lock().unwrap().take(); }
}

thread_local! {
    static OBSERVED_ASSETS: RefCell<Option<std::collections::BTreeSet<PathBuf>>> = const { RefCell::new(None) };
}

/// Observe the byte inputs of one synchronous consumer, including already pinned files.
pub fn observe_assets<T>(consume: impl FnOnce() -> T) -> (T, std::collections::BTreeSet<PathBuf>) {
    struct Restore(Option<std::collections::BTreeSet<PathBuf>>);
    impl Drop for Restore {
        fn drop(&mut self) { OBSERVED_ASSETS.with(|paths| paths.replace(self.0.take())); }
    }
    let _restore = Restore(OBSERVED_ASSETS.with(|paths| paths.replace(Some(Default::default()))));
    let value = consume();
    let paths = OBSERVED_ASSETS.with(|paths| paths.take().unwrap());
    (value, paths)
}

fn observe_asset(path: &Path) {
    OBSERVED_ASSETS.with(|paths| {
        if let Some(paths) = paths.borrow_mut().as_mut() { paths.insert(path.to_owned()); }
    });
}

impl ExportBytes {
    /// Keep small frames cheap to reopen while bounding the aggregate cost of
    /// arbitrarily long sequences, even if every frame fits the per-file limit.
    const RETAIN_PER_FILE: usize = 1024 * 1024;
    const RETAIN_TOTAL: usize = 16 * Self::RETAIN_PER_FILE;

    pub fn admit_reopenable(&self, path: &Path) -> io::Result<()> {
        use io::Read;
        let key = std::path::absolute(path)?;
        observe_asset(&key);
        let mut inputs = self.0.lock().unwrap();
        if inputs.non_regular.contains(&key) { return Err(not_regular(path)); }
        if let Some(bytes) = inputs.files.get(&key) {
            bytes.as_ref().map_err(ReadError::error)?;
        }
        if inputs.digests.contains_key(&key) && (!inputs.sealed || inputs.assets.contains(&key)) {
            inputs.assets.insert(key);
            return Ok(());
        }
        if inputs.sealed {
            return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
        }
        let mut file = open_regular_file(path)?;
        let limit = Self::RETAIN_PER_FILE.min(Self::RETAIN_TOTAL - inputs.retained_reopenable) as u64;
        let mut bytes = Vec::new();
        let retain = file.metadata()?.len() <= limit;
        if retain {
            file.by_ref().take(limit + 1).read_to_end(&mut bytes)?;
        }
        let digest = if retain && bytes.len() as u64 <= limit {
            inputs.retained_reopenable += bytes.len();
            inputs.reopen_sizes.insert(key.clone(), bytes.len() as u64);
            let digest = blake3::hash(&bytes);
            inputs.files.insert(key.clone(), Ok(Retained { bytes: bytes.into(), reopenable: true }));
            digest
        } else {
            // Hash the prefix already read if the file grew past the limit.
            let mut hash = blake3::Hasher::new();
            let size = io::copy(&mut io::Cursor::new(bytes).chain(file), &mut hash)?;
            inputs.reopen_sizes.insert(key.clone(), size);
            hash.finalize()
        };
        inputs.digests.insert(key.clone(), digest);
        inputs.assets.insert(key);
        Ok(())
    }

    pub fn read(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        self.read_input(path, false, true)
    }

    pub fn read_regular(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        self.read_input(path, true, true)
    }

    /// The normalized scene and effective settings cover these documents.
    pub fn parsed_document(&self, path: &Path) -> io::Result<Arc<[u8]>> {
        self.read_input(path, false, false)
    }

    fn read_input(&self, path: &Path, regular: bool, raw_identity: bool) -> io::Result<Arc<[u8]>> {
        let key = std::path::absolute(path)?;
        let mut inputs = self.0.lock().unwrap();
        if raw_identity {
            observe_asset(&key);
            if inputs.sealed && !inputs.assets.contains(&key) {
                return Err(io::Error::other(format!("{} was not admitted as a byte input", path.display())));
            }
            if !inputs.sealed { inputs.assets.insert(key.clone()); }
        }
        if regular && inputs.non_regular.contains(&key) { return Err(not_regular(path)); }
        if let Some(retained) = inputs.files.get(&key) {
            return retained.as_ref().map(|retained| retained.bytes.clone()).map_err(ReadError::error);
        }
        if let Some(copy) = inputs.private.get(&key) {
            return std::fs::read(&copy.path).map(Arc::from);
        }
        if let Some(pinned) = inputs.pinned.get(&key).cloned() {
            let digest = inputs.digests[&key];
            drop(inputs);
            let mut bytes = Vec::new();
            read_pinned_verified(&key, &pinned, digest, &mut [0; 8192], |reader, _, _| io::copy(reader, &mut bytes))?;
            return Ok(bytes.into());
        }
        if let Some(&size) = inputs.reopen_sizes.get(&key) {
            let digest = inputs.digests[&key];
            drop(inputs);
            let mut bytes = Vec::new();
            reopen_verified(&key, size, digest, &mut [0; 8192], |reader, _, _| io::copy(reader, &mut bytes))?;
            return Ok(bytes.into());
        }
        if inputs.sealed {
            return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
        }
        let bytes = (|| -> io::Result<Arc<[u8]>> {
            let file = if regular { open_regular_file(path)? } else { std::fs::File::open(path)? };
            if !regular && !file.metadata()?.is_file() { inputs.non_regular.insert(key.clone()); }
            let mut bytes = Vec::new();
            let digest = copy_hashed(file, &mut bytes)?;
            inputs.digests.insert(key.clone(), digest);
            Ok(bytes.into())
        })().map_err(ReadError::from);
        inputs.files.insert(key, bytes.clone().map(|bytes| Retained { bytes, reopenable: false }));
        bytes.map_err(|error| error.error())
    }

    pub fn private_file(&self, path: &Path) -> io::Result<Arc<PrivateInput>> {
        self.capture_private_file(path, true)
    }

    /// Pin shared bytes before either consumer reads them. The decoder
    /// admits the whole file later, if it actually uses the source.
    pub fn pin_private_file(&self, path: &Path) -> io::Result<Arc<PrivateInput>> {
        self.capture_private_file(path, false)
    }

    fn capture_private_file(&self, path: &Path, whole_asset: bool) -> io::Result<Arc<PrivateInput>> {
        let key = std::path::absolute(path)?;
        if whole_asset { observe_asset(&key); }
        let mut inputs = self.0.lock().unwrap();
        if inputs.non_regular.contains(&key) { return Err(not_regular(path)); }
        if let Some(copy) = inputs.private.get(&key).cloned() {
            if whole_asset {
                if inputs.sealed && !inputs.assets.contains(&key) {
                    return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
                }
                inputs.assets.insert(key);
            }
            return Ok(copy);
        }
        if inputs.sealed {
            return Err(io::Error::other(format!("{} has no admitted decoder backing", path.display())));
        }
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o700));
        }
        let directory = builder.tempdir()?;
        let name = path.file_name().ok_or(io::ErrorKind::InvalidInput)?;
        let backing = directory.path().join(name);
        let mut output = std::fs::File::create_new(&backing)?;
        let digest = if let Some(retained) = inputs.files.get(&key) {
            use io::Write;
            output.write_all(&retained.as_ref().map_err(ReadError::error)?.bytes)?;
            inputs.digests[&key]
        } else if let Some(pinned) = inputs.pinned.get(&key).cloned() {
            let digest = inputs.digests[&key];
            read_pinned_verified(&key, &pinned, digest, &mut [0; 65536], |reader, _, _| io::copy(reader, &mut output))?;
            digest
        } else if let Some(&size) = inputs.reopen_sizes.get(&key) {
            let digest = inputs.digests[&key];
            reopen_verified(&key, size, digest, &mut [0; 8192], |reader, _, _| io::copy(reader, &mut output))?;
            digest
        } else {
            copy_hashed(open_regular_file(path)?, &mut output)?
        };
        if whole_asset { inputs.assets.insert(key.clone()); }
        let copy = Arc::new(PrivateInput::new(directory, backing));
        inputs.digests.insert(key.clone(), digest);
        inputs.private.insert(key.clone(), copy.clone());
        inputs.release(&key);
        inputs.reopen_sizes.remove(&key);
        Ok(copy)
    }

    /// Pin an immutable regular file by open handle without copying it to
    /// temporary storage. Atomic replacement or unlink leaves the handle on
    /// the admitted inode; [`Self::verify_pinned`] checks for in-place writes.
    pub fn pinned_file(&self, path: &Path) -> io::Result<Arc<std::fs::File>> {
        let key = std::path::absolute(path)?;
        observe_asset(&key);
        let known_digest = {
            let mut inputs = self.0.lock().unwrap();
            if inputs.non_regular.contains(&key) { return Err(not_regular(path)); }
            if let Some(pinned) = inputs.pinned.get(&key).cloned() {
                if inputs.sealed && !inputs.assets.contains(&key) {
                    return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
                }
                inputs.assets.insert(key);
                return Ok(pinned.file);
            }
            if let Some(copy) = inputs.private.get(&key).cloned() {
                if inputs.sealed && !inputs.assets.contains(&key) {
                    return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
                }
                let file = Arc::new(open_pinned_regular_file(&copy.path)?);
                let stamp = PinnedStamp::of(&file.metadata()?);
                inputs.assets.insert(key.clone());
                inputs.pinned.insert(key, PinnedFile { file: file.clone(), stamp });
                return Ok(file);
            }
            if inputs.sealed {
                return Err(io::Error::other(format!("{} has no admitted file handle", path.display())));
            }
            inputs.digests.get(&key).copied()
        };
        let file = Arc::new(open_pinned_regular_file(path)?);
        let (stamp, digest) = hash_pinned_file(path, &file)?;
        if known_digest.is_some_and(|known| known != digest) {
            return Err(io::Error::other(format!("input changed during export: {}", path.display())));
        }
        let mut inputs = self.0.lock().unwrap();
        if inputs.sealed && !inputs.assets.contains(&key) {
            return Err(io::Error::other(format!("{} was not admitted for export", path.display())));
        }
        if inputs.digests.get(&key).is_some_and(|known| *known != digest) {
            return Err(io::Error::other(format!("input changed during export: {}", path.display())));
        }
        if let Some(existing) = inputs.pinned.get(&key).cloned() {
            inputs.assets.insert(key);
            return Ok(existing.file);
        }
        inputs.digests.insert(key.clone(), digest);
        inputs.assets.insert(key.clone());
        inputs.pinned.insert(key.clone(), PinnedFile { file: file.clone(), stamp });
        inputs.release(&key);
        inputs.reopen_sizes.remove(&key);
        Ok(file)
    }

    /// Confirm that no pinned read-only handle was mutated in place since admission.
    pub fn verify_pinned(&self) -> io::Result<()> {
        let pinned: Vec<_> = self.0.lock().unwrap().pinned.iter()
            .map(|(path, pinned)| (path.clone(), pinned.file.clone(), pinned.stamp))
            .collect();
        for (path, file, stamp) in pinned {
            if PinnedStamp::of(&file.metadata()?) != stamp {
                return Err(io::Error::other(format!("input changed during export: {}", path.display())));
            }
        }
        Ok(())
    }

    pub fn digest(&self, path: &Path) -> io::Result<blake3::Hash> {
        let key = std::path::absolute(path)?;
        observe_asset(&key);
        if let Some(digest) = self.0.lock().unwrap().digests.get(&key) { return Ok(*digest); }
        self.read_regular(path)?;
        self.0.lock().unwrap().digests.get(&key).copied()
            .ok_or_else(|| io::Error::other(format!("no digest for {}", path.display())))
    }

    /// Run the range/grid decoder on the same bytes as any earlier reader,
    /// with the digest of the whole file. If this is the first consumer, only
    /// the decoder's retained values survive, with the size and digest of the
    /// whole file: every later reader, bytes or stream, reopens it verified
    /// against them, unless a whole-file reader kept its bytes meanwhile. A
    /// sequence member shared with the decoder becomes digest-verified on
    /// reopen, even if its encoded bytes originally fit the sequence budget.
    pub fn stream<T, E: From<io::Error>>(&self, path: &Path,
        consume: impl FnOnce(&mut dyn io::Read, u64) -> Result<T, E>) -> Result<Streamed<T>, E> {
        self.stream_with_buffer(path, &mut [0; 8192], |reader, size, _| consume(reader, size))
    }

    /// Reuse caller-owned scratch for both selected ranges and the whole-file receipt.
    pub fn stream_with_buffer<T, E: From<io::Error>>(&self, path: &Path, scratch: &mut [u8],
        consume: impl FnOnce(&mut dyn io::Read, u64, &mut [u8]) -> Result<T, E>) -> Result<Streamed<T>, E> {
        if scratch.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty stream buffer").into());
        }
        let key = std::path::absolute(path)?;
        let inputs = self.0.lock().unwrap();
        if inputs.non_regular.contains(&key) { return Err(not_regular(path).into()); }
        // The decoder may read the same export, so no backing is consumed
        // under its lock: each is taken with its digest, then the lock dropped.
        if let Some(retained) = inputs.files.get(&key) {
            let retained = retained.as_ref().map_err(ReadError::error)?.clone();
            let digest = inputs.digests[&key];
            drop(inputs);
            let value = consume(&mut retained.bytes.as_ref(), retained.bytes.len() as u64, scratch)?;
            if retained.reopenable { self.0.lock().unwrap().release_kept(&key, &retained.bytes); }
            return Ok(Streamed { value, digest });
        }
        if let Some(copy) = inputs.private.get(&key).cloned() {
            let digest = inputs.digests[&key];
            drop(inputs);
            let mut file = std::fs::File::open(&copy.path)?;
            let size = file.metadata()?.len();
            return Ok(Streamed { value: consume(&mut file, size, scratch)?, digest });
        }
        if let Some(pinned) = inputs.pinned.get(&key).cloned() {
            let digest = inputs.digests[&key];
            drop(inputs);
            return Ok(Streamed { value: read_pinned_verified(&key, &pinned, digest, scratch, consume)?, digest });
        }
        if let Some(&size) = inputs.reopen_sizes.get(&key) {
            let digest = inputs.digests[&key];
            drop(inputs);
            return Ok(Streamed { value: reopen_verified(&key, size, digest, scratch, consume)?, digest });
        }
        if inputs.sealed {
            return Err(io::Error::other(format!("no retained stream for {}", path.display())).into());
        }
        drop(inputs);
        let file = open_regular_file(path)?;
        let length = file.metadata()?.len();
        let mut reader = HashingReader { source: file, hash: blake3::Hasher::new() };
        let value = consume(&mut reader, length, scratch)?;
        // The digest covers the whole file, past the decoder's last range.
        drain(&mut reader, scratch)?;
        let (size, digest) = (reader.hash.count(), reader.hash.finalize());
        let mut inputs = self.0.lock().unwrap();
        if size != length || inputs.digests.get(&key).is_some_and(|known| *known != digest) {
            return Err(io::Error::other(format!("input changed during export: {}", path.display())).into());
        }
        // A reader that kept the whole file meanwhile keeps its bytes, and
        // their charge, if any, stays with them.
        inputs.digests.insert(key.clone(), digest);
        inputs.reopen_sizes.insert(key, size);
        Ok(Streamed { value, digest })
    }

    /// A capture of `path` made from one [`Self::stream`] of it and kept by the
    /// export until it is sealed: every reader of the same type shares it,
    /// even if the file changes afterwards. Concurrent first readers wait for
    /// the one capture.
    pub fn capture<T: std::any::Any + Send + Sync, E: From<io::Error>>(&self, path: &Path,
        consume: impl FnOnce(&mut dyn io::Read, u64) -> Result<T, E>) -> Result<Arc<Streamed<T>>, E> {
        let slot = self.capture_slot::<T>(path)?;
        let mut slot = slot.lock().unwrap();
        if let Some(captured) = slot.as_ref() {
            return Ok(captured.clone().downcast().expect("captures are keyed by type"));
        }
        let captured = Arc::new(self.stream(path, consume)?);
        if !self.0.lock().unwrap().sealed {
            *slot = Some(captured.clone());
        }
        Ok(captured)
    }

    /// The capture of `path` a reader of this type already made, if any.
    pub fn captured<T: std::any::Any + Send + Sync>(&self, path: &Path) -> io::Result<Option<Arc<Streamed<T>>>> {
        let slot = self.capture_slot::<T>(path)?;
        let captured = slot.lock().unwrap().clone();
        Ok(captured.map(|captured| captured.downcast().expect("captures are keyed by type")))
    }

    fn capture_slot<T: std::any::Any>(&self, path: &Path) -> io::Result<Arc<Mutex<Option<Arc<dyn std::any::Any + Send + Sync>>>>> {
        let key = (std::path::absolute(path)?, std::any::TypeId::of::<T>());
        Ok(self.0.lock().unwrap().captures.entry(key).or_default().clone())
    }

    pub fn admit_asset(&self, path: &Path, decoded_only: bool) -> io::Result<()> {
        self.digest(path)?;
        let key = std::path::absolute(path)?;
        let mut inputs = self.0.lock().unwrap();
        if decoded_only { inputs.decoded_only.insert(key.clone()); } else { inputs.decoded_only.remove(&key); }
        inputs.assets.insert(key);
        Ok(())
    }

    /// Every successful byte input participates by default, including inputs
    /// discovered by a decoder that the scene enumerator does not know about.
    pub fn asset_digests(&self) -> Vec<(PathBuf, blake3::Hash)> {
        let inputs = self.0.lock().unwrap();
        inputs.assets.iter().filter_map(|key| inputs.digests.get(key).map(|digest| (key.clone(), *digest))).collect()
    }

    pub fn uses_whole_asset(&self, path: &Path) -> bool {
        self.0.lock().unwrap().assets.contains(path)
    }

    pub fn directory(&self, path: &Path) -> io::Result<Arc<[PathBuf]>> {
        let key = std::path::absolute(path)?;
        let mut inputs = self.0.lock().unwrap();
        if inputs.sealed && !inputs.directories.contains_key(&key) {
            return Err(io::Error::other(format!("directory {} was not admitted for export", path.display())));
        }
        inputs.directories.entry(key.clone()).or_insert_with(|| Directory(key).read().map_err(ReadError::from))
            .as_ref().cloned().map_err(ReadError::error)
    }

    pub fn canonical(&self, path: &Path) -> Option<PathBuf> {
        let mut inputs = self.0.lock().unwrap();
        if inputs.sealed { return inputs.canonical.get(path).cloned().flatten(); }
        inputs.canonical.entry(path.to_owned()).or_insert_with(|| path.canonicalize().ok()).clone()
    }

    /// Slang distinguishes regular files, directories and missing search candidates.
    pub fn is_file(&self, path: &Path) -> Option<bool> {
        let mut inputs = self.0.lock().unwrap();
        if inputs.sealed { return inputs.kinds.get(path).copied().flatten(); }
        *inputs.kinds.entry(path.to_owned()).or_insert_with(|| {
            let meta = path.metadata().ok()?;
            if meta.is_file() { Some(true) } else if meta.is_dir() { Some(false) } else { None }
        })
    }

    pub fn seal(&self) {
        let mut inputs = self.0.lock().unwrap();
        for key in std::mem::take(&mut inputs.decoded_only) { inputs.release(&key); }
        inputs.captures.clear();
        inputs.sealed = true;
    }

    pub fn current() -> Option<Self> {
        EXPORT.with(|active| active.borrow().clone())
            .or_else(|| COMMAND_INPUTS.get()?.lock().unwrap().clone())
    }
}
impl fmt::Debug for Receipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.0.lock().unwrap().keys())
            .finish()
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Receipt>> = const { RefCell::new(None) };
    // Suspending ordinary receipt recording must never re-enable authored I/O.
    static EXPORT: RefCell<Option<ExportBytes>> = const { RefCell::new(None) };
}
pub struct Scope {
    previous: Option<Receipt>,
    previous_export: Option<ExportBytes>,
    // This scope restores a thread-local value and must drop on its entering thread.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Scope {
    fn replace(next: Option<Receipt>) -> Self {
        let previous_export = EXPORT.with(|active| active.borrow().clone());
        if let Some(snapshot) = next.as_ref().and_then(|receipt| receipt.1.clone()) {
            EXPORT.with(|active| active.replace(Some(snapshot)));
        }
        Self {
            previous_export,
            previous: ACTIVE.with(|active| active.replace(next)),
            _thread: Default::default(),
        }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.replace(self.previous.take()));
        EXPORT.with(|active| active.replace(self.previous_export.take()));
    }
}
impl Receipt {
    pub fn for_export(files: ExportBytes) -> Self { Self(Default::default(), Some(files)) }
    pub fn enter(&self) -> Scope {
        Scope::replace(Some(self.clone()))
    }
    pub fn active() -> Self {
        let mut receipt = ACTIVE.with(|active| active.borrow().clone().unwrap_or_default());
        receipt.1 = ExportBytes::current();
        receipt
    }
    pub fn fork(&self) -> Self {
        Self(Arc::new(Mutex::new(self.0.lock().unwrap().clone())), self.1.clone())
    }
    pub fn is_empty(&self) -> bool {
        self.0.lock().unwrap().is_empty()
    }
    pub fn same(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.0, &other.0) {
            return true;
        }
        let prior = other.0.lock().unwrap().clone();
        let entries = self.0.lock().unwrap();
        entries.len() == prior.len()
            && entries.iter().all(|(key, entry)| {
                prior
                    .get(key)
                    .is_some_and(|before| entry.agrees(before.as_ref()))
            })
    }
    /// A new admission can consume a prior file observation when its own binding
    /// agrees with the old value and the file still occupies the live path.
    pub fn adopt_file<Q: Query>(&self, previous: &Self, query: &Q) {
        let key = (type_name::<Q>(), query.key().to_owned());
        let Some(entry) = previous.0.lock().unwrap().get(&key).cloned() else { return; };
        let observed = entry.as_any().downcast_ref::<Observation<Q>>().unwrap();
        let unchanged = observed.signal.lock().unwrap().as_ref().zip(observed.result.as_ref().ok())
            .is_some_and(|(signal, value)| query.unchanged(signal, value));
        if unchanged { self.0.lock().unwrap().entry(key).or_insert(entry); }
    }
    pub fn valid(&self) -> bool {
        let _live = Scope::replace(None);
        self.0.lock().unwrap().values().all(|entry| entry.current())
    }
    pub fn live_stamp(&self) -> blake3::Hash {
        let _live = Scope::replace(None);
        let mut hash = Stamp(blake3::Hasher::new());
        for (key, entry) in self.0.lock().unwrap().iter() {
            key.hash(&mut hash);
            entry.live_hash(&mut hash);
        }
        hash.0.finalize()
    }
}

/// Repeated reads under the same scope consume the same answer. Validation
/// calls precisely this query's implementation again, outside the scope.
pub fn read<Q: Query>(query: Q) -> io::Result<Q::Value> {
    read_with(query, Q::read_bound)
}

/// The initial read may have an already-open descriptor. The receipt retains
/// the lookup and its change signal for verification.
pub fn read_with<Q: Query>(
    query: Q,
    held: impl FnOnce(&Q, Option<&FileSignal>) -> io::Result<Q::Value>,
) -> io::Result<Q::Value> {
    let Some(receipt) = ACTIVE.with(|active| active.borrow().clone()) else {
        return held(&query, None);
    };
    let key = (type_name::<Q>(), query.key().to_owned());
    let result = |entry: &Arc<dyn Witness>| {
        entry
            .as_any()
            .downcast_ref::<Observation<Q>>()
            .unwrap()
            .result
            .as_ref()
            .cloned()
            .map_err(ReadError::error)
    };
    if let Some(entry) = receipt.0.lock().unwrap().get(&key) {
        return result(entry);
    }
    // A semantic reader may itself use other recording readers. Do I/O
    // outside the lock and give racing consumers the first published answer.
    let signal = query.signal();
    let observed = held(&query, signal.as_ref()).map_err(ReadError::from);
    let signal = signal.and_then(FileSignal::into_witness).filter(|signal| observed.as_ref().is_ok_and(|value| query.unchanged(signal, value)));
    let mut entries = receipt.0.lock().unwrap();
    result(entries.entry(key).or_insert_with(|| {
        Arc::new(Observation {
            query,
            signal: Mutex::new(signal),
            result: observed,
        })
    }))
}

struct CurrentDir;
impl Query for CurrentDir {
    type Value = PathBuf;
    fn key(&self) -> &Path {
        Path::new("")
    }
    fn read(&self) -> io::Result<PathBuf> {
        std::env::current_dir()
    }
}
pub fn current_dir() -> io::Result<PathBuf> {
    read(CurrentDir)
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Executable {
    path: PathBuf,
    bytes: blake3::Hash,
    mode: u32,
}
impl Executable {
    pub fn digest(&self) -> blake3::Hash { self.bytes }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn open(path: &Path) -> io::Result<Self> {
        let path = path.canonicalize()?;
        if !path.metadata()?.is_file() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let file = std::fs::File::open(&path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        #[cfg(unix)]
        let mode = {
            use std::os::unix::fs::PermissionsExt;
            metadata.permissions().mode()
        };
        #[cfg(not(unix))]
        let mode = u32::from(metadata.permissions().readonly());
        let bytes = blake3::Hasher::new().update_reader(file)?.finalize();
        Ok(Self { path, bytes, mode })
    }
}

struct Canonical(PathBuf);
impl Query for Canonical {
    type Value = PathBuf;
    fn key(&self) -> &Path {
        &self.0
    }
    fn read(&self) -> io::Result<PathBuf> {
        self.0.canonicalize()
    }
}
struct Contents(PathBuf);
impl Query for Contents {
    type Value = blake3::Hash;
    fn key(&self) -> &Path {
        &self.0
    }
    fn read(&self) -> io::Result<Self::Value> {
        if !self.0.metadata()?.is_file() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let file = std::fs::File::open(&self.0)?;
        Ok(blake3::Hasher::new().update_reader(file)?.finalize())
    }
}

/// Aliases and content are independent observations. Several library names
/// may refer to one large binary, whose bytes are read once in a capture.
pub fn installed_content(path: &Path) -> io::Result<(PathBuf, blake3::Hash)> {
    let canonical = read(Canonical(path.into()))?;
    let digest = read(Contents(canonical.clone()))?;
    Ok((canonical, digest))
}

/// Installation observations are process-wide. A worker restart selects a new build.
pub fn installed<Q: Query>(query: Q) -> io::Result<Q::Value> {
    use std::sync::OnceLock;
    type Entries = BTreeMap<Key, Box<dyn Any + Send + Sync>>;
    type Cell<T> = Arc<OnceLock<Result<T, ReadError>>>;
    static ENTRIES: OnceLock<Mutex<Entries>> = OnceLock::new();
    let key = (type_name::<Q>(), query.key().to_owned());
    let cell = {
        let mut entries = ENTRIES.get_or_init(Mutex::default).lock().unwrap();
        entries.entry(key).or_insert_with(|| Box::new(Cell::<Q::Value>::default()))
            .downcast_ref::<Cell<Q::Value>>().unwrap().clone()
    };
    cell.get_or_init(|| Receipt::live(|| query.read()).map_err(ReadError::from))
        .as_ref().cloned().map_err(ReadError::error)
}

/// Resolve an installed command once. Keep its native spelling for launch (a
/// multi-call executable can use argv[0]) and the identity of the selected image.
struct Program(PathBuf);
impl Query for Program {
    type Value = (PathBuf, Result<Executable, ReadError>);
    fn key(&self) -> &Path { &self.0 }
    fn read(&self) -> io::Result<Self::Value> {
        let mut name = self.0.clone();
        if cfg!(windows) && name.extension().is_none() { name.set_extension("exe"); }
        let path = if name.components().count() == 1 {
            program_directories().into_iter().map(|dir| dir.join(&name)).find(|p| executable(p))
        } else { Some(name) };
        // Keep the native Command error for an absent executable, or when the
        // OS uses a default search path and the process has no PATH setting.
        let path = path.and_then(|p| std::path::absolute(p).ok()).unwrap_or_else(|| self.0.clone());
        let identity = Executable::open(&path).map_err(ReadError::from);
        Ok((path, identity))
    }
}

fn executable(path: &Path) -> bool {
    if !path.is_file() { return false; }
    #[cfg(unix)]
    {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let Ok(path) = CString::new(path.as_os_str().as_bytes()) else { return false; };
        // The NUL-terminated path lives throughout this check of effective access.
        unsafe { libc::faccessat(libc::AT_FDCWD, path.as_ptr(), libc::X_OK, libc::AT_EACCESS) == 0 }
    }
    #[cfg(not(unix))]
    { true }
}

fn program_directories() -> Vec<PathBuf> {
    let mut directories = Vec::new();
    #[cfg(windows)]
    {
        use std::{ffi::OsString, os::windows::ffi::OsStringExt};
        use windows_sys::Win32::System::SystemInformation::{GetSystemDirectoryW, GetWindowsDirectoryW};
        // std::process searches the application and the two system directories
        // before the parent's PATH when the command inherits its environment.
        if let Ok(exe) = std::env::current_exe() && let Some(dir) = exe.parent() {
            directories.push(dir.to_owned());
        }
        for directory in [GetSystemDirectoryW, GetWindowsDirectoryW] {
            let mut buf = vec![0u16; 260];
            loop {
                // Both functions take a writable UTF-16 buffer and its capacity.
                let n = unsafe { directory(buf.as_mut_ptr(), buf.len() as u32) } as usize;
                if n == 0 { break; }
                if n < buf.len() {
                    directories.push(OsString::from_wide(&buf[..n]).into());
                    break;
                }
                buf.resize(n + 1, 0);
            }
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        directories.extend(std::env::split_paths(&paths).filter(|p| !cfg!(windows) || !p.as_os_str().is_empty()));
    }
    directories
}

fn selected_program(program: &std::ffi::OsStr) -> (PathBuf, Result<Executable, ReadError>) {
    installed(Program(program.into())).expect("command selection retains discovery errors")
}

/// Use the same installation identity for persistent capability receipts and launches.
pub fn tool_identity(program: impl AsRef<std::ffi::OsStr>) -> io::Result<Executable> {
    selected_program(program.as_ref()).1.map_err(|error| error.error())
}

pub fn tool_command(program: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    let program = program.as_ref();
    let (path, _) = selected_program(program);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let mut command = std::process::Command::new(path);
        command.arg0(program);
        command
    }
    #[cfg(not(unix))]
    { std::process::Command::new(path) }
}

/// What a tool wrote to its diagnostic pipe, kept to the last
/// `vork_limits::encode::FFMPEG_STDERR_BYTES`: FFmpeg reports why it stopped at the
/// end, and a talkative tool must not grow its caller.
pub struct DiagnosticTail {
    pub bytes: Vec<u8>,
    /// Earlier output was read and dropped.
    pub truncated: bool,
    /// Reading stopped on this error before the tool closed the pipe.
    pub error: Option<io::Error>,
}

impl DiagnosticTail {
    /// Drain `pipe` to its end, keeping the tail. Run it beside the tool's
    /// other pipes so the tool never blocks on this one.
    pub fn read(mut pipe: impl io::Read) -> Self {
        let mut tail = std::collections::VecDeque::with_capacity(2 * vork_limits::encode::FFMPEG_STDERR_BYTES);
        let mut chunk = [0; vork_limits::encode::FFMPEG_STDERR_BYTES];
        let mut truncated = false;
        let error = loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break None,
                Ok(count) => tail.extend(&chunk[..count]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => break Some(error),
            }
            let excess = tail.len().saturating_sub(vork_limits::encode::FFMPEG_STDERR_BYTES);
            truncated |= excess > 0;
            tail.drain(..excess);
        };
        Self { bytes: tail.into(), truncated, error }
    }

    /// The tail as text for a message, naming what it leaves out.
    pub fn text(&self) -> String {
        let mut text = String::new();
        if self.truncated { text.push_str("[earlier output omitted]\n"); }
        text.push_str(String::from_utf8_lossy(&self.bytes).trim());
        if let Some(error) = &self.error { text.push_str(&format!("\n[reading further output failed: {error}]")); }
        text.trim().to_owned()
    }
}

fn query_key(value: impl Hash) -> PathBuf {
    let mut key = Stamp(blake3::Hasher::new());
    value.hash(&mut key);
    key.0.finalize().to_hex().as_str().into()
}

struct ToolQuery {
    key: PathBuf,
    program: std::ffi::OsString,
    args: &'static [&'static str],
}
#[derive(Clone, Eq, PartialEq)]
pub struct ToolOutput(pub std::process::Output);
impl Hash for ToolOutput {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.status.to_string().hash(state);
        self.0.stdout.hash(state);
        self.0.stderr.hash(state);
    }
}
impl Query for ToolQuery {
    type Value = ToolOutput;
    fn key(&self) -> &Path {
        &self.key
    }
    fn read(&self) -> io::Result<ToolOutput> {
        tool_command(&self.program)
            .args(self.args)
            .output()
            .map(ToolOutput)
    }
}
pub fn tool_output(
    program: impl AsRef<std::ffi::OsStr>,
    args: &'static [&'static str],
) -> io::Result<std::process::Output> {
    let program = program.as_ref();
    installed(ToolQuery {
        key: query_key((program, args)),
        program: program.into(),
        args,
    })
    .map(|out| out.0)
}

impl Receipt {
    /// A semantic read covers the primitive operations used to compute it.
    /// Repeating the semantic operation must be sufficient to verify its result.
    pub fn live<T>(read: impl FnOnce() -> T) -> T {
        let _live = Scope::replace(None);
        read()
    }
    pub fn is_recording() -> bool {
        ACTIVE.with(|active| active.borrow().is_some())
    }
}

impl Receipt {
    /// Record a query evaluated against a held input (for example an open
    /// movie descriptor). Verification evaluates its live binding with read().
    pub fn record<Q: Query>(
        &self,
        query: Q,
        result: Result<Q::Value, ReadError>,
    ) -> io::Result<()> {
        let key = (type_name::<Q>(), query.key().to_owned());
        let observed = Arc::new(Observation { query, result, signal: Mutex::default() });
        match self.0.lock().unwrap().entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => {
                if !entry.get().agrees(observed.as_ref()) {
                    return Err(io::Error::other(format!(
                        "host input {} {:?} changed during capture; retry the command",
                        entry.key().0,
                        entry.key().1
                    )));
                }
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(observed);
            }
        }
        Ok(())
    }
}

struct Bytes(PathBuf);
impl Query for Bytes {
    fn read_bound(&self, signal: Option<&FileSignal>) -> io::Result<Self::Value> {
        use std::io::Read;
        let Some(signal) = signal else { return self.read(); };
        let mut bytes = Vec::new();
        signal.file().read_to_end(&mut bytes)?;
        Ok(bytes.into())
    }
    fn signal(&self) -> Option<FileSignal> { FileSignal::open(&self.0) }
    type Value = Arc<[u8]>;
    fn key(&self) -> &Path {
        &self.0
    }
    fn read(&self) -> io::Result<Self::Value> {
        std::fs::read(&self.0).map(Into::into)
    }
}
/// Read authored bytes. The receipt owns exactly what the caller consumed.
pub fn bytes(path: impl AsRef<Path>) -> io::Result<Arc<[u8]>> {
    if let Some(snapshot) = ExportBytes::current() { return snapshot.read(path.as_ref()); }
    read(Bytes(path.as_ref().into()))
}

struct Directory(PathBuf);
impl Query for Directory {
    fn signal(&self) -> Option<FileSignal> { FileSignal::open(&self.0) }
    type Value = Arc<[PathBuf]>;
    fn key(&self) -> &Path {
        &self.0
    }
    fn read(&self) -> io::Result<Self::Value> {
        let mut children = std::fs::read_dir(&self.0)?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        children.sort();
        Ok(children.into())
    }
}
pub fn directory(path: &Path) -> io::Result<Arc<[PathBuf]>> {
    read(Directory(path.into()))
}

struct Environment(PathBuf);
impl Query for Environment {
    type Value = Option<std::ffi::OsString>;
    fn key(&self) -> &Path {
        &self.0
    }
    fn read(&self) -> io::Result<Self::Value> {
        Ok(std::env::var_os(self.0.as_os_str()))
    }
}
pub fn var_os(name: &str) -> Option<std::ffi::OsString> {
    read(Environment(name.into())).expect("reading an environment setting is infallible")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_talkative_tool_keeps_the_reason_it_stopped_and_drains_its_pipe() {
        let mut output = b"invalid audio packet\n".repeat(8192);
        output.extend_from_slice(b"Conversion failed!\n");
        let mut pipe = output.as_slice();
        let tail = DiagnosticTail::read(&mut pipe);
        assert!(pipe.is_empty());
        assert!(tail.truncated && tail.error.is_none());
        assert!(tail.bytes.len() < output.len());
        let text = tail.text();
        assert!(text.starts_with("[earlier output omitted]"), "{text}");
        assert!(text.ends_with("Conversion failed!"), "the reason the tool stopped is kept: {text}");
        assert_eq!(DiagnosticTail::read(&b"bad header"[..]).text(), "bad header");
    }

    #[test]
    fn a_diagnostic_read_failure_keeps_what_was_read_and_says_so() {
        struct Failing(bool);
        impl io::Read for Failing {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                if std::mem::replace(&mut self.0, true) { return Err(io::Error::other("pipe broke")); }
                buffer[..8].copy_from_slice(b"bad file");
                Ok(8)
            }
        }
        let tail = DiagnosticTail::read(Failing(false));
        assert_eq!(tail.text(), "bad file\n[reading further output failed: pipe broke]");
    }
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(target_os = "linux")]
    #[test]
    fn shared_sequence_range_capture_has_bounded_peak_rss() -> io::Result<()> {
        use io::{Read, Seek, Write};

        const CHILD: &str = "VORK_TEST_SHARED_SEQUENCE_RANGE";
        if std::env::var_os(CHILD).is_none() {
            let name = std::thread::current().name().unwrap().to_owned();
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &name, "--nocapture"]).env(CHILD, "1").status()?;
            assert!(status.success());
            return Ok(());
        }

        fn peak_rss_kib() -> io::Result<u64> {
            let status = std::fs::read_to_string("/proc/self/status")?;
            Ok(status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
                .unwrap().split_whitespace().next().unwrap().parse().unwrap())
        }

        let dir = tempfile::tempdir()?;
        let frame = dir.path().join("frame0000.png");
        let mut file = std::fs::File::create(&frame)?;
        let length = 96 * 1024 * 1024;
        file.write_all(&17u32.to_le_bytes())?;
        file.set_len(length)?;
        let files = ExportBytes::default();
        files.admit_reopenable(&frame)?;
        let digest = files.digest(&frame)?;
        let peak_before = peak_rss_kib()?;
        let read_view = |reader: &mut dyn Read, size| -> io::Result<_> {
            assert_eq!(size, length);
            let mut word = [0; 4];
            reader.read_exact(&mut word)?;
            Ok(u32::from_le_bytes(word))
        };
        assert_eq!(files.stream(&frame, read_view)?.value, 17);
        let peak_growth = peak_rss_kib()?.saturating_sub(peak_before);
        assert!(peak_growth < 32 * 1024, "range capture grew peak RSS by {peak_growth} KiB");

        // A range result is valid only if the bytes outside the view agree too.
        file.seek(io::SeekFrom::End(-1))?;
        file.write_all(&[1])?;
        assert!(files.stream(&frame, read_view).unwrap_err().to_string()
            .contains("input changed during export"));
        assert_eq!(files.digest(&frame)?, digest);
        Ok(())
    }

    #[test]
    fn range_capture_releases_a_small_shared_frame() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let frame = dir.path().join("frame0000.png");
        std::fs::write(&frame, 17u32.to_le_bytes())?;
        let files = ExportBytes::default();
        files.admit_reopenable(&frame)?;
        let word = files.stream(&frame, |reader, _| -> io::Result<_> {
            let mut word = [0; 4];
            reader.read_exact(&mut word)?;
            Ok(u32::from_le_bytes(word))
        })?.value;
        assert_eq!(word, 17);
        files.seal();
        assert_eq!(blake3::hash(&files.read_regular(&frame)?), files.digest(&frame)?);
        std::fs::write(&frame, 18u32.to_le_bytes())?;
        assert!(files.read_regular(&frame).unwrap_err().to_string()
            .contains("input changed during export"));
        Ok(())
    }

    /// A capture shared between readers is one stream of the file: a later
    /// reader gets the first reader's bytes even after the file changes, and
    /// nothing reads the file again until the export is sealed.
    #[test]
    fn a_capture_is_read_once_for_every_reader() -> io::Result<()> {
        use io::Read;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("operand.bin");
        std::fs::write(&path, b"original")?;
        let files = ExportBytes::default();
        let reads = std::sync::atomic::AtomicUsize::new(0);
        let capture = |reader: &mut dyn Read, _| -> io::Result<Vec<u8>> {
            reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut bytes = Vec::new();
            reader.read_to_end(&mut bytes)?;
            Ok(bytes)
        };
        assert!(files.captured::<Vec<u8>>(&path)?.is_none());
        // Concurrent first readers share one capture.
        std::thread::scope(|threads| {
            let readers: Vec<_> = (0..4).map(|_| threads.spawn(|| files.capture(&path, capture).map(|bytes| bytes.value.clone()))).collect();
            for reader in readers { assert_eq!(reader.join().unwrap().unwrap(), b"original"); }
        });
        std::fs::write(&path, b"replaced")?;
        assert_eq!(files.capture(&path, capture)?.value, b"original");
        assert_eq!(files.captured::<Vec<u8>>(&path)?.map(|bytes| bytes.value.clone()), Some(b"original".to_vec()));
        assert_eq!(reads.load(std::sync::atomic::Ordering::Relaxed), 1);
        files.seal();
        assert!(files.captured::<Vec<u8>>(&path)?.is_none());
        Ok(())
    }

    /// A file first read by a range decoder can still be read whole, and
    /// streamed again, by later readers in either order, verified against
    /// the bytes the decoder saw.
    #[test]
    fn a_streamed_file_serves_later_byte_readers() -> io::Result<()> {
        use io::Read;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("part.bin");
        std::fs::write(&path, b"shared bytes")?;
        let prefix = |reader: &mut dyn Read, _| -> io::Result<Vec<u8>> {
            let mut bytes = vec![0; 6];
            reader.read_exact(&mut bytes)?;
            Ok(bytes)
        };
        // A decoder first, then whole-file readers.
        let files = ExportBytes::default();
        assert_eq!(files.stream(&path, prefix)?.value, b"shared");
        assert_eq!(files.read(&path)?.as_ref(), b"shared bytes");
        assert_eq!(files.stream(&path, prefix)?.value, b"shared");
        assert_eq!(files.digest(&path)?, blake3::hash(b"shared bytes"));
        assert!(files.uses_whole_asset(&std::path::absolute(&path)?));
        // A whole-file reader first, then a decoder.
        let files = ExportBytes::default();
        assert_eq!(files.read(&path)?.as_ref(), b"shared bytes");
        assert_eq!(files.stream(&path, prefix)?.value, b"shared");
        // A later reader of a changed file is refused, not given new bytes.
        let files = ExportBytes::default();
        files.stream(&path, prefix)?;
        std::fs::write(&path, b"other bytes!")?;
        assert!(files.read(&path).unwrap_err().to_string().contains("input changed during export"));
        Ok(())
    }

    #[test]
    fn streamed_receipt_checks_the_unselected_suffix_with_caller_scratch() -> io::Result<()> {
        use io::Read;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.glb");
        std::fs::write(&path, b"view and unselected bytes")?;
        let files = ExportBytes::default();
        let mut scratch = [0; 3];
        let prefix = |reader: &mut dyn Read, _, scratch: &mut [u8]| -> io::Result<u8> {
            reader.read_exact(&mut scratch[..1])?;
            Ok(scratch[0])
        };
        let first = files.stream_with_buffer(&path, &mut scratch, prefix)?;
        assert_eq!(first.value, b'v');
        assert_eq!(first.digest, blake3::hash(b"view and unselected bytes"));
        std::fs::write(&path, b"view and unselected BYTEs")?;
        let error = files.stream_with_buffer(&path, &mut scratch, prefix).err().unwrap();
        assert!(error.to_string().contains("input changed during export"));
        Ok(())
    }

    /// A whole-file read that finishes while the first decoder of the same
    /// file is still reading keeps its backing, which was never charged to
    /// the reopenable budget: later decoders read it and charge nothing.
    #[test]
    fn a_byte_read_during_a_first_stream_charges_no_reopen_budget() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("part.bin");
        std::fs::write(&path, b"shared bytes")?;
        let files = ExportBytes::default();
        let first = files.stream(&path, |reader, _| -> io::Result<Vec<u8>> {
            assert_eq!(files.read(&path)?.as_ref(), b"shared bytes");
            let mut bytes = vec![0; 6];
            reader.read_exact(&mut bytes)?;
            Ok(bytes)
        })?;
        assert_eq!((first.value.as_slice(), first.digest), (&b"shared"[..], blake3::hash(b"shared bytes")));
        for _ in 0..2 {
            let streamed = files.stream(&path, |reader, _| -> io::Result<Vec<u8>> {
                let mut bytes = Vec::new();
                reader.read_to_end(&mut bytes)?;
                Ok(bytes)
            })?;
            assert_eq!((streamed.value.as_slice(), streamed.digest), (&b"shared bytes"[..], blake3::hash(b"shared bytes")));
            assert_eq!(files.0.lock().unwrap().retained_reopenable, 0);
        }
        assert_eq!(files.read(&path)?.as_ref(), b"shared bytes");
        assert_eq!(files.digest(&path)?, blake3::hash(b"shared bytes"));
        Ok(())
    }

    /// A decoder may read its own file whole through the same export, whichever
    /// reader arrived first: no first reader holds the export across a decoder.
    #[test]
    fn a_decoder_can_read_its_own_file_whatever_reader_arrived_first() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("part.bin");
        std::fs::write(&path, b"shared bytes")?;
        let firsts: [(&str, fn(&ExportBytes, &Path) -> io::Result<()>); 5] = [
            ("a first stream", |_, _| Ok(())),
            ("a whole-file read", |files, path| files.read(path).map(drop)),
            ("a reopenable admission", |files, path| files.admit_reopenable(path)),
            ("a private copy", |files, path| files.private_file(path).map(drop)),
            ("a pinned file", |files, path| files.pinned_file(path).map(drop)),
        ];
        for (first, arrive) in firsts {
            let files = ExportBytes::default();
            arrive(&files, &path)?;
            let (done, finished) = std::sync::mpsc::channel();
            let (nested, at) = (files.clone(), path.clone());
            std::thread::spawn(move || {
                let streamed = nested.stream(&at, |reader, _| -> io::Result<Vec<u8>> {
                    assert_eq!(nested.read(&at)?.as_ref(), b"shared bytes");
                    let mut bytes = vec![0; 6];
                    reader.read_exact(&mut bytes)?;
                    Ok(bytes)
                });
                let _ = done.send(streamed.map(|streamed| (streamed.value, streamed.digest)));
            });
            let streamed = finished.recv_timeout(std::time::Duration::from_secs(20))
                .unwrap_or_else(|_| panic!("a decoder reading its own file after {first} never finished"))?;
            assert_eq!(streamed, (b"shared".to_vec(), blake3::hash(b"shared bytes")), "after {first}");
            assert_eq!(files.0.lock().unwrap().retained_reopenable, 0, "after {first}");
            assert_eq!(files.read(&path)?.as_ref(), b"shared bytes", "after {first}");
        }
        Ok(())
    }

    #[test]
    fn export_reopens_large_and_over_budget_frames_against_the_admitted_digest() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let files = ExportBytes::default();
        let small = vec![42; ExportBytes::RETAIN_PER_FILE];
        let large = dir.path().join("large.exr");
        let mut encoded = small.clone();
        encoded.push(1);
        std::fs::write(&large, &encoded)?;
        files.admit_reopenable(&large)?;
        let digest = blake3::hash(&encoded);
        let retained = dir.path().join("frame-0.exr");
        let over_budget = dir.path().join("frame-16.exr");
        for i in 0..=ExportBytes::RETAIN_TOTAL / small.len() {
            let frame = dir.path().join(format!("frame-{i}.exr"));
            std::fs::write(&frame, &small)?;
            files.admit_reopenable(&frame)?;
        }
        let replacement = dir.path().join("replacement");
        files.seal();
        std::fs::remove_file(&retained)?;
        assert_eq!(blake3::hash(&files.read_regular(&retained)?), blake3::hash(&small));
        std::fs::write(&replacement, &encoded)?;
        std::fs::rename(&replacement, &large)?;
        assert_eq!(blake3::hash(&files.read_regular(&large)?), digest);
        let streamed = files.stream(&large, |input, _| -> io::Result<_> {
            Ok(blake3::Hasher::new().update_reader(input)?.finalize())
        })?;
        assert_eq!((streamed.value, streamed.digest), (digest, digest));
        encoded[0] = 43;
        std::fs::write(&large, &encoded)?;
        std::fs::remove_file(&over_budget)?;
        for frame in [&large, &over_budget] {
            assert!(files.read_regular(frame).unwrap_err().to_string().contains("input changed during export"));
        }
        assert_eq!(files.digest(&large)?, digest);
        Ok(())
    }

    #[test]
    fn unscoped_command_worker_reads_the_sealed_revision() -> io::Result<()> {
        const CHILD: &str = "VORK_TEST_EXPORT_COMMAND_READER";
        if std::env::var_os(CHILD).is_none() {
            let name = std::thread::current().name().unwrap().to_owned();
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &name]).env(CHILD, "1").status()?;
            assert!(status.success());
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("asset");
        std::fs::write(&path, b"original")?;
        let command = ExportCommand::enter()?;
        bytes(&path)?;
        ExportBytes::current().unwrap().seal();
        std::fs::write(&path, b"replacement")?;
        std::thread::scope(|threads| threads.spawn(|| {
            assert_eq!(bytes(&path).unwrap().as_ref(), b"original");
            assert!(bytes(dir.path().join("late")).is_err());
        }).join().unwrap());
        drop(command);
        assert_eq!(bytes(&path)?.as_ref(), b"replacement");
        Ok(())
    }

    #[test]
    fn sealed_inputs_survive_nested_and_unrecorded_reads() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let raw = dir.path().join("source");
        let parsed = dir.path().join("profile");
        std::fs::write(&raw, b"original")?;
        std::fs::write(&parsed, b"{}")?;
        let files = ExportBytes::default();
        let _export = Receipt::for_export(files.clone()).enter();
        let _nested = Receipt::default().enter();
        Receipt::live(|| bytes(&raw))?;
        files.parsed_document(&parsed)?;
        files.seal();
        std::fs::write(&raw, b"replacement")?;
        assert_eq!(Receipt::live(|| bytes(&raw))?.as_ref(), b"original");
        assert!(Receipt::live(|| bytes(dir.path().join("late"))).is_err());
        assert!(bytes(&parsed).is_err());
        assert_eq!(files.asset_digests(), vec![(raw, blake3::hash(b"original"))]);
        Ok(())
    }

    struct Count(Arc<AtomicUsize>);
    impl Query for Count {
        type Value = usize;
        fn key(&self) -> &Path {
            Path::new("fixture")
        }
        fn read(&self) -> io::Result<usize> {
            Ok(self.0.load(Ordering::Relaxed))
        }
    }

    #[test]
    fn the_read_that_supplied_the_value_is_the_verifier() {
        let count = Arc::new(AtomicUsize::new(1));
        let receipt = Receipt::default();
        let scope = receipt.enter();
        assert_eq!(read(Count(count.clone())).unwrap(), 1);
        count.store(2, Ordering::Relaxed);
        assert_eq!(read(Count(count.clone())).unwrap(), 1);
        assert!(!receipt.valid());
        let other = Receipt::default();
        let other_scope = other.enter();
        assert_eq!(read(Count(count.clone())).unwrap(), 2);
        assert!(other.valid());
        assert!(!other.same(&receipt));
        drop(other_scope);
        drop(scope);
        assert_eq!(read(Count(count)).unwrap(), 2);
    }

    #[test]
    fn two_resources_can_share_the_same_held_input() {
        let count = Arc::new(AtomicUsize::new(1));
        let receipt = Receipt::default();
        receipt.record(Count(count.clone()), Ok(1)).unwrap();
        receipt.record(Count(count.clone()), Ok(1)).unwrap();
        assert!(receipt.record(Count(count), Ok(2)).is_err());
        assert!(receipt.valid());
    }

    #[test]
    fn installations_are_observed_once_across_receipts() {
        let value = Arc::new(AtomicUsize::new(1));
        let receipt = Receipt::default();
        let _scope = receipt.enter();
        assert_eq!(installed(Count(value.clone())).unwrap(), 1);
        value.store(2, Ordering::Relaxed);
        assert_eq!(installed(Count(value)).unwrap(), 1);
        assert!(receipt.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn receipt_can_observe_more_files_than_the_process_limit() -> io::Result<()> {
        const CHILD: &str = "VORK_TEST_RECEIPT_FD_LIMIT";
        if std::env::var_os(CHILD).is_none() {
            let name = std::thread::current().name().unwrap().to_owned();
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &name, "--nocapture"]).env(CHILD, "1").status()?;
            assert!(status.success());
            return Ok(());
        }
        let limit = libc::rlimit { rlim_cur: 64, rlim_max: 64 };
        // SAFETY: this isolated test process owns the limit and the struct is initialized.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let dir = tempfile::tempdir()?;
        let paths: Vec<_> = (0..128).map(|i| dir.path().join(i.to_string())).collect();
        for path in &paths { std::fs::write(path, b"first")?; }
        // Age the files past the coarsest timestamp tick so metadata can prove a read.
        std::thread::sleep(std::time::Duration::from_secs(3));
        let receipt = Receipt::default();
        let _scope = receipt.enter();
        for path in &paths { assert_eq!(bytes(path)?.as_ref(), b"first"); }
        assert!(receipt.valid());
        // A decoder already holding its file should still validate by metadata.
        struct Held(PathBuf, FileSignal, Arc<AtomicUsize>);
        impl Query for Held {
            type Value = Vec<u8>;
            fn key(&self) -> &Path { &self.0 }
            fn signal(&self) -> Option<FileSignal> { self.1.refreshed(&self.0) }
            fn read(&self) -> io::Result<Self::Value> {
                self.2.fetch_add(1, Ordering::Relaxed);
                std::fs::read(&self.0)
            }
        }
        let path = &paths[paths.len() - 2];
        let held = FileSignal::held(path, Arc::new(std::fs::File::open(path)?)).unwrap();
        let reads = Arc::new(AtomicUsize::new(0));
        assert_eq!(read(Held(path.clone(), held, reads.clone()))?, b"first");
        assert!(receipt.valid());
        assert_eq!(reads.load(Ordering::Relaxed), 1);
        std::fs::write(paths.last().unwrap(), b"changed")?;
        assert!(!receipt.valid());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn matching_stat_skips_the_read_and_changed_stat_verifies_content() -> io::Result<()> {
        // Advance the observation clock across the strict tick boundary without
        // sleeping or relying on the test host's timestamp resolution.
        struct FileQuery(PathBuf, Arc<AtomicUsize>, Arc<std::sync::atomic::AtomicBool>);
        impl Query for FileQuery {
            type Value = Vec<u8>;
            fn key(&self) -> &Path { &self.0 }
            fn read(&self) -> io::Result<Self::Value> {
                self.1.fetch_add(1, Ordering::Relaxed);
                std::fs::read(&self.0)
            }
            fn signal(&self) -> Option<FileSignal> {
                let mut signal = FileSignal::open(&self.0)?;
                signal.witness.observed_ns = signal.witness.version.proof_after_ns() + i128::from(self.2.load(Ordering::Relaxed));
                Some(signal)
            }
        }
        let file = std::env::temp_dir().join(format!("vork-stat-test-{}", std::process::id()));
        let next = file.with_extension("new");
        std::fs::write(&file, b"one")?;
        let read_count = Arc::new(AtomicUsize::new(0));
        let receipt = Receipt::default();
        let _scope = receipt.enter();
        let safely_old = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert_eq!(read(FileQuery(file.clone(), read_count.clone(), safely_old.clone()))?, b"one");
        assert!(receipt.valid());
        assert_eq!(read_count.load(Ordering::Relaxed), 2);
        safely_old.store(true, Ordering::Relaxed);
        assert!(receipt.valid()); // The first safely old read renews the signal.
        assert!(receipt.valid());
        assert_eq!(read_count.load(Ordering::Relaxed), 3);
        std::fs::write(&next, b"one")?;
        std::fs::rename(&next, &file)?;
        assert!(receipt.valid());
        assert!(receipt.valid());
        assert_eq!(read_count.load(Ordering::Relaxed), 4);
        let handle = std::fs::File::open(&file)?;
        let metadata = handle.metadata()?;
        let mtime = metadata.modified()?;
        let before_edit = FileStat::read(metadata).unwrap();
        // Preserve the inode, length and mtime. On filesystems with a coarse
        // clock, the edit and mtime reset can initially share the previous ctime.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        std::fs::write(&file, b"two")?;
        loop {
            handle.set_modified(mtime)?;
            let after_edit = FileStat::read(handle.metadata()?).unwrap();
            if after_edit.changed != before_edit.changed {
                assert_eq!(after_edit.modified, before_edit.modified);
                break;
            }
            assert!(std::time::Instant::now() < deadline, "file change time did not advance");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!receipt.valid());
        assert_eq!(read_count.load(Ordering::Relaxed), 5);
        std::fs::remove_file(file)
    }

    #[test]
    fn native_and_custom_read_errors_round_trip() {
        for error in [
            io::Error::from_raw_os_error(20),
            io::Error::new(io::ErrorKind::InvalidData, "invalid header"),
        ] {
            let observed = ReadError::from(error);
            assert_eq!(ReadError::from(observed.error()), observed);
        }
    }

    #[test]
    fn file_identity_matches_hard_links_and_missing_paths() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let missing = dir.path().join("missing");
        assert_eq!(path_file_identity(&missing)?, None);

        let a = dir.path().join("a");
        let b = dir.path().join("b");
        let c = dir.path().join("c");
        std::fs::write(&a, b"same")?;
        std::fs::hard_link(&a, &b)?;
        std::fs::write(&c, b"other")?;

        let file_a = std::fs::File::open(&a)?;
        let id_a = file_identity(&file_a, &file_a.metadata()?).expect("regular file identity");
        assert_eq!(path_file_identity(&a)?, Some(id_a));
        assert_eq!(path_file_identity(&b)?, Some(id_a));
        assert_ne!(path_file_identity(&c)?, Some(id_a));
        Ok(())
    }

    #[test]
    fn pinned_file_creates_no_private_copy_and_survives_replacement() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("hero.vtake");
        std::fs::write(&path, b"original take bytes")?;
        let files = ExportBytes::default();
        let pinned = files.pinned_file(&path)?;
        assert!(files.0.lock().unwrap().private.is_empty(), "pinned_file must not copy to temp dir");
        assert_eq!(files.digest(&path)?, blake3::hash(b"original take bytes"));
        assert!(files.uses_whole_asset(&std::path::absolute(&path)?));
        files.seal();

        // Atomic replacement and unlink must keep the pinned handle on the admitted inode.
        let replacement = dir.path().join("replacement.vtake");
        std::fs::write(&replacement, b"replaced take bytes!")?;
        std::fs::rename(&replacement, &path)?;
        files.verify_pinned()?;
        assert_eq!(files.read_regular(&path)?.as_ref(), b"original take bytes");
        assert!(Arc::ptr_eq(&pinned, &files.pinned_file(&path)?));

        std::fs::remove_file(&path)?;
        files.verify_pinned()?;
        assert_eq!(files.read_regular(&path)?.as_ref(), b"original take bytes");
        Ok(())
    }

    #[test]
    fn pinned_file_detects_in_place_mutation() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("hero.vtake");
        std::fs::write(&path, b"original take bytes")?;
        let files = ExportBytes::default();
        files.pinned_file(&path)?;
        files.seal();

        // On Unix, an in-place write mutates the pinned inode's size/mtime.
        // On Windows, the pinned handle rejects in-place writes at open time.
        #[cfg(unix)]
        {
            std::thread::sleep(std::time::Duration::from_millis(20));
            std::fs::write(&path, b"mutated  take bytes!!")?;
            assert!(files.verify_pinned().unwrap_err().to_string().contains("input changed during export"));
            assert!(files.read_regular(&path).unwrap_err().to_string().contains("input changed during export"));
        }
        #[cfg(windows)]
        {
            assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
            files.verify_pinned()?;
        }
        Ok(())
    }

    #[test]
    fn remove_private_inputs_for_exit_cleans_live_temp_dirs() -> io::Result<()> {
        const CHILD: &str = "VORK_TEST_PRIVATE_EXIT_CLEANUP";
        if let Some(target) = std::env::var_os(CHILD) {
            let files = ExportBytes::default();
            let private = files.private_file(Path::new(&target))?;
            assert!(private.path.exists());
            // Keep `files` and `private` alive across a direct process exit,
            // matching RenderedShot::exit_process.
            remove_private_inputs_for_exit();
            assert!(!private.path.exists());
            assert!(!private.path.parent().unwrap().exists());
            std::mem::forget((files, private));
            #[cfg(unix)]
            unsafe { libc::_exit(0) }
            #[cfg(not(unix))]
            std::process::exit(0);
        }
        let work = tempfile::tempdir()?;
        let tmp = tempfile::tempdir()?;
        let source = work.path().join("clip.wav");
        std::fs::write(&source, b"audio bytes")?;
        let name = std::thread::current().name().unwrap().to_owned();
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", &name])
            .env(CHILD, &source)
            .env("TMPDIR", tmp.path())
            .env("TEMP", tmp.path())
            .env("TMP", tmp.path())
            .status()?;
        assert!(status.success());
        let leftover: Vec<_> = std::fs::read_dir(tmp.path())?.collect::<Result<_, _>>()?;
        assert!(leftover.is_empty(), "private temp dirs leaked after exit: {leftover:?}");
        Ok(())
    }
}

impl Receipt {
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// Scoped jobs inherit their installation's reader. A synchronous caller
    /// already has the reader of the request it is admitting.
    pub fn enter_worker(&self) -> Option<Scope> {
        (!Self::is_recording() || (self.1.is_some() && ExportBytes::current().is_none())).then(|| self.enter())
    }

    pub fn include(&self, other: &Self) -> io::Result<()> {
        if self.same_owner(other) {
            return Ok(());
        }
        let prior = other.0.lock().unwrap().clone();
        let mut entries = self.0.lock().unwrap();
        for (key, entry) in &prior {
            if entries
                .get(key)
                .is_some_and(|present| !present.agrees(entry.as_ref()))
            {
                return Err(io::Error::other(format!(
                    "host input {} {:?} changed during installation; retry the command",
                    key.0, key.1
                )));
            }
        }
        for (key, entry) in prior {
            entries.entry(key).or_insert(entry);
        }
        Ok(())
    }
}
