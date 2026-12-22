//! The renderer's single persistent store. Callers own content keys and payload
//! formats; this module owns location, integrity, atomic publication and eviction.
mod pipeline_seed;
pub(crate) mod setup_recipes;
#[cfg(target_os = "linux")]
pub(crate) use pipeline_seed::setup_recipe;
pub(crate) use pipeline_seed::{RasterCapabilities, NativeWriter, PipelineFamily, PipelineInput};
#[doc(hidden)]
pub use pipeline_seed::{capture_release_capabilities, cloud_seed_base, cloud_seed_build, downloaded_seed_files, explicit_cloud_seed_url, has_complete_seed_pair, portable_cache_inputs, publish_downloaded_seed_pair, release_cache_inputs};
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub use pipeline_seed::has_local_pipeline_seed;
#[cfg(target_os = "linux")]
pub(crate) use pipeline_seed::{has_pipeline_seed_candidate, probe_driver_cache_families, probe_seed_families, vulkan_adapter_seed_key};
#[cfg(any(target_os = "linux", target_os = "macos", windows))]
pub(crate) use pipeline_seed::pending_seed_download;

use crate::constants::{
    DISK_CACHE_BUDGET, DISK_CACHE_EVICT_HEADROOM_DIVISOR, DISK_CACHE_HEADROOM_DIVISOR,
};
use std::{
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

fn configure_slang_stdlib_cache(root: &Path) {
    if std::env::var_os("VORK_SLANG_STDLIB_CACHE")
        .filter(|v| !v.is_empty())
        .is_none()
    {
        vork_slang::set_stdlib_cache_dir(root);
    }
}

#[derive(Clone)]
pub struct Store {
    root: PathBuf,
    identity: blake3::Hash,
    // Retained simulation state depends on the simulation engine and the
    // device and driver that computed it.
    // None where no driver build is known: such a store keeps no checkpoints.
    simulation: Option<blake3::Hash>,
    #[cfg(test)]
    local_only: bool,
    native: Option<std::sync::Arc<pipeline_seed::NativeWriter>>,
}
impl Store {
    #[cfg(test)]
    pub(crate) fn for_test(root: PathBuf) -> Self {
        Self { local_only: true, native: None, root, identity: blake3::hash(b"isolated-test-store"), simulation: Some(simulation_identity(blake3::hash(b"isolated-test-store"), b"test driver")) }
    }
    #[cfg(test)]
    pub(crate) fn without_simulation_identity(mut self) -> Self {
        self.simulation = None;
        self
    }
    /// This store's identities, kept in another directory.
    #[cfg(test)]
    pub(crate) fn rooted(mut self, root: PathBuf) -> Self {
        self.root = root;
        self
    }
    /// Stand in for a build whose simulation engine differs from this one.
    #[cfg(test)]
    pub(crate) fn with_simulation_engine(mut self, engine: &[u8]) -> Self {
        self.simulation = self.simulation.map(|simulation| blake3::keyed_hash(simulation.as_bytes(), engine));
        self
    }
    /// Host preprocessing shares the renderer's store, checksums and eviction.
    pub fn host() -> Self {
        let store = Self::host_paths();
        store.trim();
        store
    }
    pub(crate) fn host_paths() -> Self {
        let root = cache_root();
        configure_slang_stdlib_cache(&root);
        Self { #[cfg(test)] local_only: false, native: None, root, identity: blake3::hash(b"host-preprocessing"), simulation: None }
    }
    pub fn new(adapter: &wgpu::AdapterInfo, device: &wgpu::Device) -> Self {
        let device_identity = device_identity(adapter);
        let mut identity = blake3::Hasher::new();
        identity.update(env!("VORK_BUILD_ID").as_bytes());
        identity.update(device_identity.as_bytes());
        let root = cache_root();
        configure_slang_stdlib_cache(&root);
        let store = Self {
            #[cfg(test)]
            local_only: false,
            native: None,
            identity: identity.finalize(),
            simulation: pipeline_seed::backend_key(device).map(|driver| simulation_identity(device_identity, &driver)),
            root,
        };
        store.trim();
        store
    }
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
    pub fn path(&self, kind: &str, version: u32, hash: blake3::Hash) -> PathBuf {
        debug_assert_ne!(kind, "simulation", "simulation checkpoints are addressed by Store::simulation_path");
        let mut key = blake3::Hasher::new();
        // CPU decoding is independent of renderer builds and adapters. Codec
        // revisions belong in the caller's explicit format version.
        match kind {
            "decoded-texture" | "native-decoded-texture" | "decoded-display-table" | "metal-library" => {}
            // Slang emits native source/IR, not device machine code. Generated
            // scene text is the caller's key; embedded modules, generators and
            // pinned compiler inputs have their own content identity.
            "slang-variant" | "path-stage" | "path-engine" => {
                key.update(env!("VORK_SHADER_ID").as_bytes());
            }
            "slang-program" => {
                key.update(env!("VORK_PORTABLE_ID").as_bytes());
            }
            "compressed-texture" => {
                key.update(env!("VORK_TEXTURE_BUILD_ID").as_bytes());
            }
            _ => {
                key.update(self.identity.as_bytes());
            }
        }
        self.entry(key, kind, version, hash)
    }
    pub(crate) fn supports_simulation_checkpoints(&self) -> bool {
        self.simulation.is_some()
    }

    /// Where a simulation checkpoint lives. Logical checkpoints are independent
    /// of page layout, but not of the engine, device and driver that computed
    /// them; the caller's key holds the scene, solver and compiled-program
    /// lineage. None when this store's device reports no driver build.
    pub(crate) fn simulation_path(&self, version: u32, hash: blake3::Hash) -> Option<PathBuf> {
        let mut key = blake3::Hasher::new();
        key.update(self.simulation?.as_bytes());
        Some(self.entry(key, "simulation", version, hash))
    }
    fn entry(&self, mut key: blake3::Hasher, kind: &str, version: u32, hash: blake3::Hash) -> PathBuf {
        key.update(hash.as_bytes());
        key.update(kind.as_bytes());
        key.update(&version.to_le_bytes());
        self.root
            .join(format!("{}.{kind}-v{version}.entry", key.finalize()))
    }
    /// Trim on open when idle. A concurrent publisher already enforces the
    /// budget, and readers can use committed entries without the writer lock.
    pub fn trim(&self) {
        network_notice(&self.root);
        let _ = (|| -> std::io::Result<()> {
            let file = open_store_lock(&self.root)?;
            file.try_lock()?;
            let lock = recover_store_lock(&self.root, file)?;
            recover_staged_entries(&self.root);
            if lock.bytes(&self.root).is_some_and(|bytes| bytes <= current_budget(&self.root, bytes, 0)) {
                return Ok(());
            }
            lock.invalidate_bytes()?;
            if let Some(bytes) = reserve_bytes(&self.root, 0, &[], &[], true, 0)? {
                lock.record_bytes(&self.root, bytes);
            }
            Ok(())
        })();
    }
    fn make_room(&self, incoming: u64) -> std::io::Result<bool> {
        self.make_room_for(incoming, &[], &[])
    }
    /// Reserve the final stored size under the writer lock.
    /// Replaced entries give credit without being unlinked. Protected entries
    /// still count toward the budget and cannot be chosen for eviction.
    fn make_room_for(
        &self,
        incoming: u64,
        replaced: &[&Path],
        protected: &[&Path],
    ) -> std::io::Result<bool> {
        reserve(&self.root, incoming, replaced, protected, true)
    }
    fn reserve(
        &self,
        incoming: u64,
        replaced: &[&Path],
        protected: &[&Path],
        evict: bool,
    ) -> std::io::Result<bool> {
        reserve(&self.root, incoming, replaced, protected, evict)
    }
}

fn reserve(
    root: &Path,
    incoming: u64,
    replaced: &[&Path],
    protected: &[&Path],
    evict: bool,
) -> std::io::Result<bool> {
    reserve_bytes(root, incoming, replaced, protected, evict, 0).map(|bytes| bytes.is_some())
}

fn reserve_bytes(
    root: &Path,
    incoming: u64,
    replaced: &[&Path],
    protected: &[&Path],
    evict: bool,
    staged: u64,
) -> std::io::Result<Option<u64>> {
    #[cfg(test)]
    TEST_RESERVE_SCANS.with(|count| count.set(count.get() + 1));
    let mut files = Vec::new();
    let mut bytes = 0u64;
    let mut credit = 0;
    let mut pinned = 0;
    let mut account = |path: PathBuf, size, modified: Option<SystemTime>| {
        bytes += size;
        if replaced.contains(&path.as_path()) {
            credit += size;
        } else if protected.contains(&path.as_path()) {
            pinned += size;
        } else if let Some(used) = modified {
            files.push((used, size, path));
        }
    };
    for entry in fs::read_dir(root)?.flatten() {
        let path = entry.path();
        if entry.file_name() == "pipeline-seeds" && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            for (used, size, pair) in pipeline_seed::downloaded_seed_directories(&path) {
                account(pair, size, evict.then_some(used));
            }
            continue;
        }
        // The grouped publications using this prefix stage under the store lock.
        // Their leftover files have no live owner while we hold it.
        if path.extension().is_some_and(|ext| ext == "tmp")
            && entry.file_name().to_string_lossy().starts_with("store-")
        {
            if entry.file_name() == pipeline_seed::DOWNLOAD_STAGE && entry.file_type()?.is_dir() {
                fs::remove_dir_all(&path)?;
            } else {
                let _ = fs::remove_file(&path);
            }
            continue;
        }
        if path.extension().is_none_or(|ext| ext != "entry") {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_file() {
            let size = metadata.len();
            if pipeline_seed::rejection_entry(&path, size) {
                continue;
            }
            // Keep verified coverage with its ledger, unless it would prevent
            // the writer from publishing that ledger's replacement.
            let linked = pipeline_seed::coverage_ledger(&path)
                .is_some_and(|ledger| ledger.is_file() && !replaced.contains(&ledger.as_path()));
            let modified = (evict && !linked).then(|| metadata.modified()).transpose()?;
            account(path, size, modified);
        }
    }

    let mut budget = current_budget(root, bytes, staged);
    // Reclaim abandoned stages before evicting committed entries or refusing space.
    if (bytes - credit).saturating_add(incoming) > budget && recover_staged_entries(root) {
        budget = current_budget(root, bytes, staged);
    }
    if incoming > budget || pinned > budget - incoming {
        return Ok(None);
    }
    let limit = budget - incoming;
    let after_removal = if evict && bytes - credit > limit {
        // When a write overflows the budget, clear a fraction of the budget as
        // headroom so subsequent writes reuse store.lock's byte count instead of
        // rescanning every cache entry under the exclusive lock on each write.
        let headroom = if incoming > 0 {
            budget / DISK_CACHE_EVICT_HEADROOM_DIVISOR
        } else {
            0
        };
        trim_to_budget(files, bytes - credit, limit.saturating_sub(headroom))
    } else {
        bytes - credit
    };
    Ok((after_removal <= limit).then(|| after_removal + incoming))
}

fn current_budget(root: &Path, committed: u64, staged: u64) -> u64 {
    let configured = configured_budget();
    available_space(root).map_or(configured, |free| {
        // This transaction's stage consumed space and is counted again as
        // incoming committed bytes.
        configured.min(committed.saturating_add(free).saturating_add(staged) / DISK_CACHE_HEADROOM_DIVISOR)
    })
}
fn trim_to_budget(
    files: Vec<(SystemTime, u64, PathBuf)>,
    mut bytes: u64,
    budget: u64,
) -> u64 {
    if bytes <= budget {
        return bytes;
    }
    // Advisory records never take precedence over a driver archive or shader payload.
    let mut files: Vec<_> = files
        .into_iter()
        .map(|(used, len, path)| (!pipeline_seed::advisory_entry(&path), used, len, path))
        .collect();
    files.sort_unstable_by_key(|&(non_advisory, used, _, _)| (non_advisory, used));
    for (_, _, len, path) in files {
        if bytes <= budget {
            break;
        }
        let removed = if path.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        if removed.is_ok() {
            bytes -= len;
            if let Some(record) = pipeline_seed::coverage_record(&path)
                && let Ok(metadata) = fs::symlink_metadata(&record)
                && metadata.is_file()
                && !pipeline_seed::rejection_entry(&record, metadata.len())
                && fs::remove_file(&record).is_ok()
            {
                bytes -= metadata.len();
            }
        }
    }
    bytes
}

#[doc(hidden)]
pub fn configured_budget() -> u64 {
    std::env::var("VORK_CACHE_BYTES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DISK_CACHE_BUDGET)
}

/// The share of the store simulation checkpoints plan for. Replays space their
/// checkpoints so one clip's set fits it; the shared eviction still governs.
pub(crate) fn simulation_checkpoint_budget() -> u64 {
    configured_budget() / crate::constants::SIMULATION_CHECKPOINT_SHARE
}

#[doc(hidden)]
pub fn disk_cache_enabled() -> bool {
    configured_budget() != 0
}

/// The engine build that computes simulation state, on this device and driver
/// build. The driver key is the one the driver-pipeline cache trusts
/// (`pipeline_seed::backend_key`): the Vulkan driver version and pipeline-cache
/// UUID, or Metal's archive key, which names the OS build that supplies the
/// Metal compiler. Metal's adapter description carries no driver at all.
fn simulation_identity(device: blake3::Hash, driver: &[u8]) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(env!("VORK_SIMULATION_ID").as_bytes());
    hash.update(device.as_bytes());
    hash.update(&(driver.len() as u64).to_le_bytes());
    hash.update(driver);
    hash.finalize()
}

/// What makes a driver blob reusable: the GPU model and the driver build, never where the card
/// sits. The PCI bus address (and anything else wgpu adds to `AdapterInfo` later) changes from one
/// machine to the next for the same card and driver, so hashing the whole `Debug` output made every
/// cloud or multi-GPU machine miss caches built for an identical card. A blob the driver does not
/// accept is still caught when it is loaded: wgpu validates the pipeline-cache header, and a
/// rejected blob recompiles.
pub(crate) fn device_identity(adapter: &wgpu::AdapterInfo) -> blake3::Hash {
    let wgpu::AdapterInfo { name, vendor, device, device_type, driver, driver_info, backend, .. } = adapter;
    blake3::hash(format!("{name:?}|{vendor}|{device}|{device_type:?}|{driver:?}|{driver_info:?}|{backend:?}").as_bytes())
}

/// Optional captures reserve their peak owned bytes before allocating readback
/// buffers. Outstanding content keys coalesce across producers, including the
/// active writer while it waits for the filesystem. This never limits rendering.
#[derive(Default)]
struct PersistenceState {
    bytes: usize,
    keys: std::collections::HashSet<PathBuf>,
}
struct PersistenceAdmission {
    state: std::sync::Mutex<PersistenceState>,
    capacity: usize,
}
pub(crate) struct PersistenceReservation {
    admission: std::sync::Arc<PersistenceAdmission>,
    key: PathBuf,
    bytes: usize,
}
impl PersistenceAdmission {
    fn reserve(self: &std::sync::Arc<Self>, key: &Path, bytes: usize) -> Option<PersistenceReservation> {
        let mut state=self.state.try_lock().ok()?;
        if bytes==0 || bytes>self.capacity.saturating_sub(state.bytes) || state.keys.contains(key) {return None;}
        state.keys.insert(key.to_owned());state.bytes+=bytes;
        Some(PersistenceReservation {admission:self.clone(),key:key.to_owned(),bytes})
    }
}
fn persistence_admission() -> &'static std::sync::Arc<PersistenceAdmission> {
    static ADMISSION:std::sync::OnceLock<std::sync::Arc<PersistenceAdmission>>=std::sync::OnceLock::new();
    ADMISSION.get_or_init(||std::sync::Arc::new(PersistenceAdmission {
        state:Default::default(),capacity:crate::constants::CACHE_PERSISTENCE_BYTES,
    }))
}
pub(crate) fn reserve_persistence(key: &Path, bytes: usize) -> Option<PersistenceReservation> {
    persistence_admission().reserve(key,bytes)
}
impl Drop for PersistenceReservation {
    fn drop(&mut self) {
        let mut state=self.admission.state.lock().unwrap();
        state.bytes-=self.bytes;state.keys.remove(&self.key);
    }
}
impl PersistenceReservation {
    pub(crate) fn publish(self:std::sync::Arc<Self>, task: impl FnOnce() + Send + 'static) {
        persist(move || {let _reservation=self;task();});
    }
}
#[cfg(test)]
pub(crate) fn persistence_bytes() -> usize {persistence_admission().state.lock().unwrap().bytes}

/// Optional persistence owns its payload after GPU readback, and the pipeline cache is saved
/// here too (`pipelines::Compiler::save_soon`). One process worker serializes publication
/// using the ordinary store budget. Enqueueing never waits for the filesystem.
/// Process exit may discard pending work. Startup trim reclaims unpublished staging files.
pub(crate) fn persist(task: impl FnOnce() + Send + 'static) {
    type Task = Box<dyn FnOnce() + Send>;
    static WORKER: std::sync::OnceLock<Option<std::sync::mpsc::Sender<Task>>> = std::sync::OnceLock::new();
    if let Some(sender) = WORKER.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<Task>();
        std::thread::Builder::new().name("vork-cache-persistence".into()).spawn(move || {
            for task in receiver { task(); }
        }).ok().map(|_| sender)
    }) {
        let _ = sender.send(Box::new(task));
    }
}

#[cfg(test)]
pub(crate) fn wait_persistence() -> anyhow::Result<()> {
    let (done,wait)=std::sync::mpsc::channel();
    persist(move || {let _=done.send(());});
    Ok(wait.recv_timeout(std::time::Duration::from_secs(30))?)
}

/// Writers and eviction share a persistent advisory lock across processes. Never
/// unlink the lock file: existing waiters must keep locking the same inode.
pub(crate) struct StoreLock(fs::File);
impl StoreLock {
    // The same lock serializes every change to committed entries. Invalidate
    // before a mutation and record the new count only after it succeeds, so
    // an interrupted mutation forces the next client to scan.
    fn invalidate_bytes(&self) -> std::io::Result<()> {
        self.0.set_len(0)
    }

    fn bytes(&self, root: &Path) -> Option<u64> {
        let mut file = &self.0;
        let mut record = [0; 40 + blake3::OUT_LEN];
        if file.metadata().ok()?.len() != record.len() as u64 {
            return None;
        }
        file.seek(SeekFrom::Start(0)).ok()?;
        file.read_exact(&mut record).ok()?;
        let (data, digest) = record.split_at(40);
        let (stamp, bytes) = data.split_at(32);
        (blake3::hash(data).as_bytes() == digest && stamp == store_stamp(root)?)
            .then(|| u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn record_bytes(&self, root: &Path, bytes: u64) {
        let Some(stamp) = store_stamp(root) else { return };
        let mut record = [0; 40 + blake3::OUT_LEN];
        let (data, digest) = record.split_at_mut(40);
        data[..32].copy_from_slice(&stamp);
        data[32..].copy_from_slice(&bytes.to_le_bytes());
        digest.copy_from_slice(blake3::hash(data).as_bytes());
        let mut file = &self.0;
        let _ = file.seek(SeekFrom::Start(0)).and_then(|_| file.write_all(&record));
    }
}

fn store_stamp(root: &Path) -> Option<[u8; 32]> {
    // Catch cache-directory changes from outside this process protocol.
    // Stages live below a separate directory and touches of existing entries
    // only update LRU timestamps.
    let stamp = |path: &Path| {
        match fs::metadata(path) {
            Ok(metadata) => metadata.modified().ok()?.duration_since(SystemTime::UNIX_EPOCH).ok()
                .map(|age| age.as_nanos()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(0),
            Err(_) => None,
        }
    };
    let mut result = [0; 32];
    result[..16].copy_from_slice(&stamp(root)?.to_le_bytes());
    result[16..].copy_from_slice(&stamp(&root.join("pipeline-seeds"))?.to_le_bytes());
    Some(result)
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        // A forked child may retain the descriptor beyond this scope.
        let _ = self.0.unlock();
    }
}
fn open_store_lock(root: &Path) -> std::io::Result<fs::File> {
    fs::create_dir_all(root)?;
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("store.lock"))
}
fn acquire_store_lock(root: &Path) -> std::io::Result<StoreLock> {
    let file = open_store_lock(root)?;
    file.lock()?;
    recover_store_lock(root, file)
}

pub(crate) fn lock_store(root: &Path) -> std::io::Result<StoreLock> {
    let lock = acquire_store_lock(root)?;
    lock.invalidate_bytes()?;
    Ok(lock)
}
fn recover_store_lock(root: &Path, file: fs::File) -> std::io::Result<StoreLock> {
    let lock = StoreLock(file);
    // Recover the fixed-name reservation used by older writers. No live
    // writer can own it while we hold the store lock.
    match fs::remove_file(root.join("store.tmp")) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    Ok(lock)
}

#[doc(hidden)]
pub fn cache_root() -> PathBuf {
    resolve_cache_root(std::env::var_os("VORK_CACHE_DIR"))
}

fn resolve_cache_root(directory: Option<std::ffi::OsString>) -> PathBuf {
    directory.filter(|value| !value.is_empty()).map(PathBuf::from).unwrap_or_else(default_root)
}

/// Platform cache location for the same content-addressed store and trim policy.
fn default_root() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        return PathBuf::from(home).join("Library/Caches/vork");
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
    {
        return local.join("vork");
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        if let Some(cache) = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
        {
            return cache.join("vork");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
            return PathBuf::from(home).join(".cache/vork");
        }
    }
    // Unusual service accounts without a home retain best-effort caching.
    std::env::temp_dir().join("vork")
}

// Bind the integrity envelope to the requested key as well as the bytes. A
// complete entry returned for a different filename is still an ordinary miss.
fn entry_hasher(path: &Path) -> blake3::Hasher {
    let mut hash = blake3::Hasher::new();
    hash.update(b"vork-cache-entry-v2\0");
    hash.update(path.file_name().unwrap_or_default().as_encoded_bytes());
    hash.update(b"\0");
    hash
}

/// A damaged, absent or oversized entry is an ordinary cache miss.
pub fn read(path: &Path) -> Option<Vec<u8>> {
    read_with_shaders(path, shipped_shaders)
}

/// Record a cache hit only when a caller consumes a compiled artifact.
pub(crate) fn read_artifact<T>(path: &Path, decode: impl FnOnce(Vec<u8>) -> Option<T>) -> Option<T> {
    let artifact = decode(read(path)?)?;
    vork_slang::progress::artifact_cache_hit();
    Some(artifact)
}

/// Release assets are an immutable base of the same content-addressed store.
/// Never accept driver blobs, known-pipeline ledgers or preprocessing entries
/// from a different machine. Missing or damaged assets compile on demand.
/// Each asset is its store entry (digest and payload) as one XZ stream, named
/// for the entry with `.xz` appended: the entries repeat each other little
/// enough alone, and a render reads only the few it needs, so each is packed
/// and expanded by itself. The digest is checked after expansion, as for a
/// store entry. A verified asset is then published to the store like any entry
/// this machine compiled, so it is expanded once, not at every read or probe;
/// a store that cannot take it (read-only, over budget) just expands it again.
fn read_with_shaders<'a>(path: &Path, shaders: impl FnOnce() -> Option<&'a Path>) -> Option<Vec<u8>> {
    read_bounded(path, usize::MAX as u64).or_else(|| {
        let name = path.file_name()?.to_str()?;
        if !portable_name(name) {
            return None;
        }
        let packed = fs::read(shaders()?.join(format!("{name}.xz"))).ok()?;
        let payload = expand_shader(path, &packed)?;
        let _ = write_entry(path, &payload);
        Some(payload)
    })
}

fn expand_shader(path: &Path, mut packed: &[u8]) -> Option<Vec<u8>> {
    let mut entry = Vec::new();
    lzma_rs::xz_decompress(&mut packed, &mut entry).ok()?;
    let (digest, payload) = entry.split_at_checked(blake3::OUT_LEN)?;
    let mut checked = entry_hasher(path);
    checked.update(payload);
    (checked.finalize().as_bytes() == digest).then(|| payload.to_vec())
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn read_packaged_metal_library(
    store: &Store,
    source_entry: &Path,
    shaders: &Path,
    packed_digest: &str,
) -> Option<Vec<u8>> {
    use crate::sha256::Sha256;

    let name = source_entry.file_name()?.to_str()?;
    // Two packages can emit different libraries for the same source entry.
    // Keep the expanded entry tied to the same bytes as the PSO archive key.
    let mut key = blake3::Hasher::new();
    key.update(b"packaged-metal-library\0").update(name.as_bytes()).update(b"\0");
    key.update(packed_digest.as_bytes());
    let expanded = store.path("metal-library", 1, key.finalize());
    if let Some(payload) = read_bounded(&expanded, usize::MAX as u64) {
        return Some(payload);
    }

    let packed = fs::read(shaders.join(format!("{name}.xz"))).ok()?;
    if format!("{:x}", Sha256::digest(&packed)) != packed_digest {
        return None;
    }
    let payload = expand_shader(source_entry, &packed)?;
    let _ = write_entry(&expanded, &payload);
    Some(payload)
}

fn portable_name(name: &str) -> bool {
    let Some((key, kind)) = name.split_once('.') else { return false; };
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
        && matches!(kind, "path-engine-v1.entry" | "path-stage-v1.entry" | "path-stage-v2.entry" | "slang-variant-v1.entry" | "slang-program-v2.entry"
            | "slang-closed-input-v1.entry")
}

pub(crate) fn shipped_shaders() -> Option<&'static Path> {
    static DIRECTORY: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    if let Some(path) = DIRECTORY.get() {
        return Some(path);
    }
    let path = std::env::current_exe().ok()?.canonicalize().ok()?.parent()?.join("shaders");
    Some(DIRECTORY.get_or_init(|| path))
}

/// Immutable cache entries are atomically published and never modified in place.
/// An entry is trusted only through its digest, never because its file exists.
/// Keep the mapping alive through decoding/upload, including after eviction.
pub(crate) struct MappedPayload(memmap2::Mmap);

impl std::ops::Deref for MappedPayload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0[blake3::OUT_LEN..]
    }
}

/// A verified immutable entry whose pages need not stay mapped between uploads.
/// The open file survives eviction or replacement of its pathname.
pub(crate) struct ReadOnlyPayload {
    file: fs::File,
    length: usize,
}
impl ReadOnlyPayload {
    pub(crate) fn map(&self) -> std::io::Result<MappedPayload> {
        // SAFETY: publication replaces files atomically and eviction only unlinks;
        // neither changes this retained, already verified file.
        let mapped = unsafe { memmap2::Mmap::map(&self.file) }?;
        if mapped.len() != self.length + blake3::OUT_LEN {
            return Err(std::io::Error::other("immutable cache entry changed length"));
        }
        Ok(MappedPayload(mapped))
    }
}

/// Verify with bounded scratch instead of faulting a second whole pixel mapping
/// while the caller still owns freshly decoded texels.
pub(crate) fn open_payload(path: &Path, expected: usize) -> Option<ReadOnlyPayload> {
    #[cfg(not(windows))]
    let mut file = fs::File::open(path).ok()?;
    #[cfg(windows)]
    let mut file = fs::OpenOptions::new().read(true).write(true).open(path)
        .or_else(|_| fs::File::open(path)).ok()?;
    let length = usize::try_from(file.metadata().ok()?.len()).ok()?.checked_sub(blake3::OUT_LEN)?;
    if length != expected { return None; }
    let mut digest = [0; blake3::OUT_LEN];
    file.read_exact(&mut digest).ok()?;
    let mut checked = entry_hasher(path);
    let mut scratch = [0; 64 * 1024];
    let mut remaining = length;
    while remaining != 0 {
        let count = remaining.min(scratch.len());
        file.read_exact(&mut scratch[..count]).ok()?;
        checked.update(&scratch[..count]);
        remaining -= count;
    }
    if checked.finalize().as_bytes() != &digest { return None; }
    let _ = file.set_times(fs::FileTimes::new().set_modified(SystemTime::now()));
    Some(ReadOnlyPayload { file, length })
}

pub(crate) fn read_mapped(path: &Path) -> Option<MappedPayload> {
    #[cfg(test)]
    record_mapped_read(path);
    #[cfg(not(windows))]
    let file = fs::File::open(path).ok()?;
    #[cfg(windows)]
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .or_else(|_| fs::File::open(path))
        .ok()?;
    // SAFETY: the store only publishes new files by rename, and eviction unlinks
    // them. Neither operation mutates the opened file backing this mapping.
    let mapped = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let (digest, payload) = mapped.split_at_checked(blake3::OUT_LEN)?;
    let mut checked = entry_hasher(path);
    checked.update(payload);
    if checked.finalize().as_bytes() != digest {
        return None;
    }
    let _ = file.set_times(fs::FileTimes::new().set_modified(SystemTime::now()));
    Some(MappedPayload(mapped))
}

pub(crate) fn read_bounded(path: &Path, limit: u64) -> Option<Vec<u8>> {
    #[cfg(not(windows))]
    let mut file = fs::File::open(path).ok()?;
    // Windows SetFileTime requires write access. Read-only stores can still hit,
    // even when their last-use timestamp cannot be refreshed.
    #[cfg(windows)]
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .or_else(|_| fs::File::open(path))
        .ok()?;
    let length = file.metadata().ok()?.len();
    if !(blake3::OUT_LEN as u64..=limit).contains(&length) {
        return None;
    }
    let mut digest = [0; blake3::OUT_LEN];
    file.read_exact(&mut digest).ok()?;
    let payload_len = usize::try_from(length).ok()?.checked_sub(blake3::OUT_LEN)?;
    let mut payload = Vec::new();
    payload.try_reserve_exact(payload_len).ok()?;
    payload.resize(payload_len, 0);
    file.read_exact(&mut payload).ok()?;
    let mut checked = entry_hasher(path);
    checked.update(&payload);
    if checked.finalize().as_bytes() != &digest {
        return None;
    }
    // Touch only metadata on a hit, never rewrite a large pixel payload.
    let _ = file.set_times(fs::FileTimes::new().set_modified(SystemTime::now()));
    Some(payload)
}

/// Driver blobs obey the shared store budget, just like compiler artifacts.
/// There is no independent entry cap: a complete driver blob cannot be truncated.
pub(crate) fn read_pipeline(path: &Path) -> Option<MappedPayload> {
    // Keep the verified immutable blob alive through driver ingestion without
    // allocating, zeroing and copying another full cache-sized buffer.
    read_mapped(path)
}

/// Report whether publication committed; budget refusal is not a saved entry.
pub(crate) fn write_entry(path: &Path, payload: &[u8]) -> std::io::Result<bool> {
    if let Some(ledger) = pipeline_seed::ledger_path(path) {
        // A direct replacement has no compiler-owned keys to carry across.
        return pipeline_seed::write_blob(path, &ledger, payload, &[]).map(|digest| digest.is_some());
    }
    publish_parts(path, &[payload])
}

pub fn write(path: &Path, payload: &[u8]) -> std::io::Result<()> {
    write_parts(path, &[payload])
}

/// Serialize existing buffers directly, without copying decoded pixel allocations.
pub(crate) fn write_parts(path: &Path, parts: &[&[u8]]) -> std::io::Result<()> {
    publish_parts(path, parts).map(|_| ())
}

enum StreamSink<'a> {
    Measure(usize),
    Slice(&'a mut [u8]),
    #[cfg(test)]
    Writer(&'a mut dyn Write),
}

/// Host-budgeted binary cache stream encoder shared by subdivision and modelling caches.
pub(crate) struct StreamEncoder<'a> {
    sink: StreamSink<'a>,
    label: &'static str,
}

impl<'a> StreamEncoder<'a> {
    #[cfg(test)]
    pub(crate) fn writer(dst: &'a mut dyn Write, label: &'static str) -> Self {
        Self { sink: StreamSink::Writer(dst), label }
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match &mut self.sink {
            StreamSink::Measure(total) => {
                *total = total
                    .checked_add(bytes.len())
                    .ok_or_else(|| std::io::Error::other(format!("{} overflow", self.label)))?;
                Ok(())
            }
            StreamSink::Slice(dst) => dst.write_all(bytes),
            #[cfg(test)]
            StreamSink::Writer(dst) => dst.write_all(bytes),
        }
    }

    pub(crate) fn write_u8(&mut self, value: u8) -> std::io::Result<()> {
        self.write_bytes(&[value])
    }

    pub(crate) fn write_u32(&mut self, value: u32) -> std::io::Result<()> {
        self.write_bytes(&value.to_le_bytes())
    }

    pub(crate) fn write_f32(&mut self, value: f32) -> std::io::Result<()> {
        self.write_bytes(&value.to_le_bytes())
    }

    pub(crate) fn write_count(&mut self, count: usize) -> std::io::Result<()> {
        self.write_bytes(&(count as u64).to_le_bytes())
    }

    pub(crate) fn write_array<T: bytemuck::Pod>(&mut self, values: &[T]) -> std::io::Result<()> {
        self.write_count(values.len())?;
        self.write_bytes(bytemuck::cast_slice(values))
    }
}

/// Measure, allocate within `budget`, encode, and atomically publish a binary cache stream.
pub(crate) fn write_stream(
    path: &Path,
    label: &'static str,
    budget: &vork_limits::host::Budget,
    mut encode: impl FnMut(&mut StreamEncoder<'_>) -> std::io::Result<()>,
) -> anyhow::Result<()> {
    let mut measure = StreamEncoder { sink: StreamSink::Measure(0), label };
    encode(&mut measure)?;
    let size = match measure.sink {
        StreamSink::Measure(total) => total,
        _ => unreachable!(),
    };
    let mut bytes = budget.array(label, size, |_| 0u8)?;
    let mut writer = StreamEncoder { sink: StreamSink::Slice(&mut bytes[..]), label };
    encode(&mut writer)?;
    Ok(write(path, &bytes)?)
}

/// Host-budgeted binary cache stream decoder shared by subdivision and modelling caches.
pub(crate) struct StreamReader<'a> {
    bytes: &'a [u8],
    label: &'static str,
}

impl<'a> StreamReader<'a> {
    pub(crate) fn new(bytes: &'a [u8], label: &'static str) -> Self {
        Self { bytes, label }
    }

    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub(crate) fn take(&mut self, len: usize) -> anyhow::Result<&'a [u8]> {
        use anyhow::Context as _;
        let (used, rest) = self
            .bytes
            .split_at_checked(len)
            .with_context(|| format!("short {} entry", self.label))?;
        self.bytes = rest;
        Ok(used)
    }

    pub(crate) fn count(&mut self) -> anyhow::Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(
            self.take(8)?.try_into()?,
        ))?)
    }

    pub(crate) fn stream<'b, T>(
        &mut self,
        budget: &'b vork_limits::host::Budget,
        owner: &mut vork_limits::host::Reservation<'b>,
        item_label: &'static str,
        width: usize,
        decode: impl Fn(&[u8]) -> T,
    ) -> anyhow::Result<Vec<T>> {
        use anyhow::Context as _;
        let count = self.count()?;
        let bytes = self.take(
            count
                .checked_mul(width)
                .with_context(|| format!("{} overflow", self.label))?,
        )?;
        Ok(budget
            .array(item_label, count, |i| decode(&bytes[i * width..][..width]))?
            .retain(owner))
    }

    pub(crate) fn array<'b, T: bytemuck::Pod>(
        &mut self,
        budget: &'b vork_limits::host::Budget,
        item_label: &'static str,
    ) -> anyhow::Result<vork_limits::host::Array<'b, T>> {
        use anyhow::Context as _;
        let count = self.count()?;
        let width = size_of::<T>();
        let bytes = self.take(
            count
                .checked_mul(width)
                .with_context(|| format!("{} stream overflow", self.label))?,
        )?;
        Ok(budget.array(item_label, count, |i| {
            bytemuck::pod_read_unaligned(&bytes[i * width..][..width])
        })?)
    }

    pub(crate) fn retained_array<'b, T: bytemuck::Pod>(
        &mut self,
        budget: &'b vork_limits::host::Budget,
        owner: &mut vork_limits::host::Reservation<'b>,
        item_label: &'static str,
    ) -> anyhow::Result<Vec<T>> {
        Ok(self.array(budget, item_label)?.retain(owner))
    }

    pub(crate) fn string<'b>(
        &mut self,
        budget: &'b vork_limits::host::Budget,
        owner: &mut vork_limits::host::Reservation<'b>,
        item_label: &'static str,
    ) -> anyhow::Result<String> {
        let len = self.count()?;
        let text = std::str::from_utf8(self.take(len)?)?;
        let bytes = budget.array(item_label, len, |i| text.as_bytes()[i])?;
        Ok(String::from_utf8(bytes.retain(owner))?)
    }
}

#[doc(hidden)]
pub use vork_slang::PersistenceFailure;

/// Setup observes best-effort writes from all compiler and renderer worker threads.
static ENTRY_WRITE_FAILURE: std::sync::OnceLock<fn(&Path, &str)> = std::sync::OnceLock::new();

#[doc(hidden)]
pub fn observe_entry_write_failures(report: fn(&Path, &str)) {
    ENTRY_WRITE_FAILURE.set(report).expect("entry write observer already installed");
}

fn publish_parts(path: &Path, parts: &[&[u8]]) -> std::io::Result<bool> {
    let result = publish_entry(path, parts, true);
    if let Some(report) = ENTRY_WRITE_FAILURE.get() {
        match &result {
            Ok(true) => {}
            Ok(false) => report(path, "insufficient cache space or cache budget"),
            Err(error) => report(path, &error.to_string()),
        }
    }
    result
}

/// Stage independent entries concurrently between admission and publication.
fn publish_entry(path: &Path, parts: &[&[u8]], evict: bool) -> std::io::Result<bool> {
    let incoming = parts
        .iter()
        .try_fold(blake3::OUT_LEN as u64, |n, p| n.checked_add(p.len() as u64))
        .ok_or_else(|| std::io::Error::other("cache payload overflow"))?;
    if incoming > configured_budget() {
        return Ok(false);
    }
    match stage_and_publish(path, parts, evict, incoming) {
        Err(error) if matches!(error.kind(),
            std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
        ) => Ok(false),
        result => result,
    }
}

fn stage_and_publish(path: &Path, parts: &[&[u8]], evict: bool, incoming: u64) -> std::io::Result<bool> {
    let root = path.parent().unwrap();
    let Some(mut staged) = admit_stage(root, incoming)? else { return Ok(false) };
    fill_stage(path, parts, &mut staged)?;
    let lock = acquire_store_lock(root)?;
    let ordinary = path.extension().is_some_and(|ext| ext == "entry")
        && !pipeline_seed::advisory_entry(path);
    let fits = lock.bytes(root).filter(|_| ordinary).and_then(|bytes| {
        let previous = fs::symlink_metadata(path).ok().filter(|metadata| metadata.is_file())
            .map_or(0, |metadata| metadata.len());
        let total = bytes.checked_sub(previous)?.checked_add(incoming)?;
        (total <= current_budget(root, bytes, incoming)).then_some(total)
    });
    // Budget scans can evict files, so invalidate before a scan as well as a rename.
    lock.invalidate_bytes()?;
    let total = match fits {
        Some(total) => total,
        None => {
            let Some(total) = reserve_bytes(root, incoming, &[path], &[], evict, incoming)? else {
                return Ok(false);
            };
            total
        }
    };
    staged.commit(path)?;
    if ordinary {
        lock.record_bytes(root, total);
    }
    Ok(true)
}

struct StagedEntry {
    path: PathBuf,
    file: Option<fs::File>,
}

impl StagedEntry {
    // Caller holds the store lock, so the reaper cannot run between closing
    // the staging file (necessary for rename on some filesystems) and rename.
    fn commit(mut self, path: &Path) -> std::io::Result<()> {
        drop(self.file.take());
        fs::rename(&self.path, path)
    }
}

impl Drop for StagedEntry {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}

const STAGED_DIRECTORY: &str = "pending-entries";

fn recover_staged_entries(root: &Path) -> bool {
    let mut reclaimed = false;
    let Ok(entries) = fs::read_dir(root.join(STAGED_DIRECTORY)) else { return false };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(file) = fs::OpenOptions::new().read(true).write(true).open(&path)
            && file.try_lock().is_ok()
        {
            reclaimed |= fs::remove_file(&path).is_ok();
        }
    }
    reclaimed
}

fn create_stage(root: &Path, prefix: &str) -> std::io::Result<(PathBuf, fs::File)> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    loop {
        let temporary = root.join(format!("{prefix}{}-{}-{}.tmp", std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        match fs::OpenOptions::new().read(true).write(true).create_new(true).open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}

/// The logical length reserves the complete envelope even while its writer is
/// still checksumming. Only admission and publication hold the store lock.
fn admit_stage(root: &Path, incoming: u64) -> std::io::Result<Option<StagedEntry>> {
    let _lock = acquire_store_lock(root)?;
    let directory = root.join(STAGED_DIRECTORY);
    fs::create_dir_all(&directory)?;
    // Free space alone is a conservative staging limit. Committed entries
    // may provide eviction credit at publication, after the stage is filled.
    let fits = || -> std::io::Result<bool> {
        let reserved = pending_bytes(&directory)?;
        Ok(incoming.saturating_add(reserved) <= current_budget(root, 0, 0))
    };
    // An abandoned stage consumes both logical reservations and disk blocks.
    // Recheck both after recovery, under the same store lock.
    if !(fits()? || (recover_staged_entries(root) && fits()?)) {
        return Ok(None);
    }
    let (path, file) = create_stage(&directory, "entry-")?;
    let stage = StagedEntry { path, file: Some(file) };
    let file = stage.file.as_ref().unwrap();
    file.try_lock()?;
    file.set_len(incoming)?;
    Ok(Some(stage))
}

fn pending_bytes(directory: &Path) -> std::io::Result<u64> {
    let mut reserved = 0u64;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        match entry.metadata() {
            Ok(metadata) if metadata.is_file() => reserved = reserved.saturating_add(metadata.len()),
            Ok(_) => (),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(reserved)
}

fn fill_stage(path: &Path, parts: &[&[u8]], stage: &mut StagedEntry) -> std::io::Result<blake3::Hash> {
    let mut digest = entry_hasher(path);
    for part in parts {
        digest.update(part);
    }
    let digest = digest.finalize();
    let file = stage.file.as_mut().unwrap();
    file.write_all(digest.as_bytes())?;
    for part in parts {
        file.write_all(part)?;
    }
    // There is no device flush. If power loss tears a committed file, its
    // digest makes it a cache miss. Process death during staging leaves the
    // previous entry intact.
    Ok(digest)
}

// Caller holds the store lock and reserved space for the entire grouped publication.
fn publish_locked(path: &Path, parts: &[&[u8]]) -> std::io::Result<blake3::Hash> {
    let (temporary, file) = create_stage(path.parent().unwrap(), "store-")?;
    let mut stage = StagedEntry { path: temporary, file: Some(file) };
    let digest = fill_stage(path, parts, &mut stage)?;
    stage.commit(path)?;
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_override_uses_platform_cache_root() {
        assert_eq!(resolve_cache_root(Some("".into())), default_root());
        assert_eq!(resolve_cache_root(Some(".".into())), Path::new("."));
    }

    #[test]
    fn warm_cache_open_recovers_legacy_reservation_when_idle() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().to_owned());
        let legacy = root.path().join("store.tmp");
        let lock = lock_store(root.path()).unwrap();
        fs::write(&legacy, b"writer reservation").unwrap();

        store.trim();
        assert!(legacy.exists(), "startup trim must leave an active writer's reservation");
        drop(lock);
        store.trim();
        assert!(!legacy.exists(), "read-only startup must recover the interrupted write");
    }

    #[test]
    fn store_lock_releases_retained_descriptor_on_all_exits() {
        let root = std::env::temp_dir().join(format!("vork-store-unlock-{}", std::process::id()));
        for exit in 0..3 {
            let mut retained = None;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::io::Result<()> {
                let lock = lock_store(&root)?;
                retained = Some(lock.0.try_clone()?);
                match exit {
                    0 => Ok(()),
                    1 => Err(std::io::Error::other("injected I/O failure")),
                    _ => panic!("injected unwind"),
                }
            }));
            let file = fs::File::open(root.join("store.lock")).unwrap();
            file.try_lock().expect("store scope must release retained descriptors");
            let _lock = StoreLock(file);
            drop(retained);
        }
        // Recovery failure occurs after acquisition and must release too.
        fs::create_dir(root.join("store.tmp")).unwrap();
        assert!(lock_store(&root).is_err());
        let file = fs::File::open(root.join("store.lock")).unwrap();
        file.try_lock().unwrap();
        drop(StoreLock(file));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn device_identity_ignores_where_the_card_sits() {
        let card = |bus: &str, device: u32, driver_info: &str| wgpu::AdapterInfo {
            name: "NVIDIA L4".into(),
            vendor: 0x10de,
            device,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: bus.into(),
            driver: "NVIDIA".into(),
            driver_info: driver_info.into(),
            backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            transient_saves_memory: false,
        };
        let here = card("0000:80:02.0", 0x27b8, "610.57.04");
        assert_eq!(device_identity(&here), device_identity(&card("0000:00:07.0", 0x27b8, "610.57.04")));
        assert_ne!(device_identity(&here), device_identity(&card("0000:80:02.0", 0x2bb5, "610.57.04")));
        assert_ne!(device_identity(&here), device_identity(&card("0000:80:02.0", 0x27b8, "610.58.01")));
        let mut other = here.clone();
        other.name = "NVIDIA L40S".into();
        assert_ne!(device_identity(&here), device_identity(&other));
        let mut other = here.clone();
        other.backend = wgpu::Backend::Gl;
        assert_ne!(device_identity(&here), device_identity(&other));
    }

    #[test]
    fn optional_persistence_reservations_bound_bytes_coalesce_and_release() {
        let admission=std::sync::Arc::new(PersistenceAdmission {state:Default::default(),capacity:100});
        let key=Path::new("one");
        let first=admission.reserve(key,60).unwrap();
        assert!(admission.reserve(key,1).is_none());
        assert!(admission.reserve(Path::new("two"),41).is_none());
        let second=admission.reserve(Path::new("two"),40).unwrap();
        assert_eq!(admission.state.lock().unwrap().bytes,100);
        drop(first);
        assert!(admission.reserve(key,60).is_some());
        drop(second);
        assert_eq!(admission.state.lock().unwrap().bytes,0);
        let lock=admission.state.lock().unwrap();
        assert!(admission.reserve(key,1).is_none(),"admission must not block on contention");
        drop(lock);
        assert!(admission.reserve(key,100).is_some());
    }

    #[test]
    fn retained_payload_remaps_after_eviction_and_rejects_corruption() {
        let root = std::env::temp_dir().join(format!("vork-remapped-test-{}", std::process::id()));
        let path = root.join("pixels.entry");
        write(&path, b"pixels").unwrap();
        let retained = open_payload(&path, 6).unwrap();
        assert_eq!(retained.map().unwrap().len(), 6);
        assert_eq!(&*retained.map().unwrap(), b"pixels");
        fs::remove_file(&path).unwrap();
        assert_eq!(&*retained.map().unwrap(), b"pixels");
        write(&path, b"replacement").unwrap();
        assert_eq!(&*retained.map().unwrap(), b"pixels");
        assert_eq!(&*open_payload(&path, 11).unwrap().map().unwrap(), b"replacement");
        fs::write(&path, b"truncated").unwrap();
        assert!(open_payload(&path, 6).is_none());
        let mut corrupt = vec![0; blake3::OUT_LEN];
        corrupt.extend_from_slice(b"pixels");
        fs::write(&path, corrupt).unwrap();
        assert!(open_payload(&path, 6).is_none());
        drop(retained);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mapped_payload_rejects_corrupt_and_truncated_entries() {
        let root = std::env::temp_dir().join(format!("vork-mapped-test-{}", std::process::id()));
        let path = root.join("test.entry");
        write(&path, b"pixels").unwrap();
        assert_eq!(&*read_mapped(&path).unwrap(), b"pixels");
        fs::write(&path, [0; blake3::OUT_LEN + 6]).unwrap();
        assert!(read_mapped(&path).is_none());
        fs::write(&path, [0; blake3::OUT_LEN - 1]).unwrap();
        assert!(read_mapped(&path).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    /// Entries are published without a device flush, so after a power loss a renamed entry can be
    /// empty, cut short, or its full length of zeros. Every loader reads each as a miss, never as
    /// an error or as content, and the next publication replaces it.
    #[test]
    fn entry_torn_by_power_loss_is_a_miss_for_every_loader() {
        let root = std::env::temp_dir().join(format!("vork-torn-entry-{}", std::process::id()));
        let path = root.join("driver.entry");
        let payload: Vec<u8> = (0..4096u32).flat_map(u32::to_le_bytes).collect();
        let whole = blake3::OUT_LEN + payload.len();
        let torn: [(&str, Box<dyn Fn(&Path)>); 5] = [
            ("empty", Box::new(|path: &Path| fs::write(path, b"").unwrap())),
            ("digest cut short", Box::new(|path: &Path| fs::OpenOptions::new().write(true).open(path).unwrap().set_len(blake3::OUT_LEN as u64 - 1).unwrap())),
            ("digest without payload", Box::new(|path: &Path| fs::OpenOptions::new().write(true).open(path).unwrap().set_len(blake3::OUT_LEN as u64).unwrap())),
            ("payload cut short", Box::new(move |path: &Path| fs::OpenOptions::new().write(true).open(path).unwrap().set_len(whole as u64 / 2).unwrap())),
            ("zeros of the full length", Box::new(move |path: &Path| fs::write(path, vec![0; whole]).unwrap())),
        ];
        for (case, tear) in &torn {
            assert!(write_entry(&path, &payload).unwrap());
            assert_eq!(read_pipeline(&path).as_deref(), Some(&payload[..]));
            tear(&path);
            assert!(read(&path).is_none(), "{case}: read");
            assert!(read_pipeline(&path).is_none(), "{case}: pipeline blob");
            assert!(read_mapped(&path).is_none(), "{case}: mapped");
            assert!(read_bounded(&path, u64::MAX).is_none(), "{case}: bounded");
            // The known-pipeline ledger loads through the same check: no key is trusted.
            assert!(crate::pipelines::Known::load(path.clone(), true).is_empty(), "{case}: ledger");
        }
        assert!(write_entry(&path, &payload).unwrap());
        assert_eq!(read(&path).as_deref(), Some(&payload[..]));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn simulation_checkpoints_follow_the_engine_device_and_driver_only() {
        let lineage = blake3::hash(b"scene, solver and program lineage");
        let l4 = |driver_info: &str| wgpu::AdapterInfo {
            name: "NVIDIA L4".into(), vendor: 0x10de, device: 0x27b8,
            device_type: wgpu::DeviceType::DiscreteGpu, device_pci_bus_id: String::new(),
            driver: "NVIDIA".into(), driver_info: driver_info.into(), backend: wgpu::Backend::Vulkan,
            subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
        };
        // What wgpu-hal reports for every Metal device: a name, no IDs, no driver.
        let m2 = wgpu::AdapterInfo {
            name: "Apple M2".into(), vendor: 0, device: 0,
            device_type: wgpu::DeviceType::IntegratedGpu, device_pci_bus_id: String::new(),
            driver: String::new(), driver_info: String::new(), backend: wgpu::Backend::Metal,
            subgroup_min_size: 4, subgroup_max_size: 64, transient_saves_memory: true,
        };
        // The same construction as `Store::new`, with the backend's driver key given.
        let store = |identity: &[u8], adapter: &wgpu::AdapterInfo, driver: Option<&[u8]>| Store {
            local_only: true,
            native: None,
            root: PathBuf::from("cache"),
            identity: blake3::hash(identity),
            simulation: driver.map(|driver| simulation_identity(device_identity(adapter), driver)),
        };
        let checkpoint = |store: &Store| store.simulation_path(3, lineage).unwrap();
        let here = store(b"renderer build A", &l4("610.57.04"), Some(b"vulkan 610.57.04 cache uuid A"));
        // The general cache identity is independent of simulation checkpoint keys.
        assert_eq!(checkpoint(&here), checkpoint(&store(b"renderer build B", &l4("610.57.04"), Some(b"vulkan 610.57.04 cache uuid A"))));
        // Another driver computes other floating-point results.
        assert_ne!(checkpoint(&here), checkpoint(&store(b"renderer build A", &l4("610.58.01"), Some(b"vulkan 610.58.01 cache uuid B"))));
        // So does another Metal compiler on the same Mac: an OS update changes
        // the archive key while the adapter description stays identical.
        let sequoia = store(b"renderer build A", &m2, Some(b"metal archive key, Version 15.5 (Build 24F74)"));
        assert_eq!(checkpoint(&sequoia), checkpoint(&store(b"renderer build B", &m2, Some(b"metal archive key, Version 15.5 (Build 24F74)"))));
        assert_ne!(checkpoint(&sequoia), checkpoint(&store(b"renderer build A", &m2, Some(b"metal archive key, Version 15.6 (Build 24G84)"))));
        // A device that reports no driver build keeps no checkpoints.
        assert!(store(b"renderer build A", &m2, None).simulation_path(3, lineage).is_none());
        // Another simulation engine build may compute different state.
        let other = here.clone().with_simulation_engine(b"another engine");
        assert_ne!(checkpoint(&here), checkpoint(&other));
        assert_eq!(here.path("decoded-texture", 1, lineage), other.path("decoded-texture", 1, lineage));
    }

    // Exercise the same source tree hashing the build script uses.
    mod simulation_sources {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/build_simulation.rs"));

        fn engine(src: &Path) -> blake3::Hash {
            let mut hash = blake3::Hasher::new();
            hash_executor(src, &mut hash);
            hash.finalize()
        }

        #[test]
        fn checkpoints_follow_executor_edits_only() {
            let root = tempfile::tempdir().unwrap();
            let src = root.path().join("src");
            let executor = src.join("compute");
            fs::create_dir_all(&executor).unwrap();
            for &file in SHARED_EXECUTOR_FILES {
                let path = root.path().join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, b"").unwrap();
            }
            let bindings = executor.join("compute_pages.rs");
            fs::write(&bindings, "fn binding() {}").unwrap();
            let before = engine(root.path());
            fs::write(src.join("compute_declarations_tests.rs"), "updated test").unwrap();
            fs::write(src.join("canvas.rs"), "updated renderer").unwrap();
            assert_eq!(before, engine(root.path()));
            for file in ["src/rt.rs", "src/buffers_storage_planner.rs", "src/geometry_chain.rs"] {
                fs::write(root.path().join(file), b"changed").unwrap();
                assert_ne!(before, engine(root.path()), "{file}");
                fs::write(root.path().join(file), b"").unwrap();
            }
            fs::write(bindings, "fn binding(slot: u32) {}").unwrap();
            assert_ne!(before, engine(root.path()));
        }
    }

    #[test]
    fn portable_artifacts_share_content_across_builds_and_devices() {
        let a = Store {
            local_only: true,
            native: None,
            root: PathBuf::from("cache"),
            identity: blake3::hash(b"build A device A"),
            simulation: None,
        };
        let b = Store {
            local_only: true,
            native: None,
            root: a.root.clone(),
            identity: blake3::hash(b"build B device B"),
            simulation: None,
        };
        let content = blake3::hash(b"image");
        for kind in [
            "decoded-texture",
            "native-decoded-texture",
            "compressed-texture",
        ] {
            assert_eq!(a.path(kind, 2, content), b.path(kind, 2, content));
        }
        assert_eq!(
            a.path("slang-variant", 1, content),
            b.path("slang-variant", 1, content)
        );
        assert_eq!(
            a.path("slang-program", 1, content),
            b.path("slang-program", 1, content)
        );
        assert_ne!(a.path("pipeline", 1, content), b.path("pipeline", 1, content));
        assert_ne!(
            a.path("slang-variant", 1, content),
            a.path("slang-variant", 1, blake3::hash(b"changed shader"))
        );
    }

    /// The bundle's writer is scripts/shader_bundle.py (Python's lzma: LZMA2 at
    /// preset 6 with CRC64), not this crate's encoder, which stores chunks
    /// unpacked and unchecked. The fixture is that writer's output for a 3 MiB
    /// entry, so this reads compressed chunks, a chunk boundary and the check.
    #[test]
    fn a_bundle_entry_written_by_the_release_exporter_is_read() {
        const NAME: &str = "5555555555555555555555555555555555555555555555555555555555555555.slang-variant-v1.entry";
        let payload: Vec<u8> = (0..3u64 << 20).map(|i| if i % 4096 < 4000 { ((i * i >> 7) ^ (i >> 3)) as u8 } else { 0 }).collect();
        let root = std::env::temp_dir().join(format!("vork-exported-shader-{}", std::process::id()));
        let (cache, shaders) = (root.join("cache"), root.join("shaders"));
        fs::create_dir_all(&cache).unwrap();
        fs::create_dir_all(&shaders).unwrap();
        let packed = include_bytes!(concat!("../tests/fixtures/shipped-shader/", "5555555555555555555555555555555555555555555555555555555555555555.slang-variant-v1.entry.xz"));
        fs::write(shaders.join(format!("{NAME}.xz")), packed).unwrap();
        assert_eq!(read_with_shaders(&cache.join(NAME), || Some(&shaders)).as_deref(), Some(payload.as_slice()));
        // The same valid stream under another entry's name fails that entry's digest.
        let other = NAME.replace('5', "6");
        fs::write(shaders.join(format!("{other}.xz")), packed).unwrap();
        assert!(read_with_shaders(&cache.join(&other), || Some(&shaders)).is_none());
        // A damaged stream is a miss.
        let mut damaged = packed.to_vec();
        let middle = damaged.len() / 2;
        damaged[middle] ^= 0x55;
        let _ = fs::remove_file(cache.join(NAME));
        fs::write(shaders.join(format!("{NAME}.xz")), damaged).unwrap();
        assert!(read_with_shaders(&cache.join(NAME), || Some(&shaders)).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packaged_metal_library_switch_uses_the_current_catalogue() {
        use crate::sha256::Sha256;

        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().join("cache"));
        let path = store.path("metal-library", 1, blake3::hash(b"same source and compiler"));
        let name = path.file_name().unwrap().to_str().unwrap();
        let package = |directory: &str, payload: &[u8]| {
            let shaders = root.path().join(directory);
            let entry = shaders.join(name);
            write(&entry, payload).unwrap();
            let bytes = fs::read(entry).unwrap();
            let mut packed = Vec::new();
            lzma_rs::xz_compress(&mut bytes.as_slice(), &mut packed).unwrap();
            fs::write(shaders.join(format!("{name}.xz")), &packed).unwrap();
            (shaders, format!("{:x}", Sha256::digest(&packed)))
        };
        let (first, first_digest) = package("first", b"first library");
        let (second, second_digest) = package("second", b"second library");

        write(&path, b"unscoped library cached by an older build").unwrap();
        let load = |shaders: &Path, digest: &str| {
            read_packaged_metal_library(&store, &path, shaders, digest)
        };
        assert_eq!(load(&first, &first_digest).unwrap(), b"first library");
        // An otherwise valid stream cannot populate the other package's key.
        assert!(load(&first, &second_digest).is_none());
        assert_eq!(load(&second, &second_digest).unwrap(), b"second library");
        let missing = root.path().join("missing");
        assert_eq!(load(&missing, &second_digest).unwrap(), b"second library");
        assert_eq!(load(&missing, &first_digest).unwrap(), b"first library");
    }

    #[test]
    fn shipped_shader_fallback_checks_integrity_and_excludes_device_state() {
        let root = std::env::temp_dir().join(format!("vork-shipped-shaders-{}", std::process::id()));
        let store = Store::for_test(root.join("cache"));
        let shaders = root.join("shaders");
        for kind in ["path-stage", "slang-variant", "slang-program", "slang-closed-input", "slang-input", "pipeline", "pipeline-keys", "shader-warm"] {
            let version = if kind == "slang-program" {2} else {1};
            let path = store.path(kind, version, blake3::hash(b"fixture"));
            // A shipped asset is the store entry, packed.
            let entry = shaders.join(path.file_name().unwrap());
            write(&entry, b"shipped").unwrap();
            let shipped = shaders.join(format!("{}.xz", path.file_name().unwrap().to_str().unwrap()));
            let mut packed = Vec::new();
            lzma_rs::xz_compress(&mut fs::read(&entry).unwrap().as_slice(), &mut packed).unwrap();
            fs::write(&shipped, &packed).unwrap();
            fs::remove_file(&entry).unwrap();
            let portable = matches!(kind, "path-stage" | "slang-variant" | "slang-program" | "slang-closed-input");
            assert_eq!(read_with_shaders(&path, || Some(&shaders)), portable.then(|| b"shipped".to_vec()));
            write(&path, b"local").unwrap();
            assert_eq!(read_with_shaders(&path, || panic!("local hit resolved a package path")).unwrap(), b"local");
            if !portable {
                fs::remove_file(&path).unwrap();
                assert!(read_with_shaders(&path, || panic!("nonportable miss resolved a package path")).is_none());
            }
            fs::write(&path, b"corrupt").unwrap();
            assert_eq!(read_with_shaders(&path, || Some(&shaders)), portable.then(|| b"shipped".to_vec()));
            // The asset was published to the store: the next read expands nothing.
            assert_eq!(read_bounded(&path, u64::MAX), portable.then(|| b"shipped".to_vec()));
            let _ = fs::remove_file(&path);
            // A stream that expands to other bytes fails the entry's digest.
            let mut other = Vec::new();
            lzma_rs::xz_compress(&mut [0u8; 64].as_slice(), &mut other).unwrap();
            fs::write(&shipped, &other).unwrap();
            assert!(read_with_shaders(&path, || Some(&shaders)).is_none());
            fs::write(&shipped, b"corrupt").unwrap();
            assert!(read_with_shaders(&path, || Some(&shaders)).is_none());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn concurrent_process_budget_worker() {
        let Some(root) = std::env::var_os("VORK_CACHE_TEST_ROOT") else {
            return;
        };
        let root = PathBuf::from(root);
        for i in 0..24 {
            let path = root.join(format!("{}-{i}.entry", std::process::id()));
            let payload = vec![i as u8; 128];
            write(&path, &payload).unwrap();
            // Another writer may evict this entry, but a hit must be complete.
            if let Some(hit) = read(&path) {
                assert_eq!(hit, payload);
            }
        }
    }

    #[test]
    fn concurrent_processes_obey_budget_and_recover_interrupted_writer() {
        let root = std::env::temp_dir().join(format!("vork-budget-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("store.tmp"), b"interrupted write").unwrap();
        let mut children: Vec<_> = (0..4)
            .map(|_| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "disk_cache::tests::concurrent_process_budget_worker",
                    ])
                    .env("VORK_CACHE_TEST_ROOT", &root)
                    .env("VORK_CACHE_BYTES", "1024")
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in &mut children {
            assert!(child.wait().unwrap().success());
        }
        assert!(!root.join("store.tmp").exists());
        let bytes: u64 = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .filter(|entry| entry.path().extension().is_some_and(|e| e == "entry"))
            .map(|entry| entry.metadata().unwrap().len())
            .sum();
        assert!(bytes > 0 && bytes <= 1024, "{bytes}");
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn pending_envelope_consumes_headroom_before_its_first_write() {
        let root = tempfile::tempdir().unwrap();
        let budget = 1024;
        TEST_AVAILABLE_SPACE.with(|space| {
            space.replace(Some(Box::new(move |_| budget * DISK_CACHE_HEADROOM_DIVISOR)));
        });
        let held = admit_stage(root.path(), budget - blake3::OUT_LEN as u64).unwrap().unwrap();
        let path = root.path().join("another.entry");
        assert!(!write_entry(&path, b"x").unwrap());
        assert!(!path.exists());
        drop(held);
        assert!(write_entry(&path, b"x").unwrap());
        TEST_AVAILABLE_SPACE.with(|space| space.take());
    }

    #[cfg(unix)]
    #[test]
    fn reservation_rechecks_free_space_before_evicting_committed_entries() {
        let root = tempfile::tempdir().unwrap();
        let kept = root.path().join("keep.entry");
        fs::write(&kept, [0; 64]).unwrap();
        let live = admit_stage(root.path(), 64).unwrap().unwrap();
        let orphan = root.path().join(STAGED_DIRECTORY).join("orphan.tmp");
        fs::write(&orphan, [0; 1024]).unwrap();
        TEST_AVAILABLE_SPACE.with(|space| {
            space.replace(Some(Box::new(move |_| {
                if orphan.exists() { 0 } else { 128 * DISK_CACHE_HEADROOM_DIVISOR }
            })));
        });
        let _lock = acquire_store_lock(root.path()).unwrap();
        assert!(reserve(root.path(), 64, &[], &[], true).unwrap());
        assert!(kept.exists());
        assert!(live.path.exists());
        TEST_AVAILABLE_SPACE.with(|space| space.take());
    }

    #[cfg(unix)]
    #[test]
    fn stage_admission_reclaims_abandoned_stages_under_space_pressure() {
        struct ResetSpace;
        impl Drop for ResetSpace {
            fn drop(&mut self) {
                TEST_AVAILABLE_SPACE.with(|space| space.take());
            }
        }
        let _reset = ResetSpace;
        let root = tempfile::tempdir().unwrap();
        let live = admit_stage(root.path(), 64).unwrap().unwrap();
        // Logical reservation pressure: pending bytes exceed the budget until the orphan is reaped.
        let orphan_reservation = root.path().join(STAGED_DIRECTORY).join("orphan-reservation.tmp");
        fs::write(&orphan_reservation, [0; 1024]).unwrap();
        TEST_AVAILABLE_SPACE.with(|space| {
            space.replace(Some(Box::new(|_| 128 * DISK_CACHE_HEADROOM_DIVISOR)));
        });
        assert!(orphan_reservation.exists());
        let first = root.path().join("first.entry");
        assert!(write_entry(&first, b"first").unwrap());
        assert_eq!(read(&first).unwrap(), b"first");
        assert!(live.path.exists());
        assert!(!orphan_reservation.exists());
        // Disk-space pressure: pending bytes fit, so admission must recheck free space after reaping.
        let orphan_blocks = root.path().join(STAGED_DIRECTORY).join("orphan-blocks.tmp");
        fs::write(&orphan_blocks, [0; 16]).unwrap();
        let watched = orphan_blocks.clone();
        TEST_AVAILABLE_SPACE.with(|space| {
            space.replace(Some(Box::new(move |_| {
                if watched.exists() { 0 } else { 128 * DISK_CACHE_HEADROOM_DIVISOR }
            })));
        });
        assert!(orphan_blocks.exists());
        let second = root.path().join("second.entry");
        assert!(write_entry(&second, b"more").unwrap());
        assert_eq!(read(&second).unwrap(), b"more");
        assert!(live.path.exists());
        assert!(!orphan_blocks.exists());
    }

    #[test]
    fn concurrent_publication_worker() {
        let Some(root) = std::env::var_os("VORK_PUBLICATION_TEST_ROOT") else { return };
        let root = PathBuf::from(root);
        if std::env::var_os("VORK_PUBLICATION_TEST_INTERRUPT").is_some() {
            let mut stage = admit_stage(&root, 256 * 1024 + 32).unwrap().unwrap();
            // Leave only the beginning of the replacement's envelope on disk.
            let partial = entry_hasher(&root.join("shared.entry")).finalize();
            stage.file.as_mut().unwrap().write_all(&partial.as_bytes()[..16]).unwrap();
            fs::write(root.join("staged"), stage.path.file_name().unwrap().as_encoded_bytes()).unwrap();
            loop { std::thread::park(); }
        }

        let shared = root.join("shared.entry");
        let payload = vec![42; 256 * 1024];
        for i in 0..12 {
            let path = root.join(format!("{}-{i}.entry", std::process::id()));
            assert!(write_entry(&path, &payload).unwrap());
            assert!(write_entry(&shared, &payload).unwrap());
            assert_eq!(read(&shared).unwrap(), payload);
            assert_eq!(read(&path).unwrap(), payload);
        }
    }

    #[test]
    fn concurrent_publication_preserves_entries_when_a_writer_is_killed() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().to_owned());
        let shared = root.path().join("shared.entry");
        let payload = vec![42; 256 * 1024];
        assert!(write_entry(&shared, &payload).unwrap());

        let worker = || {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "disk_cache::tests::concurrent_publication_worker"])
                .env("VORK_PUBLICATION_TEST_ROOT", root.path())
                .env("VORK_CACHE_BYTES", (32 * 1024 * 1024).to_string())
                .stdout(std::process::Stdio::null());
            command
        };
        let mut interrupted = worker().env("VORK_PUBLICATION_TEST_INTERRUPT", "1").spawn().unwrap();
        let marker = root.path().join("staged");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let staged = loop {
            if let Ok(name) = fs::read_to_string(&marker)
                && name.ends_with(".tmp")
            {
                break root.path().join(STAGED_DIRECTORY).join(name);
            }
            if std::time::Instant::now() >= deadline {
                let _ = interrupted.kill();
                let _ = interrupted.wait();
                panic!("writer did not stage its partial entry");
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        store.trim();
        let active_stage_survived = staged.exists();
        let mut children: Vec<_> = (0..4).map(|_| worker().spawn().unwrap()).collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let published_while_staging = loop {
            if children.iter_mut().any(|child| child.try_wait().unwrap().is_some_and(|status| status.success())) {
                break true;
            }
            if std::time::Instant::now() >= deadline {
                break false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        interrupted.kill().unwrap();
        assert!(!interrupted.wait().unwrap().success());

        for child in &mut children {
            assert!(child.wait().unwrap().success());
            for i in 0..12 {
                let path = root.path().join(format!("{}-{i}.entry", child.id()));
                assert_eq!(read(&path).unwrap(), payload);
            }
        }
        assert!(active_stage_survived, "trim reclaimed a live writer's staging file");
        assert!(published_while_staging, "other writers waited for an unfinished stage");
        assert_eq!(read(&shared).unwrap(), payload);
        let live = admit_stage(root.path(), 64).unwrap().unwrap();
        assert!(staged.exists(), "killed writer's staging file was already reclaimed before trim");
        store.trim();
        assert!(!staged.exists(), "trim did not reclaim the killed writer's staging file");
        assert!(live.path.exists(), "trim reclaimed a live writer's staging file");
    }

    #[test]
    fn incomplete_budget_record_forces_a_scan_after_publication() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("first.entry");
        assert!(write_entry(&path, b"first").unwrap());
        let lock = acquire_store_lock(root.path()).unwrap();
        assert_eq!(lock.bytes(root.path()), Some(37));
        lock.invalidate_bytes().unwrap();
        // Simulate a writer interrupted between rename and recording the new total.
        let second = root.path().join("second.entry");
        publish_locked(&second, &[b"second"]).unwrap();
        (&lock.0).seek(SeekFrom::Start(0)).unwrap();
        (&lock.0).write_all(&[0; 17]).unwrap();
        drop(lock);

        let third = root.path().join("third.entry");
        assert!(write_entry(&third, b"third").unwrap());
        let lock = acquire_store_lock(root.path()).unwrap();
        assert_eq!(lock.bytes(root.path()), Some(37 + 38 + 37));
        assert_eq!(read(&second).unwrap(), b"second");
    }

    #[test]
    fn opened_reader_survives_eviction_and_hits_refresh_lru() {
        let root = std::env::temp_dir().join(format!("vork-reader-test-{}", std::process::id()));
        let store = Store {
            local_only: true,
            native: None,
            root: root.clone(),
            identity: blake3::hash(b"test"),
            simulation: None,
        };
        let old = store.path("texture", 1, blake3::hash(b"old"));
        let recent = store.path("texture", 1, blake3::hash(b"recent"));
        write(&old, b"old").unwrap();
        write(&recent, b"recent").unwrap();
        let mapped = read_mapped(&recent).unwrap();
        for path in [&old, &recent] {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_times(fs::FileTimes::new().set_modified(SystemTime::UNIX_EPOCH))
                .unwrap();
        }
        assert_eq!(read(&old).unwrap(), b"old");
        let mut opened = fs::File::open(&recent).unwrap();
        let files = [&old, &recent]
            .into_iter()
            .map(|path| {
                let meta = fs::metadata(path).unwrap();
                (meta.modified().unwrap(), meta.len(), path.clone())
            })
            .collect();
        trim_to_budget(files, 73, 35);
        assert!(old.exists());
        assert!(!recent.exists());
        let mut bytes = Vec::new();
        opened.read_to_end(&mut bytes).unwrap();
        assert_eq!(&bytes[blake3::OUT_LEN..], b"recent");
        assert_eq!(&*mapped, b"recent");
        // SMB defers the server-side unlink while a reader handle is open.
        drop(opened);
        drop(mapped);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pipeline_blob_survives_beyond_the_former_entry_cap() {
        let root = std::env::temp_dir().join(format!("vork-pipeline-large-{}", std::process::id()));
        let path = root.join("driver.entry");
        let payload = vec![7; 64 * 1024 * 1024 + 1];
        assert!(write_entry(&path, &payload).unwrap());
        assert_eq!(read_pipeline(&path).as_deref(), Some(payload.as_slice()));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pipeline_budget_worker() {
        let Some(root) = std::env::var_os("VORK_PIPELINE_TEST_ROOT") else { return; };
        let path = PathBuf::from(root).join("driver.entry");
        static FAILURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        use std::sync::atomic::Ordering::Relaxed;
        observe_entry_write_failures(|_, _| { FAILURES.fetch_add(1, Relaxed); });
        write_entry(&path, b"previous").unwrap();
        assert_eq!(FAILURES.load(Relaxed), 0);
        // Shader writers use the best-effort API, which accepts a budget refusal.
        write(&path, &[0; 1024]).unwrap();
        assert_eq!(FAILURES.load(Relaxed), 1);
        assert!(!write_entry(&path, &[0; 1024]).unwrap());
        assert_eq!(read_pipeline(&path).as_deref(), Some(&b"previous"[..]));
    }

    #[test]
    fn pipeline_budget_failure_preserves_previous_blob() {
        let root = std::env::temp_dir().join(format!("vork-pipeline-budget-{}", std::process::id()));
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "disk_cache::tests::pipeline_budget_worker"])
            .env("VORK_PIPELINE_TEST_ROOT", &root).env("VORK_CACHE_BYTES", "128")
            .status().unwrap();
        assert!(status.success());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn atomic_writers_and_corrupt_entry_recovery() {
        let root = std::env::temp_dir().join(format!("vork-store-test-{}", std::process::id()));
        let store = Store {
            local_only: true,
            native: None,
            root: root.clone(),
            identity: blake3::hash(b"build + adapter"),
            simulation: None,
        };
        let hash = blake3::hash(b"source");
        let path = store.path("texture", 1, hash);
        assert_ne!(path, store.path("texture", 2, hash));
        assert_ne!(path, store.path("pipeline", 1, hash));
        assert_ne!(
            path,
            store.path("texture", 1, blake3::hash(b"different source"))
        );
        assert!(read(&path).is_none());
        write(&path, b"writer A").unwrap();
        std::thread::scope(|scope| {
            for payload in [b"writer A", b"writer B"] {
                let path = &path;
                scope.spawn(move || {
                    for _ in 0..16 { write(path, payload).unwrap(); }
                });
            }
            let path = &path;
            scope.spawn(move || {
                for _ in 0..128 {
                    if let Some(data) = read(path) {
                        assert!(data == b"writer A" || data == b"writer B");
                    }
                }
            });
        });
        let data = read(&path).unwrap();
        assert!(data == b"writer A" || data == b"writer B");
        let other = store.path("texture", 1, blake3::hash(b"other request"));
        fs::copy(&path, &other).unwrap();
        assert!(read(&other).is_none(), "a valid envelope from another key is a miss");
        assert!(read_mapped(&other).is_none());
        fs::remove_file(&other).unwrap();
        fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(17).unwrap();
        assert!(read(&path).is_none(), "a truncated entry is a miss");
        write(&path, b"repaired after truncation").unwrap();
        let mut broken = fs::read(&path).unwrap();
        *broken.last_mut().unwrap() ^= 1;
        fs::write(&path, broken).unwrap();
        assert!(read(&path).is_none());
        // Process exit during a background publication leaves only an ignored
        // reservation. The next writer recovers it under the store lock.
        fs::write(root.join("store.tmp"), b"partial background artifact").unwrap();
        // So does a writer that ended between creating its temporary file and renaming it.
        fs::write(root.join("store-1-2-3.tmp"), b"partial background artifact").unwrap();
        assert!(read(&path).is_none());
        write(&path, b"recomputed").unwrap();
        assert_eq!(read(&path).unwrap(), b"recomputed");
        assert!(!root.join("store.tmp").exists());
        assert!(!root.join("store-1-2-3.tmp").exists());
        assert_eq!(fs::read_dir(root.join(STAGED_DIRECTORY)).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn eviction_is_shared_across_artifact_kinds() {
        let root = std::env::temp_dir().join(format!("vork-trim-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let store = Store {
            local_only: true,
            native: None,
            root: root.clone(),
            identity: blake3::hash(b"build + adapter"),
            simulation: None,
        };
        let old = store.path("pipeline", 1, blake3::hash(b"old"));
        let recent = store.path("hdr", 1, blake3::hash(b"recent"));
        for (path, age) in [(&old, 1), (&recent, 2)] {
            let file = fs::File::create(path).unwrap();
            // Sparse files exercise the real budget without writing a GiB.
            file.set_len(513).unwrap();
            file.set_times(
                fs::FileTimes::new()
                    .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(age)),
            )
            .unwrap();
        }
        let files = [&old, &recent]
            .into_iter()
            .map(|path| {
                let meta = fs::metadata(path).unwrap();
                (meta.modified().unwrap(), meta.len(), path.clone())
            })
            .collect();
        trim_to_budget(files, 1026, 1024);
        assert!(!old.exists());
        assert!(recent.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn overflowing_writes_at_budget_clear_headroom_to_avoid_rescanning_every_write() {
        const NAME: &str = "overflowing_writes_at_budget_clear_headroom_to_avoid_rescanning_every_write";
        const BUDGET: u64 = 16 * 1024;
        if std::env::var_os("VORK_HYSTERESIS_TEST_ROOT").is_none() {
            let root = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &format!("disk_cache::tests::{NAME}")])
                .env("VORK_CACHE_BYTES", BUDGET.to_string())
                .env("VORK_HYSTERESIS_TEST_ROOT", root.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let root = PathBuf::from(std::env::var_os("VORK_HYSTERESIS_TEST_ROOT").unwrap());
        let payload = [0xABu8; 96]; // 32-byte digest + 96-byte payload = 128 bytes on disk.
        let entry_bytes = (blake3::OUT_LEN + payload.len()) as u64;
        let capacity = (BUDGET / entry_bytes) as usize;
        for i in 0..capacity {
            let path = root.join(format!("seed-{i:04}.entry"));
            assert!(write_entry(&path, &payload).unwrap());
        }
        TEST_RESERVE_SCANS.with(|count| count.set(0));
        let headroom_entries = ((BUDGET / DISK_CACHE_EVICT_HEADROOM_DIVISOR) / entry_bytes) as usize;
        for i in 0..headroom_entries {
            let path = root.join(format!("new-{i:04}.entry"));
            assert!(write_entry(&path, &payload).unwrap());
        }
        let scans = TEST_RESERVE_SCANS.with(|count| count.get());
        assert_eq!(scans, 1, "first overflowing write should clear headroom for the next {headroom_entries} writes");
        for i in 0..headroom_entries {
            let path = root.join(format!("new-{i:04}.entry"));
            assert_eq!(read(&path).as_deref(), Some(payload.as_slice()));
        }
        let total: u64 = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .filter(|entry| entry.path().extension().is_some_and(|e| e == "entry"))
            .map(|entry| entry.metadata().unwrap().len())
            .sum();
        assert!(total <= BUDGET, "store exceeded budget: {total} > {BUDGET}");
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RESERVE_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Checked before touching TEST_MAPPED_READS so tests that do not record
    // mapped reads never trigger lazy TLS destructor registration (32 B).
    static TEST_MAPPED_READ_RECORDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_MAPPED_READS: std::cell::RefCell<Option<Vec<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record_mapped_read(path: &Path) {
    if !TEST_MAPPED_READ_RECORDING.get() {
        return;
    }
    TEST_MAPPED_READS.with(|reads| {
        if let Some(reads) = reads.borrow_mut().as_mut() {
            reads.push(path.to_path_buf());
        }
    });
}

#[cfg(test)]
pub(crate) fn record_mapped_reads<T>(f: impl FnOnce() -> T) -> (T, Vec<PathBuf>) {
    struct Guard(Option<Vec<PathBuf>>, bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MAPPED_READ_RECORDING.set(self.1);
            TEST_MAPPED_READS.with(|reads| *reads.borrow_mut() = self.0.take());
        }
    }
    let was_recording = TEST_MAPPED_READ_RECORDING.replace(true);
    let previous = TEST_MAPPED_READS.with(|reads| reads.borrow_mut().replace(Vec::new()));
    let _guard = Guard(previous, was_recording);
    let result = f();
    let recorded = TEST_MAPPED_READS
        .with(|reads| reads.borrow_mut().take())
        .unwrap_or_default();
    (result, recorded)
}

#[cfg(all(test, unix))]
type AvailableSpace = Box<dyn Fn(&Path) -> u64>;

#[cfg(all(test, unix))]
thread_local! {
    pub(crate) static TEST_AVAILABLE_SPACE: std::cell::RefCell<Option<AvailableSpace>> =
        std::cell::RefCell::new(None);
}

/// Query the filesystem containing the one cache; unavailable accounting skips eviction.
#[cfg(unix)]
fn available_space(path: &Path) -> Option<u64> {
    #[cfg(test)]
    if let Some(free) = TEST_AVAILABLE_SPACE.with(|value| value.borrow().as_ref().map(|free| free(path))) {
        return Some(free);
    }
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: path is NUL-terminated and stat points to writable storage.
    if unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return None;
    }
    let stat = unsafe { stat.assume_init() };
    (stat.f_bavail as u64).checked_mul(stat.f_frsize as u64)
}
#[cfg(not(any(unix, windows)))]
fn available_space(_path: &Path) -> Option<u64> {
    None
}

#[cfg(windows)]
fn available_space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available = 0;
    // SAFETY: path is NUL-terminated; the output pointer is valid and optional outputs are null.
    let success = unsafe {
        GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (success != 0).then_some(available)
}

/// Advise once per process; cache availability never controls rendering.
fn network_notice(root: &Path) {
    static NOTICE: std::sync::Once = std::sync::Once::new();
    let Ok(root) = std::path::absolute(root) else { return };
    let mut existing = root.as_path();
    while !existing.exists() {
        let Some(parent) = existing.parent() else { return };
        existing = parent;
    }
    if network_filesystem(existing) {
        NOTICE.call_once(|| { let _ = writeln!(std::io::stderr(), "vork: cache is on a network filesystem; consider a local VORK_CACHE_DIR for reliable, faster caching"); });
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn network_filesystem(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else { return false };
    let mut info = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: statfs initializes info on success and path is NUL terminated.
    if unsafe { libc::statfs(path.as_ptr(), info.as_mut_ptr()) } != 0 { return false }
    let info = unsafe { info.assume_init() };
    #[cfg(target_os = "linux")]
    {
        // NFS, SMB/CIFS, SMB2, NCP, 9P, AFS, Ceph and Coda (linux/magic.h).
        matches!(info.f_type as u64, 0x6969 | 0x517b | 0xff534d42 | 0xfe534d42 |
            0x564c | 0x01021997 | 0x5346414f | 0x6b414653 | 0x00c36400 | 0x73757245)
    }
    #[cfg(target_os = "macos")]
    { info.f_flags & libc::MNT_LOCAL as u32 == 0 }
}

#[cfg(windows)]
fn network_filesystem(path: &Path) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetDriveTypeW(root: *const u16) -> u32; }
    use std::path::{Component, Prefix};
    let Ok(path) = std::path::absolute(path) else { return false };
    let Some(Component::Prefix(prefix)) = path.components().next() else { return false };
    let drive = match prefix.kind() {
        Prefix::UNC(..) | Prefix::VerbatimUNC(..) => return true,
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => drive,
        _ => return false,
    };
    let root: Vec<u16> = format!("{}:\\", char::from(drive)).encode_utf16().chain(Some(0)).collect();
    // SAFETY: root is a NUL-terminated drive root; this API retains no pointer.
    unsafe { GetDriveTypeW(root.as_ptr()) == 4 }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn network_filesystem(_: &Path) -> bool { false }

#[cfg(test)]
mod stream_codec_tests {
    use super::*;
    use vork_limits::host::{Budget, Phase};

    #[test]
    fn stream_encoder_and_reader_roundtrip_and_reject_corrupt_entries() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("stream.entry");
        let budget = Budget::new(1 << 20);
        write_stream(&path, "test stream", &budget, |enc| {
            enc.write_u32(42)?;
            enc.write_array(&[1.0f32, 2.5, -3.0])?;
            enc.write_array(b"NORMAL")?;
            Ok(())
        })?;
        let mapped = read_mapped(&path).expect("written cache entry");
        let mut reader = StreamReader::new(&mapped, "test stream");
        let mut owner = Phase::default().reserve(&budget, "test owner")?;
        assert_eq!(u32::from_le_bytes(reader.take(4)?.try_into()?), 42);
        let floats: Vec<f32> = reader.retained_array(&budget, &mut owner, "floats")?;
        assert_eq!(floats, [1.0, 2.5, -3.0]);
        assert_eq!(reader.string(&budget, &mut owner, "name")?, "NORMAL");
        assert!(reader.is_empty());

        // Truncated input and count overflow are rejected cleanly.
        let mut truncated = StreamReader::new(&mapped[..6], "test stream");
        assert!(truncated.take(4).is_ok());
        assert!(truncated.count().is_err());

        let mut overflow = Vec::new();
        overflow.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut bad = StreamReader::new(&overflow, "test stream");
        assert!(bad.array::<u32>(&budget, "overflow").is_err());
        Ok(())
    }
}
