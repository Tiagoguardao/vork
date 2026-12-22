//! Optional native cache carried beside the executable. A seed is one checksummed
//! inventory; only the final blob rename makes its ledger visible to the loader.
use std::io::Write as _;
use anyhow::Context as _;
use super::{Store, device_identity, entry_hasher, lock_store, read_pipeline};
use crate::sha256::Sha256;
use std::{
    collections::HashSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, Weak},
    time::SystemTime,
};

pub(super) fn backend_key(device: &wgpu::Device) -> Option<Vec<u8>> {
    // SAFETY: only query the validation key of the live device, through its guard.
    #[cfg(any(target_os = "linux", windows))]
    if let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() } {
        // SAFETY: the physical device belongs to this live HAL device's instance.
        let properties = unsafe {
            hal.shared_instance()
                .raw_instance()
                .get_physical_device_properties(hal.raw_physical_device())
        };
        return Some(vulkan_key(&properties).to_vec());
    }
    #[cfg(target_os = "macos")]
    if let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
        use wgpu::hal::Device as _;
        // Metal's adapter description omits the OS build. The archive key includes it.
        return hal.pipeline_cache_validation_key().map(Vec::from);
    }
    None
}

// Keep the driver's version and its separate opaque cache compatibility UUID.
#[cfg(any(target_os = "linux", windows))]
fn vulkan_key(properties: &ash::vk::PhysicalDeviceProperties) -> [u8; 32] {
    let mut key = [0; 32];
    key[..4].copy_from_slice(&properties.driver_version.to_be_bytes());
    key[16..].copy_from_slice(&properties.pipeline_cache_uuid);
    key
}

#[cfg(target_os = "linux")]
pub(crate) fn probe_driver_cache_families<T>(
    path_supported: bool,
    mut admit: impl FnMut(PipelineFamily) -> Option<T>,
) -> Option<T> {
    let general = admit(PipelineFamily::General)?;
    if path_supported { admit(PipelineFamily::QueuedPath)?; }
    Some(general)
}

#[cfg(target_os = "linux")]
pub(crate) fn probe_seed_families<T>(
    prepare: Option<impl FnOnce()>,
    mut admit: impl FnMut(PipelineFamily) -> Option<T>,
) -> Option<T> {
    let general = admit(PipelineFamily::General);
    let Some(prepare) = prepare else {
        return general.or_else(|| admit(PipelineFamily::QueuedPath));
    };
    let queued = admit(PipelineFamily::QueuedPath);
    if general.is_some() && queued.is_some() {
        return general;
    }
    prepare();
    // Reserving a download can trim the store. Check what is available now.
    admit(PipelineFamily::General).or_else(|| admit(PipelineFamily::QueuedPath))
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
pub(crate) fn pending_seed_download(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
) -> Option<(String, PathBuf)> {
    if cloud_seed_base().is_none() {
        return None;
    }
    let key = seed_identity(device_identity(adapter), &backend_key(device)?);
    let key = key.to_hex().to_string();
    let (directory, from_download_cache) = seed_directory(super::shipped_shaders()?, &key)?;
    (from_download_cache && !has_complete_seed_pair(&directory, &key))
        .then_some((key, directory))
}

#[cfg(target_os = "linux")]
pub(crate) fn vulkan_adapter_seed_key(adapter: &wgpu::Adapter) -> Option<blake3::Hash> {
    // SAFETY: query properties through the live HAL adapter's instance.
    let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let properties = unsafe {
        hal.shared_instance().raw_instance().get_physical_device_properties(hal.raw_physical_device())
    };
    Some(seed_identity(device_identity(&adapter.get_info()), &vulkan_key(&properties)))
}

#[cfg(target_os = "linux")]
pub(crate) fn has_pipeline_seed_candidate(adapter: &wgpu::Adapter, fetch: bool) -> bool {
    let Some(key) = vulkan_adapter_seed_key(adapter) else { return false; };
    let key_hex = key.to_hex();
    let local = || {
        let root = super::cache_root();
        [PipelineFamily::General, PipelineFamily::QueuedPath].into_iter().any(|family| {
            let blob = root.join(blob_name(key, family));
            blob.is_file() && ledger_path(&blob).is_some_and(|ledger| ledger.is_file())
                && DonorRecord::read(&blob.with_extension("donor.entry"))
                    .is_some_and(|record| record.verified_keys().is_some_and(|keys| !keys.is_empty()))
        })
    };
    let Some(shaders) = super::shipped_shaders() else { return local(); };
    let Some((directory, from_download_cache)) = seed_directory(shaders, &key_hex) else { return local(); };
    if from_download_cache {
        (fetch && cloud_seed_base().is_some()) || has_complete_seed_pair(&directory, &key_hex) || local()
    } else {
        downloaded_seed_files(&directory, &key_hex).iter().any(|file| file.is_file()) || local()
    }
}

// Build metadata and `vork release-cache-inputs --portable` expose these identities
// directly without scanning executable bytes.
const PORTABLE_CATALOGUE: &str = concat!("vork-portable-catalogue-v1/", env!("VORK_PORTABLE_CATALOGUE"), "/");
const NATIVE_CATALOGUE_PROTOCOL: &str = env!("VORK_NATIVE_CATALOGUE_PROTOCOL");

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CapabilityReceipt {
    version: u32,
    target: Target,
    raster: RasterCapabilities,
    path: crate::passes::path::PathCapabilities,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RasterCapabilities {
    pub(crate) adapter: wgpu::AdapterInfo,
    pub(crate) limits: wgpu::Limits,
    pub(crate) features: wgpu::wgt::FeatureBits,
    pub(crate) enabled_features: wgpu::wgt::FeatureBits,
    pub(crate) downlevel: u32,
    pub(crate) formats: std::collections::BTreeMap<String, u32>,
    pub(crate) unorm16_mips: u8,
}

impl RasterCapabilities {
    pub(crate) fn capture(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        let formats = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let downlevel = adapter.get_downlevel_capabilities().flags;
        moda_engine::device::SampleCounts::from_target(device.features(), downlevel, |format| {
            let flags = adapter.get_texture_format_features(format).flags;
            formats.borrow_mut().insert(format!("{format:?}"), flags.bits());
            flags
        });
        let unorm16_mips = crate::materials::Unorm16MipSupport::query(adapter, device).bits();
        Self { adapter: adapter.get_info(), limits: adapter.limits(), features: adapter.features().bits(),
            enabled_features: device.features().bits(), downlevel: downlevel.bits(),
            formats: formats.into_inner(), unorm16_mips }
    }

    pub(crate) fn sample_counts(&self, features: wgpu::Features) -> anyhow::Result<moda_engine::device::SampleCounts> {
        let missing = std::cell::Cell::new(false);
        let downlevel = wgpu::DownlevelFlags::from_bits(self.downlevel).context("invalid target downlevel flags")?;
        let counts = moda_engine::device::SampleCounts::from_target(features, downlevel, |format| {
            self.formats.get(&format!("{format:?}")).and_then(|bits| wgpu::TextureFormatFeatureFlags::from_bits(*bits))
                .unwrap_or_else(|| { missing.set(true); wgpu::TextureFormatFeatureFlags::empty() })
        });
        anyhow::ensure!(!missing.get(), "target receipt lacks current texture format query");
        Ok(counts)
    }

    pub(crate) fn unorm16_mips(&self, features: wgpu::Features) -> anyhow::Result<crate::materials::Unorm16MipSupport> {
        let support = crate::materials::Unorm16MipSupport::from_bits(self.unorm16_mips)?;
        anyhow::ensure!(
            support.bits() == 0 || crate::materials::Unorm16MipSupport::device_supported(features),
            "target receipt claims 16-bit unorm mip support without required device features",
        );
        Ok(support)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    backend: String,
    adapter: String,
    os: String,
    os_build: String,
    driver_validation: String,
}

impl Target {
    fn current(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> anyhow::Result<Self> {
        let os_build = Self::os_build()?;
        Ok(Self { backend: format!("{:?}", info.backend), adapter: device_identity(info).to_hex().to_string(),
            driver_validation: backend_key(device).map(|bytes| bytes.iter().map(|b| format!("{b:02x}")).collect()).ok_or_else(|| anyhow::anyhow!("missing driver validation key"))?,
            os: std::env::consts::OS.to_owned(), os_build })
    }

    fn os_build() -> anyhow::Result<String> {
        // On Linux Vulkan, native pipeline cache compatibility depends on
        // driver_validation (driver_version + pipeline_cache_uuid) and adapter,
        // not the host kernel patch release (uname -r).
        #[cfg(target_os = "linux")]
        return Ok("linux".to_owned());
        #[cfg(not(target_os = "linux"))]
        {
            #[cfg(target_os = "macos")]
            let output = std::process::Command::new("sysctl").args(["-n", "kern.osversion"]).output()?;
            #[cfg(target_os = "windows")]
            let output = std::process::Command::new("cmd").args(["/c", "ver"]).output()?;
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            let output = std::process::Command::new("uname").arg("-r").output()?;
            let os_build = std::str::from_utf8(&output.stdout)?.trim().to_owned();
            anyhow::ensure!(output.status.success() && !os_build.is_empty(), "cannot identify operating system build");
            Ok(os_build)
        }
    }

    fn identity(&self) -> anyhow::Result<String> {
        Ok(blake3::hash(&serde_json::to_vec(self)?).to_hex().to_string())
    }
}

impl CapabilityReceipt {
    fn capture(device: &wgpu::Device, adapter: &wgpu::Adapter, prepare: bool) -> anyhow::Result<(Self, Vec<blake3::Hash>)> {
        let info = adapter.get_info();
        let (path, stages) = crate::passes::path::PathCapabilities::capture(device, &info, prepare)?;
        Ok((Self { version: 1, target: Target::current(device, &info)?,
            raster: RasterCapabilities::capture(adapter, device),
            path }, stages))
    }

    fn recipe(&mut self, expected_target: &str) -> anyhow::Result<blake3::Hash> {
        anyhow::ensure!(self.version == 1 && self.target.identity()? == expected_target, "target capability receipt identity mismatch");
        anyhow::ensure!(self.target.os == std::env::consts::OS, "recipe enumeration requires a target-platform executable");
        anyhow::ensure!(self.target.adapter == device_identity(&self.raster.adapter).to_hex().as_str()
            && self.target.backend == format!("{:?}", self.raster.adapter.backend), "target receipt adapter mismatch");
        let stages = self.path.recipes(None, &self.raster.adapter, false)?;
        setup_catalogue(expected_target, &self.raster, true, stages)
    }
}

fn setup_catalogue(
    expected_target: &str, raster: &RasterCapabilities, path: bool, stages: Vec<blake3::Hash>,
) -> anyhow::Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    // Each stage already identifies its compiled bytes. The build-cache
    // proxy and its installation layout are not native pipeline inputs.
    hash.update(concat!("vork-native-catalogue-", env!("VORK_NATIVE_CATALOGUE_PROTOCOL")).as_bytes());
    hash.update(vork_slang::VERSION.as_bytes());
    hash.update(expected_target.as_bytes());
    hash.update(crate::Renderer::common_raster_recipes(raster, path)?.as_bytes());
    let features = wgpu::Features::from_bits(raster.enabled_features).context("invalid device feature flags")?;
    for recipe in crate::passes::decoupled::startup_recipes(
        cfg!(target_vendor = "apple"), features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
    ) {
        hash.update(recipe.as_bytes());
    }
    for recipe in stages {
        hash.update(recipe.as_bytes());
    }
    Ok(hash.finalize())
}

#[doc(hidden)]
pub fn capture_release_capabilities() -> anyhow::Result<serde_json::Value> {
    let opened = pollster::block_on(crate::Renderer::open_device(crate::DeviceNeeds::ALL, crate::DeviceMode::Hardware,
        Default::default(), crate::DevicePurpose::Render, std::time::Instant::now(), None))?;
    let (receipt, _) = CapabilityReceipt::capture(&opened.device, &opened.adapter, true)?;
    opened.errors.check()?;
    Ok(serde_json::json!({"target_id": receipt.target.identity()?, "receipt": receipt}))
}

#[doc(hidden)]
pub fn portable_cache_inputs() -> serde_json::Value {
    serde_json::json!({"portable": PORTABLE_CATALOGUE, "native_protocol": NATIVE_CATALOGUE_PROTOCOL})
}

#[doc(hidden)]
pub fn release_cache_inputs(path: &Path, target: &str) -> anyhow::Result<serde_json::Value> {
    let mut receipt: CapabilityReceipt = serde_json::from_slice(&fs::read(path)?)?;
    let native = format!("vork-native-catalogue-{NATIVE_CATALOGUE_PROTOCOL}/{}/", receipt.recipe(target)?);
    Ok(serde_json::json!({"native": native, "portable": PORTABLE_CATALOGUE}))
}

#[cfg(target_os = "linux")]
pub(crate) fn setup_recipe(device: &wgpu::Device, adapter: &wgpu::Adapter, path: bool) -> anyhow::Result<blake3::Hash> {
    let info = adapter.get_info();
    let target = Target::current(device, &info)?;
    let raster = RasterCapabilities::capture(adapter, device);
    let stages = if path {
        crate::passes::path::PathCapabilities::capture(device, &info, false)?.1
    } else {
        Vec::new()
    };
    let recipe = setup_catalogue(&target.identity()?, &raster, path, stages)?;
    if std::env::var_os("VORK_CHECK_FIXED_STAGES").is_some() {
        let _ = writeln!(std::io::stderr(), "native setup coverage recipe {recipe}");
    }
    Ok(recipe)
}

// The container belongs to a driver. Pipeline creation presents the current
// descriptors to that driver, and ledger lookups compare individual recipes.
fn seed_identity(adapter: blake3::Hash, driver: &[u8]) -> blake3::Hash {
    let mut key = blake3::Hasher::new();
    key.update(b"native-pipeline-recipes-v1\0").update(adapter.as_bytes()).update(driver);
    // A source-built archive can have the same recipe ledger as a packaged
    // library archive, while Metal rejects the old function descriptors.
    #[cfg(target_os = "macos")]
    if let Some(libraries) = crate::metal_libraries::archive_identity() {
        key.update(libraries.as_bytes());
    }
    key.finalize()
}

/// The renderer owns one writer per compiler generation. Background saves
/// borrow it while the renderer lives.
pub(crate) struct NativeWriter {
    blob: PathBuf,
    ledger: PathBuf,
    generation: Mutex<Generation>,
}

#[derive(Default)]
struct Generation {
    digest: Option<[u8; 32]>,
    keys: Vec<u8>,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    absorbed_segments: std::collections::BTreeSet<PathBuf>,
}

#[derive(Clone, Copy)]
pub(crate) enum PipelineFamily {
    General,
    #[cfg_attr(not(any(target_os = "linux", target_os = "windows", target_os = "macos")), allow(dead_code))]
    QueuedPath,
}

const BLOB_SUFFIX: &str = ".pipeline-v3.entry";
const LEDGER_SUFFIX: &str = ".pipeline-keys-v3.entry";
const DONOR_SUFFIX: &str = ".pipeline-v3.donor.entry";

fn blob_name(key: impl std::fmt::Display, family: PipelineFamily) -> String {
    // The filename suffix separates the families. The digest identifies
    // the same device and driver in both release seeds.
    let suffix = match family {
        PipelineFamily::General => "",
        PipelineFamily::QueuedPath => ".queued-path",
    };
    format!("{key}{suffix}{BLOB_SUFFIX}")
}

pub(super) fn advisory_entry(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(DONOR_SUFFIX))
}

pub(super) fn rejection_entry(path: &Path, bytes: u64) -> bool {
    bytes == DONOR_REJECTION_BYTES && advisory_entry(path)
}

pub(super) fn ledger_path(blob: &Path) -> Option<PathBuf> {
    let key = blob.file_name()?.to_str()?.strip_suffix(BLOB_SUFFIX)?;
    Some(blob.with_file_name(format!("{key}{LEDGER_SUFFIX}")))
}

pub(super) fn coverage_ledger(record: &Path) -> Option<PathBuf> {
    let key = record.file_name()?.to_str()?.strip_suffix(DONOR_SUFFIX)?;
    Some(record.with_file_name(format!("{key}{LEDGER_SUFFIX}")))
}

pub(super) fn coverage_record(ledger: &Path) -> Option<PathBuf> {
    let key = ledger.file_name()?.to_str()?.strip_suffix(LEDGER_SUFFIX)?;
    Some(ledger.with_file_name(format!("{key}{DONOR_SUFFIX}")))
}

pub(super) fn write_blob(
    blob: &Path,
    ledger: &Path,
    payload: &[u8],
    keys: &[u8],
) -> io::Result<Option<[u8; 32]>> {
    let root = blob.parent().unwrap();
    let _guard = lock_store(root)?;
    if !super::reserve(root, payload.len() as u64 + keys.len() as u64 + 96, &[blob, ledger], &[], true)? {
        return Ok(None);
    }
    // Between the renames readers reject the preceding ledger's digest.
    let digest = super::publish_locked(blob, &[payload])?;
    super::publish_locked(ledger, &[digest.as_bytes(), keys])?;
    Ok(Some(*digest.as_bytes()))
}

impl NativeWriter {
    fn new(blob: PathBuf, ledger: PathBuf) -> Arc<Self> {
        Arc::new(Self { blob, ledger, generation: Mutex::default() })
    }

    pub(crate) fn keys(&self) -> Vec<u8> {
        self.generation.lock().unwrap().keys.clone()
    }

    pub(crate) fn publish_blob(&self, payload: &[u8]) -> io::Result<bool> {
        let mut state = self.generation.lock().unwrap();
        let Some(digest) = write_blob(&self.blob, &self.ledger, payload, &state.keys)? else {
            return Ok(false);
        };
        state.digest = Some(digest);
        Ok(true)
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn segment_prefix(&self) -> String {
        format!("{}.segment-", self.blob.file_stem().unwrap().to_string_lossy())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn list_segment_paths(&self) -> Vec<PathBuf> {
        let prefix = self.segment_prefix();
        let Ok(entries) = fs::read_dir(self.blob.parent().unwrap()) else { return Vec::new(); };
        let mut found: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(_) = path.file_name().and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix(&prefix))
                .and_then(|name| name.strip_suffix(".entry"))
                .and_then(|digest| blake3::Hash::from_hex(digest).ok())
            else { continue; };
            let mtime = entry.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            found.push((mtime, path));
        }
        // Newest first so recent scene segments take precedence and stale ones stay untouched.
        found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        found.into_iter().map(|(_, path)| path).collect()
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn load_segment(&self, path: &Path, mut import: impl FnMut(&[u8], &[[u8; 32]]) -> bool) -> Option<usize> {
        let expected_tag = current_segment_header_tag();
        let bytes = super::read_mapped(path)?;
        let (header, payload) = bytes.split_first_chunk::<8>()?;
        let count = decode_segment_header(*header, expected_tag)?;
        let size = count.checked_mul(32)?;
        let (keys, data) = payload.split_at_checked(size)?;
        // The entry checksum already binds these bytes to this exact filename.
        if data.is_empty() {
            return None;
        }
        let (keys, []) = keys.as_chunks::<32>() else { unreachable!("recipe alignment") };
        if import(data, keys) {
            // A setup checkpoint may merge the imported cache without retaining
            // its executable links. Keep keyed captures from other processes
            // available for direct probes until ordinary cache eviction.
            if keys.is_empty() {
                self.generation.lock().unwrap().absorbed_segments.insert(path.to_path_buf());
            }
            Some(data.len())
        } else {
            None
        }
    }

    /// Index segment headers newest-first without hashing full payloads or
    /// touching mtimes. Keyed segments are returned with all their recipes
    /// for on-demand loading so stale segments from previous builds/scenes are
    /// never merged into the live driver cache; unkeyed segments (and a small
    /// unseeded budget when no prepared archive exists) are imported eagerly.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn index_segments(
        &self,
        prepared_empty: bool,
        mut import: impl FnMut(&[u8], &[[u8; 32]]) -> bool,
    ) -> Vec<(PathBuf, Vec<[u8; 32]>)> {
        const MAX_EAGER_UNKEYED_SEGMENTS: usize = 16;
        const MAX_EAGER_UNKEYED_BYTES: usize = 32 * 1024 * 1024;
        const MAX_EAGER_UNSEEDED_SEGMENTS: usize = 8;
        const MAX_EAGER_UNSEEDED_BYTES: usize = 24 * 1024 * 1024;

        let mut deferred = Vec::new();
        let (mut unkeyed_count, mut unkeyed_bytes) = (0usize, 0usize);
        let (mut unseeded_count, mut unseeded_bytes) = (0usize, 0usize);

        for path in self.list_segment_paths() {
            let Some(keys) = peek_segment_keys(&path) else { continue; };
            if keys.is_empty() {
                if unkeyed_count < MAX_EAGER_UNKEYED_SEGMENTS && unkeyed_bytes < MAX_EAGER_UNKEYED_BYTES {
                    if let Some(bytes) = self.load_segment(&path, &mut import) {
                        unkeyed_count += 1;
                        unkeyed_bytes += bytes;
                    }
                }
                continue;
            }
            // Neither the prepared ledger nor another capture proves a driver
            // hit. Keep every matching source until Vulkan probes the recipe.
            if prepared_empty && unseeded_count < MAX_EAGER_UNSEEDED_SEGMENTS && unseeded_bytes < MAX_EAGER_UNSEEDED_BYTES {
                if let Some(bytes) = self.load_segment(&path, &mut import) {
                    unseeded_count += 1;
                    unseeded_bytes += bytes;
                }
                continue;
            }
            deferred.push((path, keys));
        }
        deferred
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn read_segments(&self, mut import: impl FnMut(&[u8], &[[u8; 32]]) -> bool) {
        for path in self.list_segment_paths() {
            let _ = self.load_segment(&path, &mut import);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn publish_segment(&self, data: &[u8], recipes: &[[u8; 32]]) -> io::Result<bool> {
        let keys = recipes.as_flattened();
        let header = encode_segment_header(recipes.len(), current_segment_header_tag())
            .expect("segment recipe count fits in u32");
        let id = blake3::Hasher::new().update(&header).update(keys).update(data).finalize();
        let path = self.blob.with_file_name(format!("{}{id}.entry", self.segment_prefix()));
        // A failed segment publication must leave all prior cache data available.
        let written = super::read_mapped(&path).is_some()
            || super::publish_entry(&path, &[&header, keys, data], false)?;
        // Only unkeyed captures have no independent recipe lookup to preserve.
        if written && recipes.is_empty() {
            self.generation.lock().unwrap().absorbed_segments.insert(path);
        }
        Ok(written)
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn has_absorbed_segments(&self) -> bool {
        !self.generation.lock().unwrap().absorbed_segments.is_empty()
    }

    /// Publish a consolidated native archive and its recipe ledger under one
    /// store lock, crediting segments already absorbed into this generation
    /// and unlinking only those superseded segment files after both land.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn publish_consolidated(&self, payload: &[u8], keys: &[u8]) -> io::Result<bool> {
        let mut state = self.generation.lock().unwrap();
        let root = self.blob.parent().unwrap();
        let _guard = lock_store(root)?;
        let mut replaced: Vec<&Path> = Vec::with_capacity(2 + state.absorbed_segments.len());
        replaced.push(&self.blob);
        replaced.push(&self.ledger);
        replaced.extend(state.absorbed_segments.iter().map(PathBuf::as_path));
        if !super::reserve(root, payload.len() as u64 + keys.len() as u64 + 96, &replaced, &[], true)? {
            return Ok(false);
        }
        // Between the renames readers reject the preceding ledger's digest,
        // while absorbed segments remain intact until both files land.
        let digest = super::publish_locked(&self.blob, &[payload])?;
        super::publish_locked(&self.ledger, &[digest.as_bytes(), keys])?;
        state.digest = Some(*digest.as_bytes());
        state.keys = keys.to_vec();
        for segment in std::mem::take(&mut state.absorbed_segments) {
            let _ = fs::remove_file(segment);
        }
        Ok(true)
    }

    pub(crate) fn publish_keys(&self, payload: &[u8]) -> io::Result<bool> {
        let mut state = self.generation.lock().unwrap();
        let root = self.blob.parent().unwrap();
        let _lock = lock_store(root)?;
        let Some(digest) = state.digest else {
            return Ok(false);
        };
        // Another compiler can publish between our two calls. Its blob
        // cannot acquire our keys. Eviction or a failed rename is a miss.
        let mut actual = [0; 32];
        if fs::File::open(&self.blob)
            .and_then(|mut file| file.read_exact(&mut actual))
            .is_err()
            || actual != digest
            || !super::reserve(root, payload.len() as u64 + 64, &[&self.ledger], &[&self.blob], true)?
        {
            return Ok(false);
        }
        super::publish_locked(&self.ledger, &[&digest, payload])?;
        state.keys = payload.to_vec();
        Ok(true)
    }
}

type Pair = (super::MappedPayload, Vec<u8>);

fn covers(keys: &[u8], required: &[u8]) -> bool {
    if keys == required || required.is_empty() {
        return true;
    }
    let keys: HashSet<_> = keys.chunks_exact(32).collect();
    required.chunks_exact(32).all(|key| keys.contains(key))
}

fn read_pair(blob: &Path, ledger: &Path) -> Option<Pair> {
    let data = read_pipeline(blob)?;
    if data.is_empty() {
        return None;
    }
    // The driver bytes have their own filename-bound checksum. A missing or
    // stale ledger can withhold keys but cannot invalidate those bytes.
    let record = super::read_mapped(ledger);
    let keys = record
        .as_deref()
        .and_then(|record| record.split_at_checked(32))
        .filter(|(digest, keys)| *digest == &data.0[..32] && keys.len() % 32 == 0)
        .map_or_else(Vec::new, |(_, keys)| keys.to_vec());
    Some((data, keys))
}

/// A donor is offered directly from its immutable package mapping. Its native
/// pair becomes writable store state only after create_pipeline_cache succeeds.
pub(crate) enum PipelineInput {
    Local { pair: Pair, covers_donor: bool },
    Donor(Seed),
}

impl PipelineInput {
    pub(crate) fn is_populated_donor(&self) -> bool {
        matches!(self, Self::Donor(_)) && !self.keys().is_empty()
    }

    pub(crate) fn covers_packaged_seed(&self) -> bool {
        self.is_populated_donor() || matches!(self, Self::Local { covers_donor: true, .. })
    }

    pub(crate) fn covers_current_setup(&self, required: blake3::Hash) -> bool {
        self.keys().chunks_exact(32).any(|key| key == required.as_bytes())
    }

    fn encoded_blob(&self) -> &[u8] {
        match self {
            Self::Local { pair: (data, _), .. } => &data.0,
            Self::Donor(seed) => seed.entry(seed.members.len() - 1),
        }
    }

    fn keys(&self) -> &[u8] {
        match self {
            Self::Local { pair: (_, keys), .. } => keys,
            Self::Donor(seed) => &seed.entry(seed.members.len() - 2)[64..],
        }
    }

    fn digest(&self) -> [u8; 32] {
        self.encoded_blob()[..32].try_into().unwrap()
    }
}

impl std::ops::Deref for PipelineInput {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.encoded_blob()[32..]
    }
}

pub(crate) struct Seed {
    data: memmap2::Mmap,
    members: Vec<(String, std::ops::Range<usize>)>,
    portable_matches: bool,
    // A rejected local generation must not veto its admitted replacement.
    rejected_local: Option<[u8; 32]>,
}

impl Seed {
    fn open(
        file: &fs::File,
        blob: &Path,
        ledger: &Path,
        rejected_local: Option<[u8; 32]>,
    ) -> Option<Self> {
        // SAFETY: packaged assets, like store entries, are immutable once published.
        let data = unsafe { memmap2::Mmap::map(file) }.ok()?;
        let (members, portable_matches) = seed_members(
            &data,
            blob.file_name()?.to_str()?,
            ledger.file_name()?.to_str()?,
        )?;
        Some(Self {
            data,
            members,
            portable_matches,
            rejected_local,
        })
    }

    fn entry(&self, index: usize) -> &[u8] {
        &self.data[self.members[index].1.clone()]
    }

    fn checksum(&self) -> [u8; 32] {
        self.data[..32].try_into().unwrap()
    }
}

impl Store {
    fn seed_directory_for_blob(&self, blob: &Path) -> Option<PathBuf> {
        #[cfg(test)]
        if self.local_only { return None; }
        seed_directory_for_blob(blob)
    }

    pub(crate) fn open_pipeline(
        &mut self,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
        family: PipelineFamily,
    ) -> Option<(PathBuf, Weak<NativeWriter>, Option<PipelineInput>)> {
        let driver = backend_key(device)?;
        let (blob, ledger) = self.seed_paths(device_identity(adapter), &driver, family);
        let input = self.select_pipeline(&blob, &ledger, || self.seed_directory_for_blob(&blob), None);
        let writer = NativeWriter::new(blob.clone(), ledger);
        let opened = (blob, Arc::downgrade(&writer), input);
        self.native = Some(writer);
        Some(opened)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn native_writer(&self) -> Option<Arc<NativeWriter>> {
        self.native.clone()
    }

    fn select_pipeline(
        &self,
        blob: &Path,
        ledger: &Path,
        directory: impl FnOnce() -> Option<PathBuf>,
        rejected: Option<[u8; 32]>,
    ) -> Option<PipelineInput> {
        let record_path = blob.with_extension("donor.entry");
        let record = DonorRecord::read(&record_path);
        let usable = |digest: &[u8]| {
            !record.as_ref().is_some_and(|record| record.rejects(digest))
                && rejected.as_ref().map(|d| &d[..]) != Some(digest)
        };
        let local = read_pair(blob, ledger).filter(|(data, _)| usable(&data.0[..32]));
        let local_covers = |keys: &[u8]| {
            local.as_ref().is_some_and(|(_, local_keys)| covers(local_keys, keys))
        };
        let file = directory().and_then(|dir| {
            let source = dir.join(blob.file_name()?).with_extension("vorkseed");
            fs::File::open(source).ok()
        });
        let donor_missing = file.is_none();
        let mut covers_donor = false;
        let donor = file.and_then(|mut file| {
            let mut checksum = [0; 32];
            file.read_exact(&mut checksum).ok()?;
            let matching = record.as_ref().filter(|record| record.checksum() == &checksum);
            if let Some(record) = matching {
                let keys = record.verified_keys()?;
                if local_covers(keys) {
                    covers_donor = !keys.is_empty();
                    return None;
                }
            }
            let donor = PipelineInput::Donor(Seed::open(&file, blob, ledger, rejected)?);
            if !usable(&donor.digest()) {
                return None;
            }
            if matching.is_none()
                && let Ok(_guard) = lock_store(&self.root)
                && !DonorRecord::read(&record_path).is_some_and(|record| record.verified_keys().is_none())
                && self.reserve(verified_record_size(donor.keys()), &[&record_path], &[], false).unwrap_or(false)
            {
                let _ = write_verified_record(&record_path, &checksum, donor.keys());
            }
            let covered = local_covers(donor.keys());
            covers_donor = covered && !donor.keys().is_empty();
            (!covered).then_some(donor)
        });
        donor.or_else(|| {
            let pair = local.or_else(|| self.restore_generation(blob, ledger, usable))?;
            if donor_missing && let Some(keys) = record.as_ref().and_then(DonorRecord::verified_keys) {
                covers_donor = !keys.is_empty() && covers(&pair.1, keys);
            }
            Some(PipelineInput::Local { pair, covers_donor })
        })
    }

    pub(crate) fn accepted_pipeline(&self, input: &PipelineInput) {
        let writer = self.native.as_ref().unwrap();
        if let PipelineInput::Donor(seed) = input {
            self.commit_seed(seed, &writer.blob, &writer.ledger);
        }
        *writer.generation.lock().unwrap() = Generation {
            digest: Some(input.digest()),
            keys: input.keys().to_vec(),
            ..Default::default()
        };
    }

    pub(crate) fn rejected_pipeline(
        &self,
        input: &PipelineInput,
        permanent: bool,
        retry: bool,
    ) -> Option<PipelineInput> {
        let writer = self.native.as_ref()?;
        let digest = input.digest();
        if permanent && let PipelineInput::Donor(seed) = input
            && let Ok(_guard) = lock_store(&self.root)
        {
            let path = writer.blob.with_extension("donor.entry");
            if super::publish_locked(&path, &[&seed.checksum(), &digest]).is_ok() {
                self.trim_rejections(&path);
            }
        }
        if !retry {
            return None;
        }
        self.select_pipeline(
            &writer.blob,
            &writer.ledger,
            || match input {
                PipelineInput::Donor(_) => None,
                PipelineInput::Local { .. } => self.seed_directory_for_blob(&writer.blob),
            },
            Some(digest),
        )
    }

    // Rejections have a small separate allowance. They must survive reopening
    // a full payload store even when no space was available for a positive hint.
    fn trim_rejections(&self, keep: &Path) {
        const REJECTION_LIMIT: usize = 64 * 1024 / DONOR_REJECTION_BYTES as usize;
        let Ok(entries) = fs::read_dir(&self.root) else { return };
        let mut older: Vec<_> = entries.flatten().filter_map(|entry| {
            let path = entry.path();
            let metadata = entry.metadata().ok()?;
            (path != keep && rejection_entry(&path, metadata.len()))
                .then(|| (metadata.modified().ok(), path))
        }).collect();
        if older.len() >= REJECTION_LIMIT {
            older.sort_unstable();
            for (_, path) in older.iter().take(older.len() + 1 - REJECTION_LIMIT) {
                let _ = fs::remove_file(path);
            }
        }
    }

    pub(crate) fn setup_cache_path(&self, device: &wgpu::Device, adapter: &wgpu::AdapterInfo) -> Option<PathBuf> {
        Some(self.seed_paths(device_identity(adapter), &backend_key(device)?, PipelineFamily::General).0)
    }

    fn seed_paths(
        &self,
        adapter: blake3::Hash,
        driver: &[u8],
        family: PipelineFamily,
    ) -> (PathBuf, PathBuf) {
        let blob = self.root.join(blob_name(seed_identity(adapter, driver), family));
        let ledger = ledger_path(&blob).unwrap();
        (blob, ledger)
    }

    // wgpu accepts a single opaque driver archive. If a larger donor lacks a
    // locally compiled key, retain the displaced generation as a budgeted store
    // entry. A lost or driver-rejected primary can recover these native bytes
    // and their original keys even when the installation no longer has a donor.
    fn restore_generation(
        &self,
        blob: &Path,
        ledger: &Path,
        usable: impl Fn(&[u8]) -> bool,
    ) -> Option<Pair> {
        let prefix = format!("{}.retained-", blob.file_stem()?.to_str()?);
        if let Some(pair) = read_pair(blob, ledger)
            && usable(&pair.0.0[..32])
        {
            return Some(pair);
        }
        let mut best = None;
        for entry in fs::read_dir(&self.root).ok()?.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.starts_with(&prefix) || !name.ends_with(".entry") {
                continue;
            }
            let Some(record) = super::read_mapped(&entry.path()) else {
                continue;
            };
            let Some((size, rest)) = record.split_first_chunk::<8>() else {
                continue;
            };
            let Ok(key_bytes) = usize::try_from(u64::from_le_bytes(*size)) else {
                continue;
            };
            let Some((_, encoded)) = rest.split_at_checked(key_bytes) else {
                continue;
            };
            let Some((digest, data)) = encoded.split_first_chunk::<32>() else {
                continue;
            };
            if key_bytes % 32 != 0
                || data.is_empty()
                || !usable(digest)
                || entry_hasher(blob).update(data).finalize().as_bytes() != digest
            {
                continue;
            }
            if best.as_ref().is_none_or(|(count, _)| key_bytes > *count) {
                best = Some((key_bytes, record));
            }
        }
        let (count, record) = best?;
        let _guard = lock_store(&self.root).ok()?;
        if let Some(pair) = read_pair(blob, ledger)
            && usable(&pair.0.0[..32])
        {
            return Some(pair);
        }
        let (keys, encoded) = record[8..].split_at(count);
        if !self.make_room((record.len() + 64) as u64).ok()? {
            return None;
        }
        let digest = super::publish_locked(blob, &[&encoded[32..]]).ok()?;
        super::publish_locked(ledger, &[digest.as_bytes(), keys]).ok()?;
        read_pair(blob, ledger)
    }

    fn commit_seed(&self, seed: &Seed, blob: &Path, ledger: &Path) -> Option<()> {
        // Portable entries can carry shader code and reflection. A driver
        // accepting its archive says nothing about those entries. Only the
        // matching portable catalogue may install programs and reflection.
        let first = if seed.portable_matches { 0 } else { seed.members.len() - 2 };
        let admitted = &seed.members[first..];
        let incoming: u64 = admitted
            .iter()
            .map(|(_, range)| range.len() as u64)
            .sum();
        let _guard = lock_store(&self.root).ok()?;
        let record_path = blob.with_extension("donor.entry");
        let record = DonorRecord::read(&record_path);
        let digest = *seed.entry(seed.members.len() - 1).first_chunk::<32>()?;
        if record.as_ref().is_some_and(|record| record.rejects(&digest)) {
            return None;
        }
        let donor_keys = &seed.entry(seed.members.len() - 2)[64..];
        let mut displaced = None;
        if let Some((current, keys)) = read_pair(blob, ledger)
            && Some(&current.0[..32]) != seed.rejected_local.as_ref().map(|d| &d[..])
            && !record.as_ref().is_some_and(|record| record.rejects(&current.0[..32]))
        {
            if covers(&keys, donor_keys) {
                let size = verified_record_size(donor_keys);
                if self.reserve(size, &[&record_path], &[], false).ok()? {
                    write_verified_record(&record_path, &seed.checksum(), donor_keys).ok()?;
                }
                return Some(());
            }
            if !covers(donor_keys, &keys) {
                displaced = Some((current, keys));
            }
        }
        let retained_size = displaced
            .as_ref()
            .map_or(0, |(blob, keys)| (40 + blob.0.len() + keys.len()) as u64);
        let paths: Vec<_> = admitted
            .iter()
            .map(|(name, _)| self.root.join(name))
            .collect();
        let mut replaced: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
        replaced.push(&record_path);
        let incoming = incoming.checked_add(retained_size)?.checked_add(verified_record_size(donor_keys))?;
        if !self
            .make_room_for(incoming, &replaced, &[])
            .ok()?
        {
            return None;
        }
        if let Some((current, keys)) = displaced {
            let stem = blob.file_stem()?.to_str()?;
            let digest = blake3::Hash::from_bytes(current.0[..32].try_into().ok()?);
            let name = format!("{stem}.retained-{digest}-{}.entry", blake3::hash(&keys));
            let size = (keys.len() as u64).to_le_bytes();
            super::publish_locked(&self.root.join(name), &[&size, &keys, &current.0]).ok()?;
        }
        for (index, path) in paths.iter().enumerate() {
            // Ordinary store writer, including ordinary create mode and caller umask.
            super::publish_locked(path, &[&seed.entry(first + index)[32..]]).ok()?;
        }
        write_verified_record(&record_path, &seed.checksum(), donor_keys).ok()?;
        Some(())
    }
}

/// The general and queued-path snapshots share one device/build key.
pub fn downloaded_seed_files(dir: &Path, key: &str) -> [PathBuf; 2] {
    [PipelineFamily::General, PipelineFamily::QueuedPath]
        .map(|family| dir.join(blob_name(key, family)).with_extension("vorkseed"))
}

pub fn has_complete_seed_pair(dir: &Path, key: &str) -> bool {
    let [general, queued] = downloaded_seed_files(dir, key);
    snapshot_has_declared_size(&general).unwrap_or(false)
        && match snapshot_has_declared_size(&queued) {
            Ok(complete) => complete,
            Err(e) => e.kind() == io::ErrorKind::NotFound && cfg!(target_os = "macos")
                && dir.join("general-only").is_file(),
        }
}

// Check for short restores without reading the native payload on every probe.
// Admission separately authenticates the snapshot before consuming its entries.
fn snapshot_has_declared_size(path: &Path) -> io::Result<bool> {
    if !fs::metadata(path)?.is_file() {
        return Ok(false);
    }
    let mut file = fs::File::open(path)?;
    let size = file.metadata()?.len();
    let mut prefix = [0; 36];
    file.read_exact(&mut prefix)?;
    let len = u32::from_le_bytes(prefix[32..].try_into().unwrap()) as usize;
    if len == 0 || len > MAX_MANIFEST_BYTES || size < 36 + len as u64 {
        return Ok(false);
    }
    let mut header = vec![0; len];
    file.read_exact(&mut header)?;
    let Ok(manifest) = Manifest::parse(&header) else {
        return Ok(false);
    };
    Ok(manifest.entries.iter().try_fold(36 + len as u64, |total, (_, bytes)| total.checked_add(*bytes)) == Some(size))
}

pub(super) fn downloaded_seed_directories(dir: &Path) -> impl Iterator<Item = (SystemTime, u64, PathBuf)> {
    fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|entry| {
        let key = entry.file_name();
        let name = key.to_str()?;
        // Before asset-qualified downloads the directory was the bare device key.
        let key = match name.split_once('-') {
            Some((key, asset)) if blake3::Hash::from_hex(asset).is_ok() => key,
            Some(_) => return None,
            None => name,
        };
        if !entry.file_type().ok()?.is_dir() || blake3::Hash::from_hex(key).is_err() {
            return None;
        }
        let path = entry.path();
        let mut used = SystemTime::UNIX_EPOCH;
        let mut size = 0;
        for file in downloaded_seed_files(&path, key) {
            if let Ok(metadata) = fs::symlink_metadata(file)
                && metadata.is_file()
            {
                size += metadata.len();
                used = used.max(metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH));
            }
        }
        (size > 0).then_some((used, size, path))
    })
}

pub(super) const DOWNLOAD_STAGE: &str = "store-seed.tmp";

/// Reserve the expanded size before the writer creates any files. The shared
/// lock owns the stage until publication, so a later scan can reclaim it.
pub fn publish_downloaded_seed_pair(
    dir: &Path,
    key: &str,
    size: u64,
    write: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<bool> {
    let parent = dir.parent().ok_or_else(|| io::Error::other("missing pipeline seed directory"))?;
    let root = parent.parent().ok_or_else(|| io::Error::other("missing pipeline seed cache root"))?;
    let _lock = lock_store(root)?;
    if has_complete_seed_pair(dir, key) {
        return Ok(true);
    }
    if !super::reserve(root, size, &[dir], &[], true)? {
        return Ok(false);
    }
    // The reserved replacement credit belongs to an incomplete pair. Reclaim
    // it now, before staging consumes any of the reserved space.
    match fs::remove_dir_all(dir) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    fs::create_dir_all(parent)?;
    let stage = root.join(DOWNLOAD_STAGE);
    fs::create_dir(&stage)?;
    let publish = || {
        write(&stage)?;
        fs::rename(&stage, dir)
    };
    if let Err(error) = publish() {
        let _ = fs::remove_dir_all(&stage);
        return Err(error);
    }
    Ok(true)
}

fn seed_directory_for_blob(blob: &Path) -> Option<PathBuf> {
    let key = blob.file_name()?.to_str()?.split_once('.')?.0;
    let (dir, from_download_cache) = seed_directory(super::shipped_shaders()?, key)?;
    (!from_download_cache || has_complete_seed_pair(&dir, key)).then_some(dir)
}

/// Scope downloaded native code to the exact installed binary, including source builds.
pub fn cloud_seed_build() -> Option<&'static str> {
    static BUILD: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BUILD.get_or_init(|| {
        let binary = fs::File::open(std::env::current_exe().ok()?).ok()?;
        Some(blake3::Hasher::new().update_reader(binary).ok()?.finalize().to_hex().to_string())
    }).as_deref()
}

pub fn explicit_cloud_seed_url() -> bool {
    std::env::var_os("VORK_NATIVE_CACHE_URL").is_some_and(|value| !value.is_empty())
}

pub fn cloud_seed_base() -> Option<String> {
    let base = std::env::var("VORK_NATIVE_CACHE_URL").unwrap_or_else(|_| {
        format!("https://github.com/voyager-so/vork/releases/download/v{}", env!("CARGO_PKG_VERSION"))
    });
    (!base.is_empty()).then_some(base)
}

fn downloaded_seed_directory(key: &str) -> Option<PathBuf> {
    if !super::disk_cache_enabled() {
        return None;
    }
    let build = cloud_seed_build()?;
    Some(super::cache_root().join("pipeline-seeds").join(format!("{key}-{build}")))
}

fn seed_directory(shaders: &Path, key: &str) -> Option<(PathBuf, bool)> {
    let imported = shaders.join("pipeline-seeds");
    if !explicit_cloud_seed_url() && has_complete_seed_pair(&imported, key) {
        return Some((imported, false));
    }
    if let Some(downloaded) = downloaded_seed_directory(key)
        && (cloud_seed_base().is_some() || has_complete_seed_pair(&downloaded, key))
    {
        return Some((downloaded, true));
    }
    Some((imported, false))
}

#[cfg(target_os = "linux")]
pub fn has_local_pipeline_seed(binary: &Path) -> bool {
    has_local_pipeline_seed_in(binary, &super::cache_root(), super::disk_cache_enabled(), cloud_seed_build())
}

#[cfg(target_os = "linux")]
fn has_local_pipeline_seed_in(binary: &Path, cache_root: &Path, cache_enabled: bool, build: Option<&str>) -> bool {
    if binary.parent().is_some_and(|root| root.join("shaders/pipeline-seeds").is_dir()) {
        return true;
    }
    if !cache_enabled {
        return false;
    }
    if let Some(build) = build {
        let suffix = format!("-{build}");
        if fs::read_dir(cache_root.join("pipeline-seeds")).into_iter().flatten().flatten().any(|entry| {
            entry.path().is_dir()
                && entry.file_name().to_str().is_some_and(|name| name.ends_with(&suffix))
        }) {
            return true;
        }
    }
    fs::read_dir(cache_root).into_iter().flatten().flatten().any(|entry| {
        entry.file_name().to_str().is_some_and(|name| name.ends_with(".pipeline-v3.donor.entry"))
    })
}

const SEED_MANIFEST_VERSION: u32 = 3;
#[cfg(test)]
const SEED_SUFFIX: &str = ".pipeline-v3.vorkseed";

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_portable_catalogue(s: &str) -> bool {
    s.strip_prefix("vork-portable-catalogue-v1/")
        .and_then(|rest| rest.strip_suffix('/'))
        .is_some_and(is_lower_hex_64)
}

#[cfg(test)]
fn seed_target_names(name: &str) -> anyhow::Result<(String, String)> {
    let stem = name
        .strip_suffix(SEED_SUFFIX)
        .ok_or_else(|| anyhow::anyhow!("invalid pipeline seed name: {name}"))?;
    let identity = stem.strip_suffix(".queued-path").unwrap_or(stem);
    anyhow::ensure!(is_lower_hex_64(identity), "invalid pipeline seed name: {name}");
    Ok((format!("{stem}{LEDGER_SUFFIX}"), format!("{stem}{BLOB_SUFFIX}")))
}

struct Manifest {
    version: u32,
    portable_catalogue: Option<String>,
    entries: Vec<(String, u64)>,
}

impl<'de> serde::Deserialize<'de> for Manifest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Manifest;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a pipeline seed manifest JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                use serde::de::Error as _;

                let mut version = None;
                let mut portable_catalogue = None;
                let mut entries = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "version" => {
                            if version.is_some() {
                                return Err(A::Error::duplicate_field("version"));
                            }
                            version = Some(map.next_value::<u32>()?);
                        }
                        "portable_catalogue" => {
                            if portable_catalogue.is_some() {
                                return Err(A::Error::duplicate_field("portable_catalogue"));
                            }
                            portable_catalogue = Some(map.next_value::<Option<String>>()?);
                        }
                        "entries" => {
                            if entries.is_some() {
                                return Err(A::Error::duplicate_field("entries"));
                            }
                            entries = Some(map.next_value::<Vec<(String, u64)>>()?);
                        }
                        unknown => {
                            return Err(A::Error::unknown_field(
                                unknown,
                                &["version", "portable_catalogue", "entries"],
                            ));
                        }
                    }
                }
                Ok(Manifest {
                    version: version.ok_or_else(|| A::Error::missing_field("version"))?,
                    portable_catalogue: portable_catalogue
                        .ok_or_else(|| A::Error::missing_field("portable_catalogue"))?,
                    entries: entries.ok_or_else(|| A::Error::missing_field("entries"))?,
                })
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

impl Manifest {
    fn parse(header: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !header.is_empty() && header.len() <= MAX_MANIFEST_BYTES,
            "invalid pipeline seed manifest size"
        );
        let manifest: Self = serde_json::from_slice(header)
            .map_err(|error| anyhow::anyhow!("invalid pipeline seed manifest: {error}"))?;
        anyhow::ensure!(
            manifest.version == SEED_MANIFEST_VERSION,
            "pipeline seed manifest version must be the integer {SEED_MANIFEST_VERSION}"
        );
        if let Some(catalogue) = manifest.portable_catalogue.as_deref() {
            anyhow::ensure!(
                is_portable_catalogue(catalogue),
                "invalid portable catalogue identity"
            );
        }
        anyhow::ensure!(
            manifest.entries.len() >= 2,
            "pipeline seed manifest requires ledger and blob entries"
        );
        Ok(manifest)
    }
}

const DONOR_REJECTION_BYTES: u64 = 32 + 32 + 32;

fn verified_record_size(keys: &[u8]) -> u64 {
    32 + 32 + 1 + keys.len() as u64
}

fn write_verified_record(path: &Path, checksum: &[u8; 32], keys: &[u8]) -> io::Result<blake3::Hash> {
    super::publish_locked(path, &[checksum, &[1], keys])
}

enum DonorRecord {
    Verified { checksum: [u8; 32], keys: Vec<u8> },
    Rejected { checksum: [u8; 32], digest: [u8; 32] },
}

impl DonorRecord {
    fn read(path: &Path) -> Option<Self> {
        let bytes = super::read_mapped(path)?;
        let (checksum, rest) = bytes.split_first_chunk::<32>()?;
        if let Ok(digest) = rest.try_into() {
            return Some(Self::Rejected { checksum: *checksum, digest });
        }
        let (tag, keys) = rest.split_first()?;
        (*tag == 1 && keys.len() % 32 == 0).then(|| Self::Verified {
            checksum: *checksum,
            keys: keys.to_vec(),
        })
    }

    fn checksum(&self) -> &[u8; 32] {
        match self {
            Self::Verified { checksum, .. } | Self::Rejected { checksum, .. } => checksum,
        }
    }

    fn verified_keys(&self) -> Option<&[u8]> {
        match self {
            Self::Verified { keys, .. } => Some(keys),
            Self::Rejected { .. } => None,
        }
    }

    fn rejects(&self, digest: &[u8]) -> bool {
        matches!(self, Self::Rejected { digest: rejected, .. } if rejected == digest)
    }
}

// SHA-256 of all remaining bytes, LE u32 JSON length, UTF-8 manifest, raw store entries.
// The outer digest binds the ledger to this particular snapshot of the driver blob.
const MAX_MANIFEST_BYTES: usize = 1024 * 1024;

struct ParsedSeed {
    entries: Vec<(String, std::ops::Range<usize>)>,
    portable_matches: bool,
    #[cfg(test)]
    body_digest: [u8; 32],
    #[cfg(test)]
    blob_digest: [u8; 32],
}

fn parse_seed_members(
    data: &[u8],
    blob: &str,
    ledger: &str,
    require_keys: bool,
) -> anyhow::Result<ParsedSeed> {
    let (digest, payload) = data
        .split_at_checked(32)
        .ok_or_else(|| anyhow::anyhow!("truncated pipeline seed"))?;
    let body_digest: [u8; 32] = Sha256::digest(payload).into();
    anyhow::ensure!(body_digest == digest, "damaged pipeline seed");
    let (len, rest) = payload
        .split_at_checked(4)
        .ok_or_else(|| anyhow::anyhow!("truncated pipeline seed manifest size"))?;
    let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
    anyhow::ensure!(
        len > 0 && len <= MAX_MANIFEST_BYTES,
        "invalid pipeline seed manifest size"
    );
    let (header, mut rest) = rest
        .split_at_checked(len)
        .ok_or_else(|| anyhow::anyhow!("truncated pipeline seed manifest"))?;
    let manifest = Manifest::parse(header)?;
    let mut entries = Vec::with_capacity(manifest.entries.len());
    let mut names = HashSet::with_capacity(manifest.entries.len());
    for (name, count) in manifest.entries {
        anyhow::ensure!(
            count > blake3::OUT_LEN as u64,
            "invalid pipeline seed entry size: {name}"
        );
        let entry_len = usize::try_from(count)
            .map_err(|_| anyhow::anyhow!("invalid pipeline seed entry size: {name}"))?;
        anyhow::ensure!(
            names.insert(name.clone()),
            "duplicate pipeline seed entry: {name}"
        );
        anyhow::ensure!(
            name == blob || name == ledger || super::portable_name(&name),
            "pipeline seed name and inventory disagree"
        );
        let (bytes, tail) = rest
            .split_at_checked(entry_len)
            .ok_or_else(|| anyhow::anyhow!("truncated pipeline seed entry: {name}"))?;
        let (entry_digest, content) = bytes
            .split_at_checked(blake3::OUT_LEN)
            .ok_or_else(|| anyhow::anyhow!("invalid pipeline seed entry size: {name}"))?;
        anyhow::ensure!(
            !content.is_empty()
                && entry_hasher(Path::new(&name))
                    .update(content)
                    .finalize()
                    .as_bytes()
                    == entry_digest,
            "damaged pipeline seed entry: {name}"
        );
        if name == ledger {
            anyhow::ensure!(
                content.len() >= 32 && content.len() % 32 == 0,
                "invalid pipeline key ledger: {name}"
            );
            anyhow::ensure!(
                !require_keys || content.len() > 32,
                "empty pipeline key ledger: {name}"
            );
        }
        let start = data.len() - rest.len();
        entries.push((name, start..start + entry_len));
        rest = tail;
    }
    let [(key_name, keys), (blob_name, native)] = entries
        .last_chunk::<2>()
        .ok_or_else(|| anyhow::anyhow!("pipeline seed name and inventory disagree"))?;
    anyhow::ensure!(
        rest.is_empty() && key_name == ledger && blob_name == blob,
        "pipeline seed name and inventory disagree"
    );
    let blob_digest: [u8; 32] = data[native.clone()][..32].try_into().unwrap();
    anyhow::ensure!(
        &data[keys.clone()][32..64] == &blob_digest,
        "ledger belongs to a different driver blob"
    );
    Ok(ParsedSeed {
        entries,
        portable_matches: manifest.portable_catalogue.as_deref() == Some(PORTABLE_CATALOGUE),
        #[cfg(test)]
        body_digest,
        #[cfg(test)]
        blob_digest,
    })
}

fn seed_members(
    data: &[u8],
    blob: &str,
    ledger: &str,
) -> Option<(Vec<(String, std::ops::Range<usize>)>, bool)> {
    let parsed = parse_seed_members(data, blob, ledger, false).ok()?;
    Some((parsed.entries, parsed.portable_matches))
}

#[cfg(test)]
fn validate_seed_bytes(data: &[u8], name: &str, require_keys: bool) -> anyhow::Result<ParsedSeed> {
    let (ledger, blob) = seed_target_names(name)?;
    parse_seed_members(data, &blob, &ledger, require_keys)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
const SEGMENT_HEADER_TAG_MASK: u64 = 0xffff_ffff_0000_0000;
#[cfg(any(target_os = "linux", target_os = "windows"))]
const SEGMENT_HEADER_V2_IMPLICIT_OFF: u64 = 0x5632_0001_u64 << 32;
#[cfg(any(target_os = "linux", target_os = "windows"))]
const SEGMENT_HEADER_V2_IMPLICIT_ON: u64 = 0x5632_0002_u64 << 32;

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn current_segment_header_tag() -> u64 {
    if std::env::var_os("__GL_SHADER_DISK_CACHE").is_some_and(|value| value == "0") {
        SEGMENT_HEADER_V2_IMPLICIT_OFF
    } else {
        SEGMENT_HEADER_V2_IMPLICIT_ON
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn encode_segment_header(count: usize, tag: u64) -> Option<[u8; 8]> {
    let count = u32::try_from(count).ok()?;
    Some((tag | u64::from(count)).to_le_bytes())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn decode_segment_header(raw: [u8; 8], expected_tag: u64) -> Option<usize> {
    let word = u64::from_le_bytes(raw);
    if (word & SEGMENT_HEADER_TAG_MASK) != expected_tag {
        return None;
    }
    usize::try_from(word & 0xffff_ffff).ok()
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn peek_segment_keys(path: &Path) -> Option<Vec<[u8; 32]>> {
    const MAX_HEADER_KEYS: usize = 65_536;
    let expected_tag = current_segment_header_tag();
    let mut file = fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut prefix = [0u8; blake3::OUT_LEN + 8];
    file.read_exact(&mut prefix).ok()?;
    let count = decode_segment_header(prefix[blake3::OUT_LEN..].try_into().unwrap(), expected_tag)?;
    if count > MAX_HEADER_KEYS {
        return None;
    }
    let key_bytes = count.checked_mul(32)?;
    let header_len = (prefix.len() as u64).checked_add(key_bytes as u64)?;
    if header_len >= file_len {
        return None;
    }
    let mut raw = vec![0u8; key_bytes];
    file.read_exact(&mut raw).ok()?;
    let (keys, []) = raw.as_chunks::<32>() else { unreachable!("recipe alignment") };
    Some(keys.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn index_segments_keeps_local_fallbacks_for_seeded_caches() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::for_test(dir.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"lazy segment driver");
        let writer = NativeWriter::new(blob.clone(), ledger.clone());
        let prepared_key = [0xAA; 32];
        let shared_key = [0xBB; 32];
        let stale_key = [0xCC; 32];

        assert!(writer.publish_segment(b"already-in-prepared", &[prepared_key])?);
        assert!(writer.publish_segment(b"older-shared", &[shared_key, stale_key])?);
        let old_path = writer.list_segment_paths().into_iter()
            .find(|p| peek_segment_keys(p).as_deref() == Some(&[shared_key, stale_key]))
            .unwrap();
        let old_time = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        fs::OpenOptions::new().write(true).open(&old_path)?
            .set_times(fs::FileTimes::new().set_modified(old_time))?;
        assert!(writer.publish_segment(b"newer-shared", &[shared_key])?);

        assert!(writer.publish_segment(b"unkeyed-pipeline", &[])?);

        let reader = NativeWriter::new(blob, ledger);
        let mut eager = Vec::new();
        let deferred = reader.index_segments(false, |data, keys| {
            eager.push((data.to_vec(), keys.to_vec()));
            true
        });

        // Unkeyed segments import eagerly; all keyed segments stay deferred.
        assert_eq!(eager, vec![(b"unkeyed-pipeline".to_vec(), vec![])]);
        assert!(deferred.iter().any(|(_, keys)| keys == &[prepared_key]));
        assert_eq!(fs::metadata(&old_path)?.modified()?, old_time);
        let matching = |key| deferred.iter().filter(move |(_, keys)| keys.contains(&key));
        let mut loaded = Vec::new();
        for (path, _) in matching(shared_key) {
            reader.load_segment(path, |data, _| { loaded.push(data.to_vec()); true });
        }
        assert_eq!(loaded, [b"newer-shared".to_vec(), b"older-shared".to_vec()]);
        assert!(fs::metadata(&old_path)?.modified()? > old_time);

        // Even if the most recent header survives payload corruption, the
        // remaining capture must still be available after reopening.
        let mut bytes = fs::read(&old_path)?;
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&old_path, bytes)?;
        loaded.clear();
        for (path, keys) in reader.index_segments(false, |_, _| true) {
            if keys.contains(&shared_key) {
                reader.load_segment(&path, |data, _| { loaded.push(data.to_vec()); true });
            }
        }
        assert_eq!(loaded, [b"newer-shared".to_vec()]);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn concurrent_segments_leave_their_prepared_cache_and_other_segments_intact() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::for_test(dir.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"segment test driver");
        assert!(write_blob(&blob, &ledger, b"prepared", &[0; 32])?.is_some());
        let prepared = fs::read(&blob)?;
        let keys = fs::read(&ledger)?;
        let first = NativeWriter::new(blob.clone(), ledger.clone());
        let second = NativeWriter::new(blob.clone(), ledger.clone());
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| -> io::Result<()> {
            let a = scope.spawn(|| {
                barrier.wait();
                first.publish_segment(b"first", &[[1; 32]])
            });
            barrier.wait();
            assert!(second.publish_segment(b"second", &[[2; 32]])?);
            assert!(a.join().unwrap()?);
            Ok(())
        })?;
        // An interrupted publication may leave an unfinished staging file.
        fs::write(dir.path().join("store-killed.tmp"), b"incomplete")?;
        let mut entries = Vec::new();
        second.read_segments(|bytes, recipes| {
            entries.push((bytes.to_vec(), recipes.to_vec()));
            true
        });
        entries.sort();
        assert_eq!(entries, vec![
            (b"first".to_vec(), vec![[1; 32]]),
            (b"second".to_vec(), vec![[2; 32]]),
        ]);
        assert_eq!(fs::read(&blob)?, prepared);
        assert_eq!(fs::read(&ledger)?, keys);
        Ok(())
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn consolidation_preserves_keyed_fallbacks() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::for_test(dir.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"consolidated segment driver");
        let prior = NativeWriter::new(blob.clone(), ledger.clone());
        assert!(prior.publish_segment(b"imported-ok", &[[1; 32]])?);
        assert!(prior.publish_segment(b"imported-rejected", &[[2; 32]])?);

        let active = NativeWriter::new(blob.clone(), ledger.clone());
        active.read_segments(|bytes, _| bytes == b"imported-ok");
        assert!(active.publish_segment(b"self-published", &[[3; 32]])?);
        assert!(active.publish_segment(b"unkeyed", &[])?);

        // Another writer publishes a new segment that `active` has not absorbed.
        let concurrent = NativeWriter::new(blob.clone(), ledger.clone());
        assert!(concurrent.publish_segment(b"concurrent-unabsorbed", &[[4; 32]])?);

        assert!(active.has_absorbed_segments());
        let mut keys = Vec::new();
        keys.extend_from_slice(&[1; 32]);
        keys.extend_from_slice(&[3; 32]);

        // A budget refusal must leave every absorbed segment intact on disk.
        crate::disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = Some(Box::new(|_| 0)));
        // With zero free space the budget is less than the existing store.
        // Request at least that much regardless of the fixture's segment count.
        let oversized = vec![0; active.list_segment_paths().iter()
            .map(|p| fs::metadata(p).unwrap().len() as usize).sum()];
        let refused = active.publish_consolidated(&oversized, &keys);
        crate::disk_cache::TEST_AVAILABLE_SPACE.with(|space| *space.borrow_mut() = None);
        assert!(!refused?);
        assert!(active.has_absorbed_segments());

        // Only the unkeyed capture is superseded by consolidation.
        assert!(active.publish_consolidated(b"consolidated-archive", &keys)?);
        assert!(!active.has_absorbed_segments());
        let (saved_blob, saved_keys) = read_pair(&blob, &ledger).expect("consolidated pair");
        assert_eq!(&saved_blob[..], b"consolidated-archive");
        assert_eq!(saved_keys, keys);

        let mut remaining = Vec::new();
        let inspector = NativeWriter::new(blob, ledger);
        inspector.read_segments(|bytes, recipes| {
            remaining.push((bytes.to_vec(), recipes.to_vec()));
            true
        });
        remaining.sort();
        assert_eq!(remaining, vec![
            (b"concurrent-unabsorbed".to_vec(), vec![[4; 32]]),
            (b"imported-ok".to_vec(), vec![[1; 32]]),
            (b"imported-rejected".to_vec(), vec![[2; 32]]),
            (b"self-published".to_vec(), vec![[3; 32]]),
        ]);
        Ok(())
    }

    fn fixture_paths(store: &Store, driver: &[u8]) -> (PathBuf, PathBuf) {
        store.seed_paths(
            blake3::hash(b"test adapter"),
            driver,
            PipelineFamily::General,
        )
    }

    const FOREIGN_CATALOGUE: &str =
        "vork-portable-catalogue-v1/0000000000000000000000000000000000000000000000000000000000000000/";

    fn snapshot(files: &[(&str, &[u8])]) -> Vec<u8> {
        assert_ne!(FOREIGN_CATALOGUE, PORTABLE_CATALOGUE);
        valid_snapshot_with_catalogue(files, FOREIGN_CATALOGUE)
    }

    fn valid_snapshot_with_catalogue(files: &[(&str, &[u8])], catalogue: &str) -> Vec<u8> {
        let sizes: Vec<_> = files
            .iter()
            .map(|(name, bytes)| (name, bytes.len() + 32))
            .collect();
        let header = serde_json::to_vec(&serde_json::json!({"version":3,"portable_catalogue":catalogue,"entries":sizes})).unwrap();
        let mut data = (header.len() as u32).to_le_bytes().to_vec();
        data.extend(header);
        for (name, bytes) in files {
            data.extend(
                entry_hasher(Path::new(name))
                    .update(bytes)
                    .finalize()
                    .as_bytes(),
            );
            data.extend(*bytes);
        }
        [Sha256::digest(&data).as_slice(), &data].concat()
    }

    #[cfg(unix)]
    #[test]
    fn reopens_a_populated_generation_after_download_eviction() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::for_test(root.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"driver");
        store.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        let key = blob.file_name().unwrap().to_str().unwrap().split('.').next().unwrap();
        let directory = store.root.join("pipeline-seeds").join(format!("{key}-{}", "a".repeat(64)));
        fs::create_dir_all(&directory).unwrap();
        let [general, queued] = downloaded_seed_files(&directory, key);
        let digest = entry_hasher(&blob).update(b"donor").finalize();
        let keys = [digest.as_bytes().as_slice(), &[7; 32]].concat();
        fs::write(general, snapshot(&[
            (ledger.file_name().unwrap().to_str().unwrap(), &keys),
            (blob.file_name().unwrap().to_str().unwrap(), b"donor"),
        ])).unwrap();
        fs::write(queued, b"other family").unwrap();
        assert!(admitted(&store, &blob, &ledger, Some(&directory)).is_some());
        // Under pressure, the verified coverage stays with the ledger while
        // the older download is evicted as one entry.
        for file in downloaded_seed_files(&directory, key) {
            fs::File::open(file).unwrap().set_modified(SystemTime::UNIX_EPOCH).unwrap();
        }
        let downloaded: u64 = downloaded_seed_files(&directory, key).iter()
            .map(|file| fs::metadata(file).unwrap().len()).sum();
        fs::write(store.root.join("other.entry"), vec![0; 1024]).unwrap();
        let existing: u64 = fs::read_dir(&store.root).unwrap().flatten()
            .filter_map(|entry| entry.metadata().ok().filter(|metadata| metadata.is_file()))
            .map(|metadata| metadata.len()).sum();
        super::super::TEST_AVAILABLE_SPACE.with(|free| {
            *free.borrow_mut() = Some(Box::new(move |_| existing - downloaded));
        });
        store.trim();
        assert!(!directory.exists());
        let reopened = Store::for_test(store.root.clone());
        let local = reopened.select_pipeline(&blob, &ledger, || None, None).unwrap();
        assert!(local.covers_packaged_seed());
        let required = blake3::hash(b"current catalogue");
        assert!(!local.covers_current_setup(required));
        let keys = [required.as_bytes().as_slice(), &[7; 32]].concat();
        write_blob(&blob, &ledger, b"donor", &keys).unwrap();
        assert!(reopened.select_pipeline(&blob, &ledger, || None, None).unwrap().covers_current_setup(required));
        fs::remove_file(&ledger).unwrap();
        let unbound = reopened.select_pipeline(&blob, &ledger, || None, None).unwrap();
        assert!(!unbound.covers_packaged_seed());
    }

    #[test]
    fn trim_recovers_an_interrupted_pair_stage() {
        let root = tempfile::tempdir().unwrap();
        let stage = root.path().join(DOWNLOAD_STAGE);
        fs::create_dir_all(&stage).unwrap();
        fs::write(stage.join("partial"), b"interrupted write").unwrap();
        Store::for_test(root.path().to_owned()).trim();
        assert!(!stage.exists());
    }

    #[cfg(unix)]
    #[test]
    fn download_reserves_against_free_space_before_extraction() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("pipeline-seeds");
        fs::create_dir_all(&parent).unwrap();
        let stage = root.path().join(DOWNLOAD_STAGE);
        let key = blake3::hash(b"pair").to_hex();
        let dir = parent.join(key.as_str());
        let write = |stage: &Path| -> io::Result<()> {
            for file in downloaded_seed_files(stage, &key) {
                fs::write(file, [0; 50])?;
            }
            Ok(())
        };
        // With 250 bytes free, the 100-byte pair fits the half-space rule.
        // The fixture charges for extraction as soon as the stage is written.
        let first_member = downloaded_seed_files(&stage, &key)[0].clone();
        super::super::TEST_AVAILABLE_SPACE.with(|free| {
            *free.borrow_mut() = Some(Box::new(move |_| {
                if first_member.exists() { 150 } else { 250 }
            }));
        });
        assert!(!publish_downloaded_seed_pair(&dir, &key, 126, |_| {
            panic!("over-budget pair must never start extraction")
        }).unwrap());
        assert!(publish_downloaded_seed_pair(&dir, &key, 100, write).unwrap());
    }

    #[test]
    fn validates_complete_snapshot_before_publishing_any_entry() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, &[2; 32]);
        let source = root.path().join("test.vorkseed");
        let portable = format!("{}.slang-variant-v1.entry", "a".repeat(64));
        let ledger_name = ledger.file_name().unwrap().to_str().unwrap();
        let blob_name = blob.file_name().unwrap().to_str().unwrap();
        let bound_keys = [
            entry_hasher(&blob)
                .update(b"driver")
                .finalize()
                .as_bytes()
                .as_slice(),
            &[0; 32],
        ]
        .concat();
        let files: [(&str, &[u8]); 3] = [
            (&portable, b"shader"),
            (ledger_name, &bound_keys),
            (blob_name, b"driver"),
        ];
        let valid = snapshot(&files);
        let mut corrupt = valid.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        let mismatched = snapshot(&[files[0], files[1], ("other.pipeline-v2.entry", b"driver")]);
        let malformed_ledger = snapshot(&[files[0], (ledger_name, b"short"), files[2]]);
        for data in [&corrupt[..], &valid[..31], &mismatched, &malformed_ledger] {
            fs::write(&source, data).unwrap();
            assert!(Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).is_none());
            assert!(!store.root.join(&portable).exists());
            assert!(!blob.exists() && !ledger.exists());
        }
        fs::write(&source, valid).unwrap();
        let donor = Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).unwrap();
        store.commit_seed(&donor, &blob, &ledger).unwrap();
        assert_eq!(read_pipeline(&blob).as_deref(), Some(b"driver".as_slice()));
        assert_eq!(super::super::read(&ledger).as_deref(), Some(bound_keys.as_slice()));
        assert_eq!(
            super::super::read(&store.root.join(&portable)),
            None
        );
        drop(donor);
        // Change only the producer catalogue. The payload checksums remain valid.
        let local = valid_snapshot_with_catalogue(&files, PORTABLE_CATALOGUE);
        fs::write(&source, local).unwrap();
        fs::remove_file(&blob).unwrap();
        let donor = Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).unwrap();
        store.commit_seed(&donor, &blob, &ledger).unwrap();
        assert_eq!(super::super::read(&store.root.join(files[0].0)), Some(b"shader".to_vec()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ordinary = store.root.join("ordinary.entry");
            super::super::write_entry(&ordinary, b"entry").unwrap();
            let mode = fs::metadata(ordinary).unwrap().permissions().mode();
            for path in [&blob, &ledger, &store.root.join(portable)] {
                assert_eq!(fs::metadata(path).unwrap().permissions().mode(), mode);
            }
        }
    }
    // Simulate successful driver admission through the renderer's callbacks.
    fn admitted(
        store: &Store,
        blob: &Path,
        ledger: &Path,
        directory: Option<&Path>,
    ) -> Option<Pair> {
        let input = store.select_pipeline(blob, ledger, || directory.map(Path::to_owned), None)?;
        store.accepted_pipeline(&input);
        read_pair(blob, ledger)
    }

    #[test]
    fn recovery_and_concurrent_writers_use_the_accepted_generation() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, b"driver");
        store.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        let portable = format!("{}.slang-variant-v1.entry", "a".repeat(64));
        let blob_name = blob.file_name().unwrap().to_str().unwrap();
        let ledger_name = ledger.file_name().unwrap().to_str().unwrap();
        let digest = entry_hasher(&blob).update(b"donor").finalize();
        let keys = [digest.as_bytes().as_slice(), &[7; 32]].concat();
        let donor = snapshot(&[
            (&portable, b"slang"),
            (ledger_name, &keys),
            (blob_name, b"donor"),
        ]);
        let directory = root.path().join("seeds");
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join(blob_name).with_extension("vorkseed"), donor).unwrap();
        assert!(admitted(&store, &blob, &ledger, None).is_none());
        let pair = admitted(&store, &blob, &ledger, Some(&directory));
        assert_eq!(&*pair.unwrap().0, b"donor");
        // A seedless install can have a healthy but incomplete local generation.
        let source = directory.join(blob_name).with_extension("vorkseed");
        let larger_keys = [digest.as_bytes().as_slice(), &[3; 32], &[5; 32]].concat();
        fs::remove_file(&source).unwrap();
        write_blob(&blob, &ledger, b"locally compiled", &[7; 32]).unwrap();
        let select = || {
            store
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .unwrap()
        };
        assert_eq!(&*select(), b"locally compiled");
        let replacement = directory.join("package-update");
        let superset = [digest.as_bytes().as_slice(), &[7; 32], &[3; 32]].concat();
        fs::write(
            &replacement,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &superset),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::rename(&replacement, &source).unwrap();
        assert!(matches!(select(), PipelineInput::Donor(_)));
        // A validated hint must still compare recipe identities on reopen.
        write_blob(&blob, &ledger, b"locally compiled", &[[4; 32], [7; 32]].concat()).unwrap();
        assert!(matches!(select(), PipelineInput::Donor(_)));
        fs::write(
            &replacement,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &larger_keys),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::rename(replacement, &source).unwrap();
        let donor = select();
        assert!(matches!(donor, PipelineInput::Donor(_)));
        // A writer can publish an incomparable generation while a donor is
        // being admitted. Retain the displaced blob and its unique keys.
        write_blob(&blob, &ledger, b"locally compiled", &[[4; 32], [7; 32]].concat()).unwrap();
        store.accepted_pipeline(&donor);
        drop(donor);
        assert_eq!(&*read_pair(&blob, &ledger).unwrap().0, b"donor");
        let local = select();
        assert!(local.covers_packaged_seed());
        assert!(!local.is_populated_donor());
        drop(local);
        fs::remove_file(&blob).unwrap();
        let retained = admitted(&store, &blob, &ledger, None).unwrap();
        assert_eq!(
            (&*retained.0, retained.1.as_slice()),
            (b"locally compiled".as_slice(), [[4; 32], [7; 32]].concat().as_slice())
        );
        drop(retained);
        for entry in fs::read_dir(&store.root).unwrap().flatten() {
            if entry.file_name().to_string_lossy().contains(".retained-") {
                fs::remove_file(entry.path()).unwrap();
            }
        }
        fs::write(
            &source,
            snapshot(&[
                (&portable, b"slang"),
                (ledger_name, &keys),
                (blob_name, b"donor"),
            ]),
        )
        .unwrap();
        fs::remove_file(&blob).unwrap();
        admitted(&store, &blob, &ledger, Some(&directory)).unwrap();
        let ordinary = store.root.join("ordinary.entry");
        super::super::write_entry(&ordinary, b"entry").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(ordinary).unwrap().permissions().mode();
            for path in [&blob, &ledger] {
                assert_eq!(mode, fs::metadata(path).unwrap().permissions().mode());
            }
        }
        for damaged in [&blob, &ledger] {
            fs::write(damaged, b"bad").unwrap();
            let local = admitted(&store, &blob, &ledger, None);
            if damaged == &ledger {
                let (data, keys) = local.unwrap();
                assert_eq!(&*data, b"donor");
                assert!(keys.is_empty());
            } else {
                assert!(local.is_none());
            }
            let pair = admitted(&store, &blob, &ledger, Some(&directory)).unwrap();
            assert_eq!(
                (&*pair.0, pair.1.as_slice()),
                (b"donor".as_slice(), [7; 32].as_slice())
            );
            drop(pair);
            fs::remove_file(damaged).unwrap();
            assert!(admitted(&store, &blob, &ledger, Some(&directory)).is_some());
        }
        let a = store.native.take().unwrap();
        let b = NativeWriter::new(blob.clone(), ledger.clone());
        store.native = Some(b.clone());
        admitted(&store, &blob, &ledger, None).unwrap();
        assert!(a.publish_blob(b"first").unwrap());
        assert!(b.publish_blob(b"second").unwrap());
        assert!(!a.publish_keys(&[1; 32]).unwrap());
        assert!(b.publish_keys(&[2; 32]).unwrap());
        assert_eq!(a.keys(), vec![7; 32]);
        assert_eq!(read_pair(&blob, &ledger).unwrap().1, vec![2; 32]);
        let old_ledger = fs::read(&ledger).unwrap();
        assert!(a.publish_blob(b"third").unwrap());
        fs::write(&ledger, old_ledger).unwrap();
        let (data, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*data, b"third");
        assert!(keys.is_empty());
        drop(data);
        // Force the final blob rename to fail after the ledger has landed.
        fs::remove_file(&blob).unwrap();
        fs::create_dir(&blob).unwrap();
        let donor = Seed::open(&fs::File::open(&source).unwrap(), &blob, &ledger, None).unwrap();
        assert!(store.commit_seed(&donor, &blob, &ledger).is_none());
        assert!(read_pair(&blob, &ledger).is_none());
        fs::remove_dir(&blob).unwrap();
        assert_eq!(
            &*admitted(&store, &blob, &ledger, Some(&directory))
                .unwrap()
                .0,
            b"donor"
        );
        // A driver can reject an internally consistent local archive that
        // covers all the packaged recipes.
        write_blob(
            &blob,
            &ledger,
            b"valid envelope, invalid driver archive",
            &[7; 32],
        )
        .unwrap();
        let local = store
            .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
            .unwrap();
        assert!(matches!(local, PipelineInput::Local { .. }));
        let input = store
            .select_pipeline(
                &blob,
                &ledger,
                || Some(directory.clone()),
                Some(local.digest()),
            )
            .unwrap();
        store.accepted_pipeline(&input);
        assert_eq!(&*read_pair(&blob, &ledger).unwrap().0, b"donor");
        assert!(
            store
                .select_pipeline(
                    &blob,
                    &ledger,
                    || Some(directory.clone()),
                    Some(*digest.as_bytes())
                )
                .is_none()
        );
        let retired = crate::pipelines::PipelineTarget::Native(Arc::downgrade(&a));
        drop(a);
        assert!(!retired.publish_keys(&[3; 32]).unwrap());
    }
    #[test]
    fn rejected_donor_preserves_local_pair_and_is_skipped_on_reopen() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::for_test(root.path().join("store"));
        let (blob, ledger) = fixture_paths(&store, b"driver");
        store.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        let directory = root.path().join("seeds");
        fs::create_dir(&directory).unwrap();
        let source = directory
            .join(blob.file_name().unwrap())
            .with_extension("vorkseed");
        let portable = format!("{}.slang-program-v2.entry", "c".repeat(64));
        let make_seed = |data: &[u8]| {
            let digest = entry_hasher(&blob).update(data).finalize();
            let bound = [digest.as_bytes().as_slice(), &[1; 32], &[2; 32]].concat();
            snapshot(&[
                (&portable, b"shader"),
                (ledger.file_name().unwrap().to_str().unwrap(), &bound),
                (blob.file_name().unwrap().to_str().unwrap(), data),
            ])
        };
        let valid = make_seed(b"declined donor");
        let mut corrupt = valid.clone();
        let header_len = u32::from_le_bytes(corrupt[32..36].try_into().unwrap()) as usize;
        let size = corrupt[36..36 + header_len]
            .windows(5)
            .position(|bytes| bytes == b",128]")
            .unwrap();
        corrupt[36 + size + 3] = b'0'; // A plausible but damaged ledger length.
        fs::write(&source, corrupt).unwrap();
        write_blob(&blob, &ledger, b"local", &[5; 64]).unwrap();
        let select = |store: &Store| {
            store
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .unwrap()
        };
        assert_eq!(&*select(&store), b"local");
        assert!(!blob.with_extension("donor.entry").exists());
        // Repairing the payload can leave the advertised checksum unchanged.
        fs::write(&source, valid).unwrap();
        write_blob(&blob, &ledger, b"local", &[]).unwrap();
        let candidate = select(&store);
        assert_eq!(&*candidate, b"declined donor");
        let (unchanged, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!((&*unchanged, &keys[..]), (b"local".as_slice(), &[][..]));
        assert!(!store.root.join(&portable).exists());
        let fallback = store.rejected_pipeline(&candidate, false, true).unwrap();
        assert_eq!(&*fallback, b"local");
        assert_eq!(&*select(&store), b"declined donor");

        let record = blob.with_extension("donor.entry");
        assert_eq!(fs::metadata(&record).unwrap().len(), verified_record_size(&[0; 64]));
        let fallback = store.rejected_pipeline(&candidate, true, true).unwrap();
        assert_eq!(&*fallback, b"local");
        assert_eq!(fs::metadata(&record).unwrap().len(), DONOR_REJECTION_BYTES);
        store.accepted_pipeline(&fallback);
        assert!(store.native.as_ref().unwrap().keys().is_empty());
        // A later process recognises the rejection even after a local rebuild.
        let mut reopened = Store::for_test(store.root.clone());
        reopened.native = Some(NativeWriter::new(blob.clone(), ledger.clone()));
        // The same rejected bytes from an older writer cannot bypass the
        // rejection by appearing in the primary slot.
        write_blob(&blob, &ledger, b"declined donor", &[1; 32]).unwrap();
        assert!(
            reopened
                .select_pipeline(&blob, &ledger, || Some(directory.clone()), None)
                .is_none()
        );
        write_blob(&blob, &ledger, b"rebuilt local", &[[1; 32], [2; 32]].concat()).unwrap();
        assert_eq!(&*select(&reopened), b"rebuilt local");
        // Atomically replace the immutable package, as an installation would.
        let updated = directory.join("updated");
        fs::write(&updated, make_seed(b"updated donor")).unwrap();
        fs::rename(updated, &source).unwrap();
        write_blob(&blob, &ledger, b"declined donor", &[1; 96]).unwrap();
        let updated = select(&reopened);
        assert_eq!(&*updated, b"updated donor");
        reopened.accepted_pipeline(&updated);
        let (active, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*active, b"updated donor");
        assert_eq!(keys, [[1; 32], [2; 32]].concat());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn complete_seed_pair_requires_both_valid_snapshots() {
        let temp = tempfile::tempdir().unwrap();
        let key = "b".repeat(64);
        let [general, queued] = downloaded_seed_files(temp.path(), &key);
        assert!(!has_complete_seed_pair(temp.path(), &key));
        fs::write(general, []).unwrap();
        assert!(!has_complete_seed_pair(temp.path(), &key));
        fs::create_dir(&queued).unwrap();
        assert!(!has_complete_seed_pair(temp.path(), &key));
        fs::remove_dir(&queued).unwrap();
        fs::write(&queued, []).unwrap();
        assert!(!has_complete_seed_pair(temp.path(), &key));
        let complete = snapshot(&[("ledger", &[0; 32]), ("blob", b"native")]);
        for file in downloaded_seed_files(temp.path(), &key) {
            fs::write(file, &complete).unwrap();
        }
        assert!(has_complete_seed_pair(temp.path(), &key));
    }

    #[test]
    fn seed_directory_preserves_downloaded_exact_build_pair_offline() {
        const WORKER: &str = "VORK_TEST_SEED_ROUTING";
        const NAME: &str = "disk_cache::pipeline_seed::tests::seed_directory_preserves_downloaded_exact_build_pair_offline";
        let key = "a".repeat(64);
        if std::env::var_os(WORKER).is_none() {
            for case in ["unset", "explicit_url", "offline", "cache_disabled"] {
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.args(["--exact", NAME]).env(WORKER, case);
                match case {
                    "unset" => { cmd.env_remove("VORK_NATIVE_CACHE_URL").env_remove("VORK_CACHE_BYTES"); }
                    "explicit_url" => { cmd.env("VORK_NATIVE_CACHE_URL", "http://127.0.0.1:1").env_remove("VORK_CACHE_BYTES"); }
                    "offline" => { cmd.env("VORK_NATIVE_CACHE_URL", "").env_remove("VORK_CACHE_BYTES"); }
                    "cache_disabled" => { cmd.env("VORK_NATIVE_CACHE_URL", "").env("VORK_CACHE_BYTES", "0"); }
                    _ => unreachable!(),
                }
                let root = tempfile::tempdir().unwrap();
                cmd.env("VORK_CACHE_DIR", root.path().join("cache"));
                assert!(cmd.status().unwrap().success(), "case {case}");
            }
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let shaders = temp.path().join("shaders");
        let imported = shaders.join("pipeline-seeds");
        fs::create_dir_all(&shaders).unwrap();
        // A legacy index beside the binary must never redirect exact-build routing.
        fs::write(
            shaders.join("pipeline-seed-index.json"),
            serde_json::json!({
                "version": 1,
                "seeds": {key.clone(): {"name": format!("vork-seed-{}-linux-x64-{key}.tar.gz", env!("CARGO_PKG_VERSION")), "sha256": "0".repeat(64)}},
            }).to_string(),
        ).unwrap();
        let complete = snapshot(&[("ledger", &[0; 32]), ("blob", b"native")]);
        let write_pair = |dir: &Path| {
            fs::create_dir_all(dir).unwrap();
            for file in downloaded_seed_files(dir, &key) {
                fs::write(file, &complete).unwrap();
            }
        };
        let build = cloud_seed_build().unwrap();
        let downloaded = super::super::cache_root().join("pipeline-seeds").join(format!("{key}-{build}"));
        match std::env::var(WORKER).unwrap().as_str() {
            "unset" => {
                assert_eq!(seed_directory(&shaders, &key), Some((downloaded.clone(), true)));
                write_pair(&imported);
                assert_eq!(seed_directory(&shaders, &key), Some((imported, false)));
            }
            "explicit_url" => {
                write_pair(&imported);
                assert_eq!(seed_directory(&shaders, &key), Some((downloaded, true)));
            }
            "offline" => {
                // Without a downloaded pair, offline falls back to the imported directory.
                assert_eq!(seed_directory(&shaders, &key), Some((imported.clone(), false)));
                // An incomplete downloaded pair is ignored offline.
                fs::create_dir_all(&downloaded).unwrap();
                fs::write(&downloaded_seed_files(&downloaded, &key)[0], &complete).unwrap();
                assert_eq!(seed_directory(&shaders, &key), Some((imported.clone(), false)));
                // A complete exact-build download remains readable when VORK_NATIVE_CACHE_URL="".
                write_pair(&downloaded);
                assert_eq!(seed_directory(&shaders, &key), Some((downloaded.clone(), true)));
                // Complete imported seeds still take precedence offline, matching unset behavior.
                write_pair(&imported);
                assert_eq!(seed_directory(&shaders, &key), Some((imported, false)));
            }
            "cache_disabled" => {
                write_pair(&downloaded);
                assert_eq!(seed_directory(&shaders, &key), Some((imported, false)));
            }
            other => panic!("unexpected case {other}"),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn has_local_pipeline_seed_tracks_imported_downloaded_and_donor_caches() {
        let temp = tempfile::tempdir().unwrap();
        let binary = temp.path().join("bin/vork");
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"vork").unwrap();
        let cache = temp.path().join("cache");
        fs::create_dir_all(&cache).unwrap();
        let key = "a".repeat(64);
        let build = "b".repeat(64);
        let other_build = "c".repeat(64);

        assert!(!has_local_pipeline_seed_in(&binary, &cache, true, Some(&build)));
        // Legacy index alone does not count as a local seed.
        fs::create_dir_all(binary.parent().unwrap().join("shaders")).unwrap();
        fs::write(binary.parent().unwrap().join("shaders/pipeline-seed-index.json"), "{}").unwrap();
        assert!(!has_local_pipeline_seed_in(&binary, &cache, true, Some(&build)));

        // Different build in cache/pipeline-seeds does not match this binary.
        fs::create_dir_all(cache.join("pipeline-seeds").join(format!("{key}-{other_build}"))).unwrap();
        assert!(!has_local_pipeline_seed_in(&binary, &cache, true, Some(&build)));

        // Matching exact-build downloaded seed is found when cache is enabled, ignored when disabled.
        let exact = cache.join("pipeline-seeds").join(format!("{key}-{build}"));
        fs::create_dir_all(&exact).unwrap();
        assert!(has_local_pipeline_seed_in(&binary, &cache, true, Some(&build)));
        assert!(!has_local_pipeline_seed_in(&binary, &cache, false, Some(&build)));
        fs::remove_dir_all(&exact).unwrap();

        // A local donor record in cache_root is also detected.
        let donor = cache.join(format!("{key}.pipeline-v3.donor.entry"));
        fs::write(&donor, b"donor").unwrap();
        assert!(has_local_pipeline_seed_in(&binary, &cache, true, Some(&build)));
        assert!(!has_local_pipeline_seed_in(&binary, &cache, false, Some(&build)));
        fs::remove_file(&donor).unwrap();

        // Imported shaders/pipeline-seeds beside the binary is detected regardless of cache budget.
        fs::create_dir_all(binary.parent().unwrap().join("shaders/pipeline-seeds")).unwrap();
        assert!(has_local_pipeline_seed_in(&binary, &cache, false, Some(&build)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_target_os_build_ignores_kernel_patch_release() {
        assert_eq!(Target::os_build().unwrap(), "linux");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn driver_cache_mode_requires_current_coverage_for_each_supported_family() {
        for general in [false, true] {
            for queued in [false, true] {
                let admit = |family| match family {
                    PipelineFamily::General => general.then_some(()),
                    PipelineFamily::QueuedPath => queued.then_some(()),
                };
                assert_eq!(probe_driver_cache_families(true, admit).is_some(), general && queued);
                assert_eq!(probe_driver_cache_families(false, admit).is_some(), general);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_fetches_only_if_a_family_needs_the_seed() {
        use std::cell::Cell;

        for (general, queued) in [(true, true), (true, false), (false, true), (false, false)] {
            let fetches = Cell::new(0);
            let admitted = probe_seed_families(
                Some(|| fetches.set(fetches.get() + 1)),
                |family| {
                    let covered = match family {
                        PipelineFamily::General => general,
                        PipelineFamily::QueuedPath => queued,
                    };
                    (covered || fetches.get() > 0).then_some(())
                },
            );
            assert_eq!(admitted, Some(()));
            assert_eq!(fetches.get(), usize::from(!(general && queued)));
        }
    }

    #[cfg(unix)]
    #[test]
    fn growing_pipeline_pair_can_evict_its_coverage_record() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"driver");
        let writer = NativeWriter::new(blob.clone(), ledger.clone());
        let keys = [5; 32];
        assert!(writer.publish_blob(b"old").unwrap());
        assert!(writer.publish_keys(&keys).unwrap());
        let record = blob.with_extension("donor.entry");
        write_verified_record(&record, &[4; 32], &keys).unwrap();

        let payload = vec![0; 1024];
        let budget = (payload.len() + keys.len() + 96) as u64;
        let used: u64 = [&blob, &ledger, &record].into_iter()
            .map(|path| fs::metadata(path).unwrap().len()).sum();
        super::super::TEST_AVAILABLE_SPACE.with(|free| {
            *free.borrow_mut() = Some(Box::new(move |_| {
                budget * super::super::DISK_CACHE_HEADROOM_DIVISOR - used
            }));
        });
        assert!(writer.publish_blob(&payload).unwrap());
        assert!(!record.exists());
        let (active, bound_keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*active, payload);
        assert_eq!(bound_keys, keys);
    }

    #[test]
    fn ledger_replacement_preserves_its_blob_at_the_budget_limit() {
        const NAME: &str = "ledger_replacement_preserves_its_blob_at_the_budget_limit";
        if std::env::var_os("VORK_PIPELINE_TEST_ROOT").is_none() {
            // Isolate the process-wide budget from other tests.
            let root = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!("disk_cache::pipeline_seed::tests::{NAME}"),
                ])
                .env("VORK_CACHE_BYTES", "8320")
                .env("VORK_PIPELINE_TEST_ROOT", root.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let store = Store::for_test(std::env::var_os("VORK_PIPELINE_TEST_ROOT").unwrap().into());
        let (blob, ledger) = fixture_paths(&store, b"driver");
        let writer = NativeWriter::new(blob.clone(), ledger.clone());
        let payload = vec![4; 8192];
        assert!(writer.publish_blob(&payload).unwrap());
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1);
        fs::OpenOptions::new()
            .write(true)
            .open(&blob)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert!(writer.publish_keys(&[5; 32]).unwrap());
        assert_eq!(fs::metadata(&blob).unwrap().len(), 8224);
        assert_eq!(fs::metadata(&ledger).unwrap().len(), 96);
        // An advisory donor hint must not evict the pair or any other payload.
        let hint = blob.with_extension("donor.entry");
        {
            let _guard = lock_store(&store.root).unwrap();
            assert!(
                !store
                    .reserve(verified_record_size(&[0; 64]), &[&hint], &[], false)
                    .unwrap()
            );
        }
        // Another key cannot fit. Refusal preserves the previous complete pair.
        assert!(!writer.publish_keys(&[6; 64]).unwrap());
        let (active, keys) = read_pair(&blob, &ledger).unwrap();
        assert_eq!(&*active, payload);
        assert_eq!(keys, [5; 32]);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn segment_header_tag_skips_legacy_and_opposite_mode_segments() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::for_test(root.path().to_owned());
        let (blob, ledger) = fixture_paths(&store, b"driver-v2-tag");
        let writer = NativeWriter::new(blob.clone(), ledger.clone());

        let legacy_key = [11u8; 32];
        let opposite_key = [22u8; 32];
        let current_key = [33u8; 32];

        // Legacy v1 segment (high 32 bits == 0).
        let legacy_header = 1u64.to_le_bytes();
        let legacy_data = b"legacy-segment-bytes";
        let legacy_id = blake3::Hasher::new().update(&legacy_header).update(&legacy_key).update(legacy_data).finalize();
        let legacy_path = blob.with_file_name(format!("{}{legacy_id}.entry", writer.segment_prefix()));
        super::super::publish_entry(&legacy_path, &[&legacy_header, &legacy_key, legacy_data], false).unwrap();

        // Opposite implicit-cache mode v2 segment.
        let opposite_tag = if current_segment_header_tag() == SEGMENT_HEADER_V2_IMPLICIT_OFF {
            SEGMENT_HEADER_V2_IMPLICIT_ON
        } else {
            SEGMENT_HEADER_V2_IMPLICIT_OFF
        };
        let opposite_header = encode_segment_header(1, opposite_tag).unwrap();
        let opposite_data = b"opposite-mode-bytes";
        let opposite_id = blake3::Hasher::new().update(&opposite_header).update(&opposite_key).update(opposite_data).finalize();
        let opposite_path = blob.with_file_name(format!("{}{opposite_id}.entry", writer.segment_prefix()));
        super::super::publish_entry(&opposite_path, &[&opposite_header, &opposite_key, opposite_data], false).unwrap();

        // Current mode v2 segment.
        assert!(writer.publish_segment(b"current-mode-bytes", &[current_key]).unwrap());

        let indexed = writer.index_segments(false, |_, _| {
            panic!("keyed segments must not be eagerly imported when prepared is seeded")
        });
        assert_eq!(indexed.len(), 1);
        assert_eq!(indexed[0].1, vec![current_key]);

        assert!(writer.load_segment(&legacy_path, |_, _| true).is_none());
        assert!(writer.load_segment(&opposite_path, |_, _| true).is_none());
        assert_eq!(writer.load_segment(&indexed[0].0, |data, keys| {
            assert_eq!(data, b"current-mode-bytes");
            assert_eq!(keys, &[current_key]);
            true
        }), Some(b"current-mode-bytes".len()));
    }

    #[test]
    fn shared_manifest_contract_fixtures_match_runtime_reader() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            identity: String,
            catalogue: String,
            catalogue_escaped: String,
            portable_hex: String,
            metal_hex: String,
            portable_kinds: Vec<String>,
            portable_payload: String,
            blob_payload: String,
            metal_payload: String,
        }
        #[derive(serde::Deserialize)]
        struct Case {
            id: String,
            payload: String,
            manifest: Option<String>,
            manifest_hex: Option<String>,
            prefix_hex: Option<String>,
            utf16: Option<bool>,
            deep_nesting: Option<usize>,
            seed_name: Option<String>,
            require_keys: Option<bool>,
            valid: bool,
        }
        #[derive(serde::Deserialize)]
        struct Corpus {
            version: u32,
            fixture: Fixture,
            cases: Vec<Case>,
        }

        fn decode_hex(hex: &str) -> Vec<u8> {
            assert_eq!(hex.len() % 2, 0);
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        }

        fn envelope(name: &str, payload: &[u8]) -> Vec<u8> {
            let digest = entry_hasher(Path::new(name)).update(payload).finalize();
            [digest.as_bytes().as_slice(), payload].concat()
        }

        fn wrap_seed(manifest: &[u8], payload: &[u8]) -> Vec<u8> {
            let mut body = (manifest.len() as u32).to_le_bytes().to_vec();
            body.extend_from_slice(manifest);
            body.extend_from_slice(payload);
            [Sha256::digest(&body).as_slice(), &body].concat()
        }

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/pipeline-seed-manifest-cases.json");
        let corpus: Corpus = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(corpus.version, SEED_MANIFEST_VERSION);
        let f = &corpus.fixture;
        let default_seed_name = format!("{}{SEED_SUFFIX}", f.identity);
        let blob_name = format!("{}{BLOB_SUFFIX}", f.identity);
        let ledger_name = format!("{}{LEDGER_SUFFIX}", f.identity);
        let portable_name = format!("{}.slang-variant-v1.entry", f.portable_hex);
        let metal_name = format!("{}.metal-library-v1.entry", f.metal_hex);

        let portable_escaped = format!("\\u0046{}.slang-variant-v1.entry", &f.portable_hex[1..]);
        let ledger_escaped = format!("\\u0061{}{LEDGER_SUFFIX}", &f.identity[1..]);
        let blob_escaped = format!("\\u0061{}{BLOB_SUFFIX}", &f.identity[1..]);

        let blob_entry = envelope(&blob_name, f.blob_payload.as_bytes());
        let ledger_entry = envelope(&ledger_name, &[&blob_entry[..32], &[0u8; 32]].concat());
        let ledger_empty_entry = envelope(&ledger_name, &blob_entry[..32]);
        let portable_entry = envelope(&portable_name, f.portable_payload.as_bytes());
        let metal_entry = envelope(&metal_name, f.metal_payload.as_bytes());

        let mut all_portable_payload = Vec::new();
        let mut all_portable_rows: Vec<(String, usize)> = Vec::new();
        for (i, kind) in f.portable_kinds.iter().enumerate() {
            let name = format!("{:064x}.{kind}.entry", i + 1);
            let entry = envelope(&name, f.portable_payload.as_bytes());
            all_portable_rows.push((name, entry.len()));
            all_portable_payload.extend_from_slice(&entry);
        }
        all_portable_rows.push((ledger_name.clone(), ledger_entry.len()));
        all_portable_payload.extend_from_slice(&ledger_entry);
        all_portable_rows.push((blob_name.clone(), blob_entry.len()));
        all_portable_payload.extend_from_slice(&blob_entry);
        let all_portable_entries_json = serde_json::to_string(&all_portable_rows).unwrap();

        let expand = |template: &str| -> String {
            template
                .replace("{{CATALOGUE}}", &f.catalogue)
                .replace("{{CATALOGUE_ESCAPED}}", &f.catalogue_escaped)
                .replace("{{PORTABLE}}", &portable_name)
                .replace("{{PORTABLE_ESCAPED}}", &portable_escaped)
                .replace("{{PORTABLE_LEN}}", &portable_entry.len().to_string())
                .replace("{{LEDGER}}", &ledger_name)
                .replace("{{LEDGER_ESCAPED}}", &ledger_escaped)
                .replace("{{LEDGER_LEN}}", &ledger_entry.len().to_string())
                .replace("{{LEDGER_EMPTY_LEN}}", &ledger_empty_entry.len().to_string())
                .replace("{{BLOB}}", &blob_name)
                .replace("{{BLOB_ESCAPED}}", &blob_escaped)
                .replace("{{BLOB_LEN}}", &blob_entry.len().to_string())
                .replace("{{METAL}}", &metal_name)
                .replace("{{METAL_LEN}}", &metal_entry.len().to_string())
                .replace("{{ALL_PORTABLE_ENTRIES}}", &all_portable_entries_json)
        };

        let temp = tempfile::tempdir().unwrap();
        for case in &corpus.cases {
            let payload: Vec<u8> = match case.payload.as_str() {
                "standard" => [&portable_entry[..], &ledger_entry[..], &blob_entry[..]].concat(),
                "native_only" => [&ledger_entry[..], &blob_entry[..]].concat(),
                "zero_key_ledger" => [&ledger_empty_entry[..], &blob_entry[..]].concat(),
                "duplicate_portable" => [
                    &portable_entry[..],
                    &portable_entry[..],
                    &ledger_entry[..],
                    &blob_entry[..],
                ]
                .concat(),
                "metal_prefix" => [
                    &metal_entry[..],
                    &portable_entry[..],
                    &ledger_entry[..],
                    &blob_entry[..],
                ]
                .concat(),
                "all_portable_kinds" => all_portable_payload.clone(),
                "empty" => Vec::new(),
                other => panic!("unknown fixture payload {other:?} in case {}", case.id),
            };
            let manifest_bytes: Vec<u8> = if let Some(hex) = &case.manifest_hex {
                decode_hex(hex)
            } else if let Some(depth) = case.deep_nesting {
                format!("{{\"entries\":{}0{}}}", "[".repeat(depth), "]".repeat(depth)).into_bytes()
            } else {
                let expanded = expand(case.manifest.as_deref().unwrap());
                if case.utf16.unwrap_or(false) {
                    let mut out = vec![0xff, 0xfe];
                    for unit in expanded.encode_utf16() {
                        out.extend_from_slice(&unit.to_le_bytes());
                    }
                    out
                } else {
                    let mut out = case.prefix_hex.as_deref().map(decode_hex).unwrap_or_default();
                    out.extend_from_slice(expanded.as_bytes());
                    out
                }
            };
            let seed = wrap_seed(&manifest_bytes, &payload);
            let seed_name = case.seed_name.as_deref().unwrap_or(&default_seed_name);
            let require_keys = case.require_keys.unwrap_or(false);
            let validated = validate_seed_bytes(&seed, seed_name, require_keys);
            assert_eq!(
                validated.is_ok(),
                case.valid,
                "case {} (require_keys={require_keys}) expected valid={}, got {:?}",
                case.id,
                case.valid,
                validated.err()
            );
            if !require_keys && seed_target_names(seed_name).is_ok() {
                let file_path = temp.path().join(format!("{}.vorkseed", case.id));
                fs::write(&file_path, &seed).unwrap();
                let opened = Seed::open(
                    &fs::File::open(&file_path).unwrap(),
                    Path::new(&blob_name),
                    Path::new(&ledger_name),
                    None,
                );
                assert_eq!(
                    opened.is_some(),
                    case.valid,
                    "Seed::open disagreed on case {}",
                    case.id
                );
            }
        }

        // Verify JSON-escaped portable_catalogue decodes to PORTABLE_CATALOGUE and matches at runtime.
        let escaped_current = PORTABLE_CATALOGUE.replace('/', "\\/");
        let header = format!(
            "{{\"version\":3,\"portable_catalogue\":\"{escaped_current}\",\"entries\":[[\"{portable_escaped}\",{}],[\"{ledger_escaped}\",{}],[\"{blob_escaped}\",{}]]}}",
            portable_entry.len(),
            ledger_entry.len(),
            blob_entry.len(),
        );
        let seed = wrap_seed(
            header.as_bytes(),
            &[&portable_entry[..], &ledger_entry[..], &blob_entry[..]].concat(),
        );
        let parsed = validate_seed_bytes(&seed, &default_seed_name, true).unwrap();
        assert!(parsed.portable_matches);
        assert_eq!(parsed.blob_digest, blob_entry[..32]);
        assert_eq!(parsed.body_digest, seed[..32]);
    }
}
