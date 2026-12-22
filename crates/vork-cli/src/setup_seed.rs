use std::io::Write as _;
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use vork_render::sha256::Sha256;
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Read},
    path::Path,
    time::{Duration, Instant},
};
use vork_render::disk_cache::{
    configured_budget, disk_cache_enabled, downloaded_seed_files, has_complete_seed_pair,
    publish_downloaded_seed_pair,
};

pub struct SeedAsset {
    pub name: String,
    pub sha256: String,
}

#[cfg(target_os = "linux")]
use std::{os::unix::fs::MetadataExt, path::PathBuf};

/// Reuse admission for the same install, GPU selection, and set of seed files.
/// Managed seed downloads and native donor pairs are installed atomically.
/// Track those inputs so an unrelated cache publication leaves admission valid.
#[cfg(target_os = "linux")]
pub(crate) struct ProbeMemo {
    path: PathBuf,
    binary: PathBuf,
    root: PathBuf,
}

#[cfg(target_os = "linux")]
impl ProbeMemo {
    pub(crate) fn new(binary: &Path, gpu: Option<vork_render::GpuSelection>,
        memory: Option<std::num::NonZeroU32>) -> Option<Self>
    {
        if !disk_cache_enabled() { return None; }
        let root = vork_render::disk_cache::cache_root();
        let dir = root.join("pipeline-seed-probes");
        fs::create_dir_all(&dir).ok()?;
        let mut hash = Sha256::new();
        hash.update(binary.as_os_str().as_encoded_bytes());
        hash.update(format!("{gpu:?}/{memory:?}").as_bytes());
        let path = dir.join(format!("{:x}", hash.finalize()));
        Some(Self { path, binary: binary.into(), root })
    }

    fn stamp(&self) -> Option<[u8; 32]> {
        let mut hash = Sha256::new();
        for identity in ["/proc/sys/kernel/random/boot_id", "/proc/driver/nvidia/version"] {
            hash.update(&fs::read(identity).ok()?);
        }
        for name in ["VORK_GPU", "NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "DRI_PRIME",
            "DISPLAY", "WAYLAND_DISPLAY", "WGPU_BACKEND", "LD_LIBRARY_PATH", "LD_PRELOAD",
            "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES",
            "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
            "VK_INSTANCE_LAYERS", "VK_LAYER_PATH", "VK_ADD_LAYER_PATH",
            "VK_LOADER_LAYERS_ENABLE", "VK_LOADER_LAYERS_DISABLE", "VK_LOADER_LAYERS_ALLOW",
        ] {
            if let Some(value) = std::env::var_os(name) {
                hash.update(name.as_bytes());
                hash.update(b"=");
                hash.update(value.as_encoded_bytes());
                hash.update(b"\0");
            }
        }
        hash.update([u8::from(vork_render::disk_cache::explicit_cloud_seed_url())]);
        self.stamp_files(&mut hash)?;
        Some(hash.finalize().into())
    }

    fn stamp_files(&self, hash: &mut Sha256) -> Option<()> {
        let shaders = self.binary.parent()?.join("shaders");
        let mut stamp_file = |path: &Path, include_activity: bool| -> Option<()> {
            hash.update(path.as_os_str().as_encoded_bytes());
            hash.update(b"\0");
            match fs::metadata(path) {
                Ok(meta) => {
                    for n in [meta.dev(), meta.ino()] {
                        hash.update(n.to_le_bytes());
                    }
                    if include_activity {
                        for n in [meta.size(), meta.ctime() as u64, meta.ctime_nsec() as u64] {
                            hash.update(n.to_le_bytes());
                        }
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => { hash.update(b"missing"); }
                Err(_) => return None,
            }
            Some(())
        };
        for path in [&self.binary, &shaders.join("pipeline-seeds"),
            &self.root.join("pipeline-seeds"), Path::new("/proc/driver/nvidia/gpus"),
            Path::new("/dev/nvidiactl"), Path::new("/dev/dri"), Path::new("/etc/vulkan/icd.d"),
            Path::new("/usr/share/vulkan/icd.d"),
        ] {
            stamp_file(path, true)?;
        }
        let installed = fs::read_dir(shaders.join("pipeline-seeds"));
        if let Ok(entries) = installed {
            let mut seeds = Vec::new();
            for entry in entries {
                let path = entry.ok()?.path();
                if path.extension().is_some_and(|ext| ext == "vorkseed") {
                    seeds.push(path);
                }
            }
            seeds.sort_unstable();
            for seed in seeds {
                // metadata follows the links used by shared render generations.
                stamp_file(&seed, true)?;
            }
        } else if installed.is_err_and(|error| error.kind() != io::ErrorKind::NotFound) {
            return None;
        }

        // Local donor records survive the package seed. Watch their exact
        // entries and native pairs. Ordinary portable and segment writes
        // do not change admission, and reading an entry touches its time.
        stamp_file(&self.root, false)?;
        let mut donors = Vec::new();
        for entry in fs::read_dir(&self.root).ok()? {
            let name = entry.ok()?.file_name();
            if name.to_str().is_some_and(|name| name.ends_with(".pipeline-v3.donor.entry")) {
                donors.push(name);
            }
        }
        donors.sort_unstable();
        for name in donors {
            let name = name.to_str()?;
            let prefix = name.strip_suffix(".pipeline-v3.donor.entry")?;
            stamp_file(&self.root.join(name), false)?;
            stamp_file(&self.root.join(format!("{prefix}.pipeline-v3.entry")), false)?;
            stamp_file(&self.root.join(format!("{prefix}.pipeline-keys-v3.entry")), false)?;
        }

        for variable in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"] {
            if let Some(paths) = std::env::var_os(variable) {
                for path in std::env::split_paths(&paths) {
                    stamp_file(&path, true)?;
                }
            }
        }
        Some(())
    }

    /// An unsuccessful probe operation is transient. Only driver admission
    /// and a definite absence are reusable. Serialize the first probe so
    /// simultaneous renders share one decision.
    pub(crate) fn admit(&self, mut run: impl FnMut() -> Option<bool>) -> Option<bool> {
        let read = |stamp: [u8; 32]| {
            let data = fs::read(&self.path).ok()?;
            let (key, decision) = data.split_first_chunk::<32>()?;
            if key != &stamp { return None; }
            match decision {
                [0] => Some(false),
                [1] => Some(true),
                _ => None,
            }
        };
        if let Some(admitted) = self.stamp().and_then(read) {
            return Some(admitted);
        }
        let lock = fs::OpenOptions::new().create(true).truncate(false).write(true)
            .open(self.path.with_extension("lock")).ok();
        let Some(lock) = lock.filter(|lock| lock.lock().is_ok()) else { return run(); };
        let stamp = self.stamp();
        if let Some(admitted) = stamp.and_then(read) { return Some(admitted); }
        let admitted = run()?;
        if let Some(stamp) = stamp && self.stamp() == Some(stamp) {
            let _ = super::setup_component::write_file_atomically(&self.path, |file| {
                file.write_all(&stamp)?;
                file.write_all(&[u8::from(admitted)])?;
                Ok(())
            });
        }
        drop(lock);
        Some(admitted)
    }
}

const CACHE_KIND: &str = if cfg!(target_os = "macos") { "Metal" } else { "NVIDIA" };

const SEED_DOWNLOAD_LIMIT: u64 =
    match u64::from_str_radix(include_str!("../seed-download-limit").trim_ascii_end(), 10) {
        Ok(limit) => limit,
        Err(_) => panic!("invalid seed download size limit"),
    };

fn visit_archive(
    bytes: &[u8],
    key: &str,
    mut visit: impl FnMut(&Path, &mut dyn Read, u64) -> io::Result<()>,
) -> io::Result<()> {
    let mut expected = BTreeSet::from(downloaded_seed_files(Path::new(""), key));
    for entry in tar::Archive::new(GzDecoder::new(bytes)).entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        if !entry.header().entry_type().is_file() || !expected.remove(&path) {
            return Err(io::Error::other("invalid cache archive member"));
        }
        let size = entry.size();
        visit(&path, &mut entry, size)?;
    }
    let general_only = cfg!(target_os = "macos")
        && expected == BTreeSet::from([downloaded_seed_files(Path::new(""), key)[1].clone()]);
    if !expected.is_empty() && !general_only {
        return Err(io::Error::other("incomplete cache archive"));
    }
    Ok(())
}

const OVER_BUDGET: &str = "seed pair exceeds the available disk cache budget";

/// One advisory record per destination. A replacement manifest must supply
/// the same digest before its previously verified expanded size can be used.
fn record_size(dir: &Path, digest: &str, expanded: u64) -> Result<()> {
    let path = dir.with_extension("size");
    let parent = path.parent().context("missing seed directory")?;
    fs::create_dir_all(parent)?;
    super::setup_component::write_file_atomically(&path, |file| {
        write!(file, "{digest} {expanded}")?;
        Ok(())
    })
}

fn install(bytes: &[u8], digest: &str, key: &str, dir: &Path, expanded: Option<u64>) -> Result<bool> {
    ensure!(
        format!("{:x}", Sha256::digest(bytes)) == digest,
        "cache SHA-256 mismatch"
    );
    let measured_locally = expanded.is_none();
    let expanded = match expanded {
        Some(size) => size,
        None => {
            let mut total = 0u64;
            visit_archive(bytes, key, |_, _, size| {
                total = total.checked_add(size).ok_or_else(|| io::Error::other("cache archive size overflow"))?;
                Ok(())
            })?;
            total
        }
    };
    let mut installed = false;
    let published = publish_downloaded_seed_pair(dir, key, expanded, |stage| {
        let mut remaining = expanded;
        visit_archive(bytes, key, |path, entry, size| {
            remaining = remaining.checked_sub(size).ok_or_else(|| io::Error::other("native cache expanded size mismatch"))?;
            let mut file = fs::File::create_new(stage.join(path))?;
            if io::copy(entry, &mut file)? != size {
                return Err(io::Error::other("truncated cache archive member"));
            }
            Ok(())
        })?;
        if remaining != 0 { return Err(io::Error::other("native cache expanded size mismatch")); }
        if cfg!(target_os = "macos") && !downloaded_seed_files(stage, key)[1].is_file() {
            fs::File::create_new(stage.join("general-only"))?;
        }
        installed = true;
        Ok(())
    })?;
    if !published && measured_locally && expanded > configured_budget() {
        let _ = record_size(dir, digest, expanded);
    }
    ensure!(published, "{OVER_BUDGET}");
    Ok(installed)
}

#[derive(serde::Deserialize)]
struct ArchiveSize {
    size: u64,
    expanded_size: Option<u64>,
}

fn fetch(key: &str, dir: &Path) -> Result<Option<SeedAsset>> {
    let Some(root) = vork_render::disk_cache::cloud_seed_base() else {
        return Ok(None);
    };
    let build = vork_render::disk_cache::cloud_seed_build().context("identify installed binary")?;
    fetch_cloud(&root, build, key, dir)
}

// Approximate the cost of compiling locally on M4 and L4 respectively.
// Share this ceiling across discovery and transfer, even through redirects.
// A silent peer should give up much sooner than a slow, productive one.
const DOWNLOAD_BUDGET: Duration = Duration::from_secs(if cfg!(target_os = "macos") { 55 } else { 150 });
const IDLE_TIMEOUT: Duration = Duration::from_secs(12);

#[cfg(target_os = "linux")]
pub(crate) const PROBE_BUDGET: Duration = DOWNLOAD_BUDGET.saturating_add(Duration::from_secs(60));

fn asset_agent(remaining: Duration, idle: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_resolve(Some(idle))
        .timeout_connect(Some(idle))
        .timeout_per_read(Some(idle))
        .timeout_global(Some(remaining))
        .build()
        .into()
}

fn fetch_cloud(root: &str, build: &str, key: &str, dir: &Path) -> Result<Option<SeedAsset>> {
    if !disk_cache_enabled() || has_complete_seed_pair(dir, key) {
        return Ok(None);
    }
    // This manifest authenticates native driver input. Only a local staging
    // server may use plaintext, and it cannot redirect the manifest request.
    let origin = url::Url::parse(root).context("invalid native cache URL")?;
    let https = origin.scheme() == "https";
    let loopback = match origin.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        Some(url::Host::Domain("localhost")) => true,
        _ => false,
    };
    ensure!(https || origin.scheme() == "file" || (origin.scheme() == "http" && loopback),
        "native cache manifests require HTTPS or local staging");
    let version = env!("CARGO_PKG_VERSION");
    let platform = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let identity = format!("{version}/{platform}/{arch}/{build}/{key}");
    let start = Instant::now();
    let deadline = start + IDLE_TIMEOUT;
    let download = |name: &str| {
        let remaining = deadline.checked_duration_since(std::time::Instant::now())
            .context("native cache manifest timeout")?;
        let agent = ureq::Agent::config_builder()
            .https_only(https)
            .max_redirects(if https { 3 } else { 0 })
            .timeout_global(Some(remaining)).build().into();
        super::setup_component::download(&agent, root, name, 1 << 20)
    };
    let missing = |e: &anyhow::Error| e.downcast_ref::<io::Error>()
        .is_some_and(|cause| cause.kind() == io::ErrorKind::NotFound);
    // GitHub can rename one asset atomically. During a manifest replacement the
    // complete successor is readable under its staging name until the rename.
    let bytes = match download("native-cache-manifest.json") {
        Err(e) if missing(&e) => match download("native-cache-updating.json") {
            Err(second) if missing(&second) => download("native-cache-manifest.json")?,
            other => other?,
        },
        other => other?,
    };
    #[derive(serde::Deserialize)]
    struct Manifest {
        version: u32,
        seeds: std::collections::BTreeMap<String, ReleaseAsset>,
    }
    #[derive(serde::Deserialize)]
    struct ReleaseAsset {
        name: String,
        sha256: String,
        #[serde(flatten)]
        archive: ArchiveSize,
    }
    let mut manifest: Manifest = serde_json::from_slice(&bytes)?;
    ensure!(manifest.version == 1, "unsupported native cache manifest");
    let row = manifest.seeds.remove(&identity).context("no matching build, GPU and driver")?;
    ensure!(row.sha256.len() == 64 && row.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid native cache digest");
    ensure!(row.name == format!("vork-native-{}.tar.gz", row.sha256), "invalid native asset name");
    ensure!(row.archive.size > 0 && row.archive.size <= SEED_DOWNLOAD_LIMIT, "invalid native cache size");
    let asset = SeedAsset { name: row.name, sha256: row.sha256 };
    Ok(fetch_asset(&asset, key, dir, root, row.archive, start + DOWNLOAD_BUDGET)?.then_some(asset))
}

fn fetch_asset(asset: &SeedAsset, key: &str, dir: &Path, base: &str, archive: ArchiveSize, deadline: Instant) -> Result<bool> {
    // Queue only callers sharing this destination. Publication can replace the
    // entire seed directory, so keep the transfer lock beside it.
    let _lock = super::setup_component::lock_install(dir)?;
    if has_complete_seed_pair(dir, key) {
        return Ok(false);
    }
    if archive.expanded_size.is_some_and(|size| size > configured_budget()) {
        anyhow::bail!("{OVER_BUDGET}");
    }
    if let Ok(record) = fs::read_to_string(dir.with_extension("size"))
        && let Some((digest, expanded)) = record.split_once(' ')
        && digest == asset.sha256
        && expanded.parse::<u64>().is_ok_and(|bytes| bytes > configured_budget())
    {
        anyhow::bail!("{OVER_BUDGET}");
    }
    let remaining = deadline.checked_duration_since(Instant::now())
        .context("native cache download timed out before transfer")?;
    let agent = asset_agent(remaining, IDLE_TIMEOUT);
    let bytes = super::setup_component::download(&agent, base, &asset.name, archive.size)
        .map_err(|error| anyhow::anyhow!("release download failed: {error:#}"))?;
    ensure!(bytes.len() as u64 == archive.size, "native cache size mismatch");
    // A concurrent setup can publish its own pair while this download is
    // running. Its donor cannot establish provenance for these archive bytes.
    let installed = install(&bytes, &asset.sha256, key, dir, archive.expanded_size)?;
    if installed {
        let _ = writeln!(std::io::stderr(), "Verified {} pipeline cache {}", CACHE_KIND, asset.name);
    }
    Ok(installed)
}

pub fn prepare(key: &str, dir: &Path) -> Option<SeedAsset> {
    match fetch(key, dir) {
        Ok(asset) => asset,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "{CACHE_KIND} pipeline cache: {error}; compiling locally.");
            None
        }
    }
}

#[cfg(target_os = "linux")]
pub fn admission_record(
    asset: Option<SeedAsset>,
    admission: vork_render::PipelineSeedAdmission,
) -> Option<serde_json::Value> {
    // Qualification concerns the general pipeline used by setup. A queued
    // donor or an older local cache is insufficient evidence for that asset.
    let asset = asset.filter(|_| admission == vork_render::PipelineSeedAdmission::GeneralDonor)?;
    Some(serde_json::json!({"nvidia_seed_asset": asset.name, "sha256": asset.sha256}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const KEY: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    #[cfg(target_os = "linux")]
    #[test]
    fn seed_stamp_tracks_file_edits_and_symlink_target_replacements() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("cache");
        fs::create_dir(&root)?;
        let binary = temp.path().join("vork");
        fs::write(&binary, b"binary")?;
        let seeds = temp.path().join("shaders/pipeline-seeds");
        fs::create_dir_all(&seeds)?;
        let direct = seeds.join("direct.vorkseed");
        fs::write(&direct, b"seed")?;
        let target = temp.path().join("installed.vorkseed");
        fs::write(&target, b"seed")?;
        std::os::unix::fs::symlink(&target, seeds.join("linked.vorkseed"))?;
        let memo = ProbeMemo { path: root.join("memo"), binary, root };
        let stamp = || {
            let mut hash = Sha256::new();
            memo.stamp_files(&mut hash).expect("seed inputs available");
            hash.finalize()
        };
        let dir_modified = fs::metadata(&seeds)?.modified()?;
        let initial = stamp();
        fs::write(&direct, b"new seed")?;
        let edited = stamp();
        assert_ne!(initial, edited);
        let replacement = temp.path().join("replacement");
        fs::write(&replacement, b"next")?;
        fs::rename(replacement, &target)?;
        assert_ne!(edited, stamp());
        assert_eq!(fs::metadata(&seeds)?.modified()?, dir_modified);
        Ok(())
    }

    fn snapshot() -> Vec<u8> {
        let header = br#"{"version":3,"portable_catalogue":null,"entries":[["ledger",2],["blob",2]]}"#;
        let mut bytes = vec![0; 32];
        bytes.extend((header.len() as u32).to_le_bytes());
        bytes.extend(header);
        bytes.extend(b"seed");
        bytes
    }

    const BUILD: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn release(root: &Path, build: &str) -> (SeedAsset, ArchiveSize, String, [String; 2], PathBuf) {
        use flate2::{Compression, write::GzEncoder};

        let files = [
            format!("{KEY}.pipeline-v3.vorkseed"),
            format!("{KEY}.queued-path.pipeline-v3.vorkseed"),
        ];
        let mut tar = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
        for file in &files {
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            header.set_size(snapshot().len() as u64);
            header.set_cksum();
            tar.append_data(&mut header, file, snapshot().as_slice()).unwrap();
        }
        let bytes = tar.into_inner().unwrap().finish().unwrap();
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        let name = format!("vork-native-{sha256}.tar.gz");
        fs::write(root.join(&name), &bytes).unwrap();
        let size = bytes.len() as u64;
        let identity = format!("{}/{}/{}/{build}/{KEY}", env!("CARGO_PKG_VERSION"),
            std::env::consts::OS, std::env::consts::ARCH);
        fs::write(root.join("native-cache-manifest.json"), serde_json::to_vec(&serde_json::json!({
            "version": 1, "seeds": {identity: {"name": name, "sha256": sha256, "size": size}}
        })).unwrap()).unwrap();
        let base = url::Url::from_directory_path(root).unwrap().to_string();
        let dir = root.join("cache/pipeline-seeds").join(format!("{KEY}-{build}"));
        let asset = SeedAsset { name, sha256 };
        let archive = ArchiveSize { size, expanded_size: None };
        (asset, archive, base, files, dir)
    }

    #[test]
    fn extraction_must_match_the_manifest_disk_reservation() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (asset, _, _, files, dir) = release(tmp.path(), BUILD);
        let bytes = fs::read(tmp.path().join(asset.name))?;
        let size = (files.len() * snapshot().len()) as u64;
        for wrong in [size - 1, size + 1] {
            assert!(install(&bytes, &asset.sha256, KEY, &dir, Some(wrong)).is_err());
            assert!(!dir.exists());
        }
        assert!(install(&bytes, &asset.sha256, KEY, &dir, Some(size))?);
        for file in files { assert_eq!(fs::read(dir.join(file))?, snapshot()); }
        Ok(())
    }

    #[test]
    fn cloud_manifest_is_build_and_device_specific_and_binds_archive() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (asset, archive, base, files, dir) = release(tmp.path(), BUILD);
        let archive_path = tmp.path().join(&asset.name);
        let valid_bytes = fs::read(&archive_path)?;
        assert!(fetch_cloud("http://example.invalid", BUILD, KEY, &dir)
            .is_err_and(|error| error.to_string().contains("require HTTPS")));
        // Reject corrupted archive payload against manifest digest.
        fs::write(&archive_path, vec![0; archive.size as usize])?;
        assert!(fetch_cloud(&base, BUILD, KEY, &dir).is_err());
        fs::write(&archive_path, &valid_bytes)?;
        // Reject mismatched build or device key.
        assert!(fetch_cloud(&base, &"a".repeat(64), KEY, &dir).is_err());
        assert!(fetch_cloud(&base, BUILD, &"c".repeat(64), &dir).is_err());
        assert!(!dir.exists());
        // Reject invalid manifest version or schema.
        let manifest_path = tmp.path().join("native-cache-manifest.json");
        let valid_manifest = fs::read(&manifest_path)?;
        fs::write(&manifest_path, b"{}")?;
        assert!(fetch_cloud(&base, BUILD, KEY, &dir).is_err());
        fs::write(&manifest_path, serde_json::to_vec(&serde_json::json!({"version": 2, "seeds": {}}))?)?;
        assert!(fetch_cloud(&base, BUILD, KEY, &dir).is_err());
        fs::write(&manifest_path, &valid_manifest)?;
        // Accept atomic staging name during manifest replacement.
        fs::rename(&manifest_path, tmp.path().join("native-cache-updating.json"))?;
        assert!(fetch_cloud(&base, BUILD, KEY, &dir)?.is_some());
        for file in files { assert_eq!(fs::read(dir.join(file))?, snapshot()); }
        Ok(())
    }

    #[test]
    fn fetch_routes_only_through_native_cache_url_and_stays_offline_when_empty() -> Result<()> {
        const WORKER: &str = "VORK_TEST_FETCH_ROUTING";
        const NAME: &str = "setup_seed::tests::fetch_routes_only_through_native_cache_url_and_stays_offline_when_empty";
        if std::env::var_os(WORKER).is_none() {
            let tmp = tempfile::tempdir()?;
            let build = vork_render::disk_cache::cloud_seed_build().unwrap();
            let mirror_dir = tmp.path().join("mirror");
            fs::create_dir_all(&mirror_dir)?;
            let (_, _, base, _, _) = release(&mirror_dir, build);
            // Listener for VORK_DOWNLOAD_BASE / blocked mirror: must never receive a connection.
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            listener.set_nonblocking(true)?;
            let dead_url = format!("http://{}", listener.local_addr()?);
            let cache = tmp.path().join("cache");
            let dir = cache.join("pipeline-seeds").join(format!("{KEY}-{build}"));
            let run = |step: &str, native_url: &str| -> Result<()> {
                let status = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", NAME])
                    .env(WORKER, step)
                    .env("VORK_TEST_SEED_DIR", &dir)
                    .env("VORK_CACHE_DIR", &cache)
                    .env("VORK_NATIVE_CACHE_URL", native_url)
                    .env("VORK_DOWNLOAD_BASE", &dead_url)
                    .env("NO_PROXY", "127.0.0.1")
                    .status()?;
                ensure!(status.success(), "step {step} failed");
                Ok(())
            };
            // 1. Offline before any download: returns None, creates nothing, ignores VORK_DOWNLOAD_BASE.
            run("offline_empty", "")?;
            assert!(!dir.exists());
            // 2. Online exact-build fetch via VORK_NATIVE_CACHE_URL succeeds.
            run("online_fetch", &base)?;
            assert!(has_complete_seed_pair(&dir, KEY));
            // 3. Offline after fetch: returns None without touching network, downloaded pair remains complete.
            run("offline_after_fetch", "")?;
            assert!(has_complete_seed_pair(&dir, KEY));
            // 4. Online when already complete: returns None without contacting the mirror.
            run("online_already_complete", &dead_url)?;
            assert!(matches!(listener.accept(), Err(e) if e.kind() == io::ErrorKind::WouldBlock),
                "offline or already-complete fetch contacted a mirror");
            return Ok(());
        }
        let dir = PathBuf::from(std::env::var_os("VORK_TEST_SEED_DIR").unwrap());
        match std::env::var(WORKER)?.as_str() {
            "offline_empty" | "offline_after_fetch" | "online_already_complete" => {
                assert!(fetch(KEY, &dir)?.is_none());
            }
            "online_fetch" => {
                assert!(fetch(KEY, &dir)?.is_some());
            }
            other => panic!("unexpected step {other}"),
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_the_download_admitted_as_general_donor_has_provenance() {
        use vork_render::PipelineSeedAdmission::*;
        let asset = || Some(SeedAsset { name: "seed.tar.gz".into(), sha256: "a".repeat(64) });
        assert!(admission_record(None, GeneralDonor).is_none());
        assert!(admission_record(asset(), LocalCoveringDonor).is_none());
        assert!(admission_record(asset(), QueuedPathDonor).is_none());
        assert_eq!(admission_record(asset(), GeneralDonor).unwrap(),
                   serde_json::json!({"nvidia_seed_asset": "seed.tar.gz", "sha256": "a".repeat(64)}));
    }

    #[test]
    fn oversized_seed_is_skipped_until_the_digest_or_budget_changes() -> Result<()> {
        const ROOT: &str = "VORK_TEST_OVERSIZED_SEED_ROOT";
        if let Some(root) = std::env::var_os(ROOT) {
            let root = PathBuf::from(root);
            let name = std::env::var("VORK_TEST_SEED_NAME")?;
            let sha256 = std::env::var("VORK_TEST_SEED_SHA")?;
            let size = std::env::var("VORK_TEST_SEED_SIZE")?.parse::<u64>()?;
            let base = url::Url::from_directory_path(&root).unwrap().to_string();
            let dir = root.join("cache/pipeline-seeds").join(KEY);
            let mut asset = SeedAsset { name, sha256 };
            let step = std::env::var("VORK_TEST_SEED_STEP")?;
            if step == "changed" {
                asset.sha256 = "b".repeat(64);
            }
            let result = fetch_asset(&asset, KEY, &dir, &base, ArchiveSize { size, expanded_size: None }, Instant::now() + DOWNLOAD_BUDGET);
            match step.as_str() {
                "learn" | "repeat" => assert_eq!(result.unwrap_err().to_string(), OVER_BUDGET),
                "changed" => assert!(result.unwrap_err().to_string().contains("download failed")),
                "raised" => assert!(result?),
                _ => unreachable!(),
            }
            return Ok(());
        }
        let tmp = tempfile::tempdir()?;
        let (asset, archive, _, _, _) = release(tmp.path(), BUILD);
        let archive_path = tmp.path().join(&asset.name);
        let hidden = archive_path.with_extension("hidden");
        let pair = 2 * snapshot().len();
        for (step, budget) in [("learn", pair - 1), ("repeat", pair - 1), ("changed", pair - 1), ("raised", pair)] {
            if step == "repeat" {
                fs::rename(&archive_path, &hidden)?;
            } else if step == "raised" {
                fs::rename(&hidden, &archive_path)?;
            }
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "setup_seed::tests::oversized_seed_is_skipped_until_the_digest_or_budget_changes"])
                .env(ROOT, tmp.path())
                .env("VORK_TEST_SEED_NAME", &asset.name)
                .env("VORK_TEST_SEED_SHA", &asset.sha256)
                .env("VORK_TEST_SEED_SIZE", archive.size.to_string())
                .env("VORK_TEST_SEED_STEP", step)
                .env("VORK_CACHE_BYTES", budget.to_string())
                .status()?;
            assert!(status.success(), "{step}");
        }
        Ok(())
    }

    #[test]
    fn seed_pair_respects_the_disk_cache_budget() {
        const WORKER: &str = "VORK_TEST_SEED_BUDGET";
        if std::env::var_os(WORKER).is_none() {
            for budget in [0, 2 * snapshot().len() + 4, 4 * snapshot().len() + 4] {
                assert!(
                    std::process::Command::new(std::env::current_exe().unwrap())
                        .args([
                            "--exact",
                            "setup_seed::tests::seed_pair_respects_the_disk_cache_budget"
                        ])
                        .env(WORKER, budget.to_string())
                        .env("VORK_CACHE_BYTES", budget.to_string())
                        .status()
                        .unwrap()
                        .success(),
                    "cache budget {budget}"
                );
            }
            return;
        }
        if std::env::var(WORKER).unwrap() == "trim" {
            vork_render::disk_cache::Store::host();
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let old = root.join("pipeline-seeds").join(KEY);
        let (_, _, base, files, dir) = release(tmp.path(), BUILD);
        if std::env::var(WORKER).unwrap() != "0" {
            fs::create_dir_all(&old).unwrap();
            for file in &files {
                fs::write(old.join(file), snapshot()).unwrap();
            }
        }
        fetch_cloud(&base, BUILD, KEY, &dir).unwrap();
        if std::env::var(WORKER).unwrap() == "0" {
            assert!(!root.exists());
        } else {
            assert!(files.iter().all(|file| dir.join(file).is_file()));
            let both_fit = std::env::var(WORKER).unwrap() == (4 * snapshot().len() + 4).to_string();
            assert_eq!(old.is_dir(), both_fit);
            let entry = root.join("payload.entry");
            for file in &files {
                fs::OpenOptions::new()
                    .write(true)
                    .open(dir.join(file))
                    .unwrap()
                    .set_times(fs::FileTimes::new().set_modified(std::time::SystemTime::UNIX_EPOCH))
                    .unwrap();
            }
            // Seed plus payload exceeds the budget. The payload alone fits.
            fs::write(&entry, vec![0; 2 * snapshot().len()]).unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "setup_seed::tests::seed_pair_respects_the_disk_cache_budget",
                ])
                .env(WORKER, "trim")
                .env("VORK_CACHE_DIR", &root)
                .status()
                .unwrap();
            assert!(output.success());
            assert!(!dir.exists());
            assert_eq!(old.is_dir(), both_fit);
            assert!(entry.is_file());
        }
    }

    #[test]
    fn setup_repairs_incomplete_seed_pairs() {
        let tmp = tempfile::tempdir().unwrap();
        let (_, _, base, files, dir) = release(tmp.path(), BUILD);
        fs::create_dir_all(&dir).unwrap();
        for missing in [None, Some(&files[0]), Some(&files[1])] {
            if let Some(file) = missing {
                fs::remove_file(dir.join(file)).unwrap();
            }
            fetch_cloud(&base, BUILD, KEY, &dir).unwrap();
            for file in &files {
                assert_eq!(fs::read(dir.join(file)).unwrap(), snapshot());
            }
        }
    }

    #[test]
    fn setup_restores_truncated_downloads() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let (_, _, base, files, dir) = release(tmp.path(), BUILD);
        fetch_cloud(&base, BUILD, KEY, &dir)?;
        for damaged in [&files[..], &files[..1], &files[1..]] {
            for len in [0, snapshot().len() - 1] {
                for file in damaged {
                    fs::OpenOptions::new().write(true).open(dir.join(file))?.set_len(len as u64)?;
                }
                assert!(fetch_cloud(&base, BUILD, KEY, &dir)?.is_some());
                for file in &files { assert_eq!(fs::read(dir.join(file))?, snapshot()); }
            }
        }
        Ok(())
    }

    #[test]
    fn unavailable_release_reports_the_cause_and_leaves_no_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("cache");
        let base = url::Url::from_directory_path(tmp.path()).unwrap();
        let asset = SeedAsset {
            name: "missing.tar.gz".into(),
            sha256: "0".repeat(64),
        };
        let error = fetch_asset(&asset, "key", &dir, base.as_str(), ArchiveSize { size: 1024, expanded_size: None }, Instant::now() + DOWNLOAD_BUDGET).unwrap_err();
        let diagnostic = error.to_string();
        assert!(diagnostic.contains(&asset.name), "{diagnostic}");
        let cause = fs::File::open(tmp.path().join(&asset.name)).unwrap_err();
        assert!(diagnostic.contains(&cause.to_string()), "{diagnostic}");
        assert!(!dir.exists());
    }

    #[test]
    fn download_allows_progress_but_bounds_silence_and_trickles() -> Result<()> {
        use std::{io::BufRead, net::TcpListener, thread};

        let ms = Duration::from_millis;
        for (total, idle, interval, succeeds) in [
            (3000, 300, 60, true), // body takes longer than one idle period
            (3000, 100, 300, false),
            (300, 1000, 60, false),
        ] {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            let base = format!("http://{}", listener.local_addr()?);
            let server = thread::spawn(move || -> io::Result<()> {
                let (mut socket, _) = listener.accept()?;
                for line in io::BufReader::new(&socket).lines() {
                    if line?.is_empty() { break; }
                }
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n")?;
                for _ in 0..10 {
                    thread::sleep(ms(interval));
                    if socket.write_all(b"x").is_err() { break; }
                }
                Ok(())
            });
            let agent = asset_agent(ms(total), ms(idle));
            let result = super::super::setup_component::download(&agent, &base, "archive", 10);
            server.join().unwrap()?;
            if succeeds {
                assert_eq!(result?, b"xxxxxxxxxx");
            } else {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("timeout") || error.contains("timed out"), "{error}");
            }
        }
        Ok(())
    }

    #[test]
    fn concurrent_fetches_share_one_archive_response() -> Result<()> {
        use std::{io::BufRead, net::TcpListener, sync::Barrier, thread};

        let tmp = tempfile::tempdir()?;
        let (asset, archive_size, _, _, dir) = release(tmp.path(), BUILD);
        let archive = fs::read(tmp.path().join(&asset.name))?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let base = format!("http://{}", listener.local_addr()?);
        let start = Barrier::new(2);
        thread::scope(|scope| -> Result<()> {
            let server = scope.spawn(move || -> io::Result<()> {
                let (mut socket, _) = listener.accept()?;
                drop(listener); // Any duplicate GET fails.
                for line in io::BufReader::new(&socket).lines() {
                    if line?.is_empty() { break; }
                }
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", archive.len())?;
                socket.write_all(&archive)
            });
            let fetch = || {
                start.wait();
                fetch_asset(&asset, KEY, &dir, &base, ArchiveSize { size: archive_size.size, expanded_size: None }, Instant::now() + DOWNLOAD_BUDGET)
            };
            let first = scope.spawn(fetch);
            let second = fetch();
            server.join().unwrap()?;
            assert_ne!(first.join().unwrap()?, second?);
            Ok(())
        })
    }

    #[test]
    fn an_existing_pair_skips_transfer_and_does_not_claim_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let (asset, archive_size, base, files, dir) = release(tmp.path(), BUILD);
        fs::remove_file(tmp.path().join(&asset.name)).unwrap();
        fs::create_dir_all(&dir).unwrap();
        let mut existing = snapshot();
        *existing.last_mut().unwrap() = b'x';
        for file in &files {
            fs::write(dir.join(file), &existing).unwrap();
        }
        assert!(!fetch_asset(&asset, KEY, &dir, &base, archive_size, Instant::now() + DOWNLOAD_BUDGET).unwrap());
        for file in files {
            assert_eq!(fs::read(dir.join(file)).unwrap(), existing);
        }
    }

    #[test]
    fn refuses_digest_before_installation() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("seed");
        let err = install(b"broken", &"0".repeat(64), "key", &dest, None).unwrap_err();
        assert!(err.to_string().contains("SHA-256"));
        assert!(!dest.exists());
    }
}
