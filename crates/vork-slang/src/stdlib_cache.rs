//! Content-addressed cache of precompiled `.slang-module` IR blobs for `vork`,
//! `std.*`, and `blender.*` modules used on the checked material fast path.
use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

const MAGIC: &[u8; 8] = b"VSLM\x02\x00\x00\x00";
const KEY_LEN: usize = blake3::OUT_LEN;
const DIGEST_LEN: usize = blake3::OUT_LEN;

/// Precompiled `.slang-module` blobs keyed by workspace-relative path
/// (e.g. `"vork.slang-module"`, `"std/color.slang-module"`, `"blender/nodes.slang-module"`).
pub(super) struct PrecompiledStdlib {
    pub blobs: BTreeMap<String, Vec<u8>>,
}

static CACHE_DIR: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
static MEM_CACHE: OnceLock<Mutex<HashMap<blake3::Hash, Arc<PrecompiledStdlib>>>> = OnceLock::new();
static BUILD_LOCKS: OnceLock<Mutex<HashMap<blake3::Hash, Arc<Mutex<()>>>>> = OnceLock::new();
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
thread_local! {
    static THREAD_DISK_CACHE_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static THREAD_STDLIB_COMPILES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn cache_dir_cell() -> &'static Mutex<Option<PathBuf>> {
    CACHE_DIR.get_or_init(|| {
        let initial = std::env::var_os("VORK_SLANG_STDLIB_CACHE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Mutex::new(initial)
    })
}

/// Configure the on-disk directory used to persist precompiled `.slang-module`
/// bundles across processes (typically `<disk_cache>/slang-stdlib-v1`).
pub fn set_stdlib_cache_dir(dir: impl Into<PathBuf>) {
    *cache_dir_cell().lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.into());
}

fn current_cache_dir() -> Option<PathBuf> {
    cache_dir_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn mem_cache() -> &'static Mutex<HashMap<blake3::Hash, Arc<PrecompiledStdlib>>> {
    MEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn build_lock(key: blake3::Hash) -> Arc<Mutex<()>> {
    let mut locks = BUILD_LOCKS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    locks
        .entry(key)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn include_in_surface_stdlib(name: &str, source: &str) -> bool {
    // Slang's serialized modules rewrite `__exported import` spellings by leaf name,
    // which can misbind wrappers like `blender/procedurals` -> `std/procedurals`.
    // Keep those tiny re-export shims as source while precompiling their targets.
    if source.contains("__exported") {
        return false;
    }
    if matches!(
        name,
        "vork_openpbr_constants" | "openpbr_core" | "vork_sampling" | "vork_procedurals" | "vork"
    ) {
        return true;
    }
    if name == "std/pnanovdb" {
        return false;
    }
    name.starts_with("std/") || name.starts_with("blender/")
}

fn ordered_stdlib_modules<'a>(
    vork_source: &'a str,
    constants: &'a str,
) -> Vec<(&'a str, &'a str)> {
    let all: BTreeMap<&str, &str> = program_modules(vork_source, constants)
        .filter(|&(name, src)| include_in_surface_stdlib(name, src))
        .collect();
    let mut ordered = Vec::with_capacity(all.len());
    let mut seen = BTreeSet::new();
    // Precompile foundational dependencies first so downstream modules reuse them
    // inside the single precompilation session.
    for first in [
        "vork_openpbr_constants",
        "openpbr_core",
        "std/openpbr_core",
        "vork_sampling",
        "vork_procedurals",
        "vork",
        "std/view",
        "std/color",
        "std/vector",
        "std/procedurals",
        "std/texture",
        "std/normal_filter",
        "std/grid",
        "std/hair_bsdf",
        "std/hair",
        "blender/nodes",
        "blender/texture_coordinate",
        "blender/color",
        "blender/procedurals",
        "blender/vector",
        "blender/volume",
    ] {
        if let Some(&src) = all.get(first) {
            ordered.push((first, src));
            seen.insert(first);
        }
    }
    for (name, src) in all {
        if seen.insert(name) {
            ordered.push((name, src));
        }
    }
    ordered
}

fn stdlib_key(version: &str, modules: &[(&str, &str)]) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vork-slang-stdlib-v1\0");
    hasher.update(version.as_bytes());
    hasher.update(b"\0");
    hasher.update(INITIALIZATION.as_bytes());
    hasher.update(b"\0wgsl\0");
    for &(name, src) in modules {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&(src.len() as u64).to_le_bytes());
        hasher.update(src.as_bytes());
    }
    hasher.finalize()
}

#[derive(Debug, PartialEq, Eq)]
enum DecodeError {
    Invalid,
    KeyMismatch {
        expected: blake3::Hash,
        found: blake3::Hash,
    },
}

fn encode_bundle(key: blake3::Hash, blobs: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for (name, bytes) in blobs {
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    buf
}

fn decode_bundle(
    data: &[u8],
    expected_key: blake3::Hash,
) -> std::result::Result<BTreeMap<String, Vec<u8>>, DecodeError> {
    if data.len() < MAGIC.len() + KEY_LEN + 4 + DIGEST_LEN || &data[..MAGIC.len()] != MAGIC {
        return Err(DecodeError::Invalid);
    }
    let payload_end = data.len() - DIGEST_LEN;
    let expected_digest = blake3::hash(&data[..payload_end]);
    if expected_digest.as_bytes() != &data[payload_end..] {
        return Err(DecodeError::Invalid);
    }
    let mut pos = MAGIC.len();
    let key_bytes: [u8; KEY_LEN] = data[pos..pos + KEY_LEN]
        .try_into()
        .map_err(|_| DecodeError::Invalid)?;
    let found = blake3::Hash::from_bytes(key_bytes);
    pos += KEY_LEN;
    if found != expected_key {
        return Err(DecodeError::KeyMismatch {
            expected: expected_key,
            found,
        });
    }
    let count = u32::from_le_bytes(
        data[pos..pos + 4]
            .try_into()
            .map_err(|_| DecodeError::Invalid)?,
    ) as usize;
    pos += 4;
    if count == 0 {
        return Err(DecodeError::Invalid);
    }
    let mut blobs = BTreeMap::new();
    for _ in 0..count {
        if pos.checked_add(4).is_none_or(|end| end > payload_end) {
            return Err(DecodeError::Invalid);
        }
        let nlen = u32::from_le_bytes(
            data[pos..pos + 4]
                .try_into()
                .map_err(|_| DecodeError::Invalid)?,
        ) as usize;
        pos += 4;
        if nlen == 0
            || pos
                .checked_add(nlen)
                .and_then(|end| end.checked_add(4))
                .is_none_or(|end| end > payload_end)
        {
            return Err(DecodeError::Invalid);
        }
        let name = std::str::from_utf8(&data[pos..pos + nlen])
            .map_err(|_| DecodeError::Invalid)?
            .to_owned();
        pos += nlen;
        let blen = u32::from_le_bytes(
            data[pos..pos + 4]
                .try_into()
                .map_err(|_| DecodeError::Invalid)?,
        ) as usize;
        pos += 4;
        if blen == 0 || pos.checked_add(blen).is_none_or(|end| end > payload_end) {
            return Err(DecodeError::Invalid);
        }
        blobs.insert(name, data[pos..pos + blen].to_vec());
        pos += blen;
    }
    if pos != payload_end || blobs.len() != count {
        return Err(DecodeError::Invalid);
    }
    Ok(blobs)
}

fn disk_path(dir: &Path, key: blake3::Hash) -> PathBuf {
    dir.join("slang-stdlib-v1").join(format!("{}.bin", key.to_hex()))
}

fn validate_disk_bundle(
    dir: &Path,
    key: blake3::Hash,
    expected: Option<&BTreeMap<String, Vec<u8>>>,
) -> Result<Arc<PrecompiledStdlib>> {
    let path = disk_path(dir, key);
    let data = fs::read(&path)
        .with_context(|| format!("read Slang stdlib bundle {}", path.display()))?;
    let blobs = match decode_bundle(&data, key) {
        Ok(blobs) => blobs,
        Err(DecodeError::KeyMismatch { expected, found }) => {
            bail!(
                "Slang stdlib bundle {} key mismatch (expected {}, found {})",
                path.display(),
                expected.to_hex(),
                found.to_hex()
            );
        }
        Err(DecodeError::Invalid) => {
            bail!("invalid or corrupt Slang stdlib bundle {}", path.display());
        }
    };
    ensure!(
        blobs.contains_key("vork.slang-module"),
        "Slang stdlib bundle {} is missing vork.slang-module",
        path.display()
    );
    if let Some(expected) = expected {
        ensure!(
            blobs.len() == expected.len() && blobs.keys().eq(expected.keys()),
            "Slang stdlib bundle {} module set mismatch (expected {} modules, got {})",
            path.display(),
            expected.len(),
            blobs.len()
        );
    }
    Ok(Arc::new(PrecompiledStdlib { blobs }))
}

fn read_disk_bundle(dir: &Path, key: blake3::Hash) -> Option<Arc<PrecompiledStdlib>> {
    validate_disk_bundle(dir, key, None).ok()
}

fn write_disk_bundle(
    dir: &Path,
    key: blake3::Hash,
    blobs: &BTreeMap<String, Vec<u8>>,
) -> Result<PathBuf> {
    let path = disk_path(dir, key);
    let parent = path
        .parent()
        .with_context(|| format!("invalid Slang stdlib cache path {}", path.display()))?;
    fs::create_dir_all(parent).with_context(|| {
        format!("create Slang stdlib cache directory {}", parent.display())
    })?;
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp-{}-{seq}", std::process::id()));
    let encoded = encode_bundle(key, blobs);
    if let Err(error) = fs::write(&tmp, &encoded) {
        let _ = fs::remove_file(&tmp);
        return Err(error).with_context(|| {
            format!("write temporary Slang stdlib bundle {}", tmp.display())
        });
    }
    publish_disk_bundle(&tmp, &path)?;
    Ok(path)
}

fn publish_disk_bundle(tmp: &Path, path: &Path) -> Result<()> {
    if let Err(error) = fs::rename(tmp, path) {
        let _ = fs::remove_file(tmp);
        return Err(error).with_context(|| {
            format!(
                "publish Slang stdlib bundle from {} to {}",
                tmp.display(),
                path.display()
            )
        });
    }
    Ok(())
}

fn compile_stdlib_bundle(
    compiler: &Compiler,
    ordered: &[(&str, &str)],
) -> Result<Arc<PrecompiledStdlib>> {
    #[cfg(test)]
    THREAD_STDLIB_COMPILES.with(|c| c.set(c.get() + 1));

    // Build all modules once in a virtual filesystem rooted at `/__vork_unit` so
    // embedded dependency paths inside the serialized `.slang-module` blobs match
    // CheckedImports' logicalRoot identically on every request and every machine.
    let virtual_root = PathBuf::from("/__vork_unit");
    let mut source_map = BTreeMap::new();
    for &(name, src) in ordered {
        source_map.insert(format!("{name}.slang"), src.as_bytes().to_vec());
    }
    let vfs = filesystem::VirtualFiles::new(source_map, None);
    let mod_names: Vec<&str> = ordered.iter().map(|&(name, _)| name).collect();
    let args = vec![
        INITIALIZATION.to_owned(),
        "-I".to_owned(),
        "/__vork_unit".to_owned(),
        "-target".to_owned(),
        "wgsl".to_owned(),
    ];
    let compiled = inproc::precompile_modules(
        &compiler.executable,
        &virtual_root,
        &args,
        &mod_names,
        vfs,
    )?;
    let mut blobs = BTreeMap::new();
    for (name, bytes) in compiled {
        ensure!(
            !bytes.is_empty(),
            "Slang stdlib precompile produced empty module {name}"
        );
        blobs.insert(format!("{name}.slang-module"), bytes);
    }
    ensure!(
        !blobs.is_empty(),
        "Slang stdlib precompile produced no .slang-module blobs"
    );
    ensure!(
        blobs.contains_key("vork.slang-module"),
        "Slang stdlib precompile omitted vork.slang-module"
    );
    Ok(Arc::new(PrecompiledStdlib { blobs }))
}

/// Look up an already-precompiled `.slang-module` bundle from process memory or
/// the configured disk cache (populated by `vork setup` via
/// [`Compiler::prewarm_surface_stdlib`]).
///
/// Never precompiles the full stdlib synchronously on a miss: cold renders and
/// stage-specific ABIs (such as 2D canvas paint) only parse the modules they
/// actually import and keep them warm in their per-thread `CheckedSlots`.
pub(super) fn get_cached(
    compiler: &Compiler,
    vork_source: &str,
    constants: &str,
) -> Option<Arc<PrecompiledStdlib>> {
    get_cached_in(compiler, vork_source, constants, None)
}

fn get_cached_in(
    compiler: &Compiler,
    vork_source: &str,
    constants: &str,
    cache_dir_override: Option<&Path>,
) -> Option<Arc<PrecompiledStdlib>> {
    if std::env::var_os("VORK_DISABLE_SLANG_STDLIB_CACHE").is_some() {
        return None;
    }
    let version = compiler.version().ok()?;
    let ordered = ordered_stdlib_modules(vork_source, constants);
    let key = stdlib_key(&version, &ordered);

    if let Some(hit) = mem_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(Arc::clone(hit));
    }

    let disk_dir = cache_dir_override
        .map(Path::to_path_buf)
        .or_else(current_cache_dir)?;
    let hit = read_disk_bundle(&disk_dir, key)?;
    #[cfg(test)]
    THREAD_DISK_CACHE_HITS.with(|c| c.set(c.get() + 1));
    mem_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, Arc::clone(&hit));
    Some(hit)
}

fn prewarm_bundle(
    compiler: &Compiler,
    label: &str,
    version: &str,
    vork_source: &str,
    constants: &str,
    cache_dir: &Path,
) -> Result<PathBuf> {
    ensure!(
        !cache_dir.as_os_str().is_empty(),
        "cannot prewarm {label} Slang stdlib bundle: cache directory path is empty"
    );
    let ordered = ordered_stdlib_modules(vork_source, constants);
    let key = stdlib_key(version, &ordered);
    let path = disk_path(cache_dir, key);

    let lock = build_lock(key);
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());

    // If the requested cache directory already has a valid bundle on disk,
    // keep process memory warm and avoid unnecessary rewrites.
    if let Ok(on_disk) = validate_disk_bundle(cache_dir, key, None) {
        mem_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_insert(on_disk);
        return Ok(path);
    }

    // Reuse a valid in-memory bundle (e.g. warmed earlier for a different
    // directory), or compile fresh if not yet cached in process memory.
    let mem_hit = mem_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned();
    let stdlib = match mem_hit {
        Some(hit) => hit,
        None => compile_stdlib_bundle(compiler, &ordered)
            .with_context(|| format!("precompile {label} Slang stdlib modules"))?,
    };

    let written = write_disk_bundle(cache_dir, key, &stdlib.blobs)
        .context(PersistenceFailure)
        .with_context(|| format!("persist {label} Slang stdlib bundle to {}", path.display()))?;
    let verified = validate_disk_bundle(cache_dir, key, Some(&stdlib.blobs))
        .context(PersistenceFailure)
        .with_context(|| format!("validate persisted {label} Slang stdlib bundle"))?;
    mem_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, verified);
    Ok(written)
}

impl Compiler {
    /// Precompile and persist the `.slang-module` stdlib bundles (`base`/`wrapper`
    /// and `effects`) for the given surface ABI into `cache_dir`. Called by `vork setup`.
    pub fn prewarm_surface_stdlib(&self, abi: &Abi, cache_dir: &Path) -> Result<()> {
        let version = self
            .version()
            .context("query Slang compiler version before stdlib prewarm")?;
        let constants = renderer_registry::generate(true);
        let base_vork = abi.module();
        let effects_vork = openpbr::with_layer_effects(&base_vork, &abi.closure);
        prewarm_bundle(self, "base", &version, &base_vork, &constants, cache_dir)?;
        prewarm_bundle(self, "effects", &version, &effects_vork, &constants, cache_dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Result<Self> {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "vork-stdlib-cache-{tag}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path)?;
            Ok(Self(path))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn competing_publishers_preserve_a_readable_bundle() -> Result<()> {
        let dir = TempDir::new("competing-publishers")?;
        let key = blake3::hash(b"shared key");
        let path = disk_path(dir.path(), key);
        fs::create_dir_all(path.parent().unwrap())?;
        let first = path.with_extension("tmp-first");
        let second = path.with_extension("tmp-second");
        let blobs = BTreeMap::from([("vork.slang-module".to_owned(), vec![1, 2, 3])]);
        let encoded = encode_bundle(key, &blobs);
        fs::write(&first, &encoded)?;
        fs::write(&second, &encoded)?;
        publish_disk_bundle(&first, &path)?;

        // Move the second staged file aside to force its replacement to fail.
        let held = second.with_extension("held");
        let _open_reader = fs::File::open(&path)?;
        fs::rename(&second, &held)?;
        assert!(publish_disk_bundle(&second, &path).is_err());
        assert_eq!(validate_disk_bundle(dir.path(), key, None)?.blobs, blobs);
        fs::rename(&held, &second)?;

        let started = std::sync::Barrier::new(2);
        // The reader opens the live name afresh for every lookup.
        std::thread::scope(|readers| -> Result<()> {
            let reader = readers.spawn(|| -> Result<()> {
                started.wait();
                for _ in 0..128 {
                    assert_eq!(validate_disk_bundle(dir.path(), key, None)?.blobs, blobs);
                }
                Ok(())
            });
            started.wait();
            publish_disk_bundle(&second, &path)?;
            reader.join().unwrap()
        })?;

        Ok(())
    }

    fn surface_abi() -> Abi {
        Abi::openpbr(0)
    }

    fn bundle_keys(compiler: &Compiler, abi: &Abi) -> Result<(blake3::Hash, blake3::Hash)> {
        let version = compiler.version()?;
        let constants = renderer_registry::generate(true);
        let base = abi.module();
        let effects = openpbr::with_layer_effects(&base, &abi.closure);
        Ok((
            stdlib_key(&version, &ordered_stdlib_modules(&base, &constants)),
            stdlib_key(&version, &ordered_stdlib_modules(&effects, &constants)),
        ))
    }

    #[test]
    fn prewarm_persists_to_fresh_directory_on_memory_hit_and_repairs_corrupt_bundle() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let (base_key, effects_key) = bundle_keys(&compiler, &abi)?;
        assert_ne!(base_key, effects_key);

        let dir_a = TempDir::new("a")?;
        let dir_b = TempDir::new("b")?;

        compiler.prewarm_surface_stdlib(&abi, dir_a.path())?;
        let a_base = validate_disk_bundle(dir_a.path(), base_key, None)?;
        let a_effects = validate_disk_bundle(dir_a.path(), effects_key, None)?;

        // Process memory now holds both keys from dir_a. Prewarming fresh dir_b
        // in the same process must still persist and validate both bundles in dir_b.
        let compiles_before = THREAD_STDLIB_COMPILES.with(std::cell::Cell::get);
        compiler.prewarm_surface_stdlib(&abi, dir_b.path())?;
        let compiles_after = THREAD_STDLIB_COMPILES.with(std::cell::Cell::get);
        assert_eq!(
            compiles_before, compiles_after,
            "same-process prewarm into dir_b should reuse memory instead of recompiling"
        );
        let b_base = validate_disk_bundle(dir_b.path(), base_key, Some(&a_base.blobs))?;
        let b_effects = validate_disk_bundle(dir_b.path(), effects_key, Some(&a_effects.blobs))?;
        assert_eq!(b_base.blobs, a_base.blobs);
        assert_eq!(b_effects.blobs, a_effects.blobs);

        // Corrupt one persisted bundle in dir_b; a repeat prewarm must detect
        // the corruption and rewrite a valid bundle.
        let corrupt_path = disk_path(dir_b.path(), effects_key);
        fs::write(&corrupt_path, b"corrupt-bundle")?;
        assert!(validate_disk_bundle(dir_b.path(), effects_key, None).is_err());
        compiler.prewarm_surface_stdlib(&abi, dir_b.path())?;
        validate_disk_bundle(dir_b.path(), effects_key, Some(&a_effects.blobs))?;
        Ok(())
    }

    #[test]
    fn prewarm_reports_invalid_unwritable_and_compiler_failures() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let (base_key, _) = bundle_keys(&compiler, &abi)?;

        // Warm process memory first so failure checks also cover the memory-hit path.
        let warm_dir = TempDir::new("warm")?;
        compiler.prewarm_surface_stdlib(&abi, warm_dir.path())?;

        // 1. Empty destination path.
        let err = compiler
            .prewarm_surface_stdlib(&abi, Path::new(""))
            .expect_err("empty cache_dir must fail");
        assert!(
            format!("{err:#}").contains("cache directory path is empty"),
            "unexpected diagnostic: {err:#}"
        );

        // 2. Destination path is an existing regular file (directory creation fails).
        let file_dest = warm_dir.path().join("not-a-directory");
        fs::write(&file_dest, b"occupant")?;
        let err = compiler
            .prewarm_surface_stdlib(&abi, &file_dest)
            .expect_err("regular-file cache_dir must fail");
        assert!(err.is::<PersistenceFailure>());
        let msg = format!("{err:#}");
        assert!(
            msg.contains("create Slang stdlib cache directory")
                && msg.contains(&file_dest.display().to_string()),
            "unexpected diagnostic: {msg}"
        );

        // 3. Target bundle path is a directory (atomic rename/publish fails and cleans up temp file).
        let rename_fail_dir = TempDir::new("rename-fail")?;
        let blocking_target = disk_path(rename_fail_dir.path(), base_key);
        fs::create_dir_all(&blocking_target)?;
        let err = compiler
            .prewarm_surface_stdlib(&abi, rename_fail_dir.path())
            .expect_err("directory at target bundle path must fail");
        assert!(err.is::<PersistenceFailure>());
        let msg = format!("{err:#}");
        assert!(
            msg.contains("publish Slang stdlib bundle")
                && msg.contains(&blocking_target.display().to_string()),
            "unexpected diagnostic: {msg}"
        );
        let leftovers: Vec<_> = fs::read_dir(blocking_target.parent().unwrap())?
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "failed publish left temporary files behind: {leftovers:?}"
        );

        // 4. Read-only directory (Unix non-root).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = TempDir::new("readonly")?;
            fs::set_permissions(ro_dir.path(), fs::Permissions::from_mode(0o555))?;
            // Only assert when permissions are actually enforced (root ignores 0o555).
            let probe = fs::create_dir(ro_dir.path().join("probe"));
            if probe.is_err() {
                let err = compiler
                    .prewarm_surface_stdlib(&abi, ro_dir.path())
                    .expect_err("read-only cache_dir must fail");
                let msg = format!("{err:#}");
                assert!(
                    msg.contains(&ro_dir.path().display().to_string()),
                    "unexpected diagnostic: {msg}"
                );
            }
            fs::set_permissions(ro_dir.path(), fs::Permissions::from_mode(0o755))?;
        }

        // 5. Missing compiler executable surfaces compiler diagnostic.
        let broken = Compiler::new(PathBuf::from("/nonexistent/vork-missing-slangc"));
        let fresh_dir = TempDir::new("broken-compiler")?;
        let err = broken
            .prewarm_surface_stdlib(&abi, fresh_dir.path())
            .expect_err("missing compiler executable must fail");
        assert!(!err.is::<PersistenceFailure>());
        let msg = format!("{err:#}");
        assert!(
            msg.contains("query Slang compiler version"),
            "unexpected diagnostic: {msg}"
        );
        Ok(())
    }

    #[test]
    fn get_cached_does_not_build_stdlib_on_cold_miss() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let constants = renderer_registry::generate(true);
        let unique_vork = format!("{}\n// cold-miss-test-marker\n", abi.module());
        let dir = TempDir::new("cold-miss")?;
        let compiles_before = THREAD_STDLIB_COMPILES.with(std::cell::Cell::get);
        assert!(
            get_cached_in(&compiler, &unique_vork, &constants, Some(dir.path())).is_none(),
            "runtime stdlib lookup must not synchronously build bundles on an empty cache"
        );
        assert_eq!(
            THREAD_STDLIB_COMPILES.with(std::cell::Cell::get),
            compiles_before,
            "cold runtime lookup must not compile stdlib modules"
        );
        assert!(
            !dir.path().join("slang-stdlib-v1").exists(),
            "cold runtime lookup must not write stdlib cache directory"
        );
        Ok(())
    }

    #[test]
    fn fresh_process_reuse_worker() -> Result<()> {
        if std::env::var_os("VORK_STDLIB_REUSE_CHILD").is_none() {
            return Ok(());
        }
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let constants = renderer_registry::generate(true);
        let base_vork = abi.module();
        let effects_vork = openpbr::with_layer_effects(&base_vork, &abi.closure);

        assert_eq!(THREAD_DISK_CACHE_HITS.with(std::cell::Cell::get), 0);
        assert_eq!(THREAD_STDLIB_COMPILES.with(std::cell::Cell::get), 0);

        let base = get_cached(&compiler, &base_vork, &constants)
            .context("fresh process missed base stdlib bundle")?;
        let effects = get_cached(&compiler, &effects_vork, &constants)
            .context("fresh process missed effects stdlib bundle")?;
        assert!(base.blobs.contains_key("vork.slang-module"));
        assert!(effects.blobs.contains_key("vork.slang-module"));
        assert_eq!(
            THREAD_DISK_CACHE_HITS.with(std::cell::Cell::get),
            2,
            "fresh process must load both base and effects bundles from disk"
        );
        assert_eq!(
            THREAD_STDLIB_COMPILES.with(std::cell::Cell::get),
            0,
            "fresh process must not recompile prewarmed stdlib bundles"
        );

        // Compile an actual surface material through the checked in-process path
        // to prove the reloaded bundles are usable end-to-end without recompiling.
        let src = r#"
struct Inputs { float3 albedo = float3(0.5); };
Closure surface(ShadingContext ctx, Inputs i) {
    Closure s;
    s.base_color = i.albedo;
    return s;
}
"#;
        let _compiled = compiler.compile_surface(
            &abi,
            src,
            Path::new("stdlib-reuse-test.slang"),
            "stdlibreusetest",
        )?;
        let effects_src = r#"
struct Inputs {
    float3 a_color = float3(0.8, 0.2, 0.1);
    float3 b_color = float3(0.1, 0.4, 0.9);
    float mix_factor = 0.5;
};
Blend surface(ShadingContext ctx, Inputs i) {
    Closure a = {};
    a.base_color = i.a_color;
    a.coat_weight = 0.6;
    Closure b = {};
    b.base_color = i.b_color;
    b.transmission_weight = 0.8;
    return blend(a, b, i.mix_factor);
}
"#;
        let effects_compiled = compiler.compile_surface(
            &abi,
            effects_src,
            Path::new("stdlib-reuse-effects-test.slang"),
            "stdlibreuseeffectstest",
        )?;
        assert!(
            effects_compiled.capabilities.coat && effects_compiled.capabilities.transmission,
            "reused effects bundle should preserve coat and transmission capabilities: {:?}",
            effects_compiled.capabilities
        );
        assert_eq!(
            THREAD_STDLIB_COMPILES.with(std::cell::Cell::get),
            0,
            "material compile after disk-cache reuse must not trigger stdlib compilation"
        );
        Ok(())
    }

    #[test]
    fn prewarmed_bundles_are_reused_by_fresh_process() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let dir_a = TempDir::new("reuse-a")?;
        let dir_b = TempDir::new("reuse-b")?;

        // Populate process memory via dir_a, then prewarm fresh dir_b so dir_b
        // specifically exercises the memory-hit persistence path.
        compiler.prewarm_surface_stdlib(&abi, dir_a.path())?;
        compiler.prewarm_surface_stdlib(&abi, dir_b.path())?;

        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "stdlib_cache::tests::fresh_process_reuse_worker",
                "--nocapture",
            ])
            .env("VORK_STDLIB_REUSE_CHILD", "1")
            .env("VORK_SLANG_STDLIB_CACHE", dir_b.path())
            .env_remove("VORK_DISABLE_SLANG_STDLIB_CACHE")
            .output()?;
        ensure!(
            output.status.success(),
            "fresh-process reuse child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    fn encode_legacy_v1_bundle(blobs: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"VSLM\x01\x00\x00\x00");
        buf.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        for (name, bytes) in blobs {
            buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(bytes);
        }
        let digest = blake3::hash(&buf);
        buf.extend_from_slice(digest.as_bytes());
        buf
    }

    #[test]
    fn rejects_mismatched_key_tampered_key_and_legacy_v1_bundles() -> Result<()> {
        let key_a = blake3::hash(b"stdlib-key-a");
        let key_b = blake3::hash(b"stdlib-key-b");
        let mut blobs = BTreeMap::new();
        blobs.insert("vork.slang-module".to_owned(), vec![1, 2, 3, 4]);

        let encoded_a = encode_bundle(key_a, &blobs);
        assert_eq!(decode_bundle(&encoded_a, key_a), Ok(blobs.clone()));
        assert_eq!(
            decode_bundle(&encoded_a, key_b),
            Err(DecodeError::KeyMismatch {
                expected: key_b,
                found: key_a,
            })
        );

        // Overwriting the embedded key without recomputing the checksum fails integrity.
        let mut tampered = encoded_a.clone();
        tampered[MAGIC.len()..MAGIC.len() + KEY_LEN].copy_from_slice(key_b.as_bytes());
        assert_eq!(decode_bundle(&tampered, key_b), Err(DecodeError::Invalid));

        // Legacy unkeyed VSLM v1 bundles are treated as misses.
        let legacy = encode_legacy_v1_bundle(&blobs);
        assert_eq!(decode_bundle(&legacy, key_a), Err(DecodeError::Invalid));

        // Disk validation and runtime disk reads reject both mismatched-key and legacy bundles.
        let dir = TempDir::new("key-validation")?;
        let target = disk_path(dir.path(), key_b);
        fs::create_dir_all(target.parent().unwrap())?;

        fs::write(&target, &encoded_a)?;
        let err = validate_disk_bundle(dir.path(), key_b, None)
            .err()
            .expect("bundle stored under wrong key must fail validation");
        assert!(
            format!("{err:#}").contains("key mismatch"),
            "unexpected diagnostic: {err:#}"
        );
        assert!(
            read_disk_bundle(dir.path(), key_b).is_none(),
            "runtime disk read must miss on mismatched-key bundle"
        );

        fs::write(&target, &legacy)?;
        assert!(
            validate_disk_bundle(dir.path(), key_b, None).is_err(),
            "legacy v1 bundle must fail validation"
        );
        assert!(
            read_disk_bundle(dir.path(), key_b).is_none(),
            "runtime disk read must miss on legacy v1 bundle"
        );
        Ok(())
    }

    #[test]
    fn fresh_process_swapped_repair_worker() -> Result<()> {
        if std::env::var_os("VORK_STDLIB_SWAP_REPAIR_CHILD").is_none() {
            return Ok(());
        }
        let cache_dir = current_cache_dir()
            .context("VORK_SLANG_STDLIB_CACHE must be set for swapped-repair child")?;
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let constants = renderer_registry::generate(true);
        let base_vork = abi.module();
        let effects_vork = openpbr::with_layer_effects(&base_vork, &abi.closure);
        let (base_key, effects_key) = bundle_keys(&compiler, &abi)?;

        // Before setup repairs the cache, runtime reads must treat both swapped
        // intact bundles as misses and must not poison process memory.
        assert!(
            get_cached(&compiler, &base_vork, &constants).is_none(),
            "swapped effects bundle at base path must miss runtime lookup"
        );
        assert!(
            get_cached(&compiler, &effects_vork, &constants).is_none(),
            "swapped base bundle at effects path must miss runtime lookup"
        );
        assert_eq!(THREAD_DISK_CACHE_HITS.with(std::cell::Cell::get), 0);
        assert_eq!(THREAD_STDLIB_COMPILES.with(std::cell::Cell::get), 0);

        // Setup must detect both wrong-key bundles, recompile both targets, and overwrite them.
        compiler.prewarm_surface_stdlib(&abi, &cache_dir)?;
        assert_eq!(
            THREAD_STDLIB_COMPILES.with(std::cell::Cell::get),
            2,
            "setup must rebuild both swapped bundles in a fresh process"
        );
        validate_disk_bundle(&cache_dir, base_key, None)?;
        validate_disk_bundle(&cache_dir, effects_key, None)?;

        // An effects-heavy Blend material exercises the effects stdlib (with_layer_effects)
        // and base stdlib together without triggering any further stdlib compilation.
        let effects_src = r#"
struct Inputs {
    float3 a_color = float3(0.8, 0.2, 0.1);
    float3 b_color = float3(0.1, 0.4, 0.9);
    float mix_factor = 0.5;
};
Blend surface(ShadingContext ctx, Inputs i) {
    Closure a = {};
    a.base_color = i.a_color;
    a.coat_weight = 0.6;
    Closure b = {};
    b.base_color = i.b_color;
    b.transmission_weight = 0.8;
    return blend(a, b, i.mix_factor);
}
"#;
        let compiled = compiler.compile_surface(
            &abi,
            effects_src,
            Path::new("stdlib-swapped-effects-test.slang"),
            "stdlibswappedeffects",
        )?;
        assert!(
            compiled.capabilities.coat && compiled.capabilities.transmission,
            "effects material should retain coat and transmission capabilities: {:?}",
            compiled.capabilities
        );
        assert_eq!(
            THREAD_STDLIB_COMPILES.with(std::cell::Cell::get),
            2,
            "compiling effects material after repair must reuse repaired stdlib"
        );
        Ok(())
    }

    #[test]
    fn swapped_bundles_are_repaired_by_setup_in_fresh_process_and_effects_material_loads() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = surface_abi();
        let (base_key, effects_key) = bundle_keys(&compiler, &abi)?;
        assert_ne!(base_key, effects_key);

        let dir = TempDir::new("swapped-repair")?;
        compiler.prewarm_surface_stdlib(&abi, dir.path())?;
        let base_path = disk_path(dir.path(), base_key);
        let effects_path = disk_path(dir.path(), effects_key);
        let orig_base = validate_disk_bundle(dir.path(), base_key, None)?;
        let orig_effects = validate_disk_bundle(dir.path(), effects_key, None)?;
        let base_bytes = fs::read(&base_path)?;
        let effects_bytes = fs::read(&effects_path)?;
        assert_ne!(base_bytes, effects_bytes);

        // Swap the two intact bundles on disk, leaving valid checksums and module tables.
        fs::write(&base_path, &effects_bytes)?;
        fs::write(&effects_path, &base_bytes)?;

        // Run setup repair and effects material compilation in a fresh process (empty MEM_CACHE).
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "stdlib_cache::tests::fresh_process_swapped_repair_worker",
                "--nocapture",
            ])
            .env("VORK_STDLIB_SWAP_REPAIR_CHILD", "1")
            .env("VORK_SLANG_STDLIB_CACHE", dir.path())
            .env_remove("VORK_DISABLE_SLANG_STDLIB_CACHE")
            .output()?;
        ensure!(
            output.status.success(),
            "fresh-process swapped-repair child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        // Repaired bundles on disk must validate under their own keys with the right module sets,
        // and a subsequent fresh process must load them directly from disk without recompiling.
        let repaired_base = validate_disk_bundle(dir.path(), base_key, Some(&orig_base.blobs))?;
        let repaired_effects =
            validate_disk_bundle(dir.path(), effects_key, Some(&orig_effects.blobs))?;
        assert_ne!(
            repaired_base.blobs["vork.slang-module"],
            repaired_effects.blobs["vork.slang-module"],
            "repaired base and effects bundles must carry distinct vork.slang-module payloads"
        );
        let reuse = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "stdlib_cache::tests::fresh_process_reuse_worker",
                "--nocapture",
            ])
            .env("VORK_STDLIB_REUSE_CHILD", "1")
            .env("VORK_SLANG_STDLIB_CACHE", dir.path())
            .env_remove("VORK_DISABLE_SLANG_STDLIB_CACHE")
            .output()?;
        ensure!(
            reuse.status.success(),
            "fresh-process reuse after repair failed ({}):\nstdout:\n{}\nstderr:\n{}",
            reuse.status,
            String::from_utf8_lossy(&reuse.stdout),
            String::from_utf8_lossy(&reuse.stderr)
        );

        // Also verify a stale compiler-version bundle or legacy v1 bundle at the effects path
        // is repaired by setup.
        let constants = renderer_registry::generate(true);
        let effects_vork = openpbr::with_layer_effects(&abi.module(), &abi.closure);
        let stale_key = stdlib_key(
            "stale-compiler-version-0.0.0",
            &ordered_stdlib_modules(&effects_vork, &constants),
        );
        assert_ne!(stale_key, effects_key);
        fs::write(&effects_path, encode_bundle(stale_key, &orig_effects.blobs))?;
        assert!(validate_disk_bundle(dir.path(), effects_key, None).is_err());
        compiler.prewarm_surface_stdlib(&abi, dir.path())?;
        validate_disk_bundle(dir.path(), effects_key, Some(&orig_effects.blobs))?;

        fs::write(&effects_path, encode_legacy_v1_bundle(&orig_effects.blobs))?;
        assert!(validate_disk_bundle(dir.path(), effects_key, None).is_err());
        compiler.prewarm_surface_stdlib(&abi, dir.path())?;
        validate_disk_bundle(dir.path(), effects_key, Some(&orig_effects.blobs))?;
        Ok(())
    }
}
