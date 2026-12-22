//! Shared release transport, integrity and installation lock for optional components.
use anyhow::{Context, Result, bail, ensure};
use flate2::read::GzDecoder;
use vork_render::sha256::Sha256;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read, Write},
    path::{Component, Path},
    time::Duration,
};

#[cfg(test)]
const VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) fn http_agent(timeout_global: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(5)))
        .timeout_global(Some(timeout_global))
        .build()
        .into()
}

pub(crate) struct ExtractedArchive {
    pub files: Vec<String>,
    pub dirs: Vec<String>,
}

/// Extract a validated `.tar.gz` component archive into `stage` with strict
/// path-component checks, regular-file enforcement, and overflow-safe size capping.
pub(crate) fn extract_tar_gz(
    bytes: &[u8],
    stage: &Path,
    max_bytes: u64,
    allow_dirs: bool,
    label: &str,
    mut validate_path: impl FnMut(&Path, bool) -> Result<()>,
) -> Result<ExtractedArchive> {
    let mut archive = tar::Archive::new(GzDecoder::new(bytes));
    let mut total = 0u64;
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        ensure!(
            !path.as_os_str().is_empty()
                && path.components().all(|c| matches!(c, Component::Normal(_))),
            "unexpected {label} archive path {}",
            path.display()
        );
        let rel = path.to_string_lossy().replace('\\', "/");
        let target = stage.join(&path);
        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() {
            ensure!(allow_dirs, "unexpected {label} archive entry {rel}");
            validate_path(&path, true)?;
            fs::create_dir_all(&target)?;
            dirs.push(rel);
            continue;
        }
        ensure!(
            entry_type.is_file(),
            "unexpected {label} archive member {}",
            path.display()
        );
        validate_path(&path, false)?;
        total = total
            .checked_add(entry.size())
            .with_context(|| format!("{label} archive size overflow"))?;
        ensure!(
            total <= max_bytes,
            "{label} archive exceeds installed size limit"
        );
        fs::create_dir_all(
            target
                .parent()
                .with_context(|| format!("invalid {label} archive path"))?,
        )?;
        let mut out = fs::File::create_new(&target)?;
        let written = io::copy(&mut entry, &mut out)?;
        ensure!(written == entry.size(), "truncated {label} archive");
        out.flush()?;
        files.push(rel);
    }
    Ok(ExtractedArchive { files, dirs })
}

/// Atomically replace `destination` with `staged`, setting any existing
/// directory aside and restoring it if the replacement rename fails.
pub(crate) fn replace_directory_atomically(
    staged: &Path,
    destination: &Path,
    label: &str,
    validate_existing: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let parent = destination
        .parent()
        .with_context(|| format!("missing {label} install directory"))?;
    let backup = tempfile::tempdir_in(parent)?;
    let previous = backup.path().join("previous");
    let replaced = match fs::symlink_metadata(destination) {
        Ok(metadata) => {
            ensure!(
                metadata.is_dir(),
                "expected a {label} directory at {}",
                destination.display()
            );
            validate_existing(destination)?;
            fs::rename(destination, &previous).with_context(|| {
                format!("set aside previous {label} at {}", destination.display())
            })?;
            true
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(error).with_context(|| format!("inspect {}", destination.display()));
        }
    };
    if let Err(error) = fs::rename(staged, destination) {
        if replaced && let Err(restore) = fs::rename(&previous, destination) {
            let saved = backup.keep().join("previous");
            bail!(
                "install {label} at {}: {error}; restore failed: {restore}; previous files are at {}",
                destination.display(),
                saved.display()
            );
        }
        return Err(error)
            .with_context(|| format!("install {label} at {}", destination.display()));
    }
    Ok(())
}

/// Write a file via a sibling temporary file and atomically replace `path`.
pub(crate) fn write_file_atomically(
    path: &Path,
    write: impl FnOnce(&mut tempfile::NamedTempFile) -> Result<()>,
) -> Result<()> {
    let parent = path
        .parent()
        .with_context(|| format!("missing parent directory for {}", path.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    write(&mut tmp)?;
    tmp.flush()?;
    tmp.persist(path)
        .map_err(|error| error.error)
        .with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

pub(crate) fn download(agent: &ureq::Agent, base: &str, name: &str, limit: u64) -> Result<Vec<u8>> {
    let url = format!("{}/{name}", base.trim_end_matches('/'));
    let parsed = url::Url::parse(&url).context("invalid component download URL")?;
    if parsed.scheme() == "file" {
        let mut display_url = parsed.clone();
        display_url.set_query(None);
        display_url.set_fragment(None);
        let path = parsed
            .to_file_path()
            .map_err(|()| anyhow::anyhow!("invalid local release URL {display_url}"))?;
        let file = fs::File::open(path).with_context(|| format!("open {display_url}"))?;
        return read_download(file, display_url.as_str(), name, limit);
    }
    // A remote mirror can carry credentials anywhere in its base URL.
    let source = format!("{name} (mirror origin {})", parsed.origin().ascii_serialization());
    let mut response = match agent.get(&url).call() {
        Ok(response) => response,
        // Transport error strings can include request or redirect URLs.
        Err(ureq::Error::StatusCode(404)) => return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound, format!("{source} was not found (HTTP 404)")).into()),
        Err(ureq::Error::StatusCode(status)) => bail!("download {source}: HTTP {status}"),
        Err(ureq::Error::Timeout(stage)) => bail!("download {source}: timeout ({stage})"),
        Err(ureq::Error::Io(error)) => bail!("download {source}: {}", error.kind()),
        Err(ureq::Error::HostNotFound) => bail!("download {source}: host not found"),
        Err(_) => bail!("download {source}: HTTP request failed"),
    };
    read_download(
        response.body_mut().as_reader(),
        &source,
        name,
        limit,
    )
}

pub(crate) fn download_checksums(agent: &ureq::Agent, base: &str, version: &str) -> Result<String> {
    download(agent, base, "SHA256SUMS", vork_limits::MAX_SETUP_CHECKSUM_BYTES)
        .and_then(|bytes| String::from_utf8(bytes).map_err(Into::into))
        .with_context(|| format!("could not read SHA256SUMS for vork v{version}"))
}

fn read_download(reader: impl Read, url: &str, name: &str, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            let kind = error.kind();
            match ureq::Error::from(error) {
                ureq::Error::Timeout(stage) => anyhow::anyhow!("read {url}: timeout ({stage})"),
                _ => anyhow::anyhow!("read {url}: {kind}"),
            }
        })?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{name} exceeds its download size limit of {limit} bytes"
    );
    Ok(bytes)
}

pub(crate) fn verify(sums: &str, name: &str, bytes: &[u8]) -> Result<()> {
    let mut matches = sums.lines().filter_map(|line| {
        let (digest, file) = line.split_once(char::is_whitespace)?;
        (file.trim_start().trim_start_matches('*') == name).then_some(digest)
    });
    let expected = matches
        .next()
        .with_context(|| format!("SHA256SUMS has no checksum for {name}"))?;
    ensure!(matches.next().is_none(), "duplicate checksum for {name}");
    ensure!(
        format!("{:x}", Sha256::digest(bytes)).eq_ignore_ascii_case(expected),
        "SHA-256 mismatch for {name}"
    );
    Ok(())
}

/// The release mirror URL from VORK_DOWNLOAD_BASE, which also accepts a directory.
pub(crate) fn mirror_base() -> Option<String> {
    std::env::var("VORK_DOWNLOAD_BASE")
        .ok()
        .filter(|base| !base.is_empty())
        .map(normalize_mirror_base)
}

fn normalize_mirror_base(base: String) -> String {
    let is_http_url = base.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    });
    if base.starts_with("file:") || is_http_url {
        return base;
    }
    // Resolve symlinks and parent components before URL parsing. Still form a URL
    // for a missing directory so download can report the missing release file.
    let absolute = fs::canonicalize(&base).or_else(|_| std::path::absolute(&base));
    absolute
        .ok()
        .and_then(|path| url::Url::from_directory_path(path).ok())
        .map_or(base, String::from)
}

pub(crate) fn published_release_base(repo: Option<&str>, version: &str) -> String {
    let repo = repo
        .filter(|repo| !repo.is_empty())
        .unwrap_or("voyager-so/vork");
    format!("https://github.com/{repo}/releases/download/v{version}")
}

pub(crate) fn lock_install(error_path: &Path) -> Result<fs::File> {
    let parent = error_path
        .parent()
        .context("find vork component directory")?;
    fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    // Keep the lock file in place so concurrent setup processes share it.
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(error_path.with_extension("setup-lock"))
        .context("open component setup lock")?;
    wait_for_lock(&lock, error_path, vork_limits::SETUP_STAGE_TIMEOUT)?;
    Ok(lock)
}

pub(crate) fn wait_for_lock(lock: &fs::File, path: &Path, budget: Duration) -> Result<()> {
    let start = std::time::Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(()),
            Err(fs::TryLockError::Error(error)) => return Err(error).context("lock component installation"),
            Err(fs::TryLockError::WouldBlock) => {
                let left = budget.saturating_sub(start.elapsed());
                ensure!(!left.is_zero(), "timed out waiting for installation lock for {}", path.display());
                std::thread::sleep(left.min(vork_limits::SETUP_SUPERVISOR_POLL));
            }
        }
    }
}

fn valid_manifest_relpath(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.eq_ignore_ascii_case(".vork-installed")
        && !rel.starts_with('/')
        && !rel.ends_with('/')
        && !rel.contains("//")
        && !rel.contains('\\')
        && !rel.contains(':')
        && !rel.bytes().any(|b| b < 0x20 || b == 0x7f)
        && rel.split('/').all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

fn safe_manifest_ancestors(root: &Path, rel: &str) -> bool {
    let mut current = root.to_path_buf();
    let mut parts = rel.split('/').peekable();
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            break;
        }
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_dir() => {}
            _ => return false,
        }
    }
    true
}

fn sha256_regular_file(path: &Path) -> Result<String> {
    let meta = fs::symlink_metadata(path)?;
    ensure!(meta.file_type().is_file(), "expected regular file {}", path.display());
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Record verified files and directories owned by a runtime component directory
/// (`vdb/` or `usd/`) in `<component_dir>/.vork-installed` using `vork-manifest 1`.
/// Existing verified entries are preserved while any modified or unrelated user files
/// are never claimed.
pub(crate) fn record_component_manifest(
    component_dir: &Path,
    files: &[String],
    dirs: &[String],
) -> Result<()> {
    let mut file_entries: BTreeMap<String, String> = BTreeMap::new();
    let mut dir_entries: BTreeSet<String> = BTreeSet::new();

    let manifest_path = component_dir.join(".vork-installed");
    if let Ok(meta) = fs::symlink_metadata(&manifest_path)
        && meta.file_type().is_file()
        && let Ok(existing) = fs::read_to_string(&manifest_path)
    {
        let mut lines = existing.lines();
        if lines.next() == Some("vork") && lines.next() == Some("vork-manifest 1") {
            for line in lines {
                if let Some(rest) = line.strip_prefix("F ") {
                    if let Some((hash, rel)) = rest.split_once(' ')
                        && hash.len() == 64
                        && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                        && valid_manifest_relpath(rel)
                        && safe_manifest_ancestors(component_dir, rel)
                    {
                        let path = component_dir.join(rel);
                        if sha256_regular_file(&path).is_ok_and(|actual| actual == hash) {
                            file_entries.insert(rel.to_string(), hash.to_string());
                        }
                    }
                } else if let Some(rel) = line.strip_prefix("D - ")
                    && valid_manifest_relpath(rel)
                    && safe_manifest_ancestors(component_dir, rel)
                    && fs::symlink_metadata(component_dir.join(rel))
                        .is_ok_and(|m| m.file_type().is_dir())
                {
                    dir_entries.insert(rel.to_string());
                }
            }
        }
    }

    let add_parents = |rel: &str, dirs_out: &mut BTreeSet<String>| {
        let mut prefix = String::new();
        let parts: Vec<&str> = rel.split('/').collect();
        for part in &parts[..parts.len().saturating_sub(1)] {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(part);
            dirs_out.insert(prefix.clone());
        }
    };

    for rel in files {
        ensure!(valid_manifest_relpath(rel), "invalid component manifest path {rel}");
        ensure!(safe_manifest_ancestors(component_dir, rel), "unsafe component manifest parent for {rel}");
        let digest = sha256_regular_file(&component_dir.join(rel))?;
        file_entries.insert(rel.clone(), digest);
        add_parents(rel, &mut dir_entries);
    }
    for rel in dirs {
        ensure!(valid_manifest_relpath(rel), "invalid component manifest directory {rel}");
        dir_entries.insert(rel.clone());
        add_parents(rel, &mut dir_entries);
    }

    write_file_atomically(&manifest_path, |tmp| {
        writeln!(tmp, "vork")?;
        writeln!(tmp, "vork-manifest 1")?;
        for (rel, hash) in &file_entries {
            writeln!(tmp, "F {hash} {rel}")?;
        }
        for rel in &dir_entries {
            writeln!(tmp, "D - {rel}")?;
        }
        Ok(())
    })
    .context("publish component ownership manifest")?;
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
pub(crate) struct ReadOnlyTreeGuard(std::path::PathBuf);

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
impl ReadOnlyTreeGuard {
    pub(crate) fn apply(root: &Path) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        fn strip_write(path: &Path) -> Result<()> {
            for entry in fs::read_dir(path)? {
                let child = entry?.path();
                let meta = fs::symlink_metadata(&child)?;
                if meta.is_dir() {
                    strip_write(&child)?;
                } else if meta.is_file() {
                    let mode = meta.permissions().mode() & !0o222;
                    fs::set_permissions(&child, fs::Permissions::from_mode(mode))?;
                }
            }
            let mode = fs::symlink_metadata(path)?.permissions().mode() & !0o222;
            fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
            Ok(())
        }
        let guard = Self(root.to_path_buf());
        strip_write(root)?;
        Ok(guard)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
impl Drop for ReadOnlyTreeGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        fn restore(path: &Path) {
            if let Ok(meta) = fs::symlink_metadata(path) {
                let mode = meta.permissions().mode();
                if meta.is_dir() {
                    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o700));
                    if let Ok(entries) = fs::read_dir(path) {
                        for entry in entries.flatten() {
                            restore(&entry.path());
                        }
                    }
                } else if meta.is_file() {
                    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o200));
                }
            }
        }
        restore(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        time::Duration,
    };

    #[test]
    fn plain_mirror_directories_can_be_downloaded_from() -> Result<()> {
        let working_dir = std::env::current_dir()?;
        let mirror = tempfile::Builder::new()
            .prefix("release mirror #1 %20 ")
            .tempdir_in(&working_dir)?;
        fs::write(mirror.path().join("SHA256SUMS"), b"checksums")?;
        let relative = mirror.path().strip_prefix(&working_dir)?;
        let file_url = url::Url::from_directory_path(mirror.path().canonicalize()?).unwrap();
        let agent = ureq::Agent::new_with_defaults();

        for path in [mirror.path(), relative] {
            let base = normalize_mirror_base(path.to_str().unwrap().into());
            assert_eq!(download(&agent, &base, "SHA256SUMS", 1024)?, b"checksums");
            assert_eq!(base, file_url.as_str());
        }
        let base = normalize_mirror_base(file_url.to_string());
        assert_eq!(download(&agent, &base, "SHA256SUMS", 1024)?, b"checksums");
        Ok(())
    }

    #[test]
    fn mirror_urls_are_preserved() {
        for base in [
            "file:///tmp/release%20mirror/",
            "https://example.com/releases/v0.9.0/",
            "HTTPS://example.com/releases/v0.9.0/",
            "http://example.com/releases/v0.9.0/",
        ] {
            assert_eq!(normalize_mirror_base(base.into()), base);
        }
    }

    #[test]
    fn release_checksums_name_the_download_limit() -> Result<()> {
        let mirror = tempfile::tempdir()?;
        let base = url::Url::from_directory_path(mirror.path())
            .expect("absolute temporary directory");
        let path = mirror.path().join("SHA256SUMS");
        let agent = ureq::Agent::new_with_defaults();
        let cap = vork_limits::MAX_SETUP_CHECKSUM_BYTES;
        let file = fs::File::create(path)?;
        file.set_len(cap)?;
        assert_eq!(download_checksums(&agent, base.as_str(), VERSION)?.len() as u64, cap);
        file.set_len(cap + 1)?;
        let message = format!("{:#}", download_checksums(&agent, base.as_str(), VERSION).unwrap_err());
        assert!(message.contains(&format!("SHA256SUMS exceeds its download size limit of {cap} bytes")), "{message}");
        Ok(())
    }

    #[test]
    fn stalled_body_reports_timeout() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base = format!("http://{}", listener.local_addr()?);
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            for line in BufReader::new(&socket).lines() {
                if line?.is_empty() {
                    break;
                }
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 128\r\n\r\na")?;
            let _ = wait.recv_timeout(Duration::from_secs(5));
            Ok(())
        });
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_recv_body(Some(Duration::from_millis(100)))
            .build()
            .into();
        let result = download(&agent, &base, "SHA256SUMS", 1024);
        drop(done);
        server.join().unwrap()?;
        let message = result.unwrap_err().to_string();
        assert!(message.contains("timeout"), "{message}");
        Ok(())
    }

    #[test]
    fn missing_checksums_identify_asset_origin_and_version() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base = format!("http://{}", listener.local_addr()?);
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            for line in BufReader::new(&socket).lines() {
                if line?.is_empty() {
                    break;
                }
            }
            socket.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
        });
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into();
        let message = format!(
            "{:#}",
            download_checksums(&agent, &format!("{base}/release/v1"), VERSION).unwrap_err()
        );
        assert!(message.contains(&format!("SHA256SUMS (mirror origin {base})")), "{message}");
        assert!(!message.contains(&format!("{base}/SHA256SUMS")), "{message}");
        assert!(message.contains("HTTP 404"), "{message}");
        assert!(message.contains(VERSION), "{message}");
        server.join().unwrap()?;
        Ok(())
    }

    #[test]
    fn component_manifest_records_verified_files_and_drops_user_edits() -> Result<()> {
        let root = tempfile::tempdir()?;
        fs::create_dir_all(root.path().join("0.9.0/lib"))?;
        fs::write(root.path().join("0.9.0.setup-lock"), b"")?;
        fs::write(root.path().join("0.9.0/lib/reader.so"), b"original")?;
        fs::write(root.path().join("0.9.0/my layer.usda"), b"user file")?;

        record_component_manifest(
            root.path(),
            &[
                "0.9.0.setup-lock".to_string(),
                "0.9.0/lib/reader.so".to_string(),
            ],
            &["0.9.0".to_string()],
        )?;
        let first = fs::read_to_string(root.path().join(".vork-installed"))?;
        assert!(first.starts_with("vork\nvork-manifest 1\n"));
        assert!(first.contains("0.9.0/lib/reader.so\n"));
        assert!(first.contains("D - 0.9.0/lib\n"));
        assert!(!first.contains("my layer.usda"));

        // Modifying a previously recorded file drops it from future manifest merges
        // so upgrades preserve the user's edit.
        fs::write(root.path().join("0.9.0/lib/reader.so"), b"edited")?;
        fs::write(root.path().join("0.9.0.setup-state"), b"ready")?;
        record_component_manifest(
            root.path(),
            &["0.9.0.setup-state".to_string()],
            &[],
        )?;
        let second = fs::read_to_string(root.path().join(".vork-installed"))?;
        assert!(second.contains("0.9.0.setup-lock\n"));
        assert!(second.contains("0.9.0.setup-state\n"));
        assert!(!second.contains("0.9.0/lib/reader.so"));
        assert!(!second.contains("my layer.usda"));

        assert!(record_component_manifest(root.path(), &["../escape".to_string()], &[]).is_err());
        Ok(())
    }

    fn build_tar_gz(entries: &[(&str, tar::EntryType, &[u8])]) -> Result<Vec<u8>> {
        let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(encoder);
        for &(name, kind, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(kind);
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            if kind == tar::EntryType::Symlink {
                header.set_link_name("target")?;
            }
            header.set_cksum();
            tar.append_data(&mut header, name, data)?;
        }
        Ok(tar.into_inner()?.finish()?)
    }

    #[test]
    fn extract_tar_gz_enforces_paths_types_and_size_caps() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let valid = build_tar_gz(&[
            ("lib", tar::EntryType::Directory, b""),
            ("lib/tool.so", tar::EntryType::Regular, b"hello"),
        ])?;
        let extracted = extract_tar_gz(&valid, dir.path(), 5, true, "test", |_, _| Ok(()))?;
        assert_eq!(extracted.dirs, ["lib"]);
        assert_eq!(extracted.files, ["lib/tool.so"]);
        assert_eq!(fs::read(dir.path().join("lib/tool.so"))?, b"hello");

        // Exceeding size cap fails.
        let stage_cap = tempfile::tempdir()?;
        assert!(extract_tar_gz(&valid, stage_cap.path(), 4, true, "test", |_, _| Ok(())).is_err());

        // Disallowing directory entries rejects directory headers.
        let stage_nodir = tempfile::tempdir()?;
        assert!(extract_tar_gz(&valid, stage_nodir.path(), 1024, false, "test", |_, _| Ok(())).is_err());

        // Symlinks are rejected.
        let symlink = build_tar_gz(&[("lib/link", tar::EntryType::Symlink, b"")])?;
        let stage_sym = tempfile::tempdir()?;
        assert!(extract_tar_gz(&symlink, stage_sym.path(), 1024, true, "test", |_, _| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn replace_directory_atomically_swaps_and_rolls_back_on_error() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dest = root.path().join("component");
        fs::create_dir(&dest)?;
        fs::write(dest.join("marker"), b"old")?;

        // Validator refusal leaves existing directory untouched.
        let staged_bad = root.path().join("staged_bad");
        fs::create_dir(&staged_bad)?;
        assert!(replace_directory_atomically(&staged_bad, &dest, "test", |_| bail!("refused")).is_err());
        assert_eq!(fs::read(dest.join("marker"))?, b"old");

        // Missing staged directory triggers rollback so old destination survives.
        let missing = root.path().join("does_not_exist");
        assert!(replace_directory_atomically(&missing, &dest, "test", |_| Ok(())).is_err());
        assert_eq!(fs::read(dest.join("marker"))?, b"old");

        // Valid replacement swaps atomically.
        let staged_ok = root.path().join("staged_ok");
        fs::create_dir(&staged_ok)?;
        fs::write(staged_ok.join("marker"), b"new")?;
        replace_directory_atomically(&staged_ok, &dest, "test", |_| Ok(()))?;
        assert_eq!(fs::read(dest.join("marker"))?, b"new");
        Ok(())
    }
}
