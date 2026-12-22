//! glTF document compatibility and geometry conversion into static upload pages.
pub(crate) mod bindings;
pub(crate) use bindings::NodeMaterialSlots;
pub(crate) mod fbx;
pub(crate) mod identity;
mod geometry;
mod images;
pub(crate) use images::{ImageIndices, ImageUse};
pub(crate) mod usd;
use anyhow::{Context, Result, bail, ensure};

use std::path::Path;

pub(crate) type SimulatedVisuals = std::collections::BTreeMap<String, vork_std::sim::SimulatedVisual>;

/// Imported glTF positions are already right-handed, Y-up and in meters.
pub(crate) fn transform(parent: glam::Mat4, local: glam::Mat4) -> glam::Mat4 {
    let mut transform = parent * local;
    // Preserve exact collapse through hierarchy multiplication.
    if crate::collapsed(parent) || crate::collapsed(local) {
        transform.x_axis = glam::Vec4::ZERO;
        transform.y_axis = glam::Vec4::ZERO;
        transform.z_axis = glam::Vec4::ZERO;
    }
    transform
}

/// Reads a glTF or GLB file once and parses it from those bytes. gltf-json's
/// validation can itself panic on malformed documents; that is reported as an error.
pub(crate) fn open(path: &Path) -> Result<gltf::Gltf> {
    open_with(path, || crate::source_file(path))
}

pub(crate) fn open_published(path: &Path, files: Option<&crate::asset_revision::SourceFiles>) -> Result<gltf::Gltf> {
    open_for_install(path, files, true)
}

pub(crate) fn open_for_install(path: &Path, files: Option<&crate::asset_revision::SourceFiles>, animation: bool) -> Result<gltf::Gltf> {
    open_with_simulated_visuals(path, files, animation, None)
}

pub(crate) fn open_with_simulated_visuals(
    path: &Path,
    files: Option<&crate::asset_revision::SourceFiles>,
    animation: bool,
    simulated_visuals: Option<&SimulatedVisuals>,
) -> Result<gltf::Gltf> {
    if usd::is_file(path) {
        let name = files.map_or_else(||path.to_owned(), |files|files.authored_name(path));
        let bytes = if let Some(files)=files {files.source(&name).read()?}else{vork_inputs::bytes(&name)?.to_vec()};
        return usd::open(&name, &bytes, files, animation, simulated_visuals);
    }
    if let Some(files) = files && files.export.is_some() {
        let source = files.source(path);
        let bytes = source.read()?;
        if fbx::is_file(path) { return fbx::open_resolved(&bytes, path, Some(files), animation); }
        check_extension(path)?;
        let gltf = crate::failure::contain("the glTF parser", || from_slice(&bytes))?;
        warn_source_features(&gltf.document, path);
        return Ok(gltf);
    }
    if fbx::is_file(path) {
        let authored = files.map(|files| files.authored_name(path));
        let bytes = if let Some(snapshot) = vork_inputs::ExportBytes::current() {
            snapshot.read_regular(path)?
        } else {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut crate::source_file(path)?, &mut bytes)?;
            bytes.into()
        };
        return fbx::open_resolved(&bytes, authored.as_deref().unwrap_or(path), files, animation);
    }
    open(path)
}

pub(crate) fn open_with<R: std::io::Read>(path: &Path, open: impl FnOnce() -> std::io::Result<R>) -> Result<gltf::Gltf> {
    check_extension(path)?;
    let bytes = (|| -> Result<std::sync::Arc<[u8]>> {
        if let Some(files) = vork_inputs::ExportBytes::current() { return Ok(files.read_regular(path)?); }
        let mut file = open()?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut bytes)?;
        Ok(bytes.into())
    })().with_context(|| format!("read {}", path.display()))?;
    if usd::is_file(path) { return usd::open(path, &bytes, None, true, None); }
    if fbx::is_file(path) { return fbx::open(&bytes, path); }
    let gltf = crate::failure::contain("the glTF parser", || from_slice(&bytes))?;
    warn_source_features(&gltf.document,path);
    Ok(gltf)
}

pub(crate) fn check_extension(path: &Path) -> Result<()> {
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        ensure!(extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb") || fbx::is_file(path) || usd::is_file(path),
            "unsupported asset format .{extension}: {}; supported formats are glTF/GLB, FBX, USD, SPZ and Gaussian PLY", path.display());
    }
    Ok(())
}

/// The files the imported asset or clip at `path` reads beside itself (glTF buffers
/// and images, FBX textures, USD layers), resolved as source admission resolves them.
/// A Gaussian splat reads none.
pub(crate) fn asset_dependencies(path: &Path, usage: ImageUse, files: &crate::asset_revision::SourceFiles,
    open: impl FnOnce(&Path) -> std::io::Result<std::fs::File>) -> Result<Dependencies> {
    if crate::splats::is_file(path) { return Ok(Default::default()); }
    if usd::is_file(path) && files.is_published() { return usd::published_dependencies(path, files); }
    validate_file(usage, path, path.parent().unwrap_or(Path::new(".")), open)
}

/// The files the scene's imported assets and clips read beside themselves: each
/// distinct asset slot of the scene's resource traversal, resolved once.
pub(crate) fn scene_dependencies(scene: &vork_scene::Scene, base: &Path) -> Result<std::collections::BTreeSet<std::path::PathBuf>> {
    let assets: std::collections::BTreeSet<_> = scene.resource_paths().into_iter()
        .filter(|(_, read)| *read == vork_scene::v2::ResourceRead::Asset).map(|(file, _)| base.join(file)).collect();
    let mut files = std::collections::BTreeSet::new();
    for path in assets {
        let dependencies = asset_dependencies(&path, ImageUse::ExportDependencies, &Default::default(), |path| crate::source_file(path))?;
        files.extend(dependencies.required);
        files.extend(dependencies.optional_images);
    }
    Ok(files)
}

pub(crate) fn warn_source_features(document: &gltf::Document, path: &Path) {
    // Low-level readers are shared with character export. Render admission also
    // reports alternates specific to the renderer.
    warn_source_features_for(ImageUse::ExportDependencies, document, path);
}

fn warn_source_features_for(usage: ImageUse, document: &gltf::Document, path: &Path) {
    use gltf::mesh::Mode;
    let mut skipped = std::collections::BTreeMap::<&str, usize>::new();
    for primitive in document.meshes().flat_map(|mesh| mesh.primitives())
        .filter(|primitive| !is_triangle_primitive(primitive))
    {
        let mode = match primitive.mode() {
            Mode::Points => "POINTS",
            Mode::Lines => "LINES",
            Mode::LineLoop => "LINE_LOOP",
            Mode::LineStrip => "LINE_STRIP",
            _ => unreachable!("triangle modes were filtered out"),
        };
        *skipped.entry(mode).or_default() += 1;
    }
    if !skipped.is_empty() {
        let modes = skipped.keys().copied().collect::<Vec<_>>().join(", ");
        crate::warnings::dropped(
            "gltf_primitive_mode",
            serde_json::json!({"file": crate::warnings::source_name(path), "skipped": skipped}),
            format!("skipped unsupported glTF primitives ({modes}); export them as triangle meshes to render them."),
        );
    }

    for extension in document.extensions_used().filter(|name| usage.ignores_alternate(name)) {
        crate::warnings::dropped(
            "gltf_alternate_texture",
            serde_json::json!({"file": crate::warnings::source_name(path), "extension": extension}),
            format!("skipped {extension} texture alternatives; using their core glTF image sources."),
        );
    }
    if document.extensions_used().any(|name| name == "KHR_animation_pointer") {
        crate::warnings::dropped(
            "gltf_animation_pointer",
            serde_json::json!({"file": crate::warnings::source_name(path), "extension": "KHR_animation_pointer"}),
            "skipped KHR_animation_pointer channels; ordinary node animation is supported.".into(),
        );
    }
    for node in document.nodes() {
        if node.extension_value("EXT_mesh_gpu_instancing").is_some() {
            crate::warnings::dropped("gltf_instancing", serde_json::json!({"file":crate::warnings::source_name(path),"node":node.index(),"name":node.name(),"extension":"EXT_mesh_gpu_instancing"}),
                "instance placements are ignored; using the node's mesh once. Export separate mesh nodes instead of EXT_mesh_gpu_instancing.".into());
        }
    }
}

#[derive(Default)]
pub(crate) struct Dependencies {
    pub(crate) required: Vec<std::path::PathBuf>,
    pub(crate) optional_images: Vec<std::path::PathBuf>,
}

/// Source admission needs the GLB document and BIN extent, not the BIN payload.
/// Installation still uses `open` and the original buffer loader.
pub(crate) fn validate_file(usage: ImageUse, path: &Path,base: &Path, open: impl FnOnce(&Path) -> std::io::Result<std::fs::File>) -> Result<Dependencies> {
    check_extension(path)?;
    if usd::is_file(path) {
        let bytes = if let Some(files) = vork_inputs::ExportBytes::current() {
            files.read_regular(path)?.to_vec()
        } else {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut open(path)?, &mut bytes)?;
            bytes
        };
        return usd::dependencies(path, &bytes, |p| Ok(vork_inputs::bytes(p)?.to_vec()));
    }
    if let Some(files) = vork_inputs::ExportBytes::current() {
        let bytes = files.read_regular(path).with_context(|| format!("read {}", path.display()))?;
        if fbx::is_file(path) {
            return Ok(Dependencies { optional_images: fbx::dependencies(&bytes, path, base)?, ..Default::default() });
        }
        let (gltf, bin_length) = crate::failure::contain("the glTF parser", ||
            source_document(&mut std::io::Cursor::new(&*bytes), bytes.len() as u64))?;
        warn_source_features_for(usage, &gltf.document, path);
        return Ok(Dependencies { required: validate_sources(usage, &gltf.document, bin_length, base)?, ..Default::default() });
    }
    let mut file=open(path).with_context(||format!("read {}",path.display()))?;
    if fbx::is_file(path) {
        let mut bytes=Vec::new();
        std::io::Read::read_to_end(&mut file,&mut bytes)?;
        return Ok(Dependencies { optional_images: fbx::dependencies(&bytes, path, base)?, ..Default::default() });
    }
    let length=file.metadata().with_context(||format!("read {}",path.display()))?.len();
    let (gltf,bin_length)=crate::failure::contain("the glTF parser",||source_document(&mut file,length))
        .map_err(|error|if error.is::<std::io::Error>() {error.context(format!("read {}",path.display()))} else {error})?;
    warn_source_features_for(usage, &gltf.document, path);
    Ok(Dependencies { required: validate_sources(usage, &gltf.document,bin_length,base)?, ..Default::default() })
}

fn source_document(reader: &mut (impl std::io::Read+std::io::Seek),length: u64) -> Result<(gltf::Gltf,Option<u64>)> {
    use std::io::{Read,Seek,SeekFrom};
    let mut magic=Vec::new();
    (&mut *reader).take(4).read_to_end(&mut magic)?;
    reader.seek(SeekFrom::Start(0))?;
    if magic!=b"glTF" {
        // A binary file with an external BOM is refused without touching BIN.
        if magic.starts_with(b"\xEF\xBB\xBF") {
            let mut prefix=Vec::new();
            (&mut *reader).take(7).read_to_end(&mut prefix)?;
            ensure!(!vork_scene::diagnostics::without_bom(&prefix).starts_with(b"glTF"),
                "a UTF-8 byte-order mark precedes binary glTF");
            reader.seek(SeekFrom::Start(0))?;
        }
        let mut bytes=Vec::new();
        reader.read_to_end(&mut bytes)?;
        return Ok((from_slice(&bytes)?,None));
    }
    ensure!(length>=12,"GLB header is truncated");
    let mut header=[0u8;12];reader.read_exact(&mut header)?;
    let declared=u32::from_le_bytes(header[8..12].try_into().unwrap()) as u64;
    ensure!(declared>=12 && declared==length,"GLB header length {declared} does not match the {length}-byte file");
    // Match check_glb: validate every chunk extent before version/type/JSON errors.
    // gltf 1.4 only interprets the first two chunk types, ignoring later chunks.
    let mut chunks=Vec::new();
    let mut reader=std::io::BufReader::new(reader);
    let mut at=12;
    while at<length {
        ensure!(length-at>=8,"GLB chunk header at byte {at} is truncated");
        let mut chunk=[0u8;8];
        // Do not read ahead into JSON or BIN. Later extension chunks can be
        // scanned in buffered windows; seek_relative keeps small skips in
        // memory and seeks over payloads larger than the remaining buffer.
        if chunks.len()<2 {reader.get_mut().read_exact(&mut chunk)?;}
        else {reader.read_exact(&mut chunk)?;}
        let size=u32::from_le_bytes(chunk[..4].try_into().unwrap()) as u64;
        ensure!(size<=length-at-8,"GLB chunk at byte {at} has length {size}, past the declared length {length}");
        if chunks.len()<2 {chunks.push((size,<[u8;4]>::try_from(&chunk[4..]).unwrap()));}
        at+=8+size;
        reader.seek_relative(size as i64)?;
    }
    let current=reader.seek(SeekFrom::End(0))?;
    ensure!(current==length,"GLB header length {declared} does not match the {current}-byte file");
    let version=u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version!=2 {return Err(gltf::Error::Binary(gltf::binary::Error::Version(version)).into());}
    for (index,&(_,kind)) in chunks.iter().enumerate() {
        use gltf::binary::{ChunkType,Error};
        let kind=match &kind {b"JSON"=>ChunkType::Json,b"BIN\0"=>ChunkType::Bin,
            _=>return Err(gltf::Error::Binary(Error::UnknownChunkType(kind)).into())};
        if !matches!((index,kind),(0,ChunkType::Json)|(1,ChunkType::Bin)) {
            return Err(gltf::Error::Binary(Error::ChunkType(kind)).into());
        }
    }
    // Preserve the embedded-JSON parser, including its BOM and normalization
    // behavior, without a placeholder BIN allocation or a second JSON parser.
    let json_length=chunks.first().map(|&(size,_)|size);
    let mut json_glb=header.to_vec();
    if let Some(size)=json_length {
        json_glb.extend((size as u32).to_le_bytes());json_glb.extend(b"JSON");
        json_glb.resize(20+size as usize,0);
        reader.seek(SeekFrom::Start(20))?;reader.get_mut().read_exact(&mut json_glb[20..])?;
    }
    let json_total=json_glb.len() as u32;
    json_glb[8..12].copy_from_slice(&json_total.to_le_bytes());
    Ok((from_slice(&json_glb)?,chunks.get(1).map(|&(size,_)|size)))
}

fn validate_local_asset_path(_path: &Path) -> Result<()> {
    #[cfg(windows)]
    if let Some(std::path::Component::Prefix(prefix)) = _path.components().next() {
        use std::path::Prefix;
        ensure!(matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)),
            "glTF asset must name a local path: {}", _path.display());
    }
    Ok(())
}

pub(crate) fn external(uri: &str, base: &Path) -> Result<Option<std::path::PathBuf>> {
    if uri.starts_with("data:") { return Ok(None); }
    if let Some(path) = uri.strip_prefix("file:") {
        // Keep the existing working-directory-relative file: spelling.
        let path = if !path.starts_with('/') && !Path::new(path).is_absolute() {
            urlencoding::decode(path).context("correct the percent-encoded file URI")?.as_ref().into()
        } else {
            let url = url::Url::parse(uri).context("invalid glTF file URI")?;
            ensure!(url.host_str().is_none_or(|host| host.eq_ignore_ascii_case("localhost")),
                "glTF file URI must name a local path: {uri}");
            url.to_file_path().map_err(|()| anyhow::anyhow!(
                "glTF file URI must name a local path: {uri}"
            ))?
        };
        validate_local_asset_path(&path)?;
        return Ok(Some(path));
    }
    ensure!(!uri.contains(':'), "unsupported glTF URI scheme: {uri}; use a local file or data URI");
    let decoded = urlencoding::decode(uri).context("correct the percent-encoded URI")?;
    let path = Path::new(decoded.as_ref());
    validate_local_asset_path(path)?;
    Ok(Some(base.join(path)))
}

pub(crate) fn file_uri(path: &Path) -> Result<String> {
    let path = std::path::absolute(path)?;
    url::Url::from_file_path(&path)
        .map(String::from)
        .map_err(|()| anyhow::anyhow!("cannot represent {} as a file URI", path.display()))
}

pub(crate) fn external_data(
    uri: &str,
    base: Option<&Path>,
    read: impl FnOnce(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<gltf::buffer::Data> {
    let path = external(uri, base.unwrap_or_else(|| Path::new(".")))?
        .context("external glTF URI requires a path")?;
    // Report a malformed URI even when this import has no filesystem base.
    // A valid URI still needs a base before it can reach the filesystem.
    base.ok_or(gltf::Error::ExternalReferenceInSliceImport)?;
    let mut bytes = read(&path).map_err(gltf::Error::Io)
        .with_context(|| format!("read external asset resource {}", path.display()))?;
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    Ok(gltf::buffer::Data(bytes))
}

/// Check filesystem facts without loading buffer payloads or decoding images.
/// Match gltf's URI resolution and four-byte buffer padding. Missing sampled
/// images retain the installer's magenta substitution; other I/O errors refuse.
fn validate_sources(usage: ImageUse, gltf: &gltf::Document, bin_length: Option<u64>, base: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut errors = Vec::new();
    let mut files = Vec::new();
    for buffer in gltf.buffers() {
        let source = buffer.source();
        let result = (|| -> Result<()> {
            let length = match source {
                gltf::buffer::Source::Uri(uri) => match external(uri, base)? {
                    Some(path) => {
                        // Use the importer's error type, retaining its failure category.
                        let length = crate::asset_revision::regular_size(&path).map_err(|error| {
                            let missing = error.kind() == std::io::ErrorKind::NotFound;
                            let error = anyhow::Error::new(gltf::Error::Io(error));
                            if missing {
                                let field = format!("glTF buffers[{}].uri", buffer.index());
                                let reference = vork_scene::v2::diagnostics::file_reference(&field, uri, &path);
                                error.context(format!("{reference}: restore the buffer file or correct its URI/byteLength"))
                            } else { error }
                        })?;
                        files.push(path);
                        length
                    }
                    None => return Ok(()), // Embedded data is checked when consumed.
                },
                gltf::buffer::Source::Bin => bin_length.context("missing GLB binary chunk")?,
            };
            let padded = length.checked_add(3).context("buffer size overflow")? / 4 * 4;
            ensure!(padded >= buffer.length() as u64,
                "expected {} bytes but received {length} bytes ({} after glTF padding)", buffer.length(), padded);
            Ok(())
        })();
        if let Err(error) = result {
            if error.downcast_ref::<gltf::Error>().is_some_and(|error|
                matches!(error, gltf::Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound)) {
                errors.push(error);
                continue;
            }
            let source = match source { gltf::buffer::Source::Uri(uri) => uri, _ => "GLB binary chunk" };
            errors.push(error.context(format!("glTF buffer {} ({source}): restore the buffer file or correct its URI/byteLength", buffer.index())));
        }
    }
    let images = ImageIndices::for_document(gltf, usage);
    for image in gltf.images().filter(|image| images.slot(image.index()).is_some()) {
        let gltf::image::Source::Uri {uri,..} = image.source() else {continue};
        let result = (|| -> Result<()> {
            let Some(path) = external(uri, base)? else {return Ok(())};
            files.push(path.clone());
            match crate::asset_revision::regular_size(&path) {
                Ok(_) => {},
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
                Err(error) => return Err(gltf::Error::Io(error).into()),
            }
            Ok(())
        })();
        if let Err(error) = result {
            errors.push(error.context(format!("glTF image {} ({uri}): restore the image file or correct its URI", image.index())));
        }
    }
    vork_scene::v2::diagnostics::joined(errors)?;
    Ok(files)
}

/// The document's buffers, read as `gltf::import_buffers` reads them (it checks each
/// holds its declared length), with its panics on malformed URIs reported as errors.
pub(crate) fn buffers(
    document: &gltf::Document,
    base: Option<&Path>,
    blob: Option<Vec<u8>>,
) -> Result<Vec<gltf::buffer::Data>> {
    buffers_in(document, base, blob, &Default::default())
}

pub(crate) fn buffers_in(document: &gltf::Document, base: Option<&Path>, mut blob: Option<Vec<u8>>,
    inputs: &crate::asset_revision::SourceFiles) -> Result<Vec<gltf::buffer::Data>> {
    let bin_length = blob.as_ref().map(|bytes| bytes.len() as u64);
    crate::failure::contain("the glTF buffer reader", || {
        let result = document.buffers().map(|buffer| {
            let data = match buffer.source() {
                gltf::buffer::Source::Uri(uri) if !uri.starts_with("data:") => {
                    external_data(uri, base, |path| match &inputs.export {
                        Some(files) => files.read(path).map(|bytes| bytes.to_vec()),
                        None => std::fs::read(path),
                    })?
                }
                source => gltf::buffer::Data::from_source_and_blob(source, None, &mut blob)?,
            };
            if data.len() < buffer.length() {
                return Err(gltf::Error::BufferLength { buffer: buffer.index(),
                    expected: buffer.length(), actual: data.len() }.into());
            }
            Ok(data)
        }).collect::<Result<Vec<_>>>();
        match result {
            // A sidecar can disappear after admission. Recover its URI and
            // resolved path from the same dependency walk used for admission.
            Err(error) if inputs.export.is_none() && error.downcast_ref::<gltf::Error>().is_some_and(|error|
                matches!(error, gltf::Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound)) => {
                if let Err(diagnostic) = validate_sources(ImageUse::Render, document, bin_length, base.unwrap_or(Path::new(".")))
                    && diagnostic.downcast_ref::<gltf::Error>().is_some_and(|error|
                        matches!(error, gltf::Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound))
                {
                    return Err(diagnostic);
                }
                Err(error)
            }
            result => result,
        }
    })
}

/// The bytes of a bufferView, which `check_document` bounds by its buffer.
pub(crate) fn view_bytes<'a>(
    buffers: &'a [gltf::buffer::Data],
    view: &gltf::buffer::View<'_>,
) -> Result<&'a [u8]> {
    buffers
        .get(view.buffer().index())
        .and_then(|data| data.get(view.offset()..view.offset().checked_add(view.length())?))
        .with_context(|| format!("glTF bufferView {} runs past its buffer", view.index()))
}

/// Checks the GLB header and chunk lengths against the bytes. gltf 1.4.1 subtracts the 12-byte
/// header from the declared length unchecked and allocates the declared length before reading.
fn check_glb(bytes: &[u8]) -> Result<()> {
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize)
    };
    let length = word(8).context("GLB header is truncated")?;
    // The declared length is the whole file; gltf's slice parser reads chunks to the end of the bytes.
    ensure!(
        length >= 12 && length == bytes.len(),
        "GLB header length {length} does not match the {}-byte file",
        bytes.len()
    );
    let mut at = 12;
    while at < length {
        let chunk = word(at)
            .filter(|_| length - at >= 8)
            .with_context(|| format!("GLB chunk header at byte {at} is truncated"))?;
        ensure!(
            chunk <= length - at - 8,
            "GLB chunk at byte {at} has length {chunk}, past the declared length {length}"
        );
        at += 8 + chunk;
    }
    Ok(())
}

/// Parse the core document, with a fallback for extensions that gltf-json
/// cannot represent. Blender's unset texCoord uses the glTF default.
pub(crate) fn from_slice(bytes: &[u8]) -> Result<gltf::Gltf> {
    let text = vork_scene::diagnostics::without_bom(bytes);
    ensure!(!bytes.starts_with(b"Kaydara FBX Binary")
        && !text.trim_ascii_start().starts_with(b"; FBX"),
        "FBX content in a glTF asset. Use the .fbx file extension.");
    let glb = bytes.starts_with(b"glTF");
    let bytes = if glb { bytes } else { vork_scene::diagnostics::without_bom(bytes) };
    // gltf's parser detects GLB again; a BOM must not route binary past check_glb.
    ensure!(glb || !bytes.starts_with(b"glTF"), "a UTF-8 byte-order mark precedes binary glTF");
    if glb {
        check_glb(bytes)?;
    }
    let original = match gltf::Gltf::from_slice(bytes) {
        Ok(gltf) => return check_document(gltf),
        Err(error) => error,
    };
    let (json, blob) = if glb {
        let glb = gltf::binary::Glb::from_slice(bytes)?;
        (glb.json, glb.bin)
    } else {
        (std::borrow::Cow::Borrowed(bytes), None)
    };
    let mut json: serde_json::Value = match serde_json::from_slice(&json) {
        Ok(json) => json,
        Err(_) => return Err(original.into()),
    };
    // gltf-json 1.4 decodes volume through its typed feature but omits it
    // from ENABLED_EXTENSIONS. Vork also handles several OpenPBR extensions itself.
    fn handled_by_vork(name: &str) -> bool {
        name == "KHR_materials_volume" || crate::materials::GLTF_OPENPBR_EXTENSIONS.contains(&name)
    }
    if let Some(required) = json.get("extensionsRequired").and_then(serde_json::Value::as_array) {
        let unsupported = required.iter().filter_map(serde_json::Value::as_str)
            .filter(|name| !gltf::json::extensions::ENABLED_EXTENSIONS.contains(name)
                && !handled_by_vork(name)).collect::<std::collections::BTreeSet<_>>();
        if !unsupported.is_empty() {
            bail!("glTF requires unsupported extension(s): {}. Re-export the asset without these extensions, with core glTF geometry, PNG/JPEG textures and node animation.",
                unsupported.into_iter().collect::<Vec<_>>().join(", "));
        }
    }
    // Pointer channels use path "pointer" and omit node, a shape gltf-json
    // cannot represent. Keep ordinary channels and the original clip indices.
    let mut removed_pointer = false;
    if json.get("extensionsUsed").and_then(serde_json::Value::as_array)
        .is_some_and(|used| used.iter().any(|extension| extension == "KHR_animation_pointer"))
        && let Some(animations) = json.get_mut("animations").and_then(serde_json::Value::as_array_mut)
    {
        for animation in animations {
            if let Some(channels) = animation.get_mut("channels").and_then(serde_json::Value::as_array_mut) {
                let count = channels.len();
                channels.retain(|channel| {
                    channel.pointer("/target/path").and_then(serde_json::Value::as_str) != Some("pointer")
                        || channel.pointer("/target/extensions/KHR_animation_pointer").is_none()
                });
                removed_pointer |= channels.len() != count;
            }
        }
    }
    fn absent_uv(value: &mut serde_json::Value) -> bool {
        let mut changed = false;
        match value {
            serde_json::Value::Object(object) => {
                if object.get("texCoord").and_then(|v| v.as_i64()) == Some(-1) {
                    object.remove("texCoord");
                    changed = true;
                }
                for child in object.values_mut() {
                    changed |= absent_uv(child);
                }
            }
            serde_json::Value::Array(array) => {
                for child in array {
                    changed |= absent_uv(child);
                }
            }
            _ => {}
        }
        changed
    }
    // Validate the rest of the document with the dependency's own checks,
    // then restore the declaration so snapshot export retains it.
    let mut original_required = None;
    if let Some(required) = json.get_mut("extensionsRequired").and_then(|v| v.as_array_mut())
        && required.iter().any(|e| e.as_str().is_some_and(handled_by_vork))
    {
        original_required = Some(serde_json::from_value::<Vec<String>>(required.clone().into())?);
        required.retain(|e| !e.as_str().is_some_and(handled_by_vork));
    }
    if !(absent_uv(&mut json) | original_required.is_some() | removed_pointer) {
        return Err(original.into());
    }
    let mut gltf = gltf::Gltf::from_slice(&serde_json::to_vec(&json)?)?;
    if let Some(required) = original_required {
        let mut root = gltf.document.into_json();
        root.extensions_required = required;
        gltf.document = gltf::Document::from_json_without_validation(root);
    }
    gltf.blob = blob.map(std::borrow::Cow::into_owned);
    check_document(gltf)
}

fn check_node_forest(document: &gltf::Document) -> Result<()> {
    // Validate every component, including nodes outside the selected scene.
    // An explicit DFS stack also keeps validation safe for deep hierarchies.
    let node_count = document.nodes().len();
    let mut state = vec![0u8; node_count];
    let mut has_parent = vec![false; node_count];
    let mut stack = Vec::new();
    for root in document.nodes() {
        stack.push((root, false));
        while let Some((node, leaving)) = stack.pop() {
            let index = node.index();
            if leaving {
                state[index] = 2;
                continue;
            }
            ensure!(state[index] != 1, "glTF node hierarchy contains a cycle at node {index}");
            if state[index] == 2 {
                continue;
            }
            state[index] = 1;
            stack.push((node.clone(), true));
            for child in node.children() {
                let child_index = child.index();
                ensure!(!has_parent[child_index],
                    "glTF node {child_index} has more than one incoming child edge");
                has_parent[child_index] = true;
                stack.push((child, false));
            }
        }
    }
    let mut last_root_scene = vec![None; node_count];
    for scene in document.scenes() {
        let scene_index = scene.index();
        for root in scene.nodes() {
            let index = root.index();
            ensure!(!has_parent[index], "glTF scene {scene_index} root node {index} has a parent");
            ensure!(last_root_scene[index] != Some(scene_index),
                "glTF scene {scene_index} lists root node {index} more than once");
            last_root_scene[index] = Some(scene_index);
        }
    }
    Ok(())
}

/// gltf-json validates indices and byteStride's range but none of the following:
/// the node forest, image sources (`Image::source` unwraps a missing uri or mimeType),
/// accessor types per use (gltf's readers match only the types glTF allows, else
/// `unreachable!`), byteStride against the element, and views and accessors
/// against the bytes they address (refused rather than let gltf's readers drop
/// truncated data). Every importer's document passes here: glTF files, and the
/// FBX and OpenUSD lowerings, so install can rely on these rules.
fn check_document(gltf: gltf::Gltf) -> Result<gltf::Gltf> {
    check_node_forest(&gltf.document)?;
    check_accessor_types(&gltf.document)?;
    for (index, image) in gltf.document.as_json().images.iter().enumerate() {
        match (&image.buffer_view, &image.uri) {
            (Some(_), _) => ensure!(
                image.mime_type.is_some(),
                "glTF image {index} is stored in a bufferView without the required mimeType"
            ),
            (None, Some(_)) => {}
            (None, None) => bail!("glTF image {index} has neither a uri nor a bufferView"),
        }
    }
    for view in gltf.views() {
        let buffer = view.buffer();
        ensure!(
            view.offset().checked_add(view.length()).is_some_and(|end| end <= buffer.length()),
            "glTF bufferView {} ({} bytes at offset {}) runs past buffer {} ({} bytes)",
            view.index(),
            view.length(),
            view.offset(),
            buffer.index(),
            buffer.length()
        );
    }
    // Elements an accessor (or a sparse index/value list) reads from its view.
    let within = |what: String, view: gltf::buffer::View, offset: usize, count: usize, size: usize| {
        let stride = view.stride().unwrap_or(size);
        ensure!(stride >= size, "glTF {what}: byteStride {stride} is smaller than its {size}-byte element");
        ensure!(count > 0, "glTF {what} has no elements");
        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(offset))
            .and_then(|start| start.checked_add(size));
        ensure!(
            end.is_some_and(|end| end <= view.length()),
            "glTF {what}: {count} elements of {size} bytes at offset {offset}, stride {stride}, run past bufferView {} ({} bytes)",
            view.index(),
            view.length()
        );
        Ok(())
    };
    for accessor in gltf.accessors() {
        let index = accessor.index();
        if let Some(sparse) = accessor.sparse() {
            let (indices, values) = (sparse.indices(), sparse.values());
            ensure!(
                indices.view().stride().is_none() && values.view().stride().is_none(),
                "glTF accessor {index} sparse views must not declare byteStride"
            );
            within(format!("accessor {index} sparse indices"), indices.view(), indices.offset(), sparse.count(), indices.index_type().size())?;
            within(format!("accessor {index} sparse values"), values.view(), values.offset(), sparse.count(), accessor.size())?;
        }
        if let Some(view) = accessor.view() {
            within(format!("accessor {index}"), view, accessor.offset(), accessor.count(), accessor.size())?;
        }
    }
    Ok(gltf)
}

/// The accessor types glTF 2.0 allows for each use; gltf's readers assume them.
fn check_accessor_types(document: &gltf::Document) -> Result<()> {
    use gltf::accessor::{DataType::*, Dimensions::*};
    use gltf::{Semantic, animation::Property};
    let check = |what: &str,
                 accessor: gltf::Accessor,
                 dimensions: &[gltf::accessor::Dimensions],
                 types: &[gltf::accessor::DataType]| {
        ensure!(
            dimensions.contains(&accessor.dimensions()) && types.contains(&accessor.data_type()),
            "glTF {what}: accessor {} is {:?} {:?}; glTF allows {dimensions:?} of {types:?}",
            accessor.index(),
            accessor.dimensions(),
            accessor.data_type()
        );
        Ok(())
    };
    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            let what = format!("mesh {} primitive {}", mesh.index(), primitive.index());
            if let Some(indices) = primitive.indices() {
                check(&format!("{what} indices"), indices, &[Scalar], &[U8, U16, U32])?;
            }
            // glTF requires every attribute and morph target of a primitive to
            // hold one element per vertex; install reads them by vertex index.
            // This walk is the one owner of that rule for every importer. A
            // wrong type anywhere in the primitive is reported before a count.
            let vertices = primitive.get(&Semantic::Positions).map(|positions| positions.count());
            let mut miscounted = None;
            let mut per_vertex = |name: &dyn std::fmt::Display, accessor: &gltf::Accessor| {
                if miscounted.is_none() && vertices.is_some_and(|vertices| accessor.count() != vertices) {
                    miscounted = Some(anyhow::anyhow!(
                        "glTF {what} {name}: accessor {} has {} elements for {} vertices; glTF requires one per vertex",
                        accessor.index(),
                        accessor.count(),
                        vertices.unwrap_or_default()
                    ));
                }
            };
            for (semantic, accessor) in primitive.attributes() {
                let allowed: Option<(&[_], &[_])> = match semantic {
                    Semantic::Positions | Semantic::Normals => Some((&[Vec3], &[F32])),
                    Semantic::Tangents => Some((&[Vec4], &[F32])),
                    Semantic::Colors(_) => Some((&[Vec3, Vec4], &[U8, U16, F32])),
                    Semantic::TexCoords(_) => Some((&[Vec2], &[U8, U16, F32])),
                    Semantic::Joints(_) => Some((&[Vec4], &[U8, U16])),
                    Semantic::Weights(_) => Some((&[Vec4], &[U8, U16, F32])),
                    // Application attributes: install checks the types it reads.
                    _ => None,
                };
                if let Some((dimensions, types)) = allowed {
                    check(&format!("{what} {semantic:?}"), accessor.clone(), dimensions, types)?;
                }
                per_vertex(&format_args!("{semantic:?}"), &accessor);
            }
            for (target, morph) in primitive.morph_targets().enumerate() {
                for (name, accessor) in [("POSITION", morph.positions()), ("NORMAL", morph.normals()), ("TANGENT", morph.tangents())] {
                    let Some(accessor) = accessor else { continue };
                    check(&format!("{what} morph target {target}"), accessor.clone(), &[Vec3], &[F32])?;
                    per_vertex(&format_args!("morph target {target} {name}"), &accessor);
                }
            }
            if let Some(error) = miscounted {
                return Err(error);
            }
        }
    }
    for animation in document.animations() {
        for channel in animation.channels() {
            let what = format!("animation {} channel {}", animation.index(), channel.index());
            let sampler = channel.sampler();
            check(&format!("{what} input"), sampler.input(), &[Scalar], &[F32])?;
            let (dimensions, types): (&[_], &[_]) = match channel.target().property() {
                Property::Translation | Property::Scale => (&[Vec3], &[F32]),
                Property::Rotation => (&[Vec4], &[I8, U8, I16, U16, F32]),
                Property::MorphTargetWeights => (&[Scalar], &[I8, U8, I16, U16, F32]),
            };
            check(&format!("{what} output"), sampler.output(), dimensions, types)?;
        }
    }
    for skin in document.skins() {
        if let Some(matrices) = skin.inverse_bind_matrices() {
            let (index, count, joints) = (matrices.index(), matrices.count(), skin.joints().len());
            check(&format!("skin {} inverse bind matrices", skin.index()), matrices, &[Mat4], &[F32])?;
            ensure!(
                count >= joints,
                "glTF skin {}: inverse bind matrices accessor {index} has {count} elements for {joints} joints; glTF requires one per joint",
                skin.index()
            );
        }
    }
    Ok(())
}

use super::*;
use crate::install::Draw;

pub(crate) fn is_triangle_primitive(primitive: &gltf::Primitive<'_>) -> bool {
    use gltf::mesh::Mode::*;
    matches!(primitive.mode(), Triangles | TriangleStrip | TriangleFan)
}

/// The number of output triangles for a validated triangle primitive.
pub(crate) fn triangle_count(mode: gltf::mesh::Mode, indices: usize) -> Result<usize> {
    use gltf::mesh::Mode::*;
    match mode {
        Triangles => {
            ensure!(indices % 3 == 0, "invalid glTF {mode:?} indices");
            Ok(indices / 3)
        }
        TriangleStrip | TriangleFan => {
            ensure!(indices >= 3, "invalid glTF {mode:?} indices");
            Ok(indices - 2)
        }
        _ => bail!("unsupported glTF primitive mode {mode:?}"),
    }
}

/// Map an output triangle to indices in the source stream, including its winding.
pub(crate) fn triangle_corners(mode: gltf::mesh::Mode, triangle: usize) -> [usize; 3] {
    use gltf::mesh::Mode::*;
    match mode {
        Triangles => [triangle * 3, triangle * 3 + 1, triangle * 3 + 2],
        TriangleStrip if triangle % 2 == 0 => [triangle, triangle + 1, triangle + 2],
        TriangleStrip => [triangle + 1, triangle, triangle + 2],
        TriangleFan => [0, triangle + 1, triangle + 2],
        _ => unreachable!("triangle mode was checked"),
    }
}

pub(crate) struct TrianglePositions {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl TrianglePositions {
    pub fn read(primitive: &gltf::Primitive<'_>, buffers: &[gltf::buffer::Data]) -> Result<Self> {
        use gltf::mesh::Mode::*;
        let mode = primitive.mode();
        ensure!(is_triangle_primitive(primitive), "unsupported glTF primitive mode {mode:?}");
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let positions: Vec<_> = reader
            .read_positions()
            .context("mesh missing POSITION")?
            .collect();
        let indices: Vec<_> = reader
            .read_indices()
            .map(|indices| indices.into_u32().collect())
            .unwrap_or_else(|| (0..positions.len() as u32).collect());
        let count = triangle_count(mode, indices.len())?;
        ensure!(
            indices.iter().all(|&index| (index as usize) < positions.len()),
            "invalid glTF {mode:?} indices"
        );
        let indices = if mode == Triangles {
            indices
        } else {
            (0..count).flat_map(|i| triangle_corners(mode, i).map(|corner| indices[corner])).collect()
        };
        Ok(Self { positions, indices })
    }
}

/// Preorder of the glTF scene installed for a placement, with each node's depth.
pub(crate) struct SelectedNodes(Vec<(usize, usize)>);

impl SelectedNodes {
    pub(crate) fn new(doc: &gltf::Document) -> Result<Self> {
        let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("glTF has no scene")?;
        let mut stack: Vec<_> = scene.nodes().map(|node| (node.index(), 0)).collect();
        stack.reverse();
        let mut nodes = Vec::new();
        while let Some((index, depth)) = stack.pop() {
            nodes.push((index, depth));
            if let Some(children) = &doc.as_json().nodes[index].children {
                stack.extend(children.iter().rev().map(|child| (child.value(), depth + 1)));
            }
        }
        Ok(Self(nodes))
    }

    pub(super) fn nodes<'a>(&'a self, doc: &'a gltf::Document) -> impl Iterator<Item = (gltf::Node<'a>, usize)> {
        self.0.iter().map(|&(index, depth)| (doc.nodes().nth(index).unwrap(), depth))
    }

    pub(crate) fn primitives<'a>(&'a self, doc: &'a gltf::Document)
        -> impl Iterator<Item = (usize, gltf::Primitive<'a>)>
    {
        self.nodes(doc).flat_map(|(node, _)| {
            let index = node.index();
            node.mesh().into_iter().flat_map(move |mesh| mesh.primitives().filter(is_triangle_primitive).map(move |p| (index, p)))
        })
    }
}

pub(crate) struct GeometryUpload<'a> {
    pub(crate) node_name: &'a str,
    pub(crate) simulated_visuals: Option<&'a SimulatedVisuals>,
    pub(crate) attribute_names: &'a [String],
    pub(crate) evaluated_layout: bool,
    pub(crate) stream_layout: bool,
    /// Per material: alpha-tested in a ray scene (empty without ray techniques).
    pub(crate) asset: Option<usize>,
    pub(crate) animated: bool,
    pub(crate) usd: bool,
    pub(crate) r: &'a Renderer,
    /// The scene traces rays, so geometry buffers are also BLAS inputs.
    pub(crate) rays: bool,
    pub(crate) retained: bool,
    pub(crate) buffers: &'a [gltf::buffer::Data],
    pub(crate) draws: &'a mut Vec<Draw>,
    pub(crate) object: u32,
    pub(crate) node_slots: &'a NodeMaterialSlots,
    pub(crate) material_map: &'a [usize],
    pub(crate) materials: &'a [materials::PendingMaterial],
    pub(crate) default: usize,
    pub(crate) pages: &'a mut GeometryPages,
    pub(crate) placeholder: &'a wgpu::Buffer,
    pub(crate) min: &'a mut Vec3,
    pub(crate) max: &'a mut Vec3,
    pub(crate) rigid_primitives: &'a mut std::collections::HashMap<(usize, usize, [u32; 2]), usize>,
    pub(crate) path: NodePath,
}
/// A draw's glTF ancestry. Each node links to its parent's path, so a chain
/// of nested meshes keeps one link per node instead of a copy of every
/// ancestor per draw.
#[derive(Clone, Default)]
pub(crate) struct NodePath(Option<std::sync::Arc<NodeLink>>);

struct NodeLink {
    parent: NodePath,
    node: (usize, String),
    len: usize,
}

impl Drop for NodeLink {
    // Unlink iteratively: a deep chain would otherwise drop recursively.
    fn drop(&mut self) {
        let mut parent = self.parent.0.take();
        while let Some(link) = parent {
            parent = match std::sync::Arc::try_unwrap(link) {
                Ok(mut link) => link.parent.0.take(),
                Err(_) => None,
            };
        }
    }
}

impl NodePath {
    pub(crate) fn child(&self, index: usize, name: String) -> Self {
        Self(Some(std::sync::Arc::new(NodeLink { parent: self.clone(), node: (index, name), len: self.len() + 1 })))
    }
    pub(crate) fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |link| link.len)
    }
    /// The draw's own node.
    pub(crate) fn last(&self) -> Option<&(usize, String)> {
        self.0.as_deref().map(|link| &link.node)
    }
    /// The draw's node, then each ancestor up to the root.
    pub(crate) fn ancestors(&self) -> impl Iterator<Item = &(usize, String)> {
        std::iter::successors(self.0.as_deref(), |link| link.parent.0.as_deref()).map(|link| {
            #[cfg(test)]
            LINK_VISITS.with(|visits| visits.set(visits.get() + 1));
            &link.node
        })
    }
    /// Root first.
    pub(crate) fn nodes(&self) -> Vec<&(usize, String)> {
        let mut nodes = self.ancestors().collect::<Vec<_>>();
        nodes.reverse();
        nodes
    }
    /// Identifies this node's link: draws of one imported node share it.
    /// Zero for the empty path.
    pub(crate) fn identity(&self) -> usize {
        self.0.as_ref().map_or(0, |link| std::sync::Arc::as_ptr(link) as usize)
    }
}

/// A value each imported node inherits from its ancestors, resolved once per
/// node, parent first, however many draws share that ancestry. Resolving a
/// draw walks only the links not resolved yet, so a set of draws costs one
/// step per distinct node plus one per draw.
pub(crate) struct Inherited<T> {
    /// By (scope, link identity). The held link keeps its address from being reused.
    values: std::collections::HashMap<(usize, usize), (std::sync::Arc<NodeLink>, T)>,
}

impl<T> Default for Inherited<T> {
    fn default() -> Self {
        Self { values: Default::default() }
    }
}

impl<T: Clone> Inherited<T> {
    /// `path`'s value in `scope` (the vork node whose overrides apply): `root`
    /// above the imported root, then `step(parent value, node's own path)` down
    /// to the draw's node.
    pub(crate) fn resolve<E>(
        &mut self,
        scope: usize,
        path: &NodePath,
        root: impl FnOnce() -> Result<T, E>,
        mut step: impl FnMut(&T, &NodePath) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut pending = Vec::new();
        let mut link = path.0.as_ref();
        let mut value = loop {
            let Some(current) = link else { break root()? };
            #[cfg(test)]
            LINK_VISITS.with(|visits| visits.set(visits.get() + 1));
            if let Some((_, value)) = self.values.get(&(scope, std::sync::Arc::as_ptr(current) as usize)) {
                break value.clone();
            }
            pending.push(current);
            link = current.parent.0.as_ref();
        };
        for current in pending.into_iter().rev() {
            value = step(&value, &NodePath(Some(current.clone())))?;
            self.values.insert(
                (scope, std::sync::Arc::as_ptr(current) as usize),
                (current.clone(), value.clone()),
            );
        }
        Ok(value)
    }
}

#[cfg(test)]
thread_local! {
    /// Ancestry links walked on this thread, so tests can bound the work a
    /// deep chain costs.
    pub(crate) static LINK_VISITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl FromIterator<(usize, String)> for NodePath {
    /// From the root down.
    fn from_iter<I: IntoIterator<Item = (usize, String)>>(nodes: I) -> Self {
        nodes.into_iter().fold(Self::default(), |path, (index, name)| path.child(index, name))
    }
}

impl PartialEq for NodePath {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) if std::sync::Arc::ptr_eq(a, b) => true,
            _ => self.len() == other.len() && self.ancestors().eq(other.ancestors()),
        }
    }
}
impl Eq for NodePath {}
impl std::fmt::Debug for NodePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.nodes()).finish()
    }
}

/// Joint influence sets must be paired and numbered from zero (JOINTS_0 and
/// WEIGHTS_0 up to JOINTS_n-1 and WEIGHTS_n-1). Checked before the per-vertex
/// influence table is sized, so a high set number cannot size it alone.
fn influence_sets(semantics: impl Iterator<Item = gltf::Semantic>) -> Result<usize> {
    let (mut joints, mut weights) = (Vec::new(), Vec::new());
    for semantic in semantics {
        match semantic {
            gltf::Semantic::Joints(set) => joints.push(set),
            gltf::Semantic::Weights(set) => weights.push(set),
            _ => {}
        }
    }
    joints.sort_unstable();
    weights.sort_unstable();
    for (expected, &set) in joints.iter().enumerate() {
        ensure!(set as usize == expected, "skin influence set JOINTS_{expected} is missing (the mesh names JOINTS_{set}); number the sets from 0 without gaps");
    }
    ensure!(joints == weights, "skin influence sets must pair JOINTS_n with WEIGHTS_n (JOINTS {joints:?}, WEIGHTS {weights:?})");
    Ok(joints.len())
}

/// Packed geometry is a storage binding for camera and ray-hit reconstruction,
/// even when the same allocation also feeds vertex/index fetch.
pub(crate) fn admit_geometry_streams(limits: &wgpu::Limits, node_name: &str, bytes: [u64; 3]) -> Result<u64> {
    let limit = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
    for (name, demand) in ["geometry vertices", "geometry attributes", "geometry indices"].into_iter().zip(bytes) {
        crate::gpu_memory::storage_binding(limits, name, demand, "reduce the geometry buffer size")
            .with_context(|| format!("node {node_name:?}, geometry upload"))?;
    }
    Ok(limit)
}
/// Expanded points own exact-sized pages. Only the remaining pages participate
/// in the ordinary mesh packing search.
#[derive(Default)]
pub(crate) struct GeometryPages {
    pub(crate) pages: Vec<crate::geometry::GeometryPage>,
    reusable: Vec<usize>,
}

impl GeometryPages {
    fn pack(
        &mut self, layout: crate::geometry::VertexLayout, vertices: Vec<u8>, attributes: Vec<u8>,
        indices: &[u32], limit: usize, expanded_points: bool,
    ) -> (usize, u64, u64) {
        use crate::geometry::GeometryPage;
        if expanded_points {
            let page = self.pages.len();
            self.pages.push(GeometryPage { layout, vertices, attributes, indices: indices.to_vec() });
            return (page, 0, 0);
        }
        let page = self.reusable.iter().rev().copied().find(|&index| {
            let page = &self.pages[index];
            page.layout == layout
                && page.vertices.len() + vertices.len() <= limit
                && page.attributes.len() + attributes.len() <= limit
                && (page.indices.len() + indices.len()) * 4 <= limit
        }).unwrap_or_else(|| {
            let index = self.pages.len();
            self.pages.push(GeometryPage::new(layout));
            self.reusable.push(index);
            index
        });
        let data = &mut self.pages[page];
        let vertex_offset = data.vertices.len() as u64;
        let index_offset = (data.indices.len() * 4) as u64;
        data.vertices.extend_from_slice(&vertices);
        data.attributes.extend_from_slice(&attributes);
        data.indices.extend_from_slice(indices);
        (page, vertex_offset, index_offset)
    }
}

impl GeometryUpload<'_> {
    fn material_id(&self, node: usize, source: Option<usize>) -> usize {
        self.node_slots.slot(node, source).map_or(self.default, |slot| self.material_map[slot])
    }

    pub(crate) fn upload(
        &mut self,
        geometry: &std::sync::Arc<crate::geometry::Geometry>,
        expanded_points: Option<(&crate::points::ExpandedMemory, &mut crate::points::ExpandedBudget)>,
        deform: Option<Deform>,
        material: usize,
        node: (usize, String),
        local: Mat4,
    ) -> Result<()> {
        // Deformation, subdivision and displacement retain source vertex identity.
        // Rigid animated instances can share the immutable indexed mesh normally.
        // Streams with more corners than vertices already provide index reuse.
        // Do not rehash their complete tuples on every install: large imported
        // meshes commonly have no further duplicates, so that only adds startup.
        let indexed = if expanded_points.is_none() && deform.is_none() && !self.evaluated_layout && geometry.refinement.is_none()
            && geometry.indices.len() <= geometry.vertices.len() {
            geometry.indexed().map(std::sync::Arc::new)
        } else { None };
        let geometry = indexed.as_ref().unwrap_or(geometry);
        let crate::geometry::Geometry {
            vertices,
            indices,
            bounds,
            uv_sets,
            attributes,
            ..
        } = geometry.as_ref();
        let bounds = *bounds;
        let layout = expanded_points.as_ref().map(|(memory, _)| memory.layout).unwrap_or_else(|| {
            let has_points = !geometry.point_centers.is_empty();
            let full_layout = self.stream_layout || (self.evaluated_layout && has_points);
            let mut layout = crate::geometry::VertexLayout::for_vertices(vertices, deform.is_some() || self.evaluated_layout)
                .with_geometry_attributes(full_layout, self.stream_layout || geometry.refinement.is_some(),
                    self.attribute_names, |name| attributes.contains_key(name));
            layout.points = full_layout && has_points;
            layout
        });
        if vertices.is_empty() || indices.is_empty() {
            return Ok(());
        }

        let is_expanded_points = expanded_points.is_some();
        if let Some((memory, budget)) = expanded_points {
            budget.admit_upload(self.node_name, memory,
                crate::subdivision::host_headroom(), || crate::residency::available(&self.r.device), self.r.device_memory)?;
        }

        let point_count = if geometry.shared_point_shape { geometry.point_centers.len() } else { 1 };
        let (virtual_vertices, virtual_indices) = if geometry.adaptive_point_lod {
            let template = crate::points::adaptive_template();
            (
                u32::try_from(template.rt_vtx_count.checked_mul(point_count).context("point vertex count overflow")?)
                    .with_context(|| format!("node {:?}: adaptive point geometry ({point_count} points) exceeds u32 vertex count; reduce point count", self.node_name))?,
                u32::try_from(template.rt_idx_count.checked_mul(point_count).context("point index count overflow")?)
                    .with_context(|| format!("node {:?}: adaptive point geometry ({point_count} points) exceeds u32 index count; reduce point count", self.node_name))?,
            )
        } else {
            (
                u32::try_from(vertices.len().checked_mul(point_count).context("point vertex count overflow")?)
                    .with_context(|| format!("node {:?}: expanded point geometry ({point_count} points, {} vertices per point) exceeds u32 vertex count; reduce geometry density or point count", self.node_name, vertices.len()))?,
                u32::try_from(indices.len().checked_mul(point_count).context("point index count overflow")?)
                    .with_context(|| format!("node {:?}: expanded point geometry ({point_count} points, {} indices per point) exceeds u32 index count; reduce geometry density or point count", self.node_name, indices.len()))?,
            )
        };
        let streams = layout.stream_bytes(vertices.len(), indices.len())?;
        let binding_limit = admit_geometry_streams(&self.r.device.limits(), self.node_name, streams)?;
        let shape_attributes = Default::default();
        let (packed_vertices, mut packed_attributes) = layout.pack(
            vertices, self.attribute_names,
            if geometry.shared_point_shape { &shape_attributes } else { attributes },
        );
        // A packed page can move when another mesh is inserted. A built static
        // BLAS depends on its triangle inputs, independently of their page.
        let triangle_source = (self.retained && self.rays && !layout.deform).then(|| {
            let mut hash = blake3::Hasher::new();
            hash.update(&(packed_vertices.len() as u64).to_le_bytes());
            hash.update(&packed_vertices);
            hash.update(bytemuck::cast_slice(indices));
            hash.finalize()
        });
        let (vertex_buffer, index_buffer, geometry_page, vertex_offset, index_offset) =
            if !layout.deform {
                // Bound upload allocations; a scene can exceed one
                // device buffer even when each primitive fits.
                let limit = binding_limit.min(constants::STATIC_GEOMETRY_PAGE_BYTES) as usize;
                let (page, vertex_offset, index_offset) = self.pages.pack(
                    layout, packed_vertices, std::mem::take(&mut packed_attributes), indices, limit, is_expanded_points,
                );
                (
                    self.placeholder.clone(),
                    self.placeholder.clone(),
                    Some(page),
                    vertex_offset,
                    index_offset,
                )
            } else {
                (
                    init(
                        &self.r.device,
                        "deform raster vertices",
                        &packed_vertices,
                        // Evaluated layout is asset-wide: rigid siblings still
                        // build static BLASes from this imported vertex buffer.
                        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE
                            | crate::rt::geometry_usage(self.rays),
                    ),
                    init(
                        &self.r.device,
                        "indices",
                        bytemuck::cast_slice(&indices),
                        wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE
                            | if geometry.shared_point_shape { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() }
                            | crate::rt::geometry_usage(self.rays),
                    ),
                    None,
                    0,
                    0,
                )
            };
        *self.min = self.min.min(bounds.0);
        *self.max = self.max.max(bounds.1);
        self.draws.push(Draw {
            curves: None,
            curve_attribute_stride: 0,
            procedural_points: None,
            pulled_points: geometry.shared_point_shape,
            adaptive_point_lod: geometry.adaptive_point_lod,
            point_placement: None,
            implicit: None,
            sort_order: 0,
            vertices: vertex_buffer,
            attributes: if !layout.deform {
                self.placeholder.clone()
            } else {
                init(
                    &self.r.device,
                    "immutable vertex attributes",
                    &packed_attributes,
                    // Ray hits read attribute streams in place (rt::hit_record).
                    wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
                )
            },
            layout,
            uv_sets: *uv_sets,
            // The CPU mesh is immutable. Evaluated draws own separate vertex
            // buffers, which identify their mutable displacement state.
            exit_geometry: Some(std::sync::Arc::clone(geometry)),
            exit_bvh: None,
            indices: index_buffer,
            refit_indices: None,
            geometry_page,
            triangle_source,
            vertex_offset,
            index_offset,
            count: virtual_indices,
            vertex_count: virtual_vertices,
            computed: false,
            ray_nonopaque: false,
            ray_corners: None,
            material,
            material_slot: None,
            object: self.object,
            instances: self.object..self.object + 1,
            sort_stride: 1,
            local,
            gltf_node: node,
            gltf_path: self.path.clone(),
            primitive_start: 0,
            generated_bounds: bounds,
            center: (bounds.0 + bounds.1) * 0.5,
            bounds,
            deform,
            displacement: None,
            final_stage: None,
            displacement_leader: None,
        });
        Ok(())
    }

    pub(crate) fn upload_selected(&mut self, doc: &gltf::Document, selected: &SelectedNodes) -> Result<()> {
        let mut stack: Vec<(NodePath, Mat4)> = Vec::new();
        for (node, depth) in selected.nodes(doc) {
            stack.truncate(depth);
            let (path, parent) = stack.last().cloned().unwrap_or((NodePath::default(), Mat4::IDENTITY));
            let world = transform(parent, Mat4::from_cols_array_2d(&node.transform().matrix()));
            self.path = path.child(node.index(), node.name().unwrap_or("").to_owned());
            stack.push((self.path.clone(), world));
            self.upload_node(node, world)?;
        }
        self.path = NodePath::default();
        Ok(())
    }

    fn upload_node(&mut self, node: gltf::Node<'_>, transform: Mat4) -> Result<()> {
        if let Some(mesh) = node.mesh() {
            // Every rigid mesh retains its source object frame, including a
            // single-use mesh. Baking its node transform into vertices changes
            // Object/Normal/Generated coordinates seen by surface programs.
            // Animated nodes retain their deformation binding.
            let shared = !self.animated
                && node.skin().is_none()
                && mesh.primitives().filter(is_triangle_primitive).all(|p| p.morph_targets().len() == 0);
            let draw_start = self.draws.len();
            for prim in mesh.primitives().filter(is_triangle_primitive) {
                let material = self.material_id(node.index(), prim.material().index());
                let uv_sources = self.materials[material].uv_sources;
                // USD keeps composed bindings per occurrence. Independently
                // bound prototype meshes still reference the same accessors.
                let key = if self.usd {
                    (usize::MAX, prim.get(&gltf::Semantic::Positions).context("USD primitive positions")?.index(), uv_sources)
                } else {
                    (mesh.index(), prim.index(), uv_sources)
                };
                let simulated_visual = self.simulated_visuals.and_then(|paths| paths.get(node.name().unwrap_or("")));
                let reusable = shared && simulated_visual.is_none();
                if reusable && let Some(&index) = self.rigid_primitives.get(&key) {
                    let mut draw = self.draws[index].clone();
                    draw.material = material;
                    draw.material_slot = prim.material().index();
                    draw.local = transform;
                    draw.object = self.object;
                    draw.instances = self.object..self.object + 1;
                    draw.gltf_node = (node.index(), node.name().unwrap_or("").to_owned());
                    draw.gltf_path.clone_from(&self.path);
                    *self.min = self.min.min(draw.bounds.0);
                    *self.max = self.max.max(draw.bounds.1);
                    self.draws.push(draw);
                    continue;
                }
                let TrianglePositions { positions, indices } = TrianglePositions::read(&prim, self.buffers)?;
                let reader = prim.reader(|b| Some(&self.buffers[b.index()]));
                let supplied_normals = reader.read_normals();
                let generate_flat = supplied_normals.is_none();
                let normals = supplied_normals.map(|values|values.collect::<Vec<_>>())
                    .unwrap_or_else(||vec![[0.;3];positions.len()]);
                let mut uv = vec![[[0.; 2]; 2]; positions.len()];
                let mut uv_sets = 0;
                for (set, source) in uv_sources.into_iter().enumerate() {
                    if let Some(values) = reader.read_tex_coords(source) {
                        for (uv, value) in uv.iter_mut().zip(values.into_f32()) {
                            uv[set as usize] = value;
                        }
                        uv_sets |= 1 << set;
                    }
                }
                let colors = reader
                    .read_colors(0)
                    .map(|c| c.into_rgba_f32().collect::<Vec<_>>())
                    .unwrap_or_else(|| vec![[1.; 4]; positions.len()]);
                let tangents = reader
                    .read_tangents()
                    .map(|v| v.collect::<Vec<_>>())
                    .unwrap_or_else(|| vec![[0.; 4]; positions.len()]);
                let mut bound_attributes=vork_std::modelling::Named::default();
                for name in self.attribute_names {
                    let Some((semantic,accessor))=prim.attributes().find(|(s,_)|s.to_string()==*name) else {continue;};
                    let values:Vec<[f32;4]>=match semantic {
                        gltf::Semantic::Colors(set)=>reader.read_colors(set).context("colour attribute")?.into_rgba_f32().collect(),
                        gltf::Semantic::TexCoords(set)=>reader.read_tex_coords(set).context("UV attribute")?.into_f32().map(|v|[v[0],v[1],0.,0.]).collect(),
                        _=>{
                            ensure!(accessor.data_type()==gltf::accessor::DataType::F32,"attribute {name}: expected floating-point data");
                            let buffer=|b:gltf::Buffer|Some(&self.buffers[b.index()].0[..]);
                            match accessor.dimensions() {
                                gltf::accessor::Dimensions::Scalar=>gltf::accessor::Iter::<f32>::new(accessor,buffer).context("scalar attribute")?.map(|v|[v,0.,0.,0.]).collect(),
                                gltf::accessor::Dimensions::Vec2=>gltf::accessor::Iter::<[f32;2]>::new(accessor,buffer).context("float2 attribute")?.map(|v|[v[0],v[1],0.,0.]).collect(),
                                gltf::accessor::Dimensions::Vec3=>gltf::accessor::Iter::<[f32;3]>::new(accessor,buffer).context("float3 attribute")?.map(|v|[v[0],v[1],v[2],0.]).collect(),
                                gltf::accessor::Dimensions::Vec4=>gltf::accessor::Iter::<[f32;4]>::new(accessor,buffer).context("float4 attribute")?.collect(),
                                _=>anyhow::bail!("attribute {name}: only float through float4 are supported"),
                            }
                        }
                    };
                    bound_attributes.insert(name.clone(),values);
                }
                let source_count = positions.len();
                // Keep the packed local stream through deformation-source upload and
                // final transformation. Only omitted normals need corner expansion.
                let source_indices = generate_flat.then(||indices.clone());
                let source_index = |i: usize| source_indices.as_ref().map_or(i, |indices|indices[i] as usize);
                let vertices: Vec<_> = positions.into_iter().zip(normals).zip(uv).zip(colors).zip(tangents)
                    .map(|((((position,normal),uv),color),tangent)| Vertex {
                        POSITION:position,NORMAL:normal,TEXCOORD_0:uv[0],TEXCOORD_1:uv[1],pad:[0.;2],COLOR_0:color,TANGENT:tangent,
                    }).collect();
                let (local_vertices,indices,bound_attributes) = if generate_flat {
                    let mut local=crate::geometry::Geometry::new(vertices,indices,uv_sets);
                    local.attributes=bound_attributes;
                    local.flat_normals()?;
                    (local.vertices,local.indices,local.attributes)
                } else {(vertices,indices,bound_attributes)};
                let mut deform = if self.animated
                    || node.skin().is_some()
                    || prim.morph_targets().len() > 0
                {
                    let joint_count = node.skin().map_or(1, |s| s.joints().len());
                    ensure!(joint_count > 0, "skin has no joints");
                    let sets = if node.skin().is_some() {
                        influence_sets(prim.attributes().map(|(semantic, _)| semantic))?
                    } else {
                        1
                    };
                    ensure!(sets > 0, "skinned mesh requires joint influences");
                    let influence_bytes = (local_vertices.len() as u64)
                        .checked_mul(sets as u64)
                        .and_then(|n| n.checked_mul(std::mem::size_of::<Influence>() as u64))
                        .context("joint influence byte demand overflow")?;
                    crate::gpu_memory::storage_binding(&self.r.device.limits(), "joint influences", influence_bytes,
                        "reduce the joint influence sets or split the skinned mesh")
                        .with_context(|| format!("node {:?}, skin", self.node_name))?;
                    let mut influences = vec![
                        Influence {
                            JOINTS_0: [0; 4],
                            WEIGHTS_0: [0.; 4]
                        };
                        local_vertices.len() * sets
                    ];
                    for set in 0..sets {
                        if node.skin().is_none() {
                            for inf in &mut influences {
                                inf.WEIGHTS_0 = [1., 0., 0., 0.];
                            }
                            break;
                        }
                        let joints: Vec<_> = reader
                            .read_joints(set as u32)
                            .context("missing JOINTS set")?
                            .into_u16()
                            .map(|v| v.map(u32::from))
                            .collect();
                        let weights: Vec<_> = reader
                            .read_weights(set as u32)
                            .context("missing WEIGHTS set")?
                            .into_f32()
                            .collect();
                        for i in 0..local_vertices.len() {
                            let index=source_index(i);
                            let joints=joints[index];let weights=weights[index];
                            ensure!(
                                joints.iter().all(|j| (*j as usize) < joint_count)
                                    && weights.iter().all(|w| w.is_finite() && *w >= 0.),
                                "invalid skin influence"
                            );
                            influences[i * sets + set] = Influence { JOINTS_0: joints, WEIGHTS_0: weights };
                        }
                    }
                    let mut morphs = Vec::<f32>::new();
                    for (p, n, tangent) in reader.read_morph_targets() {
                        let p: Vec<_> = p
                            .map(|v| v.collect())
                            .unwrap_or_else(|| vec![[0.; 3]; source_count]);
                        let n: Vec<_> = n
                            .map(|v| v.collect())
                            .unwrap_or_else(|| vec![[0.; 3]; source_count]);
                        let tangent: Vec<_> = tangent
                            .map(|v| v.collect())
                            .unwrap_or_else(|| vec![[0.; 3]; source_count]);
                        for i in 0..local_vertices.len() {
                            let index=source_index(i);
                            let (p,n,tangent)=(p[index],n[index],tangent[index]);
                            morphs.extend(p);
                            morphs.extend(n);
                            morphs.extend(tangent);
                        }
                    }
                    if morphs.is_empty() {
                        morphs.push(0.);
                    }
                    Some(crate::geometry::deformation(
                        self.r,
                        self.asset,
                        node.index(),
                        node.skin().map(|skin| skin.index()),
                        &local_vertices,
                        influences,
                        morphs,
                        joint_count,
                        sets,
                        prim.morph_targets().len(),
                    )?)
                } else {
                    None
                };
                let vertex_transform = if shared { Mat4::IDENTITY } else { transform };
                if vertex_transform != Mat4::IDENTITY && simulated_visual.is_none()
                    && let Some(binding) = &mut deform {
                    binding.diagnostic_primitive = Some(prim.index());
                }
                let normal = crate::inverse_or_identity(vertex_transform).transpose();
                let mut bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
                let vertex_ids = if simulated_visual.is_some() {
                    let extra=prim.extras().as_ref().context("missing USD source-point identities")?;
                    #[derive(serde::Deserialize)]
                    struct SourcePoints { source_points:Vec<u32> }
                    let points:SourcePoints=serde_json::from_str(extra.get())?;
                    ensure!(points.source_points.len()==source_count,"USD corner-to-point count mismatch");
                    (0..local_vertices.len()).map(|i|u64::from(points.source_points[source_index(i)])).collect()
                } else if self.evaluated_layout {
                    let accessor=(prim.get(&gltf::Semantic::Positions).unwrap().index() as u64)<<32;
                    (0..local_vertices.len()).map(|i|accessor|source_index(i) as u64).collect()
                } else {Vec::new()};
                let mut vertices=local_vertices;
                for vertex in &mut vertices {
                    let p=vertex_transform.transform_point3(Vec3::from(vertex.POSITION));
                    bounds.0=bounds.0.min(p);bounds.1=bounds.1.max(p);
                    vertex.POSITION=p.to_array();
                    vertex.NORMAL=normal.transform_vector3(Vec3::from(vertex.NORMAL)).normalize_or_zero().to_array();
                    vertex.TANGENT=vertex_transform.transform_vector3(Vec3::from_slice(&vertex.TANGENT[..3]))
                        .extend(vertex.TANGENT[3]*vertex_transform.determinant().signum()).to_array();
                }
                let mut geometry = crate::geometry::Geometry {
                    refinement: None,
                    point_centers: Vec::new(),
                    point_widths: Vec::new(),
                    point_normals: Vec::new(),
                    shared_point_shape: false,
                    adaptive_point_lod: false,
                    primitive_ids: (0..(indices.len()/3) as u32).collect(),
                    vertices,
                    vertex_ids,
                    indices,
                    bounds,
                    uv_sets,
                    attributes: bound_attributes,
                };
                if let Some(visual) = simulated_visual {
                    // Skin and morph buffers share the original vertex numbering.
                    // Otherwise the point ID and corner attributes suffice to weld.
                    if deform.is_none() && let Some(indexed) = geometry.indexed() {
                        geometry = indexed;
                    }
                    geometry.refine_simulated_visual(&visual.edges)?;
                }
                let index = self.draws.len();
                self.upload(
                    &std::sync::Arc::new(geometry),
                    None,
                    deform,
                    material,
                    (node.index(), node.name().unwrap_or("").to_owned()),
                    if shared { transform } else { Mat4::IDENTITY },
                )?;
                if let Some(draw) = self.draws.get_mut(index) {
                    draw.material_slot = prim.material().index();
                    if reusable { self.rigid_primitives.insert(key, index); }
                }
            }
            let generated_bounds = self.draws[draw_start..].iter().fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo, hi), draw| (lo.min(draw.bounds.0), hi.max(draw.bounds.1)),
            );
            for draw in &mut self.draws[draw_start..] {
                draw.generated_bounds = generated_bounds;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "import_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "import_source_tests.rs"]
mod source_tests;
