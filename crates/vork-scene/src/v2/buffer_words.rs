//! The one numeric buffer decoder. A buffer's words are what installation
//! uploads: inline rows as single precision, u32 or i32 words, zero dense
//! cells, or the authored range of its file. The renderer and the solver
//! builders both decode through it and supply only the file source: a live
//! file, an export's retained bytes, or a test reader.
use super::{Buffer, BufferType};
use anyhow::{Context, Result, ensure};

/// One authored number of a buffer row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowNumber {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

impl BufferType {
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::Vec2 | Self::Vec3 | Self::Vec4 | Self::Mat4)
    }

    fn is_signed(self) -> bool {
        matches!(self, Self::I32 | Self::Ivec2 | Self::Ivec3 | Self::Ivec4)
    }

    /// The word an element component holds for an authored number.
    pub fn word(self, number: RowNumber) -> Result<u32> {
        if self.is_float() {
            let x = match number {
                RowNumber::Unsigned(x) => x as f64,
                RowNumber::Signed(x) => x as f64,
                RowNumber::Float(x) => x,
            } as f32;
            ensure!(x.is_finite(), "attribute requires finite f32");
            Ok(x.to_bits())
        } else if self.is_signed() {
            let x = match number {
                RowNumber::Unsigned(x) => i64::try_from(x).ok(),
                RowNumber::Signed(x) => Some(x),
                RowNumber::Float(x) if x.fract() == 0.0
                    && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x) => Some(x as i64),
                RowNumber::Float(_) => None,
            };
            Ok(i32::try_from(x.context("attribute requires i32")?)? as u32)
        } else {
            match number {
                RowNumber::Unsigned(x) => Ok(u32::try_from(x)?),
                RowNumber::Float(x) if x.fract() == 0.0
                    && (0.0..=f64::from(u32::MAX)).contains(&x) => Ok(x as u32),
                _ => anyhow::bail!("attribute requires u32"),
            }
        }
    }

    /// The word for an authored JSON number, read as the type reads it.
    pub fn json_word(self, value: &serde_json::Value) -> Result<u32> {
        let number = value.as_u64().map(RowNumber::Unsigned)
            .or_else(|| value.as_i64().map(RowNumber::Signed))
            .or_else(|| value.as_f64().map(RowNumber::Float))
            .context("attribute requires a number")?;
        self.word(number)
    }

    /// The authored rows for whole elements of `words`: the inverse of
    /// [`Buffer::inline_words`]. One number per scalar element, otherwise one
    /// array of components per element.
    pub fn rows(self, words: &[u32]) -> Vec<serde_json::Value> {
        let component = |word: u32| if self.is_float() {
            serde_json::Value::from(f32::from_bits(word))
        } else if self.is_signed() {
            serde_json::Value::from(word as i32)
        } else {
            serde_json::Value::from(word)
        };
        let width = self.width();
        words.chunks_exact(width).map(|element| if width == 1 {
            component(element[0])
        } else {
            serde_json::Value::Array(element.iter().copied().map(component).collect())
        }).collect()
    }
}

impl Buffer {
    pub(super) fn validate_file_offset(&self) -> Result<()> {
        ensure!(self.offset % 4 == 0, "expected a byte offset divisible by 4, found {}", self.offset);
        Ok(())
    }

    /// The bytes this buffer reads after its offset, in a file of
    /// `file_size` bytes.
    pub fn file_length(&self, file_size: u64) -> Result<u64> {
        self.validate_file_offset()?;
        let available = file_size.checked_sub(self.offset)
            .with_context(|| format!("expected a byte offset at most {file_size}, found {}", self.offset))?;
        let stride = self.element_type.width()
            .checked_mul(std::mem::size_of::<u32>())
            .context("buffer stride overflow")?;
        let length = if let Some(count) = self.len() {
            u64::try_from(count)?
                .checked_mul(stride as u64)
                .context("buffer size overflow")?
        } else {
            ensure!(
                available % stride as u64 == 0,
                "expected a whole number of {stride}-byte elements, found {available} bytes after the offset"
            );
            available
        };
        ensure!(length <= available, "buffer file is too short: expected at least {length} bytes after the offset, found {available} bytes");
        ensure!(length > 0, "expected at least one {stride}-byte element, found zero elements");
        Ok(length)
    }

    /// Words of the file view's bytes: exactly [`Self::file_length`] of them.
    pub fn words_from_bytes(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let words: Vec<_> = bytes.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        if self.element_type.is_float() {
            ensure!(
                words.iter().all(|v| f32::from_bits(*v).is_finite()),
                "expected finite f32 values, found a nonfinite value"
            );
        }
        Ok(words)
    }

    /// Read the view from `reader`, positioned at the buffer's offset in a
    /// file of `size` bytes. Only the view's bytes are read.
    pub fn read_view(&self, reader: &mut dyn std::io::Read, size: u64, path: &std::path::Path) -> Result<Vec<u32>> {
        use std::io::Read;
        let length = self.file_length(size)?;
        let mut bytes = Vec::with_capacity(usize::try_from(length)?);
        reader.take(length).read_to_end(&mut bytes)
            .with_context(|| format!("read buffer {}", path.display()))?;
        ensure!(bytes.len() as u64 == length,
            "buffer file is too short: expected {length} bytes after the offset, read {} bytes", bytes.len());
        self.words_from_bytes(&bytes)
    }

    /// Read the view from a seekable file of `size` bytes.
    pub fn read_file_view(&self, mut file: impl std::io::Read + std::io::Seek, size: u64, path: &std::path::Path) -> Result<Vec<u32>> {
        self.file_length(size)?;
        file.seek(std::io::SeekFrom::Start(self.offset))?;
        self.read_view(&mut file, size, path)
    }

    /// The words of this buffer's view of the file at `path`, read as a
    /// recorded host input: a kept session's receipt holds the view, so a
    /// changed file makes whatever was derived from it stale. An export reads
    /// its retained bytes instead. Builders that bake buffer contents into
    /// other data read through this; installation uploads its own capture.
    pub fn observed_file_words(&self, path: &std::path::Path) -> Result<Vec<u32>> {
        FileSpans::observed(path, std::iter::once(self))?.words(self)
    }

    /// The words of the inline rows.
    pub fn inline_words(&self, rows: &[serde_json::Value]) -> Result<Vec<u32>> {
        let count = rows.len().checked_mul(self.element_type.width()).context("buffer size overflow")?;
        let mut words = vec![0; count];
        self.fill_inline_words(rows, &mut words)?;
        Ok(words)
    }

    /// Decode into the caller's exact row layout, including nested inline arrays.
    pub fn fill_inline_words(&self, rows: &[serde_json::Value], words: &mut [u32]) -> Result<()> {
        fn fill(ty: BufferType, value: &serde_json::Value, dst: &mut std::slice::IterMut<'_, u32>) -> Result<()> {
            if let Some(values) = value.as_array() {
                for value in values { fill(ty, value, dst)?; }
            } else {
                *dst.next().context("attribute element width mismatch")? = ty.json_word(value)?;
            }
            Ok(())
        }
        let width = self.element_type.width();
        ensure!(rows.len().checked_mul(width) == Some(words.len()), "attribute element width mismatch");
        for (row, values) in rows.iter().zip(words.chunks_exact_mut(width)) {
            let mut dst = values.iter_mut();
            fill(self.element_type, row, &mut dst)?;
            ensure!(dst.len() == 0, "attribute element width mismatch");
        }
        Ok(())
    }

    /// The buffer's words: inline rows, zero dense cells, or its file view,
    /// which `file` reads given the authored path. Grids are not numeric.
    pub fn words(&self, file: impl FnOnce(&str) -> Result<Vec<u32>>) -> Result<Vec<u32>> {
        ensure!(self.grid.is_none(), "grid buffers cannot be used as numeric attributes");
        let words = if let Some(rows) = &self.data {
            self.inline_words(rows)?
        } else if self.dims.is_some() && self.file.is_none() {
            vec![0; self.len().context("dense grid size overflow")?.checked_mul(self.element_type.width()).context("dense grid size overflow")?]
        } else {
            file(self.file.as_deref().context("expected inline data or a file, found neither")?)?
        };
        ensure!(!words.is_empty(), "buffer is empty");
        Ok(words)
    }
}

/// The bytes of several views of one file, read in one pass in offset order.
/// Overlapping and adjacent views merge, so each requested byte is read once.
/// One source serves every view of the file: an export's single stream of
/// it, or one open of the live file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileSpans {
    size: u64,
    spans: std::collections::BTreeMap<u64, Vec<u8>>,
}

impl FileSpans {
    /// Read the views from a stream at the start of a file of `size` bytes,
    /// reading past the gaps between them. The stream is left after the last
    /// view.
    pub fn read<'a, R: std::io::Read + ?Sized>(source: &mut R, size: u64, path: &std::path::Path,
        views: impl Iterator<Item = &'a Buffer>) -> Result<Self> {
        Self::collect(source, size, path, views, |source, gap| {
            let skipped = std::io::copy(&mut std::io::Read::take(&mut *source, gap), &mut std::io::sink())?;
            if skipped < gap { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
            Ok(())
        })
    }

    /// Read the views from a seekable file of `size` bytes positioned at its
    /// start, seeking over the gaps: only the views' bytes are read.
    pub fn read_seekable<'a, R: std::io::Read + std::io::Seek>(source: &mut R, size: u64, path: &std::path::Path,
        views: impl Iterator<Item = &'a Buffer>) -> Result<Self> {
        Self::collect(source, size, path, views, |source, gap| {
            source.seek(std::io::SeekFrom::Current(i64::try_from(gap).map_err(std::io::Error::other)?)).map(drop)
        })
    }

    fn collect<'a, R: std::io::Read + ?Sized>(source: &mut R, size: u64, path: &std::path::Path,
        views: impl Iterator<Item = &'a Buffer>, mut skip: impl FnMut(&mut R, u64) -> std::io::Result<()>) -> Result<Self> {
        use std::io::Read;
        let mut ranges = Vec::new();
        for view in views {
            ranges.push((view.offset, view.offset + view.file_length(size)?));
        }
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (start, stop) in ranges {
            match merged.last_mut() {
                Some((_, end)) if start <= *end => *end = (*end).max(stop),
                _ => merged.push((start, stop)),
            }
        }
        let changed = || anyhow::anyhow!("buffer file {} changed size during capture", path.display());
        let mut spans = std::collections::BTreeMap::new();
        let mut position = 0;
        for (start, stop) in merged {
            skip(source, start - position).map_err(|error| match error.kind() {
                std::io::ErrorKind::UnexpectedEof => changed(),
                _ => anyhow::Error::new(error).context(format!("read buffer {}", path.display())),
            })?;
            let length = usize::try_from(stop - start)?;
            let mut bytes = Vec::with_capacity(length);
            Read::take(&mut *source, stop - start).read_to_end(&mut bytes)
                .with_context(|| format!("read buffer {}", path.display()))?;
            if bytes.len() != length { return Err(changed()); }
            spans.insert(start, bytes);
            position = stop;
        }
        Ok(Self { size, spans })
    }

    /// The words of one view the spans were read for.
    pub fn words(&self, buffer: &Buffer) -> Result<Vec<u32>> {
        let length = buffer.file_length(self.size)?;
        let (start, span) = self.spans.range(..=buffer.offset).next_back().context("numeric view missing from capture")?;
        let first = usize::try_from(buffer.offset - start)?;
        let end = usize::try_from(buffer.offset - start + length)?;
        buffer.words_from_bytes(span.get(first..end).context("numeric view missing from capture")?)
    }
}

impl FileSpans {
    /// The views of the file at `path`, read in one pass as a recorded host
    /// input: a kept session's receipt holds the views, not the whole file,
    /// so a changed file makes whatever was derived from them stale. During
    /// an identified export, one stream of the export's bytes instead.
    /// Builders that bake buffer contents into other data read through this;
    /// installation uploads its own capture.
    pub fn observed<'a>(path: &std::path::Path, views: impl Iterator<Item = &'a Buffer>) -> Result<std::sync::Arc<Self>> {
        match vork_inputs::ExportBytes::current() {
            Some(inputs) => inputs.stream(path, |reader, size| Self::read(reader, size, path, views).map(std::sync::Arc::new))
                .map(|streamed| streamed.value),
            None => Ok(vork_inputs::read(FileViews::new(path, views))?),
        }
    }
}

/// The bytes of a file's views, read through one open, as a recorded host
/// input: the receipt holds the views, not the whole file.
struct FileViews {
    /// The file, then its views: distinct sets of views are distinct reads.
    key: std::path::PathBuf,
    path: std::path::PathBuf,
    views: Vec<Buffer>,
}

impl FileViews {
    fn new<'a>(path: &std::path::Path, views: impl Iterator<Item = &'a Buffer>) -> Self {
        let views: Vec<Buffer> = views.map(|view| Buffer { data: None, ..view.clone() }).collect();
        let mut key = path.as_os_str().to_owned();
        for view in &views {
            key.push(format!("#{:?}@{}+{:?}{:?}", view.element_type, view.offset, view.count, view.dims));
        }
        Self { key: key.into(), path: path.into(), views }
    }
}

impl vork_inputs::Query for FileViews {
    type Value = std::sync::Arc<FileSpans>;
    fn key(&self) -> &std::path::Path { &self.key }
    fn signal(&self) -> Option<vork_inputs::FileSignal> { vork_inputs::FileSignal::open(&self.path) }
    fn unchanged(&self, signal: &vork_inputs::FileWitness, _: &Self::Value) -> bool { signal.current(&self.path) }
    fn read(&self) -> std::io::Result<Self::Value> {
        let mut file = vork_inputs::open_regular_file(&self.path)?;
        let size = file.metadata()?.len();
        FileSpans::read_seekable(&mut file, size, &self.path, self.views.iter()).map(std::sync::Arc::new).map_err(std::io::Error::other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(element_type: BufferType, offset: u64, count: Option<u32>) -> Buffer {
        Buffer { element_type, data: None, file: Some("view.bin".into()), grid: None, dims: None, offset, count }
    }

    /// A view reads its own bytes and stops: the reader past it is never
    /// consumed.
    #[test]
    fn a_file_view_reads_only_its_range() {
        struct Counting<'a>(&'a [u8], usize);
        impl std::io::Read for Counting<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let n = std::io::Read::read(&mut &self.0[self.1..], out)?;
                self.1 += n;
                Ok(n)
            }
        }
        impl std::io::Seek for Counting<'_> {
            fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
                let std::io::SeekFrom::Start(to) = to else { unreachable!() };
                self.1 = to as usize;
                Ok(to)
            }
        }
        let bytes: Vec<u8> = (0..64u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut reader = Counting(&bytes, 0);
        let words = buffer(BufferType::Vec3, 16, Some(2)).read_file_view(&mut reader, bytes.len() as u64, "view.bin".as_ref()).unwrap();
        assert_eq!(words, (4..10).map(|i| (i as f32).to_bits()).collect::<Vec<_>>());
        assert_eq!(reader.1, 16 + 24);
    }

    /// Several views of one file come from one pass: a seekable file reads
    /// only the views' bytes, a stream reads up to the last view, and both
    /// give each view its own words, whether views overlap or not.
    #[test]
    fn file_spans_read_every_view_in_one_pass() {
        struct Counting<'a>(&'a [u8], usize, usize);
        impl std::io::Read for Counting<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let n = std::io::Read::read(&mut &self.0[self.1..], out)?;
                self.1 += n;
                self.2 += n;
                Ok(n)
            }
        }
        impl std::io::Seek for Counting<'_> {
            fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
                let std::io::SeekFrom::Current(by) = to else { unreachable!() };
                self.1 += by as usize;
                Ok(self.1 as u64)
            }
        }
        let bytes: Vec<u8> = (0..1000u32).flat_map(|i| i.to_le_bytes()).collect();
        let views = [(900, 3), (10, 4), (12, 4), (16, 1), (500, 2)]
            .map(|(first, count)| buffer(BufferType::U32, first * 4, Some(count)));
        let size = bytes.len() as u64;
        let mut file = Counting(&bytes, 0, 0);
        let seeked = FileSpans::read_seekable(&mut file, size, "view.bin".as_ref(), views.iter()).unwrap();
        assert_eq!(file.2, (7 + 2 + 3) * 4, "only the merged views are read");
        let mut stream = Counting(&bytes, 0, 0);
        let streamed = FileSpans::read(&mut stream, size, "view.bin".as_ref(), views.iter()).unwrap();
        assert_eq!(stream.2, 903 * 4, "the stream stops after the last view");
        assert_eq!(seeked, streamed);
        for view in &views {
            let first = (view.offset / 4) as u32;
            assert_eq!(seeked.words(view).unwrap(), (first..first + view.count.unwrap()).collect::<Vec<_>>());
        }
        let short = FileSpans::read(&mut &bytes[..2000], size, "view.bin".as_ref(), views.iter());
        assert!(format!("{:#}", short.unwrap_err()).contains("changed size during capture"));
    }

    #[test]
    fn inline_rows_decode_by_type() {
        let rows = |text: &str| serde_json::from_str::<Vec<serde_json::Value>>(text).unwrap();
        let mut b = buffer(BufferType::U32, 0, None);
        assert_eq!(b.inline_words(&rows("[1, 4294967295]")).unwrap(), [1, u32::MAX]);
        assert!(b.inline_words(&rows("[1.5]")).is_err());
        assert!(b.inline_words(&rows("[-1]")).is_err());
        b.element_type = BufferType::I32;
        assert_eq!(b.inline_words(&rows("[-1]")).unwrap(), [u32::MAX]);
        b.element_type = BufferType::Vec2;
        assert_eq!(b.inline_words(&rows("[[1, 0.5]]")).unwrap(), [1f32.to_bits(), 0.5f32.to_bits()]);
        assert!(b.inline_words(&rows("[[1]]")).is_err());
        assert!(b.inline_words(&rows("[[1, 1e300]]")).is_err());
    }
}
