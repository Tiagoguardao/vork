"""Release assets from the renderer's portable, content-addressed shader entries.

A bundle holds each entry as one XZ stream, `<entry name>.xz` (disk_cache.rs
reads it): a render expands only the few entries it needs.
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import lzma
import mmap
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

PORTABLE_KINDS = r'path-engine-v1|path-stage-v[12]|slang-variant-v1|slang-program-v2|slang-closed-input-v1'
PORTABLE_ENTRY = re.compile(rf'[0-9a-f]{{64}}\.(?:{PORTABLE_KINDS})\.entry')
ENTRY = re.compile(rf'[0-9a-f]{{64}}\.(?:{PORTABLE_KINDS}|metal-library-v1)\.entry')
PACKED = re.compile(ENTRY.pattern + r'\.xz')


PORTABLE_CATALOGUE = re.compile(rb'vork-portable-catalogue-v1/[0-9a-f]{64}/')


def _valid_portable_catalogue(value):
    return isinstance(value, str) and value.isascii() and PORTABLE_CATALOGUE.fullmatch(value.encode('ascii')) is not None


def _receipt_portable_catalogue(binary):
    receipt_path = binary.with_name('vork-build.json')
    try:
        raw = receipt_path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    try:
        receipt = json.loads(raw)
    except ValueError as error:
        raise ValueError(f'invalid build receipt at {receipt_path}: {error}') from error
    if not isinstance(receipt, dict):
        raise ValueError(f'build receipt at {receipt_path} must be a JSON object')
    if receipt.get('binary_sha256') != digest(binary):
        raise ValueError(f'build receipt at {receipt_path} does not match {binary}')
    catalogue = receipt.get('portable_catalogue')
    if catalogue is None:
        return None
    if not _valid_portable_catalogue(catalogue):
        raise ValueError(f'invalid portable_catalogue in {receipt_path}: {catalogue!r}')
    return catalogue


def _legacy_binary_portable_catalogue(binary):
    tags = set()
    with binary.open('rb') as source:
        if os.fstat(source.fileno()).st_size:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                tags.update(PORTABLE_CATALOGUE.findall(mapped))
    if len(tags) != 1:
        raise ValueError(f'expected one portable catalogue identity in {binary}')
    return tags.pop().decode('ascii')


def portable_catalogue(binary):
    binary = Path(binary)
    catalogue = _receipt_portable_catalogue(binary)
    if catalogue is not None:
        return catalogue
    try:
        result = subprocess.run(
            [str(binary), 'release-cache-inputs', '--portable'],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except subprocess.CalledProcessError as error:
        details = (error.stderr or '') + (error.stdout or '')
        if error.returncode == 2 and ("'--portable'" in details or "'release-cache-inputs'" in details):
            return _legacy_binary_portable_catalogue(binary)
        raise ValueError(
            f'expected portable_catalogue in {binary.with_name("vork-build.json")} '
            f'or `release-cache-inputs --portable` from {binary}: {error}'
        ) from error
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f'expected portable_catalogue in {binary.with_name("vork-build.json")} '
            f'or `release-cache-inputs --portable` from {binary}: {error}'
        ) from error
    try:
        payload = json.loads(result.stdout)
    except ValueError as error:
        raise ValueError(f'invalid release-cache-inputs --portable JSON from {binary}: {error}') from error
    catalogue = payload.get('portable') if isinstance(payload, dict) else None
    if not _valid_portable_catalogue(catalogue):
        raise ValueError(f'invalid portable catalogue identity from {binary}: {catalogue!r}')
    return catalogue


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


BLOB_SUFFIX = '.pipeline-v3.entry'
LEDGER_SUFFIX = '.pipeline-keys-v3.entry'
DONOR_SUFFIX = '.pipeline-v3.donor.entry'
_CACHE_ENTRY_CHUNK_BYTES = 1 << 20


def cache_entry_prefix(name):
    """The filename binding that precedes the payload in the cache digest."""
    return b'vork-cache-entry-v2\0' + os.fsencode(name) + b'\0'


def seal_cache_entry(name, payload):
    """Return the 32-byte filename-bound BLAKE3 envelope followed by payload."""
    from blake3 import blake3

    checked = blake3(cache_entry_prefix(name))
    checked.update(payload)
    return checked.digest() + bytes(payload)


def verify_cache_entry(name, data, *, allow_empty=False):
    """Verify a raw cache entry envelope and return its payload bytes."""
    from blake3 import blake3

    min_len = 32 if allow_empty else 33
    if len(data) < min_len:
        raise ValueError(f'invalid cache entry: {name}')
    payload = memoryview(data)[32:]
    checked = blake3(cache_entry_prefix(name))
    checked.update(payload)
    if checked.digest() != data[:32]:
        raise ValueError(f'invalid cache entry checksum: {name}')
    return bytes(payload)


def verify_cache_entry_stream(stream, name, *, expected_size=None, allow_empty=False):
    """Stream-verify a cache entry envelope and return its 32-byte digest."""
    from blake3 import blake3

    digest = stream.read(32)
    if len(digest) != 32:
        raise ValueError(f'invalid cache entry: {name}')
    checked = blake3(cache_entry_prefix(name))
    actual_size = 32
    while chunk := stream.read(_CACHE_ENTRY_CHUNK_BYTES):
        checked.update(chunk)
        actual_size += len(chunk)
    if (not allow_empty and actual_size == 32) or (expected_size is not None and actual_size != expected_size):
        raise ValueError(f'invalid cache entry: {name}')
    if checked.digest() != digest:
        raise ValueError(f'invalid cache entry checksum: {name}')
    return digest


def verify_cache_entry_file(path, *, allow_empty=False):
    """Stream-verify an on-disk cache entry and return its 32-byte digest."""
    path = Path(path)
    with path.open('rb') as stream:
        return verify_cache_entry_stream(stream, path.name, allow_empty=allow_empty)


def _read_cache_entry_with_digest(path, *, allow_xz=False, allow_empty=False):
    from blake3 import blake3

    path = Path(path)
    name = path.name
    packed = allow_xz and name.endswith('.xz')
    if packed:
        name = name[:-3]
    try:
        opener = (lambda: lzma.open(path, 'rb', format=lzma.FORMAT_XZ)) if packed else (lambda: path.open('rb'))
        with opener() as stream:
            digest = stream.read(32)
            if len(digest) != 32:
                raise ValueError(f'invalid cache entry: {path}')
            checked = blake3(cache_entry_prefix(name))
            payload = bytearray()
            while chunk := stream.read(_CACHE_ENTRY_CHUNK_BYTES):
                checked.update(chunk)
                payload.extend(chunk)
    except (lzma.LZMAError, EOFError) as error:
        raise ValueError(f'corrupt compressed cache entry: {path}') from error
    if not allow_empty and not payload:
        raise ValueError(f'empty cache entry payload: {path}')
    if checked.digest() != digest:
        raise ValueError(f'invalid cache entry checksum: {path}')
    return digest, bytes(payload)


def read_cache_entry(path, *, allow_xz=False, allow_empty=False):
    """Read and verify an on-disk cache entry (or .xz packed entry) and return its payload."""
    return _read_cache_entry_with_digest(path, allow_xz=allow_xz, allow_empty=allow_empty)[1]


def verify_pipeline_ledger(path, blob_digest):
    """Verify a pipeline key ledger bound to blob_digest and return its 32-byte keys."""
    payload = read_cache_entry(path)
    if len(payload) < 32 or (len(payload) - 32) % 32 != 0 or payload[:32] != blob_digest:
        raise ValueError(f'invalid pipeline key ledger: {path}')
    return frozenset(payload[offset:offset + 32] for offset in range(32, len(payload), 32))


def read_pipeline_pair(blob, ledger):
    """Mirror disk_cache::pipeline_seed::read_pair: stream-verify blob and bound ledger keys.

    Returns (blob_digest, keys) when blob is valid and non-empty, or None when blob is
    absent or damaged. A missing, damaged, or stale ledger yields an empty key set without
    invalidating the verified blob.
    """
    try:
        blob_digest = verify_cache_entry_file(blob)
    except (OSError, ValueError):
        return None
    try:
        keys = verify_pipeline_ledger(ledger, blob_digest)
    except (OSError, ValueError):
        keys = frozenset()
    return blob_digest, keys


def compile_metal_libraries(sources, cache, minimum):
    """Compile package-only MSL while leaving GPU-specific PSOs to setup."""
    from blake3 import blake3

    commands = (['xcrun', '--sdk', 'macosx', 'metal'], ['xcrun', '--sdk', 'macosx', 'metallib'])
    inputs = sorted(sources.glob('*/*.metal-library-v1.entry.metal'))
    if not inputs:
        raise ValueError('shader preparation produced no fixed Metal sources')

    def compile_entry(source):
        name = source.stem
        mode = source.parent.name
        fp32 = 'precise' if mode == 'safe' else 'fast'
        with tempfile.TemporaryDirectory(dir=sources) as temp:
            air = Path(temp) / 'module.air'
            library = Path(temp) / 'module.metallib'
            for command in (
                [*commands[0], '-c', '-std=metal3.2',
                 '-fpreserve-invariance', f'-mmacosx-version-min={minimum}',
                 f'-fmetal-math-mode={mode}', f'-fmetal-math-fp32-functions={fp32}',
                 str(source), '-o', str(air)],
                [*commands[1], str(air), '-o', str(library)],
            ):
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise ValueError(f'{source.name}: {result.stdout.decode(errors="replace").strip()}')
            data = library.read_bytes()
        (cache / name).write_bytes(seal_cache_entry(name, data))

    with ThreadPoolExecutor(max_workers=min(4, len(inputs))) as workers:
        for _ in workers.map(compile_entry, inputs):
            pass


def _encoder_count(entry_count, resident_bytes, *, proc_self=Path('/proc/self')):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        pages = os.sysconf('SC_AVPHYS_PAGES')
        page_size = os.sysconf('SC_PAGE_SIZE')
        if pages <= 0 or page_size <= 0:
            return 1
        available = pages * page_size
        if sys.platform == 'linux':
            memberships = (proc_self / 'cgroup').read_text().splitlines()
            mounts = [line.split(' - ', 1) for line in (proc_self / 'mountinfo').read_text().splitlines()]
            for membership in memberships:
                _, controllers, member = membership.split(':', 2)
                if not controllers:
                    kind, limit_file, usage_file = 'cgroup2', 'memory.max', 'memory.current'
                elif 'memory' in controllers.split(','):
                    kind, limit_file, usage_file = 'cgroup', 'memory.limit_in_bytes', 'memory.usage_in_bytes'
                else:
                    continue
                found_mount = False
                for fields, filesystem in mounts:
                    fs_type, _, options = filesystem.split()
                    if fs_type != kind or (kind == 'cgroup' and 'memory' not in options.split(',')):
                        continue
                    found_mount = True
                    root, mount = (
                        re.sub(r'\\(040|011|012|134)', lambda match: chr(int(match[1], 8)), field)
                        for field in fields.split()[3:5]
                    )
                    root, mount = PurePosixPath(root), Path(mount)
                    # Match host_memory.rs: membership can be relative to the
                    # namespace root. Keep parent traversals inside the mount.
                    relative = PurePosixPath(member)
                    if relative.is_relative_to(root):
                        relative = relative.relative_to(root)
                    elif relative.is_absolute():
                        relative = relative.relative_to('/')
                    group = mount if '..' in relative.parts else mount.joinpath(*relative.parts)
                    for directory in (group, *group.parents):
                        if not directory.is_relative_to(mount):
                            break
                        try:
                            limit = (directory / limit_file).read_text().strip()
                        except FileNotFoundError:
                            # The controller files can be absent at the root.
                            continue
                        if limit == 'max':
                            continue
                        limit = int(limit)
                        if not 0 <= limit < 2**64:
                            return 1
                        if limit >= 2**62:
                            # v1 represents unlimited as LONG_MAX rounded to a page.
                            continue
                        used = int((directory / usage_file).read_text())
                        if not 0 <= used < 2**64:
                            return 1
                        available = min(available, max(0, limit - used))
                if not found_mount:
                    return 1
    except (AttributeError, OSError, ValueError):
        # Always allow one encoder to make progress if headroom is unknown.
        return 1

    # Reserve the uncompressed entries and spend at most half the rest on
    # preset-6 encoders, which each use roughly 94 MiB.
    encoders = max(1, (available - resident_bytes) // (2 * 94 * 1024**2))
    return min(cpus, encoders, entry_count)


def export(binary, caches, output, *, metal_compiler=None):
    # Preparation needs BLAKE3 to verify the renderer's existing cache envelope.
    # Packaging remains stdlib-only: its SHA-256 manifest binds these verified bytes.
    try:
        from blake3 import blake3
    except ImportError as error:
        raise RuntimeError('shader preparation requires blake3; run with uv run --with blake3==1.0.8 python scripts/prepare-shaders') from error
    entries = {}
    corrupt = {}
    for cache in caches:
        # A store holds entries as they are; a bundle beside a packaged binary holds them packed.
        for entry in sorted([*Path(cache).glob('*.entry'), *Path(cache).glob('*.entry.xz')]):
            name = entry.name.removesuffix('.xz')
            if not ENTRY.fullmatch(name):
                continue
            try:
                entry_digest, payload = _read_cache_entry_with_digest(entry, allow_xz=True)
            except ValueError:
                corrupt.setdefault(name, entry)
                continue
            entries[name] = entry_digest + payload
    # A valid duplicate wins in either store order; a corrupt unique entry fails
    # preparation before any output is published, rather than silently losing it.
    for name, entry in corrupt.items():
        if name not in entries:
            raise ValueError(f'corrupt shader artifact: {entry}')
    if not entries:
        raise ValueError('setup produced no portable shader artifacts')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    def pack_entry(item):
        name, data = item
        # CRC64 and LZMA2 alone: what the renderer's decoder reads.
        packed = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6)
        (output / (name + '.xz')).write_bytes(packed)
        return name + '.xz', hashlib.sha256(packed).hexdigest()

    encoders = _encoder_count(len(entries), sum(map(len, entries.values())))
    # Consume results in input order to preserve the serial manifest bytes.
    with ThreadPoolExecutor(max_workers=encoders) as workers:
        files = dict(workers.map(pack_entry, entries.items()))
    manifest = {
        'version': 3, 'portable_catalogue': portable_catalogue(binary), 'files': files,
    }
    if metal_compiler is not None:
        manifest['metal_compiler'] = metal_compiler
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def package(binary, source, output, *, require_seeds=True):
    source = Path(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('version') != 3 or manifest.get('portable_catalogue') != portable_catalogue(binary):
        raise ValueError('shader bundle has a different portable catalogue')
    files = manifest['files']
    if not files:
        raise ValueError('empty shader bundle')
    for name, expected in files.items():
        if not PACKED.fullmatch(name) or digest(source / name) != expected:
            raise ValueError(f'invalid shader bundle entry: {name}')
    output = Path(output)
    output.mkdir()
    for name in [*files, 'manifest.json']:
        shutil.copy2(source / name, output / name)
    package_pipeline_seeds(source, output, required=require_seeds)


def package_release_shaders(binary, source, output):
    package(binary, source, output, require_seeds=False)


# Native entries never enter the portable catalogue. The renderer selects one
# snapshot by its own exact native cache key before opening its contents.
NATIVE = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)\.pipeline-v3\.vorkseed')
RENDER_SEGMENT = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)\.pipeline-v3\.segment-([0-9a-f]{64})\.entry')
_ARCHIVE_SEGMENT = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)/segment-([0-9a-f]{64})\.entry')
# The Rust importer accepts either case in the hex portion of portable names.
SEED_PORTABLE = re.compile(PORTABLE_ENTRY.pattern.replace('[0-9a-f]', '[0-9a-fA-F]', 1))


def _reject_json_constant(token):
    raise ValueError(f'unexpected JSON constant {token!r}')


def _seed_manifest(header_bytes, name, ledger, blob):
    """Validate the v3 seed manifest inventory and its filename binding.

    Mirrors crates/vork-render/src/disk_cache/pipeline_seed.rs (Manifest /
    parse_seed_members); differential fixtures keep both readers aligned.
    """
    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f'duplicate manifest field {key!r}')
            fields[key] = value
        return fields

    try:
        source = header_bytes.decode('utf-8')
    except UnicodeError as error:
        raise ValueError(f'invalid UTF-8 in pipeline seed manifest: {name}') from error
    try:
        header = json.loads(
            source,
            object_pairs_hook=unique_fields,
            parse_constant=_reject_json_constant,
        )
    except RecursionError as error:
        raise ValueError(f'pipeline seed manifest nesting is too deep: {name}') from error
    except ValueError as error:
        raise ValueError(f'invalid pipeline seed manifest in {name}: {error}') from error
    if not isinstance(header, dict):
        raise ValueError(f'pipeline seed manifest must be a JSON object: {name}')
    fields = {'version', 'entries', 'portable_catalogue'}
    missing = fields - header.keys()
    if missing:
        raise ValueError(f'pipeline seed manifest missing {", ".join(sorted(missing))}: {name}')
    unknown = header.keys() - fields
    if unknown:
        raise ValueError(f'unknown pipeline seed manifest fields in {name}: {sorted(unknown)!r}')
    if type(header['version']) is not int or header['version'] != 3:
        raise ValueError(f'pipeline seed manifest version must be the integer 3: {name}')
    catalogue = header['portable_catalogue']
    if catalogue is not None and (not isinstance(catalogue, str)
            or not PORTABLE_CATALOGUE.fullmatch(catalogue.encode())):
        raise ValueError(f'invalid portable catalogue identity: {name}')
    inventory = header['entries']
    if not isinstance(inventory, list):
        raise ValueError(f'invalid pipeline seed inventory: {name}')
    names = []
    for index, row in enumerate(inventory, start=1):
        if not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str):
            raise ValueError(f'invalid pipeline seed inventory row {index} in {name}')
        entry, count = row
        # u64 in the versioned manifest contract, and the BLAKE3 envelope is 32 bytes.
        if type(count) is not int or not 32 < count < 2**64:
            raise ValueError(f'invalid pipeline seed entry size: {entry!r} in {name}')
        names.append(entry)
    if (len(names) < 2 or len(set(names)) != len(names) or names[-2:] != [ledger, blob]
            or any(not SEED_PORTABLE.fullmatch(n) for n in names[:-2])):
        raise ValueError(f'pipeline seed name and inventory disagree: {name}')
    return inventory


def _validate_seed(stream, name, *, require_keys=False):
    from blake3 import blake3

    match = NATIVE.fullmatch(name)
    if not match:
        raise ValueError(f'invalid pipeline seed name: {name}')
    blob = name.removesuffix('.vorkseed') + '.entry'
    ledger = match[1] + LEDGER_SUFFIX
    expected_body_digest = stream.read(32)
    length = stream.read(4)
    size = int.from_bytes(length, 'little')
    if len(length) != 4 or not 0 < size <= 1024 * 1024:
        raise ValueError(f'invalid pipeline seed manifest size: {name}')
    header_bytes = stream.read(size)
    if len(header_bytes) != size:
        raise ValueError(f'truncated pipeline seed manifest: {name}')
    inventory = _seed_manifest(header_bytes, name, ledger, blob)
    body_prefix = length + header_bytes
    body_hash = hashlib.sha256(body_prefix)
    seed_hash = hashlib.sha256(expected_body_digest + body_prefix)
    for entry, count in inventory:
        # Bound reads by the actual file, including for a damaged size field.
        checked = blake3(cache_entry_prefix(entry))
        envelope = stream.read(32)
        body_hash.update(envelope)
        seed_hash.update(envelope)
        remaining = count - 32
        if entry == ledger:
            if remaining < 32 or remaining % 32:
                raise ValueError(f'invalid pipeline key ledger: {entry}')
            if require_keys and remaining == 32:
                raise ValueError(f'empty pipeline key ledger: {entry}')
            binding = stream.read(32)
            body_hash.update(binding)
            seed_hash.update(binding)
            checked.update(binding)
            remaining -= 32
        if entry == blob and binding != envelope:
            raise ValueError('ledger belongs to a different driver blob')
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f'truncated pipeline seed entry: {entry}')
            checked.update(chunk)
            body_hash.update(chunk)
            seed_hash.update(chunk)
            remaining -= len(chunk)
        if checked.digest() != envelope:
            raise ValueError(f'damaged pipeline seed entry: {entry}')
    if stream.read(1) or body_hash.digest() != expected_body_digest:
        raise ValueError(f'damaged pipeline seed: {name}')
    return seed_hash.hexdigest(), expected_body_digest, binding


def validate_seed(stream, name, *, require_keys=False):
    """Validate the seed in one pass and return its whole-file SHA-256."""
    return _validate_seed(stream, name, require_keys=require_keys)[0]


def validate_seed_digests(stream, name):
    """Validate the seed and return (body_checksum, native_blob_digest)."""
    return _validate_seed(stream, name)[1:]


def _seed_identity_and_family(name):
    match = NATIVE.fullmatch(name)
    if not match:
        raise ValueError(f'invalid pipeline seed name: {name}')
    identity, _, family = match[1].partition('.')
    return identity, family or 'general'


def require_seed_pairs(names, *, single=False):
    """Require both Vulkan families for each identity in a seed inventory."""
    general = set()
    queued = set()
    for name in names:
        identity, family = _seed_identity_and_family(name)
        identities = queued if family == 'queued-path' else general
        if single and identity in identities:
            raise ValueError(f'duplicate render seed pair member: {name}')
        identities.add(identity)
    for missing, family in ((general - queued, 'queued-path'), (queued - general, 'general')):
        if missing:
            raise ValueError(f'Linux pipeline seed missing {family} for identity {", ".join(sorted(missing))}')
    if single and len(general) != 1:
        raise ValueError('expected one render seed pair')


MAX_RENDER_SEED_BYTES = 2 * 1024**3


class _RenderSeedMember(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, buf, encoding, errors):
        member = super().frombuf(buf, encoding, errors)
        # Reject extension headers before tarfile reads an advertised payload.
        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
            raise ValueError(f'unexpected render archive member {member.name!r}')
        return member


# Match crates/vork-render/src/disk_cache/pipeline_seed.rs: v2 segments tag the
# high 32 bits of the 8-byte header with the implicit-cache mode, while legacy
# v1 segments leave the high 32 bits zero.
SEGMENT_HEADER_V2_IMPLICIT_OFF = 0x5632_0001
SEGMENT_HEADER_V2_IMPLICIT_ON = 0x5632_0002
SEGMENT_HEADER_V2_TAGS = frozenset((SEGMENT_HEADER_V2_IMPLICIT_OFF, SEGMENT_HEADER_V2_IMPLICIT_ON))
_SEGMENT_HEADER_TAGS = frozenset((0, *SEGMENT_HEADER_V2_TAGS))
MAX_SEGMENT_HEADER_KEYS = 65_536


def expected_segment_tag(env=None):
    if env and env.get('__GL_SHADER_DISK_CACHE') == '0':
        return SEGMENT_HEADER_V2_IMPLICIT_OFF
    return SEGMENT_HEADER_V2_IMPLICIT_ON


def validate_native_blob(stream, name, size):
    if size <= 32:
        raise ValueError(f'invalid native pipeline blob: {name}')
    try:
        return verify_cache_entry_stream(stream, name, expected_size=size)
    except ValueError as error:
        raise ValueError(f'damaged native pipeline blob: {name}') from error


def donor_record_rejects(stream, name, size, blob_digest, *, seed_checksum=None):
    """Return True if a valid .donor.entry rejection record rejects seed_checksum or blob_digest."""
    if size != 96:
        return False
    raw = stream.read(97)
    if len(raw) != 96:
        return False
    try:
        payload = verify_cache_entry(name, raw)
    except ValueError:
        return False
    return (seed_checksum is not None and payload[:32] == seed_checksum) or (
        blob_digest is not None and payload[32:] == blob_digest)


def validate_render_segment(stream, name, size, *, expected_tag=None, max_keys=None):
    from blake3 import blake3

    digest = stream.read(32)
    header = stream.read(8)
    if len(digest) != 32 or len(header) != 8:
        raise ValueError(f'invalid render cache segment: {name}')
    word = int.from_bytes(header, 'little')
    tag, count = word >> 32, word & 0xffff_ffff
    valid_tags = (expected_tag,) if expected_tag is not None else _SEGMENT_HEADER_TAGS
    if tag not in valid_tags or (max_keys is not None and count > max_keys) or 40 + 32 * count >= size:
        raise ValueError(f'invalid render cache segment: {name}')
    checked = blake3(cache_entry_prefix(name))
    checked.update(header)
    actual_size = len(digest) + len(header)
    while chunk := stream.read(1024 * 1024):
        checked.update(chunk)
        actual_size += len(chunk)
    if actual_size != size or checked.digest() != digest:
        raise ValueError(f'damaged render cache segment: {name}')


def read_render_seed_archive(archive, *, staging=None):
    """Verify a prepared pair and its optional render cache segments."""
    seeds = []
    members = set()
    segments = set()
    expanded = 0
    with tarfile.open(archive, 'r|gz', tarinfo=_RenderSeedMember) as bundle:
        for member in bundle:
            segment = _ARCHIVE_SEGMENT.fullmatch(member.name)
            name = f'{segment[1]}.pipeline-v3.segment-{segment[2]}.entry' if segment else member.name
            if name in members or (not segment and (len(seeds) == 2 or not NATIVE.fullmatch(name))):
                raise ValueError(f'unexpected render seed pair member {name!r}')
            expanded += member.size
            if member.size <= 0 or expanded > MAX_RENDER_SEED_BYTES:
                raise ValueError('render archive exceeds its size bound')
            members.add(name)
            if segment:
                segments.add(segment[1])
                def validate(source):
                    validate_render_segment(source, name, member.size)
            else:
                seeds.append(name)
                def validate(source):
                    validate_seed(source, name)
            with bundle.extractfile(member) as source:
                if staging is None:
                    validate(source)
                else:
                    with (staging/name).open('w+b') as entry:
                        shutil.copyfileobj(source, entry, 1024**2)
                        entry.seek(0)
                        validate(entry)
    require_seed_pairs(seeds, single=True)
    if segments - {NATIVE.fullmatch(name)[1] for name in seeds}:
        raise ValueError('render cache segment belongs to a different driver')
    return sorted(members)


def warm_release_seed(binary, env):
    """Run the unsupervised donor catalogue for every release seed producer."""
    command = [binary, "setup", "--warmup-worker"]
    if sys.platform in ("linux", "win32"):
        command.append("--record-seed-coverage")
    subprocess.run(command, env=env, check=True)


def write_pipeline_seeds(binary, cache, directory, *, include_portable=True, require_pair=False, allow_partial=False):
    path_blobs = sorted(cache.glob(f'*.queued-path{BLOB_SUFFIX}'))
    if len(path_blobs) > 1:
        raise ValueError('expected at most one queued-path native cache from the GPU workload')
    general_blobs = sorted(set(cache.glob(f'*{BLOB_SUFFIX}')) - set(path_blobs))
    if len(general_blobs) != 1 and not (allow_partial and not general_blobs and path_blobs):
        raise ValueError(f'expected one general native cache from the GPU workload, found {len(general_blobs)}')
    blobs = [*general_blobs, *path_blobs]
    if require_pair:
        require_seed_pairs([blob.with_suffix('.vorkseed').name for blob in blobs])
    # The packaged library catalogue is already beside this executable. The
    # seed holds its PSOs and any additional portable entries from the warmup.
    portable = sorted(p for p in cache.glob('*.entry')
                      if PORTABLE_ENTRY.fullmatch(p.name)) if include_portable else []
    # A partial render can update a single family. Carry portable entries once.
    catalogue = portable_catalogue(binary) if portable else None
    return [_write_pipeline_seed(catalogue if i == 0 else None, blob, directory, portable if i == 0 else [], require_pair)
            for i, blob in enumerate(blobs)]


def _write_pipeline_seed(catalogue, blob, directory, portable, require_keys):
    ledger = blob.with_name(blob.name.removesuffix(BLOB_SUFFIX) + LEDGER_SUFFIX)
    entries = [*portable, ledger, blob]
    manifest = json.dumps({
        'version': 3, 'portable_catalogue': catalogue,
        'entries': [(p.name, p.stat().st_size) for p in entries],
    }, separators=(',', ':')).encode()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / blob.with_suffix('.vorkseed').name
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('w+b') as stream:
            stream.write(bytes(32))
            stream.write(len(manifest).to_bytes(4, 'little'))
            stream.write(manifest)
            for entry in entries:
                with entry.open('rb') as source:
                    shutil.copyfileobj(source, stream)
            stream.seek(32)
            checksum = hashlib.file_digest(stream, 'sha256').digest()
            stream.seek(0)
            stream.write(checksum)
            stream.seek(0)
            validate_seed(stream, target.name, require_keys=require_keys)
        temporary.chmod(0o644)
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def package_pipeline_seeds(source, output, *, required=True):
    directory = source / 'pipeline-seeds'
    seeds = sorted(directory.glob('*.vorkseed'))
    if seeds:
        target = output / 'pipeline-seeds'
        target.mkdir()
        rejected = set()
        for artifact in seeds:
            path = target / artifact.name
            shutil.copyfile(artifact, path)
            try:
                with path.open('rb') as staged:
                    validate_seed(staged, artifact.name)
            except ValueError as error:
                path.unlink()
                if required:
                    raise
                print(f'warning: skipping optional pipeline seed {artifact.name}: {error}', file=sys.stderr)
                if NATIVE.fullmatch(artifact.name):
                    rejected.add(_seed_identity_and_family(artifact.name)[0])
                continue
            path.chmod(0o644)
        # A rejected optional member must not leave a partial Linux pair or
        # a queued-only Metal seed. Omit that identity from the package.
        if rejected:
            for path in target.iterdir():
                if _seed_identity_and_family(path.name)[0] in rejected:
                    path.unlink()
        if not any(target.iterdir()):
            target.rmdir()


def verify_archive_seeds(archive, expected):
    """Check final tar members, regular-file type, inventory and content."""
    prefix = 'shaders/pipeline-seeds/'
    seen = set()
    with tarfile.open(archive, 'r|*') as package:
        for member in package:
            if not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if (not member.isfile() or name not in expected or name in seen
                    or hashlib.file_digest(package.extractfile(member), 'sha256').hexdigest() != expected[name]):
                raise ValueError(f'invalid pipeline seed member in {archive.name}: {member.name}')
            seen.add(name)
    if seen != expected.keys() or not seen:
        raise ValueError(f'missing expected pipeline seed in {archive.name}')


def check_notary_receipt(receipt, archive):
    result = json.loads(receipt.read_text())
    with archive.open('rb') as stream:
        expected = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (not isinstance(result, dict) or result.get('status') != 'Accepted'
            or not result.get('submission_id') or result.get('archive_sha256') != expected):
        raise ValueError('expected an Accepted receipt for the original dist gzip')
    return expected


def require_mac_seeds(names, *, single=False):
    general = set()
    queued = set()
    for name in names:
        identity, family = _seed_identity_and_family(name)
        identities = general if family == 'general' else queued
        if identity in identities:
            raise ValueError(f'duplicate Mac {family} seed for {identity}')
        identities.add(identity)
    if not general or (single and len(general) != 1):
        raise ValueError('expected a Mac general seed for each donor')
    if queued - general:
        raise ValueError('Mac queued-path seed is missing a general seed for the same identity')


def seed_download_limit():
    return int((Path(__file__).resolve().parents[1] / 'crates/vork-cli/seed-download-limit').read_text())


def check_seed_download_size(asset):
    size = asset.stat().st_size
    limit = seed_download_limit()
    if size > limit:
        raise ValueError(f'{asset.name}: {size} bytes exceeds the download size limit of {limit} bytes')


def pack_native_seed_archive(donors, output, platform='linux-x64'):
    """Pack one device's verified donor seeds directly to vork-native-<sha256>.tar.gz."""
    donors = sorted(Path(p) for p in donors)
    validate = require_mac_seeds if platform == 'darwin-arm64' else require_seed_pairs
    validate([p.name for p in donors], single=True)
    keys = {p.name.split('.')[0] for p in donors}
    if len(keys) != 1:
        raise ValueError('expected donor seeds for a single native device identity')
    key = next(iter(keys))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output, prefix='.vork-native-', suffix='.tar.gz', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        expanded_size = 0
        with staged.open('wb') as file, gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w|') as tar:
                for donor in donors:
                    with donor.open('rb') as src:
                        size = os.fstat(src.fileno()).st_size
                        member = tarfile.TarInfo(donor.name)
                        member.size = size
                        tar.addfile(member, src)
                        expanded_size += size
        verify_native_seed_asset(staged, key, platform)
        sha = digest(staged)
        asset = output / f'vork-native-{sha}.tar.gz'
        staged.chmod(0o644)
        staged.replace(asset)
        return key, asset, sha, expanded_size
    finally:
        staged.unlink(missing_ok=True)


def verify_native_seed_asset(asset, key, platform='linux-x64'):
    check_seed_download_size(asset)
    expected = {key + suffix for suffix in ('.pipeline-v3.vorkseed', '.queued-path.pipeline-v3.vorkseed')}
    inventory = {}
    with tarfile.open(asset, 'r:gz') as tar:
        for member in tar:
            if not member.isfile() or member.name not in expected or member.name in inventory:
                raise ValueError(f'{asset.name}: invalid seed archive member')
            with tar.extractfile(member) as src:
                # Metal can populate a native archive without reporting individual
                # pipeline keys. The release ledger requirement is Vulkan-specific.
                inventory[member.name] = validate_seed(src, member.name, require_keys=platform == 'linux-x64')
    if platform == 'darwin-arm64':
        require_mac_seeds(inventory, single=True)
    elif inventory.keys() != expected:
        raise ValueError(f'{asset.name}: incomplete seed pair')
    return inventory
