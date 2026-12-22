# Build the codec SDK and relocatable runtime together for release and development packages.
FROM ubuntu:22.04 AS codecs
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential pkg-config nasm meson ninja-build autoconf automake libtool zlib1g-dev patchelf xz-utils python3
ADD --checksum=sha256:8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz /ffmpeg.tar.xz
ADD --checksum=sha256:401813f1f89fa8fd4295805aa5284d9aed9bc7fc1fdbe554af4292f64cbabe21 https://download.videolan.org/pub/videolan/dav1d/1.5.1/dav1d-1.5.1.tar.xz /dav1d-1.5.1.tar.xz
ADD --checksum=sha256:26fcd3db88045dee380e581862a6ef106f49b74b6396ee95c2993a260b4636aa https://github.com/webmproject/libvpx/archive/refs/tags/v1.15.2.tar.gz /v1.15.2.tar.gz
ADD --checksum=sha256:be89390f13a5c9b2388ce0f44a5e89364a20c1c57ce46d382b1fcc3967057577 https://github.com/sekrit-twc/zimg/archive/refs/tags/release-3.0.6.tar.gz /release-3.0.6.tar.gz
WORKDIR /deps
RUN tar xf /dav1d-1.5.1.tar.xz && meson setup davbuild dav1d-1.5.1 --prefix=/usr --libdir=lib --buildtype=release -Denable_tests=false -Denable_tools=false && ninja -C davbuild -j6 install
RUN tar xf /v1.15.2.tar.gz && cd libvpx-1.15.2 && ./configure --prefix=/usr --enable-shared --disable-static --disable-tools --disable-examples --disable-unit-tests --disable-docs --enable-pic && make -j6 && make install
RUN tar xf /release-3.0.6.tar.gz && cd zimg-release-3.0.6 && ./autogen.sh && ./configure --prefix=/usr --disable-static && make -j6 && make install
WORKDIR /build
RUN tar xf /ffmpeg.tar.xz --strip-components=1 && find . -type f > /sources && \
    ./configure --disable-filter=perlin,codecview --disable-autodetect --disable-gpl --disable-nonfree \
      --enable-shared --disable-static --disable-doc --disable-debug --disable-network --disable-ffplay \
      --enable-zlib --enable-libvpx --enable-libdav1d --enable-libzimg --prefix=/usr && \
    grep -Fx '#define FFMPEG_LICENSE "LGPL version 2.1 or later"' config.h && \
    make -j6 && make install DESTDIR=/stage
# Package corresponding source after component selection. Keep build files
# and public headers, but only include filter implementations and internal
# headers used by this build. Omit unused test and platform code.
RUN python3 - <<'PYTHON'
from pathlib import Path
used = set()
for dep in Path('.').rglob('*.d'):
    used.update(Path(item) for item in dep.read_text().split())
with open('../selected', 'w') as selected:
    for name in Path('../sources').read_text().splitlines():
        path = Path(name)
        if path.parts[0] == 'libavfilter' and path.suffix in {'.c', '.h', '.asm', '.S'}:
            if path not in used and not (Path('/stage/usr/include') / path).exists():
                continue
        print(name, file=selected)
PYTHON
RUN XZ_OPT=-3 tar -cJf /ffmpeg-9.0.2.tar.xz \
    --exclude='tests/checkasm/*.[ch]' --exclude='tests/checkasm/*/*' \
    --exclude=tiny_ssim.c --exclude=make_sunver.pl --exclude=t2h.pm --exclude=texi2pod.pl \
    --exclude=target_dec_fate.sh --exclude='libswresample/tests/swresample.c' \
    --exclude=COPYING.GPLv2 --exclude=COPYING.GPLv3 --exclude=flac_dsp_gpl.asm --exclude='macos_kperf.*' --exclude='libavutil/aarch64/crc.S' \
    --exclude='libavcodec/aarch64/ac3dsp*' -T ../selected
# Keep replaceable shared objects under their SONAMEs. npm drops symlinks.
RUN set -eu; mkdir /media-runtime; cd /media-runtime; \
    cp /stage/usr/bin/ffmpeg /stage/usr/bin/ffprobe .; \
    cp -L /stage/usr/lib/*.so.[0-9][0-9] /stage/usr/lib/*.so.[0-9] /usr/lib/libdav1d.so.7 /usr/lib/libzimg.so.2 /usr/lib/libvpx.so.11 .; \
    for file in *; do patchelf --force-rpath --set-rpath '$ORIGIN' "$file"; done; \
    ./ffmpeg -L 2>/dev/null | grep 'Lesser General Public'; ./ffprobe -version; \
    cp /deps/dav1d-1.5.1/COPYING dav1d-COPYING; cp /deps/dav1d-1.5.1/doc/PATENTS dav1d-PATENTS; \
    cp /deps/libvpx-1.15.2/LICENSE libvpx-LICENSE; cp /deps/libvpx-1.15.2/PATENTS libvpx-PATENTS; \
    cp /deps/zimg-release-3.0.6/COPYING zimg-COPYING; \
    cp /build/COPYING.LGPLv2.1 /ffmpeg-9.0.2.tar.xz .; chmod 644 ffmpeg-9.0.2.tar.xz
FROM scratch AS media
COPY --from=codecs /media-runtime/ /runtime/
COPY --from=codecs /stage/usr/include/ /include/

FROM rust:1.96.0-slim AS rust
FROM ubuntu:22.04 AS build
COPY --from=media /include/ /opt/media/include/
ENV VORK_LINUX_DIST_AV_HEADERS=/opt/media/include
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates pkg-config clang libclang-dev python3 && rm -rf /var/lib/apt/lists/*
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup CARGO_TARGET_DIR=/target
WORKDIR /src
# Resolve the checkout's Rust channel once, before the per-commit build step.
COPY rust-toolchain.toml ./
RUN rustc --version
COPY dist/slang.json ./dist/
COPY scripts/install-slang ./scripts/
RUN python3 scripts/install-slang /opt/slang
ENV VORK_SLANGC=/opt/slang/bin/slangc
ARG VORK_SHADER_CACHE=dist/empty-shader-cache
COPY ${VORK_SHADER_CACHE} /shader-cache
ARG VORK_BUILD_COMMIT
# Compile with the checkout visible only to this step. Drop the private Cargo
# products and downloads before BuildKit snapshots the release outputs.
RUN --mount=type=bind,target=/src,rw \
    mkdir -p /target /release/licenses && test -n "$VORK_BUILD_COMMIT" \
    && VORK_BUILD_COMMIT="$VORK_BUILD_COMMIT" python3 scripts/build-with-shader-cache --cache /shader-cache -- cargo build --locked --release -p vork-cli --message-format=json-render-diagnostics > /target/build.jsonl \
    && strip --strip-unneeded /target/release/vork \
    && python3 scripts/linux-build-receipt.py --requirements dist/linux-build.json /target/build.jsonl /target/release/vork /target/release/vork-build.json \
    && mv /target/release/vork /target/release/vork-build.json /target/release/vork-slang-filesystem /release/ \
    && cp crates/vork-render/src/ltc/LICENSE.ltc crates/vork-render/src/ltc/LICENSE.three /release/licenses/ \
    && cp crates/vork-render/src/ltc/README.md /release/licenses/LTC.md \
    && rm -rf /target "$CARGO_HOME/registry" "$CARGO_HOME/git"
RUN /release/vork --version && objdump -T /release/vork | sed -n 's/.*(GLIBC_\([0-9.]*\)).*/\1/p' | sort -Vu | tail -1
FROM ubuntu:22.04 AS smoke
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgcc-s1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /release/vork /usr/local/bin/vork
RUN vork --version
FROM scratch AS artifact
COPY --from=build /shader-cache /shader-cache
COPY --from=smoke /usr/local/bin/vork /vork
COPY --from=build /release/vork-build.json /vork-build.json
COPY --from=build /release/vork-slang-filesystem /vork-slang-filesystem
COPY --from=build /release/licenses /licenses
COPY --from=media /runtime/ /vork-media/
