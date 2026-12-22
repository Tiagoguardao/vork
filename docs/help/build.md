BUILD FROM SOURCE
From the checkout root, follow docs/BUILD.md for platform prerequisites, the pinned
Slang installer and workspace tests. Building and running help require no GPU.
Set VORK_SLANGC to the absolute path of the pinned slangc for build and runtime,
or put it on PATH. Build with cargo +1.96 build --release --workspace --locked.
Run target/release/vork help (or use $CARGO_TARGET_DIR/release/vork).
For Windows commands and optional runtime dependencies, use vork help build --all.
<!-- all -->
Windows x64 needs Visual Studio Build Tools (Desktop development with C++), LLVM
(libclang), Python 3.12+, Rust 1.96 and Developer PowerShell. Choose an unused Slang destination.
    python scripts/install-slang "$env:LOCALAPPDATA/vork/slang-2026.21"
    $env:VORK_SLANGC = "$env:LOCALAPPDATA/vork/slang-2026.21/bin/slangc.exe"
    cargo +1.96 build --release --workspace --locked
    .\target\release\vork.exe help

Linux builds can set VORK_SHADER_TARGETS=spirv to skip Metal. For GPU and binary
installation requirements see vork help limits. Linux/Windows video output and
audio muxing use FFmpeg on PATH. The macOS and Linux packages include FFmpeg and ffprobe
for input. Other builds need both on PATH for footage. Native Mac H.264
uses VideoToolbox. On Windows set VORK_OIDN to the installed bin/OpenImageDenoise.dll
for denoising. To enable GPU tests in PowerShell set $env:VORK_GPU_TESTS = "1".
