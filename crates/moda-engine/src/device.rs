//! device.rs — headless wgpu device acquisition across Metal, Vulkan, and
//! software Vulkan (lavapipe) backends selectable by env/flag.
//!
//! Backend selection precedence: explicit `--backend` flag → `WGPU_BACKEND`
//! env var → auto (all backends, first adapter). `lavapipe` selects the
//! Vulkan backend and REQUIRES a CPU-type adapter (Mesa llvmpipe via
//! `VK_ICD_FILENAMES=…lvp_icd.x86_64.json`); it fails loudly when only a real
//! GPU is present so software-backend runs cannot silently pick a hardware GPU.

use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, bail, Context, Result};

/// Set by wgpu's device-lost callback when the GPU device is genuinely lost.
/// Process-global because the callback is a `'static` closure and the engine is
/// process-global (moda-mobile-ffi's `engine_slot`). A lost device is permanent:
/// callers must rebuild the [`GpuContext`]/`Engine` rather than retry on it.
///
/// This is the signal of last resort. A loss can surface to the render caller
/// three ways: (1) a failed buffer map ([`is_device_lost_error`]); (2) a poll
/// that wgpu treats as fatal; (3) a later GPU call (e.g. `Queue::write_buffer`)
/// validating against the now-invalid device and PANICKING. Cases (2) and (3)
/// never return an `Err` the caller can classify, so this flag lets the caller
/// drop a dead engine even when the render unwound via a panic.
static DEVICE_LOST: AtomicBool = AtomicBool::new(false);

/// True once wgpu's device-lost callback has fired for the current device.
/// moda-mobile-ffi checks this after every render and drops its process-global
/// engine when set, so the next render rebuilds the device.
pub fn device_lost_flag() -> bool {
    DEVICE_LOST.load(Ordering::Acquire)
}

/// Clear the device-lost flag — call right after building a fresh
/// [`GpuContext`], so a loss recorded against the previous (now-dropped) device
/// does not immediately condemn the new one.
pub fn clear_device_lost_flag() {
    DEVICE_LOST.store(false, Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    Auto,
    Metal,
    Vulkan,
    /// Vulkan + require a software (CPU) adapter.
    Lavapipe,
}

impl BackendChoice {
    pub fn parse(s: &str) -> Result<BackendChoice> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(BackendChoice::Auto),
            "metal" => Ok(BackendChoice::Metal),
            "vulkan" => Ok(BackendChoice::Vulkan),
            "lavapipe" => Ok(BackendChoice::Lavapipe),
            other => bail!("unknown backend '{other}' (metal|vulkan|lavapipe|auto)"),
        }
    }

    /// flag (if given) → WGPU_BACKEND env → auto.
    pub fn resolve(flag: Option<&str>) -> Result<BackendChoice> {
        if let Some(f) = flag {
            return BackendChoice::parse(f);
        }
        if let Ok(env) = std::env::var("WGPU_BACKEND") {
            if !env.is_empty() {
                return BackendChoice::parse(&env);
            }
        }
        Ok(BackendChoice::Auto)
    }

    fn backends(self) -> wgpu::Backends {
        match self {
            BackendChoice::Auto => wgpu::Backends::all(),
            BackendChoice::Metal => wgpu::Backends::METAL,
            BackendChoice::Vulkan | BackendChoice::Lavapipe => wgpu::Backends::VULKAN,
        }
    }
}

#[derive(Clone)]
pub struct GpuContext {
    /// Standalone contexts own their canvas compiler. Embedded contexts use the renderer’s registration.
    #[cfg(not(target_arch = "wasm32"))]
    pub pipeline_device: Option<std::sync::Arc<moda_text_draw::device::PipelineDevice>>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub sample_counts: SampleCounts,
    /// Whether the PRESENTATION surface can be a `COPY_SRC` source.
    /// NOT a raw capability read — it's forced on for wasm32 (browsers back
    /// COPY_SRC for canvas textures even though wgpu's webgpu backend doesn't
    /// advertise it) and uses real advertised caps on native; see
    /// `new_async_for_surface`. When true, backdrop-effect frames present
    /// DIRECTLY into the swapchain (configured with `RENDER_ATTACHMENT | COPY_SRC`)
    /// and copy only the small backdrop region back out of it for the effect chain.
    /// When false — notably Dawn's Android Vulkan swapchains, which can't be a
    /// copy source — those frames fall back to the offscreen target + full-frame
    /// blit. `false` on the native / headless `new` path (no surface to query).
    pub surface_copy_src: bool,
}

/// Supported resolves for the color and depth/stencil attachments drawn in one pass.
#[derive(Clone, Copy)]
pub struct SampleCounts {
    rgba: wgpu::TextureFormatFeatureFlags,
    bgra: wgpu::TextureFormatFeatureFlags,
    float: wgpu::TextureFormatFeatureFlags,
    masks: MaskSampleCounts,
}

#[derive(Clone, Copy)]
pub(crate) struct MaskSampleCounts {
    pub(crate) color: u32,
    pub(crate) stencil: u32,
}

impl MaskSampleCounts {
    pub(crate) fn for_pass(self, stencil: bool) -> u32 {
        if stencil { self.stencil } else { self.color }
    }
}

impl SampleCounts {
    pub fn query(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        Self::from_target(device.features(), adapter.get_downlevel_capabilities().flags,
            |format| adapter.get_texture_format_features(format).flags)
    }

    /// Resolve sample counts using the same format queries on hardware and in
    /// release admission. The latter records or replays the adapter's answers.
    pub fn from_target(
        features: wgpu::Features, downlevel: wgpu::DownlevelFlags,
        advertised: impl Fn(wgpu::TextureFormat) -> wgpu::TextureFormatFeatureFlags,
    ) -> Self {
        let flags = |format: wgpu::TextureFormat| {
            let advertised = advertised(format);
            if features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
                || !downlevel.contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT)
            {
                advertised
            } else {
                advertised & format.guaranteed_format_features(features).flags
            }
        };
        Self::from_format_flags(flags)
    }

    pub(crate) fn from_format_flags(flags: impl Fn(wgpu::TextureFormat) -> wgpu::TextureFormatFeatureFlags) -> Self {
        use wgpu::TextureFormat as F;
        let depth = flags(crate::depth::FORMAT);
        let frame = |format| resolve_counts(flags(format), depth);
        let mask_color = flags(F::R8Unorm);
        let requested = crate::effects::mask::MASK_SAMPLE_COUNT;
        Self {
            rgba: frame(F::Rgba8Unorm),
            bgra: frame(F::Bgra8Unorm),
            float: frame(F::Rgba16Float),
            masks: MaskSampleCounts {
                color: choose_samples(resolve_counts(mask_color, mask_color), requested),
                stencil: choose_samples(resolve_counts(mask_color, flags(F::Stencil8)), requested),
            },
        }
    }

    pub fn frame(self, format: wgpu::TextureFormat, requested: u32) -> u32 {
        let flags = match format {
            wgpu::TextureFormat::Bgra8Unorm => self.bgra,
            wgpu::TextureFormat::Rgba16Float => self.float,
            _ => self.rgba,
        };
        choose_samples(flags, requested)
    }

    pub(crate) fn masks(self) -> MaskSampleCounts { self.masks }

    #[cfg(test)]
    pub(crate) fn limit_mask_stencil_to_single_sample(&mut self) {
        self.masks.stencil = 1;
    }
}

fn resolve_counts(color: wgpu::TextureFormatFeatureFlags, stencil: wgpu::TextureFormatFeatureFlags)
    -> wgpu::TextureFormatFeatureFlags {
    if color.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
        color & stencil
    } else {
        wgpu::TextureFormatFeatureFlags::empty()
    }
}

fn choose_samples(flags: wgpu::TextureFormatFeatureFlags, requested: u32) -> u32 {
    [8, 4, 2].into_iter().find(|&count| count <= requested && flags.sample_count_supported(count)).unwrap_or(1)
}

/// True when `err`'s chain shows the wgpu device is genuinely LOST — a state
/// that never recovers, so callers holding a long-lived [`GpuContext`]/`Engine`
/// must rebuild it instead of retrying (moda-mobile-ffi drops its process-global
/// engine slot on this). On Android a loss means a driver reset, GPU OOM, or
/// background GPU-work reclaim.
///
/// A failed buffer map ([`wgpu::BufferAsyncError`]) is the recoverable-vs-lost
/// boundary signal we key on: the map callback fires `Err` when the buffer's
/// device is lost or destroyed, and no retry on the same device will ever
/// succeed.
///
/// A fence timeout can mean a slow frame. Only explicit loss or a failed
/// map invalidates the engine. A wrong submission index is a caller error.
pub fn is_device_lost_error(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.is::<wgpu::BufferAsyncError>()
            || matches!(cause.downcast_ref::<wgpu::PollError>(), Some(wgpu::PollError::DeviceLost(..))))
}

impl GpuContext {
    pub fn new(choice: BackendChoice) -> Result<GpuContext> {
        Self::new_with_timestamps(choice, false)
    }

    fn new_with_timestamps(choice: BackendChoice, profile: bool) -> Result<GpuContext> {
        // Headless: no display handle, no surface (wgpu 29 dedicated ctor).
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = choice.backends();
        let instance = wgpu::Instance::new(instance_desc);

        let adapter = match choice {
            BackendChoice::Lavapipe => {
                let adapters =
                    pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
                adapters
                    .into_iter()
                    .find(|a| a.get_info().device_type == wgpu::DeviceType::Cpu)
                    .ok_or_else(|| {
                        anyhow!(
                            "backend 'lavapipe' requested but no CPU-type Vulkan adapter found \
                             (is Mesa llvmpipe installed and VK_ICD_FILENAMES set?)"
                        )
                    })?
            }
            // HighPerformance: when both a discrete GPU ICD and lavapipe are
            // visible, the default no-preference request does not guarantee the
            // discrete adapter wins; this selects the discrete GPU deterministically
            // for headless rendering. Surface creation (`new_async_for_surface`)
            // keeps the no-preference default.
            _ => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("no GPU adapter for {choice:?}: {e}"))?,
        };

        let adapter_info = adapter.get_info();
        let descriptor = Self::device_descriptor(&adapter, profile);
        // Bounded retry ladder — see `fallback_descriptors` for why each tier
        // exists (adapter-parity for advertised-below-default adapters, spec
        // baseline for advertised-above-grantable ones, WEB-NEXTJS-21G).
        // Server-lane requests succeed on the first attempt, so the ladder
        // never runs there.
        let (device, queue) = match pollster::block_on(adapter.request_device(&descriptor)) {
            Ok(pair) => pair,
            Err(first_err) => {
                let [parity, baseline] = Self::fallback_descriptors(adapter.limits());
                match pollster::block_on(adapter.request_device(&parity)) {
                    Ok(pair) => pair,
                    Err(parity_err) => pollster::block_on(adapter.request_device(&baseline))
                        .with_context(|| {
                            format!(
                                "wgpu device request failed (parity and baseline limits also \
                                 rejected: {first_err}; parity: {parity_err})"
                            )
                        })?,
                }
            }
        };
        // Publish the GRANTED per-axis texture limit so the raster/SVG sizing
        // policy clamps to what this device can actually create — on a
        // baseline-tier device (8192) an oversized photo downscales at decode
        // instead of failing texture creation mid-render.
        moda_assets::constants::set_live_max_texture_dimension(
            device.limits().max_texture_dimension_2d,
        );

        // Record + log the loss ONCE. The flag lets the render caller drop a
        // dead engine even when the loss surfaces as a panic from a later GPU
        // call (e.g. `Queue::write_buffer` validating against the invalid
        // device) rather than as a classifiable `Err`. stderr is teed to
        // logcat under ModaNativeStdio on Android.
        device.set_device_lost_callback(|reason, message| {
            DEVICE_LOST.store(true, Ordering::Release);
            let _ = writeln!(std::io::stderr(), "moda-engine: ERROR: GPU device lost ({reason:?}): {message}");
        });

        let sample_counts = SampleCounts::query(&adapter, &device);

        Ok(GpuContext {
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_device: Some(std::sync::Arc::new(moda_text_draw::device::PipelineDevice::register(&device, Some(queue.clone()), None))),
            device,
            queue,
            adapter_info,
            sample_counts,
            // No presentation surface on the blocking/native path.
            surface_copy_src: false,
        })
    }

    /// Request `maxTextureDimension2D = min(16384, adapter limit)` so
    /// full-resolution photo pattern textures fit up to the device limit
    /// (see `moda_assets::constants::MAX_TEXTURE_DIMENSION`). wgpu's default
    /// limit is 8192, which would reject larger textures that the adapter supports.
    fn device_descriptor(
        adapter: &wgpu::Adapter,
        profile: bool,
    ) -> wgpu::DeviceDescriptor<'static> {
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = limits
            .max_texture_dimension_2d
            .max(16384.min(adapter.limits().max_texture_dimension_2d));
        limits.max_multiview_view_count = adapter.limits().max_multiview_view_count;
        let paint_arrays = wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        let paint = if adapter.features().contains(paint_arrays) {
            limits.max_binding_array_elements_per_shader_stage = adapter.limits().max_binding_array_elements_per_shader_stage;
            paint_arrays
        } else { wgpu::Features::empty() };
        let timestamps =
            profile || std::env::var("MODA_GPU_TIMESTAMPS").is_ok_and(|value| value == "1") || crate::prof::gpu();
        wgpu::DeviceDescriptor {
            required_limits: limits,
            required_features: paint | (adapter.features() & (wgpu::Features::MULTIVIEW | wgpu::Features::MULTISAMPLE_ARRAY | wgpu::Features::DUAL_SOURCE_BLENDING)) | Self::timestamp_features(
                adapter.get_info().backend,
                adapter.features(),
                timestamps,
                profile,
            ),
            ..Default::default()
        }
    }

    /// The timestamp features a device asks for: `TIMESTAMP_QUERY` when timing is on, plus
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS` for a profiled device (the format pass's readback timing), except on Metal.
    /// Apple GPUs sample counters only at encoder boundaries, so wgpu emulates `write_timestamp` with extra blit
    /// encoders; with them in the format pass's readback, that command buffer never completes and the wait for it
    /// hangs. Without the feature the format pass times its readback from a separate submission instead.
    fn timestamp_features(
        backend: wgpu::Backend,
        adapter: wgpu::Features,
        timestamps: bool,
        profile: bool,
    ) -> wgpu::Features {
        if !timestamps || !adapter.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return wgpu::Features::empty();
        }
        let mut wanted = wgpu::Features::TIMESTAMP_QUERY;
        if profile && backend != wgpu::Backend::Metal {
            wanted |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        }
        adapter & wanted
    }

    /// The bounded requestDevice retry ladder that follows a rejected
    /// [`Self::device_descriptor`] opt-in. Two descriptors, tried in order:
    ///
    /// 1. **Adapter parity** — exactly what the adapter advertises
    ///    (`adapter.limits()`). Recovers adapters that advertise LESS than the
    ///    WebGPU defaults (the iOS simulator's Metal adapter reports
    ///    `max_inter_stage_shader_variables = 15` < default 16), where any
    ///    default-based request over-asks. Shaders that genuinely exceed a
    ///    granted limit still fail at pipeline creation with a precise error.
    /// 2. **Spec baseline** — `wgpu::Limits::default()`, the WebGPU-spec
    ///    minimums every conformant implementation must grant. Recovers
    ///    adapters that advertise MORE than their own `requestDevice` grants
    ///    (WEB-NEXTJS-21G: `maxTextureDimension2D` advertised 16384, granted
    ///    8192 — and the parity tier re-requests the advertised lie, so it
    ///    deterministically fails the same way; the browser's actual grants
    ///    were exactly the spec baseline). The engine only ever opts in ABOVE
    ///    baseline for `max_texture_dimension_2d` (see
    ///    [`Self::device_descriptor`]), so landing on this tier costs only
    ///    texture headroom — and the sizing policy tracks the granted limit
    ///    (`moda_assets::constants::set_live_max_texture_dimension`), so
    ///    oversized rasters downscale instead of failing texture creation.
    fn fallback_descriptors(adapter_limits: wgpu::Limits) -> [wgpu::DeviceDescriptor<'static>; 2] {
        [
            wgpu::DeviceDescriptor {
                required_limits: adapter_limits,
                ..Default::default()
            },
            wgpu::DeviceDescriptor {
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            },
        ]
    }

    /// WASM-EDITOR PROTOTYPE (research/wasm-editor/SPIKE-wasm-render.md): async
    /// device acquisition for environments where blocking is impossible
    /// (browser WebGPU via wgpu's webgpu backend). Caller owns the
    /// `wgpu::Instance` (it also creates the canvas surface) and may pass
    /// that surface so the adapter is presentation-compatible. Pure async —
    /// also works on native, where it is simply unused today.
    pub async fn new_async_for_surface(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<GpuContext> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface,
                ..Default::default()
            })
            .await
            .map_err(|e| anyhow!("no GPU adapter: {e}"))?;
        let adapter_info = adapter.get_info();
        let descriptor = Self::device_descriptor(&adapter, false);
        // Same bounded retry ladder as the blocking `new` path — see
        // `fallback_descriptors` (adapter parity for the iOS-sim Metal case,
        // spec baseline for the advertised-but-refused-limit case,
        // WEB-NEXTJS-21G).
        let (device, queue) = match adapter.request_device(&descriptor).await {
            Ok(pair) => pair,
            Err(first_err) => {
                let [parity, baseline] = Self::fallback_descriptors(adapter.limits());
                match adapter.request_device(&parity).await {
                    Ok(pair) => pair,
                    Err(parity_err) => {
                        adapter.request_device(&baseline).await.with_context(|| {
                            format!(
                                "wgpu device request failed (parity and baseline limits also \
                                 rejected: {first_err}; parity: {parity_err})"
                            )
                        })?
                    }
                }
            }
        };
        // Publish the GRANTED per-axis texture limit for the sizing policy —
        // see the blocking path's comment.
        moda_assets::constants::set_live_max_texture_dimension(
            device.limits().max_texture_dimension_2d,
        );
        let sample_counts = SampleCounts::query(&adapter, &device);
        // Can the presentation surface be a copy SOURCE? Backdrop
        // frames then present direct and copy only their region back out of the
        // swapchain; otherwise they keep the offscreen + blit path.
        //
        // On the WEB (wgpu's webgpu backend) `get_capabilities` HARDCODES surface
        // usages to RENDER_ATTACHMENT and never introspects the canvas, but
        // `configure` passes the requested usage straight through to
        // `GPUCanvasContext.configure`, which WebGPU canvases back for
        // `RENDER_ATTACHMENT | COPY_SRC`. So the canvas (not the under-reporting
        // capability) is authoritative: force it on for wasm32. On NATIVE backends
        // the advertised usages are real — honor them (Dawn's Android Vulkan
        // swapchains, notably, can't be a copy source). `false` when there is no
        // surface (headless / readback).
        let surface_copy_src = compatible_surface
            .map(|s| {
                cfg!(target_arch = "wasm32")
                    || s.get_capabilities(&adapter)
                        .usages
                        .contains(wgpu::TextureUsages::COPY_SRC)
            })
            .unwrap_or(false);
        Ok(GpuContext {
            #[cfg(not(target_arch = "wasm32"))]
            pipeline_device: Some(std::sync::Arc::new(moda_text_draw::device::PipelineDevice::register(&device, Some(queue.clone()), None))),
            device,
            queue,
            adapter_info,
            sample_counts,
            surface_copy_src,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_never_requests_encoder_timestamps() {
        let ts = wgpu::Features::TIMESTAMP_QUERY;
        let all = ts | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let f = GpuContext::timestamp_features;
        // A profiled Metal device times the format pass, never with timestamps inside encoders.
        assert_eq!(f(wgpu::Backend::Metal, all, true, true), ts);
        // Other backends keep the readback timestamp.
        assert_eq!(f(wgpu::Backend::Vulkan, all, true, true), all);
        assert_eq!(f(wgpu::Backend::Dx12, all, true, true), all);
        // Bench timing (MODA_GPU_TIMESTAMPS) asks for pass timestamps only.
        assert_eq!(f(wgpu::Backend::Vulkan, all, true, false), ts);
        // Nothing without timing, or without adapter support.
        assert_eq!(f(wgpu::Backend::Vulkan, all, false, true), wgpu::Features::empty());
        let encoders_only = wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        assert_eq!(f(wgpu::Backend::Vulkan, encoders_only, true, true), wgpu::Features::empty());
        assert_eq!(f(wgpu::Backend::Vulkan, ts, true, true), ts);
    }

    #[test]
    #[ignore = "requires a working GPU adapter"]
    fn max_sample_count_is_supported_and_clamps() {
        let gpu = GpuContext::new(BackendChoice::Auto).expect("GPU test requires a working adapter");
        let counts = gpu.sample_counts;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        for requested in [1, 2, 4] {
            let selected = counts.frame(format, requested);
            assert!(matches!(selected, 1 | 2 | 4) && selected <= requested);
            assert_eq!(counts.frame(format, selected), selected);
        }
    }

    #[test]
    fn samples_require_color_resolve_and_the_actual_stencil_format() {
        use wgpu::{TextureFormat as F, TextureFormatFeatureFlags as C};
        let color = C::MULTISAMPLE_X2 | C::MULTISAMPLE_X4 | C::MULTISAMPLE_RESOLVE;
        let counts = SampleCounts::from_format_flags(|format| match format {
            F::Rgba8Unorm | F::R8Unorm => color,
            F::Rgba16Float => color - C::MULTISAMPLE_X2,
            F::Bgra8Unorm => color - C::MULTISAMPLE_RESOLVE,
            F::Depth24PlusStencil8 => C::MULTISAMPLE_X4,
            F::Stencil8 => C::empty(),
            unexpected => panic!("unexpected attachment format {unexpected:?}"),
        });
        assert_eq!(counts.frame(F::Rgba8Unorm, 4), 4);
        assert_eq!(counts.frame(F::Rgba8Unorm, 2), 1);
        assert_eq!(counts.frame(F::Bgra8Unorm, 4), 1);
        assert_eq!(counts.frame(F::Rgba16Float, 4), 4);
        assert_eq!(counts.masks().color, 4);
        assert_eq!(counts.masks().stencil, 1);
    }

    #[test]
    fn mask_samples_require_r8_multisampling_and_resolve() {
        use wgpu::{TextureFormat as F, TextureFormatFeatureFlags as C};
        let full = C::MULTISAMPLE_X4 | C::MULTISAMPLE_RESOLVE;
        for r8 in [C::MULTISAMPLE_RESOLVE, C::MULTISAMPLE_X4] {
            let counts = SampleCounts::from_format_flags(|f| if f == F::R8Unorm { r8 } else { full });
            assert_eq!(counts.masks().color, 1, "{r8:?}");
            assert_eq!(counts.masks().stencil, 1, "{r8:?}");
        }
    }

    #[test]
    fn buffer_map_failure_classifies_as_device_loss() {
        // The exact chain readback.rs produces when the map callback fires Err
        // because the buffer's device was lost or destroyed.
        let map = anyhow::Error::new(wgpu::BufferAsyncError).context("map_async channel");
        assert!(is_device_lost_error(&map));
    }

    #[test]
    fn explicit_poll_loss_survives_readback_context() {
        let lost = wgpu::PollError::DeviceLost(wgpu::DeviceLostReason::Parent, "lost".into());
        assert!(is_device_lost_error(&anyhow::Error::new(lost).context("readback")));
    }

    #[test]
    fn poll_timeout_is_not_device_loss() {
        // REGRESSION GUARD (the bug that broke mobile canvas-open): a poll
        // timeout is a SLOW frame on a healthy device — a first-render shader
        // compile or a GPU watchdog `VK_TIMEOUT`. Misclassifying it as loss
        // drops a healthy engine, forcing a cold rebuild + recompile that times
        // out again — a loop. The exact chain readback.rs / frame.rs produce on
        // a slow poll:
        let poll =
            anyhow::Error::new(wgpu::PollError::Timeout).context("device poll during readback");
        assert!(!is_device_lost_error(&poll));
        let submit =
            anyhow::Error::new(wgpu::PollError::Timeout).context("device poll after submit");
        assert!(!is_device_lost_error(&submit));
    }

    #[test]
    fn poll_wrong_submission_index_is_not_device_loss() {
        // A wrong index — a caller bug, not a device condition.
        let wrong = anyhow::Error::new(wgpu::PollError::WrongSubmissionIndex(7, 3))
            .context("device poll after submit");
        assert!(!is_device_lost_error(&wrong));
    }

    #[test]
    fn device_lost_flag_round_trips() {
        // The flag is process-global; this test owns it within its own
        // set/clear pair (no other test touches it).
        clear_device_lost_flag();
        assert!(!device_lost_flag());
        DEVICE_LOST.store(true, Ordering::Release);
        assert!(device_lost_flag());
        clear_device_lost_flag();
        assert!(!device_lost_flag());
    }

    #[test]
    fn fallback_descriptors_are_parity_then_spec_baseline() {
        // WEB-NEXTJS-21G ladder shape: tier 1 re-requests exactly what the
        // adapter advertises (recovers advertised-below-default adapters);
        // tier 2 drops to the WebGPU-spec baseline every conformant
        // implementation must grant (recovers adapters whose requestDevice
        // refuses their own advertised limits — the parity tier re-requests
        // the lie, so only a baseline tier can recover that shape).
        let mut advertised = wgpu::Limits::default();
        advertised.max_texture_dimension_2d = 16384; // the advertised lie
        advertised.max_compute_invocations_per_workgroup = 1024;
        let [parity, baseline] = GpuContext::fallback_descriptors(advertised.clone());
        assert_eq!(parity.required_limits, advertised);
        assert_eq!(baseline.required_limits, wgpu::Limits::default());
        // The baseline tier must never itself opt in above spec defaults —
        // that is the whole point of the tier.
        assert_eq!(baseline.required_limits.max_texture_dimension_2d, 8192);
        assert_eq!(
            baseline
                .required_limits
                .max_compute_invocations_per_workgroup,
            256
        );
    }

    #[test]
    fn ordinary_errors_do_not_classify_as_device_loss() {
        assert!(!is_device_lost_error(&anyhow::anyhow!(
            "scene has no pages"
        )));
        let wrapped = anyhow::anyhow!("inner").context("GPU device init");
        assert!(!is_device_lost_error(&wrapped));
    }
}


/// Readers only inspect published values. A failed attempt stays scalar and can
/// be retried after the driver has had time to recover from allocation pressure.
#[derive(Default)]
enum Attempt {
    #[default]
    Idle,
    Building,
    Failed(std::time::Instant),
}

impl Attempt {
    fn may_start(&self) -> bool {
        match self {
            Self::Idle => true,
            Self::Building => false,
            Self::Failed(at) => at.elapsed() >= std::time::Duration::from_secs(1),
        }
    }
}

struct Publication<T> {
    ready: std::sync::OnceLock<T>,
    attempt: std::sync::Mutex<Attempt>,
}

pub(crate) struct OptionalPipeline<T>(std::sync::OnceLock<std::sync::Arc<Publication<T>>>);

impl<T> Default for OptionalPipeline<T> {
    fn default() -> Self { Self(Default::default()) }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync + 'static> OptionalPipeline<T> {
    pub(crate) fn request(&self, device: &wgpu::Device, family: &'static str,
        hint: impl FnOnce() -> Option<String> + Send + 'static,
        build: impl FnOnce(&wgpu::Device, Option<&wgpu::PipelineCache>) -> anyhow::Result<T> + Send + 'static) {
        let slot = self.0.get_or_init(|| std::sync::Arc::new(Publication {
            ready: Default::default(), attempt: Default::default(),
        }));
        if slot.ready.get().is_some() { return; }
        {
            let mut attempt = slot.attempt.lock().unwrap();
            if !attempt.may_start() || slot.ready.get().is_some() { return; }
            *attempt = Attempt::Building;
        }
        let result = slot.clone();
        let compiler = moda_text_draw::device::OptionalCompiler::new(device);
        let worker = compiler.clone();
        if compiler.enqueue(move || {
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker.compile(family, hint().as_deref(), build)));
            if let Ok(Ok(pipeline)) = built {
                let _ = result.ready.set(pipeline);
            }
            else { *result.attempt.lock().unwrap() = Attempt::Failed(std::time::Instant::now()); }
        }).is_err() {
            *slot.attempt.lock().unwrap() = Attempt::Failed(std::time::Instant::now());
        }
    }
}

impl<T> OptionalPipeline<T> {
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn request(&self, _: &wgpu::Device, _: &'static str, _: impl FnOnce() -> Option<String>,
        _: impl FnOnce(&wgpu::Device, Option<&wgpu::PipelineCache>) -> anyhow::Result<T>) {}

    pub(crate) fn failed(&self) -> bool {
        self.0.get().is_some_and(|s| s.ready.get().is_none() && matches!(*s.attempt.lock().unwrap(), Attempt::Failed(_)))
    }

    pub(crate) fn ready(&self) -> Option<&T> { self.0.get()?.ready.get() }
}

#[cfg(test)]
thread_local! {
    pub(crate) static VARIANT_DRAWS: std::cell::RefCell<std::collections::HashSet<&'static str>> = Default::default();
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optional_tests {
    use super::*;

    #[test]
    #[ignore = "requires a working GPU adapter"]
    fn failed_capture_pipeline_can_be_published_after_recovery() {
        let gpu = GpuContext::new(BackendChoice::Auto).unwrap();
        let slot = OptionalPipeline::<u32>::default();
        slot.request(&gpu.device, "retry test", || None, |_, _| anyhow::bail!("temporary pressure"));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !slot.failed() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        while slot.ready().is_none() {
            assert!(std::time::Instant::now() < deadline);
            slot.request(&gpu.device, "retry test", || None, |_, _| Ok(7));
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(slot.ready(), Some(&7));
    }
}
