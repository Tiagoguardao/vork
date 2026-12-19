//! Shared resource admission diagnostic for renderer and encoder.
/// The refusal every device-limit check returns: a typed device failure of a working device,
/// wherever it surfaces.
pub fn device_limit(
    label: impl std::fmt::Display,
    requested: impl std::fmt::Display,
    limit: impl std::fmt::Display,
    remedy: &str,
) -> crate::DeviceLimit {
    crate::DeviceLimit(
        format!("{label} exceeds device limit: requested {requested}; limit {limit}; {remedy}; see vork help limits")
    )
}

/// The first terminal GPU failure, retained by the session across device replacements.
#[derive(Clone, Default)]
pub struct SessionLoss(std::sync::Arc<std::sync::OnceLock<TerminalCause>>);

#[derive(Debug)]
pub struct GpuLost;
impl std::fmt::Display for GpuLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the GPU stopped responding; this vork process cannot use it again. To retry, quit vork and start a new session, or run the command again as a new vork process. Repeated attempts can leave a Mac GPU unresponsive")
    }
}
impl std::error::Error for GpuLost {}

impl SessionLoss {
    pub fn record(&self, message: String) {
        let _ = self.0.set(TerminalCause::Wgpu(message));
    }

    pub fn is_lost(&self) -> bool {
        self.0.get().is_some()
    }

    pub fn check(&self) -> anyhow::Result<()> {
        match self.0.get() {
            Some(cause) => Err(anyhow::Error::new(cause.clone()).context(GpuLost)),
            None => Ok(()),
        }
    }
}

/// wgpu can invalidate a logical device specifically because a fence wait ran out
/// of memory. Its callback names the HAL error; poll names the wgpu-core error.
#[derive(Clone, Default)]
pub struct DeviceHealth {
    pub session: SessionLoss,
    invalidated: std::sync::Arc<std::sync::OnceLock<String>>,
}

impl DeviceHealth {
    pub(crate) fn wait(&self, device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::SubmissionIndex) -> anyhow::Result<()> {
        vork_gpu_wait::wait(device, Some(target), None, None, || self.check(),
            |_| Ok(queue.submit([])), |error| {
                self.observe_poll(&error);
                self.check().err().unwrap_or_else(|| error.into())
            }).map(|_| ())
    }

    pub fn new(session: SessionLoss) -> Self {
        Self {
            session,
            ..Self::default()
        }
    }

    pub fn check(&self) -> anyhow::Result<()> {
        self.session.check()?;
        if let Some(cause) = self.invalidated.get() {
            anyhow::bail!("GPU logical device invalidated: {cause}");
        }
        Ok(())
    }

    pub fn observe_poll(&self, error: &wgpu::PollError) {
        self.observe(Report::Poll(error));
    }

    pub fn report_loss(&self, reason: wgpu::DeviceLostReason, message: &str) -> bool {
        self.observe(Report::WgpuLoss(reason, message))
    }

    fn observe(&self, report: Report<'_>) -> bool {
        match report.classify() {
            Decision::Terminal(cause) => {
                let _ = self.session.0.set(cause);
                true
            }
            Decision::ParentLost if self.invalidated.get().is_none() => {
                self.session
                    .record("GPU device lost: Parent device is lost".into());
                true
            }
            Decision::Invalidated(message) => {
                let _ = self.invalidated.set(message);
                false
            }
            Decision::Recoverable | Decision::ParentLost => false,
        }
    }

    pub fn observe_source(&self, error: &(dyn std::error::Error + 'static)) {
        let mut source = Some(error);
        while let Some(error) = source {
            if let Some(report) = Report::from_source(error) {
                self.observe(report);
            }
            source = error.source();
        }
    }

    pub fn api<T, E: std::error::Error + 'static>(&self, result: Result<T, E>) -> Result<T, E> {
        result.inspect_err(|error| self.observe_source(error))
    }

    pub fn observe_error(&self, error: &anyhow::Error) {
        self.observe_source(error.as_ref());
    }

    /// Observe the typed cause before a caller can dispose an owner or choose a fallback.
    pub fn checked<T>(&self, result: anyhow::Result<T>) -> anyhow::Result<T> {
        if let Err(error) = &result {
            self.observe_error(error);
        }
        self.check()?;
        result
    }
}

#[cfg(target_os = "macos")]
#[derive(Debug)]
pub(crate) struct AppleError {
    pub domain: String,
    pub code: i64,
}
#[cfg(target_os = "macos")]
impl std::fmt::Display for AppleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} code {}", self.domain, self.code)
    }
}
#[cfg(target_os = "macos")]
impl std::error::Error for AppleError {}

/// Equal integers from different APIs have different meanings.
#[derive(Debug, Clone, Copy)]
pub enum NativeStatus {
    Cuda(i32),
    Nvenc(i32),
    Metal(i64),
    Vulkan(i32),
    VideoToolbox(i32),
    LibAv(i32),
    Oidn(i32),
}

impl std::fmt::Display for NativeStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(code) => write!(f, "CUDA status {code}"),
            Self::Nvenc(code) => write!(f, "NVENC status {code}"),
            Self::Metal(code) => write!(f, "MTLCommandBufferErrorDomain code {code}"),
            Self::Vulkan(code) => write!(f, "VkResult {code}"),
            Self::LibAv(code) => write!(f, "FFmpeg AVERROR {code}"),
            Self::Oidn(code) => write!(f, "OIDN status {code}"),
            Self::VideoToolbox(code) => write!(f, "VideoToolbox status {code}"),
        }
    }
}
impl std::error::Error for NativeStatus {}

#[derive(Debug, Clone)]
enum TerminalCause {
    Wgpu(String),
    Native(&'static str, NativeStatus),
}
impl std::fmt::Display for TerminalCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Wgpu(message) => f.write_str(message),
            Self::Native(reason, status) => write!(f, "{reason} ({status})"),
        }
    }
}
impl std::error::Error for TerminalCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(_, status) => Some(status),
            _ => None,
        }
    }
}

enum Report<'a> {
    WgpuLoss(wgpu::DeviceLostReason, &'a str),
    Poll(&'a wgpu::PollError),
    #[cfg(not(target_arch = "wasm32"))]
    Hal(&'a wgpu::hal::DeviceError),
    #[cfg(not(target_arch = "wasm32"))]
    Core(&'a wgpu::wgc::device::DeviceError),
    Native(NativeStatus),
}

enum Decision {
    Terminal(TerminalCause),
    Invalidated(String),
    ParentLost,
    Recoverable,
}

impl<'a> Report<'a> {
    fn from_source(source: &'a (dyn std::error::Error + 'static)) -> Option<Self> {
        if let Some(error) = source.downcast_ref::<wgpu::PollError>() {
            return Some(Self::Poll(error));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(hal) = source.downcast_ref::<wgpu::hal::DeviceError>() {
                return Some(Self::Hal(hal));
            }
            if let Some(core) = source.downcast_ref::<wgpu::wgc::device::DeviceError>() {
                return Some(Self::Core(core));
            }
            let request = source
                .downcast_ref::<wgpu::RequestDeviceError>()
                .and_then(wgpu::RequestDeviceError::core_error)
                .or_else(|| source.downcast_ref::<wgpu::wgc::instance::RequestDeviceError>());
            if let Some(wgpu::wgc::instance::RequestDeviceError::Device(core)) = request {
                return Some(Self::Core(core));
            }
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(code) = source.downcast_ref::<ash::vk::Result>() {
            return Some(Self::Native(NativeStatus::Vulkan(code.as_raw())));
        }
        #[cfg(target_os = "macos")]
        if let Some(error) = source.downcast_ref::<AppleError>() {
            if error.domain == "MTLCommandBufferErrorDomain" {
                return Some(Self::Native(NativeStatus::Metal(error.code)));
            }
        }
        source
            .downcast_ref::<NativeStatus>()
            .copied()
            .map(Self::Native)
    }

    // The policy for all producers. Poll slice expiry and Vulkan VK_TIMEOUT
    // report a host wait budget. Only a driver execution timeout is terminal.
    fn classify(self) -> Decision {
        use Decision::*;
        use NativeStatus::*;
        match self {
            Self::Poll(wgpu::PollError::DeviceLost(reason, message)) => Self::WgpuLoss(*reason, message).classify(),
            Self::WgpuLoss(wgpu::DeviceLostReason::OutOfMemory, message) => Invalidated(message.into()),
            Self::WgpuLoss(wgpu::DeviceLostReason::Parent, _) => ParentLost,
            Self::WgpuLoss(wgpu::DeviceLostReason::Destroyed, _) => Recoverable,
            Self::WgpuLoss(wgpu::DeviceLostReason::MetalCommandBuffer(code), message) => {
                match Self::Native(Metal(code)).classify() {
                    Recoverable => Invalidated(message.into()),
                    decision => decision,
                }
            }
            Self::WgpuLoss(wgpu::DeviceLostReason::Unknown, reason) => {
                Terminal(TerminalCause::Wgpu(format!("GPU device lost: {reason}")))
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Hal(wgpu::hal::DeviceError::MetalCommandBuffer(code, message))
            | Self::Core(wgpu::wgc::device::DeviceError::MetalCommandBuffer(code, message)) => {
                Self::WgpuLoss(wgpu::DeviceLostReason::MetalCommandBuffer(*code), message).classify()
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Core(wgpu::wgc::device::DeviceError::Lost) => ParentLost,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Hal(
                error @ (wgpu::hal::DeviceError::Lost | wgpu::hal::DeviceError::LostWithReason(_)),
            ) => Terminal(TerminalCause::Wgpu(format!("GPU device lost: {error}"))),
            Self::Native(status @ (Metal(2) | Cuda(702))) => {
                Terminal(TerminalCause::Native("GPU timeout", status))
            }
            // VK_ERROR_DEVICE_LOST, NV_ENC_ERR_DEVICE_NOT_EXIST, Metal Internal
            // (including ImpactingInteractivity watchdog and InnocentVictim),
            // PageFault, AccessRevoked and DeviceRemoved, plus fatal CUDA errors.
            Self::Native(
                status @ (Vulkan(-4)
                | Nvenc(5)
                | Metal(1 | 3 | 4 | 11)
                | Cuda(214 | 700 | 709 | 710 | 714..=719)),
            ) => Terminal(TerminalCause::Native("GPU device lost", status)),
            _ => Recoverable,
        }
    }
}

impl SessionLoss {
    pub fn observe_native(&self, status: NativeStatus) {
        if let Decision::Terminal(cause) = Report::Native(status).classify() {
            let _ = self.0.set(cause);
        }
    }
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
extern "C" fn vork_encoder_metal_error(loss: &SessionLoss, code: i64) {
    loss.observe_native(NativeStatus::Metal(code));
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
extern "C" fn vork_encoder_lost(loss: &SessionLoss) -> bool {
    loss.is_lost()
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
unsafe extern "C" fn vork_encoder_release_loss(loss: *mut SessionLoss) {
    drop(unsafe { Box::from_raw(loss) });
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Select the first Vulkan memory type permitted by `memory_type_bits` that has
/// `DEVICE_LOCAL`, matching the requirement for dedicated external buffers.
pub fn select_device_local_memory_type(
    memory_type_bits: u32,
    memory_types: &[ash::vk::MemoryType],
) -> anyhow::Result<u32> {
    use anyhow::Context as _;
    memory_types
        .iter()
        .enumerate()
        .find(|&(i, m)| {
            u32::try_from(i)
                .ok()
                .and_then(|bit| 1u32.checked_shl(bit))
                .is_some_and(|mask| memory_type_bits & mask != 0)
                && m.property_flags
                    .contains(ash::vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .context("no device-local external memory type")
        .map(|(i, _)| i as u32)
}

/// Dedicated device-local Vulkan buffer allocated for `OPAQUE_FD` export.
/// Owns its raw Vulkan handles and external-memory reservation until
/// [`Self::into_wgpu`] transfers them to `wgpu`.
///
/// Callers importing an exported fd into CUDA must drop that import before
/// dropping this allocation or the `wgpu::Buffer` returned by [`Self::into_wgpu`].
#[cfg(target_os = "linux")]
pub struct ExternalVulkanBuffer {
    device: ash::Device,
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
    charge: Option<wgpu::hal::vulkan::ExternalMemoryCharge>,
    size: u64,
    allocation_size: u64,
    label: &'static str,
}

#[cfg(target_os = "linux")]
impl ExternalVulkanBuffer {
    /// Create a Vulkan buffer configured for `OPAQUE_FD` export, reserve its
    /// backing size under `label`, allocate dedicated device-local memory, and
    /// bind it at offset 0.
    pub fn allocate_opaque_fd(
        hal: &wgpu::hal::vulkan::Device,
        health: &DeviceHealth,
        label: &'static str,
        size: u64,
        usage: ash::vk::BufferUsageFlags,
    ) -> anyhow::Result<Self> {
        use anyhow::ensure;
        use ash::{khr::external_memory_fd, vk};

        ensure!(size > 0, "external Vulkan buffer size must be positive");
        ensure!(
            hal.enabled_device_extensions()
                .contains(&external_memory_fd::NAME),
            "VK_KHR_external_memory_fd unavailable"
        );
        let device = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();

        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .push_next(&mut external);
        let raw_buffer = health.api(unsafe { device.create_buffer(&info, None) })?;
        let mut allocation = Self {
            device: device.clone(),
            buffer: raw_buffer,
            memory: vk::DeviceMemory::null(),
            charge: None,
            size,
            allocation_size: 0,
            label,
        };
        let requirements = unsafe { device.get_buffer_memory_requirements(raw_buffer) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical) };
        let memory_type = select_device_local_memory_type(
            requirements.memory_type_bits,
            memory_properties.memory_types_as_slice(),
        )?;
        let mut export = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(raw_buffer);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        allocation.charge = hal.reserve_external(label, requirements.size)?;
        allocation.memory = health.api(unsafe { device.allocate_memory(&allocate, None) })?;
        allocation.allocation_size = requirements.size;
        health.api(unsafe { device.bind_buffer_memory(raw_buffer, allocation.memory, 0) })?;
        Ok(allocation)
    }

    /// Raw Vulkan buffer handle (valid for the lifetime of this allocation or
    /// the `wgpu::Buffer` returned by [`Self::into_wgpu`]).
    pub fn raw_buffer(&self) -> ash::vk::Buffer {
        self.buffer
    }

    /// Backing Vulkan allocation size (`VkMemoryRequirements::size`).
    pub fn allocation_size(&self) -> u64 {
        self.allocation_size
    }

    /// Export a new `OPAQUE_FD` file descriptor for this dedicated allocation.
    pub fn export_opaque_fd(
        &self,
        hal: &wgpu::hal::vulkan::Device,
        health: &DeviceHealth,
    ) -> anyhow::Result<std::os::fd::OwnedFd> {
        use ash::{khr::external_memory_fd, vk};
        use std::os::fd::{FromRawFd, OwnedFd};

        let instance = hal.shared_instance().raw_instance();
        let export_api = external_memory_fd::Device::new(instance, &self.device);
        let fd = health.api(unsafe {
            export_api.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(self.memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
            )
        })?;
        // SAFETY: `vkGetMemoryFdKHR` returns ownership of a fresh fd.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Transfer ownership of the Vulkan buffer, dedicated memory, and
    /// accounting charge into a managed `wgpu::Buffer`.
    pub fn into_wgpu(
        mut self,
        device: &wgpu::Device,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        use ash::vk;
        use wgpu::hal::{api::Vulkan, vulkan};

        let raw_buffer = std::mem::replace(&mut self.buffer, vk::Buffer::null());
        let memory = std::mem::replace(&mut self.memory, vk::DeviceMemory::null());
        let charge = self.charge.take();
        // SAFETY: `raw_buffer` and `memory` are bound at offset 0 with size
        // `self.allocation_size` and reserved under `charge`. Replacing both
        // handles with null prevents `Drop` from freeing transferred ownership.
        unsafe {
            device.create_buffer_from_hal::<Vulkan>(
                vulkan::Buffer::from_raw_managed(
                    raw_buffer,
                    memory,
                    0,
                    self.allocation_size,
                    charge,
                ),
                &wgpu::BufferDescriptor {
                    label: Some(self.label),
                    size: self.size,
                    usage,
                    mapped_at_creation: false,
                },
            )
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ExternalVulkanBuffer {
    fn drop(&mut self) {
        use ash::vk;
        unsafe {
            if self.buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classifies_the_api_domain_before_fallback() {
        for (status, terminal) in [
            (NativeStatus::Nvenc(5), true),
            (NativeStatus::Cuda(5), false),
            (NativeStatus::Cuda(702), true),
            (NativeStatus::Cuda(2), false),
            (NativeStatus::Metal(1), true),
            (NativeStatus::Metal(2), true),
            (NativeStatus::Metal(3), true),
            (NativeStatus::Metal(4), true),
            (NativeStatus::Metal(8), false),
            (NativeStatus::Metal(11), true),
            (NativeStatus::Vulkan(-4), true),
            (NativeStatus::Vulkan(2), false),
        ] {
            let health = DeviceHealth::default();
            let error = health
                .checked::<()>(Err(anyhow::Error::new(status).context("open device")))
                .unwrap_err();
            assert_eq!(error.is::<GpuLost>(), terminal, "{error:#}");
            assert_eq!(health.session.is_lost(), terminal);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_later_native_timeout_survives_logical_device_oom() {
        let session = SessionLoss::default();
        let callback = DeviceHealth::new(session.clone());
        callback.observe_source(&wgpu::hal::DeviceError::MetalCommandBuffer(8, "allocation failed".into()));
        assert!(callback.check().is_err());
        session.check().unwrap();
        callback.observe_source(&wgpu::hal::DeviceError::MetalCommandBuffer(2, "execution timed out".into()));
        drop(callback);
        let error = session.check().unwrap_err();
        assert!(error.is::<GpuLost>());
        assert!(format!("{error:#}").contains("MTLCommandBufferErrorDomain code 2"));
    }

    #[test]
    fn native_callback_records_loss_before_cleanup_returns() {
        let loss = SessionLoss::default();
        let error = loss
            .native::<()>(|| {
                vork_gpu_report(2, 5);
                assert!(vork_gpu_stopped());
                anyhow::bail!("native setup failed")
            })
            .unwrap_err();
        assert!(format!("{error:#}").contains("NVENC status 5"));
        assert!(!vork_gpu_stopped());
        assert!(loss.native::<()>(|| panic!("fallback ran")).is_err());
    }

    #[test]
    fn encoder_timeout_survives_encoder_disposal() {
        let session = SessionLoss::default();
        let encoder = session.clone();
        encoder.observe_native(NativeStatus::Metal(2));
        drop(encoder);
        let error = session.check().unwrap_err();
        assert!(error.is::<GpuLost>());
        assert!(format!("{error:#}").contains("GPU timeout (MTLCommandBufferErrorDomain code 2)"));
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn selects_first_eligible_device_local_memory_type() {
        use ash::vk;
        let types = [
            vk::MemoryType::default().property_flags(
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
            vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            vk::MemoryType::default().property_flags(
                vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
            ),
        ];
        // Skips host-only index 0, picks first eligible DEVICE_LOCAL index 1.
        assert_eq!(select_device_local_memory_type(0b111, &types).unwrap(), 1);
        // Skips ineligible DEVICE_LOCAL index 1, picks DEVICE_LOCAL|HOST_VISIBLE index 2.
        assert_eq!(select_device_local_memory_type(0b101, &types).unwrap(), 2);
        // Rejects when only non-DEVICE_LOCAL or no bits are eligible.
        for (bits, slice) in [(0b001, &types[..]), (0b000, &types[..]), (u32::MAX, &[][..])] {
            let error = select_device_local_memory_type(bits, slice).unwrap_err();
            assert!(
                error.to_string().contains("no device-local external memory type"),
                "{error}"
            );
        }
        // Does not overflow shifts when given more than 32 entries.
        let mut oversized = vec![vk::MemoryType::default(); 33];
        oversized[32] =
            vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        assert!(select_device_local_memory_type(u32::MAX, &oversized).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a Vulkan device with VK_KHR_external_memory_fd"]
    fn external_vulkan_buffer_exports_opaque_fd_and_transfers_to_wgpu() -> anyhow::Result<()> {
        use ash::vk;
        use std::os::fd::AsRawFd;
        use wgpu::hal::api::Vulkan;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
        let hal = unsafe { device.as_hal::<Vulkan>() }
            .ok_or_else(|| anyhow::anyhow!("Vulkan HAL unavailable"))?;
        let health = DeviceHealth::default();

        // Zero-sized allocations are rejected before calling Vulkan.
        assert!(ExternalVulkanBuffer::allocate_opaque_fd(
            &hal,
            &health,
            "zero-size external test",
            0,
            vk::BufferUsageFlags::TRANSFER_DST,
        )
        .is_err());

        // Dropping before handoff frees raw Vulkan handles and releases reservation cleanly.
        let dropped = ExternalVulkanBuffer::allocate_opaque_fd(
            &hal,
            &health,
            "dropped external test",
            4096,
            vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        assert_ne!(dropped.raw_buffer(), vk::Buffer::null());
        assert!(dropped.allocation_size() >= 4096);
        let fd = dropped.export_opaque_fd(&hal, &health)?;
        assert!(fd.as_raw_fd() >= 0);
        drop(fd);
        drop(dropped);

        // Handoff transfers ownership to wgpu and supports normal copy commands.
        let allocation = ExternalVulkanBuffer::allocate_opaque_fd(
            &hal,
            &health,
            "transferred external test",
            4096,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let fd = allocation.export_opaque_fd(&hal, &health)?;
        assert!(fd.as_raw_fd() >= 0);
        let buffer = allocation.into_wgpu(
            &device,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        assert_eq!(buffer.size(), 4096);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffer, 0, None);
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely())?;
        drop(fd);
        drop(buffer);
        Ok(())
    }
}

/// A native entry point can call several APIs, including synchronous parser
/// callbacks and error cleanup. Capture failures as they happen, before the
/// native library can reduce their status to a null handle or a generic error.
struct NativeCall {
    session: SessionLoss,
    error: Option<NativeStatus>,
}
thread_local! {
    static NATIVE: std::cell::RefCell<Option<NativeCall>> = const { std::cell::RefCell::new(None) };
}

impl SessionLoss {
    pub fn native<T>(&self, run: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        self.check()?;
        struct Restore(Option<NativeCall>);
        impl Drop for Restore {
            fn drop(&mut self) {
                NATIVE.set(self.0.take());
            }
        }
        let _restore = Restore(NATIVE.replace(Some(NativeCall {
            session: self.clone(),
            error: None,
        })));
        let result = run();
        self.check()?;
        result.map_err(|error| {
            match NATIVE.with_borrow(|call| call.as_ref().and_then(|call| call.error)) {
                Some(status) => error.context(status),
                None => error,
            }
        })
    }
}

#[unsafe(no_mangle)]
extern "C" fn vork_gpu_stopped() -> bool {
    NATIVE.with_borrow(|call| call.as_ref().is_some_and(|call| call.session.is_lost()))
}

#[unsafe(no_mangle)]
extern "C" fn vork_gpu_report(domain: i32, code: i64) {
    let status = match domain {
        1 => NativeStatus::Cuda(code as i32),
        2 => NativeStatus::Nvenc(code as i32),
        3 => NativeStatus::Metal(code),
        4 => NativeStatus::VideoToolbox(code as i32),
        5 => NativeStatus::LibAv(code as i32),
        _ => return,
    };
    NATIVE.with_borrow_mut(|call| {
        if let Some(call) = call {
            call.session.observe_native(status);
            call.error = Some(status);
        }
    });
}
