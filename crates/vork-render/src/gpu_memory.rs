//! Resource context and normal-error delivery for synchronous and asynchronous GPU failures.
use anyhow::Result;
use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
    time::Duration,
};

/// Shared diagnostic for resource and dispatch admission against a known device limit.
pub(crate) use vork_encode::gpu_memory::device_limit;
/// A refusal naming a feature or capacity this device lacks: a device failure wherever it surfaces.
pub(crate) use vork_encode::DeviceLimit;

/// Check the complete binding, with recovery advice specific to its allocation.
/// Allocation capacity alone does not imply that a buffer can be bound whole.
pub(crate) fn storage_binding(limits: &wgpu::Limits, label: &str, bytes: u64, remedy: &str) -> Result<()> {
    anyhow::ensure!(
        bytes <= limits.max_storage_buffer_binding_size && bytes <= limits.max_buffer_size,
        device_limit(label, format_args!("{bytes} bytes in one storage binding"),
            format_args!("max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes", limits.max_storage_buffer_binding_size, limits.max_buffer_size), remedy)
    );
    Ok(())
}

/// Check whole-frame buffers whose sizes grow with pixels and samples. When one
/// does not fit, report the internal camera-budget ceiling and a same-aspect
/// resolution at which every buffer fits this device. `bindings(extent, samples)` gives
/// (label, bytes) pairs that grow with each argument; returns their sizes.
pub(crate) fn frame_bindings<const N: usize>(
    limits: &wgpu::Limits,
    [width, height]: [u32; 2],
    samples: u32,
    bindings: impl Fn([u32; 2], u32) -> [(&'static str, u64); N],
) -> Result<[u64; N]> {
    let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let fits = |extent, samples| bindings(extent, samples).iter().all(|(_, bytes)| *bytes <= limit);
    let sizes = bindings([width, height], samples);
    let Some(&(label, needed)) = sizes.iter().find(|(_, bytes)| *bytes > limit) else {
        return Ok(sizes.map(|(_, bytes)| bytes));
    };
    // Largest value in 0..high for which `fits` holds (high itself does not fit).
    let largest = |high: u32, fits: &dyn Fn(u32) -> bool| {
        let (mut lo, mut hi) = (0, high.saturating_sub(1));
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid) { lo = mid } else { hi = mid - 1 }
        }
        lo
    };
    let fewer = largest(samples, &|s| s > 0 && fits([width, height], s));
    let scaled = |w: u32| [w, (u64::from(w) * u64::from(height) / u64::from(width)).max(1) as u32];
    let smaller = largest(width, &|w| w > 0 && fits(scaled(w), samples));
    let mut remedies = Vec::new();
    if fewer > 0 {
        remedies.push(format!("request at most {fewer} samples"));
    }
    if smaller > 0 {
        let [w, h] = scaled(smaller);
        remedies.push(format!("reduce the rendered resolution to {w}x{h} or smaller"));
    }
    let advice = if remedies.is_empty() {
        "use a GPU with larger storage binding and buffer limits; no sample budget or resolution fits this allocation".to_owned()
    } else {
        remedies.join(", or ")
    };
    anyhow::bail!(device_limit(label,
        format_args!("{needed} bytes at {width}x{height} with {samples} samples"),
        format_args!("max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes (camera budget ceiling at this extent={fewer} samples)", limits.max_storage_buffer_binding_size, limits.max_buffer_size),
        &advice))
}

/// Wait for a submission or snapshot the queue once.
pub(crate) fn wait(device: &wgpu::Device, queue: &wgpu::Queue, errors: &Errors, submission: Option<wgpu::SubmissionIndex>) -> Result<()> {
    wait_with_deadline(device, queue, errors, submission, None)
}

/// Wait for `submission` to complete while checking `stop` every ~10 ms.
/// Returns `Ok(true)` once the submission completed, or `Ok(false)` as soon as
/// `stop.requested()` becomes true so callers stop queueing further GPU chunks.
pub(crate) fn wait_or_stop(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    errors: &Errors,
    submission: &wgpu::SubmissionIndex,
    stop: &dyn crate::shot::StopSignal,
) -> Result<bool> {
    wait_fixed(device, queue, errors, Some(submission.clone()), None, Some(&|| stop.requested()))
}

fn wait_with_deadline(device: &wgpu::Device, queue: &wgpu::Queue, errors: &Errors,
    submission: Option<wgpu::SubmissionIndex>, completion_timeout: Option<Duration>) -> Result<()> {
    profile_span!(_profile, "gpu_wait");
    #[cfg(feature = "frame-profile")]
    crate::frame_profile::count("gpu_wait_calls", 1);
    wait_fixed(device, queue, errors, submission, completion_timeout, None).map(|_| ())
}

fn wait_fixed(device: &wgpu::Device, queue: &wgpu::Queue, errors: &Errors,
    submission: Option<wgpu::SubmissionIndex>, budget: Option<Duration>, stop: Option<&dyn Fn() -> bool>) -> Result<bool> {
    vork_gpu_wait::wait(device, submission, budget, stop, || errors.check(), |_probe| {
        #[cfg(test)]
        if _probe { WAIT_HEARTBEATS.with(|count| count.set(count.get() + 1)); }
        Ok(crate::command_finish::Segments::flush(queue))
    }, |error| errors.poll_failed(error))
}

// Timeout heartbeats submitted by `wait` on this thread, so submission-count
// tests can tell them from the submissions their subject owes.
#[cfg(test)]
thread_local! {
    static WAIT_HEARTBEATS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(crate) fn wait_heartbeat_count() -> usize { WAIT_HEARTBEATS.with(|count| count.get()) }

thread_local! {
    static CREATING: RefCell<Option<Request>> = const { RefCell::new(None) };
}

struct Request {
    description: String,
    failed: bool,
}

/// The resource being created on this thread, marked failed by the error.
fn creating_failed() -> Option<String> {
    CREATING.with(|current| {
        current.borrow_mut().as_mut().map(|request| {
            request.failed = true;
            request.description.clone()
        })
    })
}

type WeakErrors = std::sync::Weak<DeviceErrors>;
static DEVICE_ERRORS: Mutex<Vec<(u64, WeakErrors)>> = Mutex::new(Vec::new());
static LEDGERS: Mutex<Vec<(u64, std::sync::Weak<crate::residency::Ledger>)>> = Mutex::new(Vec::new());
pub(crate) fn ledger(device: &wgpu::Device) -> Arc<crate::residency::Ledger> {
    let mut ledgers = LEDGERS.lock().unwrap();
    ledgers.retain(|(_, ledger)|ledger.strong_count()>0);
    let key = device_key(device);
    if let Some(value) = ledgers.iter().find(|(id, _)|*id==key).and_then(|(_, value)|value.upgrade()) {return value;}
    let value = Arc::new(crate::residency::Ledger::default());
    ledgers.push((key, Arc::downgrade(&value)));
    value
}
fn device_errors(device: &wgpu::Device) -> Option<Errors> {
    let key = device_key(device);
    DEVICE_ERRORS.lock().unwrap().iter().find(|(id, _)| *id == key)
        .and_then(|(_, weak)| weak.upgrade()).map(Errors)
}

pub(crate) fn device_health(device: &wgpu::Device) -> vork_encode::gpu_memory::DeviceHealth {
    device_errors(device).map(|errors| errors.health().clone()).unwrap_or_default()
}

pub(crate) fn session_loss(device: &wgpu::Device) -> crate::failure::SessionLoss {
    device_errors(device).map(|errors| errors.health().session.clone()).unwrap_or_default()
}

/// Record even a diagnostic or reclamation poll whose result the caller discards.
pub(crate) fn poll(device: &wgpu::Device) -> Result<wgpu::PollStatus, wgpu::PollError> {
    device.poll(wgpu::PollType::Poll).inspect_err(|error| observe_poll(device, error))
}

/// Interop and canvas workers can hold the device and queue without a Renderer.
pub(crate) fn wait_for_device(device: &wgpu::Device, queue: &wgpu::Queue,
    submission: Option<wgpu::SubmissionIndex>, completion_timeout: Option<Duration>) -> Result<()> {
    wait_with_deadline(device, queue, &device_errors(device).unwrap_or_default(), submission, completion_timeout)
}

pub(crate) fn observe_poll(device: &wgpu::Device, error: &wgpu::PollError) {
    if let wgpu::PollError::DeviceLost(reason, message) = error {
        if let Some(errors) = device_errors(device) { errors.callback(*reason, message); }
    }
}

fn try_allocation<T>(device: &wgpu::Device, _bytes: u64, mut create: impl FnMut() -> T) -> std::result::Result<T, (T, wgpu::Error)> {
    let mut first = true;
    ledger(device).retry(|| {
        if !first { let _ = poll(device); }
        first = false;
        let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let value = create();
        match pollster::block_on(scope.pop()) {
            None => Ok(value),
            Some(error) => {
                device_health(device).observe_source(&error);
                Err((value, error))
            }
        }
    }, |_| !is_lost(device), || Ok(()))
}

fn allocation<T>(device: &wgpu::Device, bytes: u64, create: impl FnMut() -> T) -> T {
    match try_allocation(device, bytes, create) {
        Ok(value) => value,
        Err((value, error)) => {
            creating_failed();
            if let Some(errors) = device_errors(device) { errors.record(error); }
            value
        }
    }
}
/// The staging caller decides whether an OOM is fatal or an optional cache miss.
pub(crate) fn upload_staging(device: &wgpu::Device, size: u64) -> Result<wgpu::Buffer> {
    try_allocation(device, size, || device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("large upload staging"),
        size,
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    })).map_err(|(_, error)| anyhow::Error::new(error).context("allocating large upload staging"))
}

/// Optional retention must never turn a successful simulation into an OOM.
pub(crate) fn optional_buffer(device: &wgpu::Device, desc: &wgpu::BufferDescriptor<'_>) -> Option<wgpu::Buffer> {
    if is_lost(device) {return None;}
    match try_allocation(device, desc.size, ||device.create_buffer(desc)) {
        Ok(value) if !is_lost(device) => Some(value),
        _ => None,
    }
}

/// Paged transfers are atomic with respect to admission: failed optional pages
/// release prior allocations without recording copies or mutating working state.
pub(crate) fn optional_pages<T>(count: usize, allocate: impl FnMut(usize) -> Option<T>, mut copy: impl FnMut(usize, &T)) -> Option<Vec<T>> {
    let pages: Option<Vec<_>> = (0..count).map(allocate).collect();
    let pages = pages?;
    for (index, page) in pages.iter().enumerate() { copy(index,page); }
    Some(pages)
}

/// Speculative snapshots do not displace other caches. Unknown telemetry still
/// attempts the native allocation, with OOM contained by the error scope.
pub(crate) fn retention_buffer(device: &wgpu::Device, desc: &wgpu::BufferDescriptor<'_>) -> Option<wgpu::Buffer> {
    #[cfg(test)]
    if !test_retention_admitted(desc) { return None; }
    if is_lost(device) { return None; }
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let value = device.create_buffer(desc);
    if let Some(error) = pollster::block_on(scope.pop()) {
        device_health(device).observe_source(&error);
        return None;
    }
    (!is_lost(device)).then_some(value)
}

pub(crate) fn optional_buffer_init(device: &wgpu::Device, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
    let size = (contents.len() as u64).div_ceil(wgpu::COPY_BUFFER_ALIGNMENT)*wgpu::COPY_BUFFER_ALIGNMENT;
    let uploads = (contents.len() > crate::upload::CHUNK_BYTES).then(|| crate::upload::Uploads::for_device(device)).flatten();
    let buffer = optional_buffer(device, &wgpu::BufferDescriptor {
        label: Some(label), size, usage: if uploads.is_some() {usage | wgpu::BufferUsages::COPY_DST} else {usage},
        mapped_at_creation: uploads.is_none() && !contents.is_empty(),
    })?;
    if let Some(uploads) = uploads {
        uploads.buffer(&buffer, 0, size as usize, crate::upload::CHUNK_BYTES, |start, view| copy_init_chunk(contents, start, view)).ok()?;
    } else if !contents.is_empty() {
        copy_init_chunk(contents, 0, &mut buffer.get_mapped_range_mut(..));
        buffer.unmap();
    }
    Some(buffer)
}

/// Devices that have been lost, by wgpu identity (its id carries an epoch, so
/// it is never reused). A lost device returns every later resource invalid.
static LOST: Mutex<Vec<u64>> = Mutex::new(Vec::new());
pub(crate) fn device_key(device: &wgpu::Device) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    device.hash(&mut hasher);
    hasher.finish()
}
pub(crate) fn is_lost(device: &wgpu::Device) -> bool {
    LOST.lock().unwrap().contains(&device_key(device)) || session_loss(device).is_lost()
}

#[derive(Clone, Default)]
pub(crate) struct Errors(Arc<DeviceErrors>);
#[derive(Default)]
struct DeviceErrors {
    first: Mutex<Option<Failure>>,
    health: vork_encode::gpu_memory::DeviceHealth,
}
struct Failure {
    lost: bool,
    oom: bool,
    message: String,
}
impl Errors {
    fn new(session: crate::failure::SessionLoss) -> Self {
        Self(Arc::new(DeviceErrors {
            first: Mutex::default(), health: vork_encode::gpu_memory::DeviceHealth::new(session),
        }))
    }
    pub(crate) fn health(&self) -> &vork_encode::gpu_memory::DeviceHealth { &self.0.health }
    pub(crate) fn install(device: &wgpu::Device, session: crate::failure::SessionLoss) -> Self {
        let errors = Self::new(session);
        {
            let mut registry = DEVICE_ERRORS.lock().unwrap();
            registry.retain(|(_, failure)|failure.strong_count()>0);
            registry.push((device_key(device), Arc::downgrade(&errors.0)));
        }
        let callback = errors.clone();
        device.on_uncaptured_error(Arc::new(move |error| callback.record(error)));
        // wgpu surfaces device loss only here; later calls on the lost device
        // report nothing (wgpu_core.rs handle_error ignores ErrorType::DeviceLost).
        let lost = errors.clone();
        let key = device_key(device);
        device.set_device_lost_callback(move |reason, message| {
            LOST.lock().unwrap().push(key);
            lost.callback(reason, &message);
        });
        errors
    }
    fn callback(&self, reason: wgpu::DeviceLostReason, message: &str) {
        if reason == wgpu::DeviceLostReason::Destroyed {
            self.0.first.lock().unwrap().get_or_insert_with(|| Failure {
                lost: false, oom: false, message: "GPU device lost: explicitly destroyed".into(),
            });
            return;
        }
        self.record_invalidation(reason, message);
    }

    fn lose(&self, message: &str) {
        self.record_invalidation(wgpu::DeviceLostReason::Unknown, message);
    }

    /// The device is gone, so this failure outranks errors it caused; an
    /// out-of-memory failure that preceded it remains the root cause. wgpu
    /// reports a loss synchronously from the call that noticed it, so a
    /// resource being created on this thread is named.
    fn record_invalidation(&self, reason: wgpu::DeviceLostReason, message: &str) {
        let creating = creating_failed();
        let mut first = self.0.first.lock().unwrap();
        if !self.health().report_loss(reason, message) {
            first.get_or_insert_with(|| Failure { lost: false, oom: false, message: format!("GPU logical device invalidated: {message}") });
            return;
        }
        if first.as_ref().is_some_and(|failure| failure.lost) { return; }
        let message = match creating {
            Some(resource) => format!("GPU device lost while creating {resource}: {message}"),
            None => format!("GPU device lost: {message}"),
        };
        if let Some(prior) = first.as_mut().filter(|f| f.oom) {
            prior.lost = true;
            prior.message.push_str(&format!("; subsequent device loss: {message}"));
        } else {
            *first = Some(Failure { lost: true, oom: false, message });
        }
    }
    fn record(&self, error: wgpu::Error) {
        self.health().observe_source(&error);
        let kind = match &error {
            wgpu::Error::OutOfMemory { .. } => "out of memory",
            wgpu::Error::Validation { .. } => "validation error",
            wgpu::Error::Internal { .. } => "internal error",
        };
        let context = creating_failed().map(|a| format!(" creating {a}")).unwrap_or_default();
        // Invalid resources can produce secondary validation errors. Retain the
        // creation failure that caused them, including its requested size.
        let mut first = self.0.first.lock().unwrap();
        let oom = matches!(error, wgpu::Error::OutOfMemory { .. });
        if first.as_ref().is_none_or(|failure| oom && !failure.oom) {
            let detail = if oom {
                format!("{:#}", anyhow::Error::new(error))
            } else {
                error.to_string()
            };
            let mut message = format!("GPU {kind}{context}: {detail}");
            if let Some(prior)=first.as_ref() {
                message.push_str(&format!("; earlier GPU failure: {}",prior.message));
            }
            let lost = first.as_ref().is_some_and(|failure| failure.lost);
            *first = Some(Failure { lost, oom, message });
        }
    }
    pub(crate) fn record_upload(&self, result: Result<()>) {
        if let Err(error) = result {
            let context = creating_failed().map(|resource| format!(" creating {resource}")).unwrap_or_default();
            let oom = matches!(error.downcast_ref::<wgpu::Error>(), Some(wgpu::Error::OutOfMemory { .. }));
            self.health().observe_error(&error);
            let mut first = self.0.first.lock().unwrap();
            if first.as_ref().is_none_or(|failure| oom && !failure.oom) {
                *first = Some(Failure {
                    lost: self.health().session.is_lost(),
                    oom,
                    message: format!("GPU upload failed{context}: {error:#}"),
                });
            }
        }
    }

    /// A diagnostic probe keeps its bounded wait outcome for the shader report,
    /// but a real poll loss must survive even if the caller discards that report.
    pub(crate) fn probe(&self, submit: impl FnOnce(), poll: impl FnOnce() -> Result<wgpu::PollStatus, wgpu::PollError>)
        -> Result<Result<wgpu::PollStatus, wgpu::PollError>>
    {
        self.check()?;
        submit();
        self.check()?;
        let result = poll();
        if let Err(wgpu::PollError::DeviceLost(reason, message)) = &result { self.callback(*reason, message); }
        self.check()?;
        Ok(result)
    }
    fn poll_failed(&self, error: wgpu::PollError) -> anyhow::Error {
        if let wgpu::PollError::DeviceLost(reason, message) = &error {
            // The callback may have the native command-buffer reason already.
            // A loss returned by poll is terminal even if the callback has yet to run.
            self.callback(*reason, message);
        }
        self.check().err().unwrap_or_else(|| anyhow::Error::from(error).context(crate::failure::FailureKind::Device))
    }
    /// A completed map alone does not establish that frame execution succeeded.
    pub(crate) fn frame_complete<T>(&self, validity: Result<T>) -> Result<T> {
        self.check().map_err(|error| error.context("frame discarded"))?;
        validity.map_err(|error| {
            self.lose(&format!("frame completion could not be verified: {error:#}"));
            self.check().unwrap_err().context("frame discarded")
        })
    }
    pub(crate) fn check(&self) -> Result<()> {
        if let Some(error) = self.0.first.lock().unwrap().as_ref() {
            let message=error.message.clone();
            let cause = anyhow::anyhow!(message);
            let cause = if error.lost {
                cause.context(crate::failure::GpuLost)
            } else if let Err(lost) = self.health().session.check() {
                lost.context(cause.to_string())
            } else { cause };
            return Err(cause.context(crate::failure::FailureKind::Device));
        }
        self.health().session.check().map_err(crate::failure::device)
    }
}

/// Run `create` with `description` naming the resource in any GPU error it causes.
fn creating<T>(description: String, create: impl FnOnce() -> T) -> T {
    struct Restore(Option<Request>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CREATING.with(|current| current.replace(self.0.take()));
        }
    }
    let _restore = Restore(CREATING.with(|current| {
        current.replace(Some(Request {
            description,
            failed: false,
        }))
    }));
    create()
}

pub(crate) fn render_pipeline(
    device: &wgpu::Device,
    desc: &wgpu::RenderPipelineDescriptor<'_>,
    target: vork_slang::compile_memory::DriverTarget,
    stage: vork_slang::compile_memory::DriverStage,
) -> wgpu::RenderPipeline {
    let code_bytes = desc.vertex.module.passthrough_code_bytes()
        + desc.fragment.as_ref().map_or(0, |fragment| fragment.module.passthrough_code_bytes());
    let _permit = vork_slang::compile_memory::driver(
        vork_slang::compile_memory::DriverWork::new(target, stage, code_bytes),
    );
    let _driver = vork_slang::progress::driver_guard();
    let _progress = vork_slang::progress::Job::pipeline(desc.label.unwrap_or("pipeline"));
    creating(format!("render pipeline {:?}", desc.label.unwrap_or("unnamed")), || crate::setup_audit::pipeline(device, desc.label,
        std::iter::once(desc.vertex.module).chain(desc.fragment.iter().map(|stage| stage.module)),
        || allocation(device, 0, || device.create_render_pipeline(desc))))
}

pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    desc: &wgpu::ComputePipelineDescriptor<'_>,
    target: vork_slang::compile_memory::DriverTarget,
    stage: vork_slang::compile_memory::DriverStage,
) -> wgpu::ComputePipeline {
    let _permit = vork_slang::compile_memory::driver(
        vork_slang::compile_memory::DriverWork::new(
            target,
            stage,
            desc.module.passthrough_code_bytes(),
        ),
    );
    let _driver = vork_slang::progress::driver_guard();
    let _progress = vork_slang::progress::Job::pipeline(desc.label.unwrap_or("pipeline"));
    creating(format!("compute pipeline {:?}", desc.label.unwrap_or("unnamed")), || crate::setup_audit::pipeline(device, desc.label, [desc.module],
        || allocation(device, 0, || device.create_compute_pipeline(desc))))
}

#[cfg(test)]
thread_local! {
    static EXPOSURE_BUDGET: RefCell<Option<ExposureBudget>> = const { RefCell::new(None) };
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct ExposureBudget {
    remaining: u64,
    pub(crate) refused_optional: u64,
    pub(crate) overcommitted_history: u64,
}

#[cfg(test)]
pub(crate) fn test_exposure_budget<T>(bytes: u64, run: impl FnOnce() -> T) -> (T, ExposureBudget) {
    EXPOSURE_BUDGET.with(|budget| {
        assert!(budget.borrow().is_none());
        *budget.borrow_mut() = Some(ExposureBudget { remaining: bytes, ..Default::default() });
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) { EXPOSURE_BUDGET.with(|budget| { budget.borrow_mut().take(); }); }
    }
    let _reset = Reset;
    let result = run();
    let budget = EXPOSURE_BUDGET.with(|budget| budget.borrow_mut().take().unwrap());
    (result, budget)
}

#[cfg(test)]
fn test_retention_admitted(desc: &wgpu::BufferDescriptor<'_>) -> bool {
    if desc.label != Some("exposure producer columns") { return true; }
    EXPOSURE_BUDGET.with(|budget| {
        let mut budget = budget.borrow_mut();
        let Some(budget) = budget.as_mut() else { return true; };
        if let Some(remaining) = budget.remaining.checked_sub(desc.size) {
            budget.remaining = remaining;
            return true;
        }
        budget.refused_optional += desc.size;
        false
    })
}

#[cfg(test)]
thread_local! {static BUFFER_ALLOCATIONS:RefCell<Option<Vec<String>>>=const {RefCell::new(None)};}
#[cfg(test)]
pub(crate) fn test_buffer_allocations<T>(run:impl FnOnce()->T) -> (T,Vec<String>) {
    BUFFER_ALLOCATIONS.with(|trace| {assert!(trace.borrow().is_none());*trace.borrow_mut()=Some(Vec::new());});
    struct Reset;
    impl Drop for Reset {fn drop(&mut self) {BUFFER_ALLOCATIONS.with(|trace| {trace.borrow_mut().take();});}}
    let _reset=Reset;
    let result=run();
    let allocations=BUFFER_ALLOCATIONS.with(|trace|trace.borrow_mut().take().unwrap());
    (result,allocations)
}
#[cfg(test)]
pub(crate) fn trace_buffer(label:&str) {BUFFER_ALLOCATIONS.with(|trace| {if let Some(labels)=trace.borrow_mut().as_mut() {labels.push(label.to_owned());}});}

pub(crate) fn buffer(device: &wgpu::Device, desc: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
    #[cfg(test)]
    {
        trace_buffer(desc.label.unwrap_or("unnamed"));
        if desc.label == Some("historical geometry columns") {
            EXPOSURE_BUDGET.with(|budget| {
                if let Some(budget) = budget.borrow_mut().as_mut() {
                    budget.overcommitted_history += desc.size.saturating_sub(budget.remaining);
                    budget.remaining = budget.remaining.saturating_sub(desc.size);
                }
            });
        }
    }
    creating(
        format!(
            "buffer {:?} ({} bytes)",
            desc.label.unwrap_or("unnamed"),
            desc.size
        ),
        || allocation(device, desc.size, || device.create_buffer(desc)),
    )
}

pub(crate) fn buffer_init(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let bytes = buffer_init_size(contents.len());
    buffer_init_with(device, label, bytes, usage, crate::upload::CHUNK_BYTES, |start, view| {
        copy_init_chunk(contents, start, view);
    })
}

pub(crate) fn buffer_init_size(bytes: usize) -> usize {
    bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize)
}

pub(crate) fn copy_init_chunk(contents: &[u8], start: usize, view: &mut wgpu::BufferViewMut) {
    let len = view.len().min(contents.len() - start);
    view.slice(..len).copy_from_slice(&contents[start..start + len]);
    if len < view.len() {
        let padding = view.len() - len;
        view.slice(len..).copy_from_slice(&[0; wgpu::COPY_BUFFER_ALIGNMENT as usize][..padding]);
    }
}

pub(crate) fn buffer_init_with(
    device: &wgpu::Device,
    label: &str,
    bytes: usize,
    usage: wgpu::BufferUsages,
    chunk_bytes: usize,
    mut fill: impl FnMut(usize, &mut wgpu::BufferViewMut),
) -> wgpu::Buffer {
    #[cfg(test)] trace_buffer(label);
    let uploads = (bytes > chunk_bytes).then(|| crate::upload::Uploads::for_device(device)).flatten();
    creating(format!("buffer {label:?} ({bytes} bytes)"), || {
        let buffer = allocation(device, bytes as u64, || device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes as u64,
            usage: if uploads.is_some() {usage | wgpu::BufferUsages::COPY_DST} else {usage},
            mapped_at_creation: uploads.is_none() && bytes != 0,
        }));
        // A failed allocation or lost device can return an invalid buffer.
        let failed = CREATING.with(|current| current.borrow().as_ref().is_some_and(|r| r.failed))
            || is_lost(device);
        if !failed && bytes != 0 {
            if let Some(uploads) = uploads {
                uploads.initialize(&buffer, bytes, chunk_bytes, fill);
            } else {
                fill(0, &mut buffer.get_mapped_range_mut(..));
                buffer.unmap();
            }
        }
        buffer
    })
}

/// Requested texel bytes, including blocks, mip levels, layers and samples;
/// driver padding and internal allocations are outside the resource descriptor.
pub(crate) fn texture_bytes(desc: &wgpu::TextureDescriptor<'_>) -> u64 {
    let (bw, bh) = desc.format.block_dimensions();
    let block = desc
        .format
        .block_copy_size(Some(wgpu::TextureAspect::DepthOnly))
        .or(desc.format.block_copy_size(None))
        .unwrap_or(std::mem::size_of::<u32>() as u32) as u64;
    (0..desc.mip_level_count)
        .map(|level| {
            let size = desc.mip_level_size(level).unwrap();
            u64::from(size.width.div_ceil(bw))
                * u64::from(size.height.div_ceil(bh))
                * u64::from(size.depth_or_array_layers)
        })
        .sum::<u64>()
        * block
        * u64::from(desc.sample_count)
}

pub(crate) fn texture(device: &wgpu::Device, desc: &wgpu::TextureDescriptor<'_>) -> wgpu::Texture {
    texture_with_memory(device, desc, false)
}

pub(crate) fn texture_with_memory(
    device: &wgpu::Device,
    desc: &wgpu::TextureDescriptor<'_>,
    prefer_dedicated: bool,
) -> wgpu::Texture {
    creating(
        format!(
            "texture {:?} ({} bytes; {}x{}x{}, {:?}, {} samples)",
            desc.label.unwrap_or("unnamed"),
            texture_bytes(desc),
            desc.size.width,
            desc.size.height,
            desc.size.depth_or_array_layers,
            desc.format,
            desc.sample_count
        ),
        || allocation(device, texture_bytes(desc), || {
            if prefer_dedicated {
                device.create_texture_with_dedicated_memory(desc)
            } else {
                device.create_texture(desc)
            }
        }),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn limit_messages_include_demand_limit_remedy_and_help() -> Result<()> {
        for (binding, allocation) in [(127, 256), (256, 127)] {
            let limits = wgpu::Limits {
                max_storage_buffer_binding_size: binding,
                max_buffer_size: allocation,
                ..Default::default()
            };
            let error = storage_binding(&limits, "test pool", 128, "reduce pool size").unwrap_err().to_string();
            for expected in ["test pool", "128 bytes", &format!("max_storage_buffer_binding_size={binding} bytes"),
                &format!("max_buffer_size={allocation} bytes"), "reduce pool size", "vork help limits"] {
                assert!(error.contains(expected), "{error}");
            }
            storage_binding(&limits, "test pool", 127, "reduce pool size")?;
        }
        let limits = wgpu::Limits {max_storage_buffer_binding_size: 128, max_buffer_size: 256, ..Default::default()};
        let error = frame_bindings(&limits, [8, 8], 4, |[w,h], samples| {
            [("sample records", u64::from(w)*u64::from(h)*u64::from(samples))]
        }).unwrap_err().to_string();
        for expected in ["256 bytes", "8x8", "4 samples", "128 bytes", "reduce the rendered resolution", "vork help limits"] {
            assert!(error.contains(expected), "{error}");
        }
        Ok(())
    }

    use super::*;
    #[test]
    fn partial_optional_admission_records_no_transfers() {
        for fail_at in [Some(0),Some(1),Some(2),None] {
            let mut allocated=0; let mut copied=Vec::new();
            let pages=optional_pages(3,|i| {
                allocated+=1;
                (Some(i)!=fail_at).then_some(i)
            },|i,value|copied.push((i,*value)));
            if let Some(failed)=fail_at {
                assert!(pages.is_none()); assert!(copied.is_empty()); assert_eq!(allocated,failed+1);
            } else { assert_eq!(pages,Some(vec![0,1,2])); assert_eq!(copied,vec![(0,0),(1,1),(2,2)]); }
        }
    }
    #[test]
    fn storage_admission_uses_device_limits_without_a_fixed_ceiling() -> Result<()> {
        let mut limits = wgpu::Limits::default();
        // Finer eval fog transport and the three original fur material tables.
        for bytes in [317_030_400, 1_276_706_584, 920_858_124, 557_962_124] {
            limits.max_buffer_size = 2 << 30;
            limits.max_storage_buffer_binding_size = 128 << 20;
            let error = storage_binding(&limits, "authored resource", bytes, "reduce the resource pool size").unwrap_err();
            assert!(error.to_string().contains(&format!("{bytes} bytes")));
            limits.max_storage_buffer_binding_size = bytes;
            storage_binding(&limits, "authored resource", bytes, "reduce the resource pool size")?;
            limits.max_buffer_size = bytes - 1;
            assert!(storage_binding(&limits, "authored resource", bytes, "reduce the resource pool size").is_err());
        }
        Ok(())
    }
    #[test]
    fn allocation_failure_is_an_error_with_resource_size_and_keeps_the_root_cause() {
        let errors = Errors::default();
        creating("buffer \"frame objects\" (1048576 bytes)".into(), || {
            errors.record(wgpu::Error::OutOfMemory {
                source: Box::new(std::io::Error::other("device memory exhausted")),
            })
        });
        errors.record(wgpu::Error::Validation {
            source: Box::new(std::io::Error::other("invalid resource")),
            description: "secondary validation".into(),
        });
        let error = errors.check().unwrap_err();
        assert_eq!(crate::failure::exit_code(&error), 4);
        let message = format!("{error:#}");
        assert!(message.contains("GPU out of memory"), "{message}");
        assert!(
            message.contains("frame objects") && message.contains("1048576 bytes"),
            "{message}"
        );
        assert!(!message.contains("secondary"), "{message}");
        errors.lose("Metal native fault 0x42");
        assert!(errors.check().unwrap_err().is::<crate::failure::GpuLost>());
        let combined=format!("{:#}",errors.check().unwrap_err());
        assert!(combined.contains("GPU out of memory") && combined.contains("Metal native fault 0x42"), "{combined}");
    }

    #[test]
    fn invalid_frame_timestamps_discard_frame_without_loss_callback() {
        for (begin, end) in [(0, 0), (0, 20), (20, 0), (20, 19)] {
            let errors = Errors::default();
            let timing = crate::timing::elapsed_ms(begin, end, 1.)
                .map(|_| ())
                .ok_or_else(|| anyhow::anyhow!("invalid GPU timestamp pair for query 24, sample 0: begin={begin}, end={end}"));
            let error = errors.frame_complete(timing).expect_err("invalid frame was published");
            assert_eq!(crate::failure::exit_code(&error), 4);
            let message = format!("{error:#}");
            assert!(message.contains("GPU device lost") && message.contains("frame discarded") && message.contains("query 24"), "{message}");
            assert!(errors.check().is_err(), "a suspect device must not publish successors");
        }
    }

    #[test]
    fn frame_completion_preserves_loss_and_accepts_valid_timestamps() {
        let errors = Errors::default();
        errors.frame_complete(Ok(())).unwrap();
        errors.lose("simulated delayed driver reset");
        let error = errors.frame_complete::<()>(Err(anyhow::anyhow!("secondary invalid timestamp"))).unwrap_err();
        assert_eq!(crate::failure::exit_code(&error), 4);
        let message = format!("{error:#}");
        assert!(message.contains("simulated delayed driver reset") && message.contains("frame discarded"), "{message}");
    }

    #[test]
    fn reported_loss_is_terminal_with_or_without_the_callback() {
        const TIMEOUT: &str = "Caused GPU Timeout Error (kIOGPUCommandBufferCallbackErrorTimeout)";
        for callback in [false, true] {
            let errors = Errors::default();
            if callback { errors.lose(TIMEOUT); }
            let reason = if callback { wgpu::DeviceLostReason::Parent } else { wgpu::DeviceLostReason::Unknown };
            let poll = errors.poll_failed(wgpu::PollError::DeviceLost(reason, TIMEOUT.into()));
            for error in [poll, errors.check().unwrap_err()] {
                assert!(error.is::<crate::failure::GpuLost>());
                assert_eq!(crate::failure::exit_code(&error), 4);
                assert!(format!("{error:#}").contains(TIMEOUT));
            }
        }
    }

    #[test]
    fn diagnostic_probe_records_poll_loss_before_another_submission() {
        let session = crate::failure::SessionLoss::default();
        let errors = Errors::new(session.clone());
        let error = errors.probe(|| {}, || Err(wgpu::PollError::DeviceLost(wgpu::DeviceLostReason::Unknown, "injected probe loss".into()))).unwrap_err();
        assert!(error.is::<crate::failure::GpuLost>());
        drop(errors);
        let successor = Errors::new(session);
        assert!(successor.probe(|| panic!("probe submitted after loss"), || unreachable!()).is_err());
    }

    #[test]
    fn teardown_callback_survives_renderer_replacement_and_early_return() {
        let session = crate::failure::SessionLoss::default();
        let device = Errors::new(session.clone());
        let callback = device.clone();
        drop(device);
        callback.callback(wgpu::DeviceLostReason::Unknown, "Timed out draining the GPU queue during teardown");
        drop(callback);
        let error = crate::failure::after_gpu(&session, Err::<(), _>(anyhow::anyhow!("unrelated request error"))).unwrap_err();
        assert!(error.is::<crate::failure::GpuLost>());
        assert!(format!("{error:#}").contains("during teardown"));
        assert!(Errors::new(session).check().is_err());
    }

    #[test]
    fn fence_oom_invalidates_only_the_logical_device() {
        let session = crate::failure::SessionLoss::default();
        let device = Errors::new(session.clone());
        device.callback(wgpu::DeviceLostReason::OutOfMemory, "Out of memory");
        for reason in [wgpu::DeviceLostReason::OutOfMemory, wgpu::DeviceLostReason::Parent] {
            let error = device.poll_failed(wgpu::PollError::DeviceLost(reason, "driver detail".into()));
            assert!(!error.is::<crate::failure::GpuLost>());
        }
        let replacement = Errors::new(session);
        replacement.check().unwrap();
        replacement.callback(wgpu::DeviceLostReason::Parent, "Parent device is lost");
        assert!(replacement.check().unwrap_err().is::<crate::failure::GpuLost>());
    }

    #[test]
    fn metal_completion_retains_its_code_through_callback_and_poll() {
        for callback in [false, true] {
            for (code, terminal) in [(8, false), (1, true), (2, true), (3, true), (4, true), (11, true)] {
                let device = Errors::default();
                let reason = wgpu::DeviceLostReason::MetalCommandBuffer(code);
                let detail = "driver-localized description with a buffer label";
                let poll_reason = if callback {
                    device.callback(reason, detail);
                    wgpu::DeviceLostReason::Parent
                } else {
                    reason
                };
                let error = device.poll_failed(wgpu::PollError::DeviceLost(poll_reason, detail.into()));
                assert_eq!(error.is::<crate::failure::GpuLost>(), terminal);
                assert_eq!(device.health().session.is_lost(), terminal);
                assert!(device.health().check().is_err());
            }
        }
    }

    #[test]
    fn device_loss_names_the_resource_being_created() {
        let errors = Errors::default();
        creating("compute pipeline \"unidirectional path\"".into(), || errors.lose("lost"));
        let error = errors.check().unwrap_err();
        assert_eq!(crate::failure::exit_code(&error), 4);
        let message = format!("{error:#}");
        assert!(message.contains("GPU device lost while creating compute pipeline \"unidirectional path\""), "{message}");
    }

    #[test]
    fn device_loss_retains_reason_after_secondary_errors() {
        let errors = Errors::default();
        errors.lose("Unknown native command fault 0x42");
        errors.record(wgpu::Error::Validation {
            source: Box::new(std::io::Error::other("invalid resource")),
            description: "secondary validation".into(),
        });
        let message = format!("{:#}", errors.check().unwrap_err());
        assert!(message.contains("native command fault 0x42"), "{message}");
        assert!(!message.contains("secondary validation"), "{message}");
        errors.record(wgpu::Error::OutOfMemory {
            source: Box::new(std::io::Error::other("later allocation failure")),
        });
        assert!(errors.check().unwrap_err().is::<crate::failure::GpuLost>());
        let combined=format!("{:#}",errors.check().unwrap_err());
        assert!(combined.contains("GPU out of memory") && combined.contains("native command fault 0x42"), "{combined}");
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn lost_device_initialized_buffers_report_instead_of_panicking() -> Result<()> {
        let renderer = crate::test_renderer()?;
        renderer.device.destroy();
        // wgpu reports a destroyed device's loss from the next poll.
        let _ = renderer.device.poll(wgpu::PollType::Poll);
        let _buffer = buffer_init(&renderer.device, "after loss", &[1, 2, 3, 4], wgpu::BufferUsages::VERTEX);
        let message = format!("{:#}", renderer.errors.check().unwrap_err());
        assert!(message.contains("GPU device lost"), "{message}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn device_validation_uses_the_normal_error_boundary() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let size = renderer.device.limits().max_buffer_size + 1;
        let _buffer = buffer(
            &renderer.device,
            &wgpu::BufferDescriptor {
                label: Some("oversized test buffer"),
                size,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let error = renderer.errors.check().unwrap_err();
        assert_eq!(crate::failure::exit_code(&error), 4);
        let message = format!("{error:#}");
        assert!(
            message.contains("oversized test buffer") && message.contains(&format!("{size} bytes")),
            "{message}"
        );
        Ok(())
    }
}
