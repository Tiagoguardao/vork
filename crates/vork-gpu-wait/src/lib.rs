//! Fence waits shared by rendering, video export and standalone canvases.
use anyhow::Result;
use std::time::{Duration, Instant};

const PROBE: Duration = Duration::from_secs(1);
const STOP_POLL: Duration = Duration::from_millis(10);

/// Returns false only on cancellation. A probe must never advance the target.
/// NVIDIA can report a hung dispatch (Xid 109) only on a later submission.
/// An unlimited poll on the original fence once hung for 20 minutes on an L4.
pub fn wait(
    device: &wgpu::Device,
    submission: Option<wgpu::SubmissionIndex>,
    budget: Option<Duration>,
    stop: Option<&dyn Fn() -> bool>,
    check: impl Fn() -> Result<()>,
    flush: impl Fn(bool) -> Result<wgpu::SubmissionIndex>,
    failed: impl Fn(wgpu::PollError) -> anyhow::Error,
) -> Result<bool> {
    // A failed queue submission can invalidate the device even if a subsequent
    // poll retires the original fence and the map callback reports success.
    // Give the owner first chance to report a more specific native cause.
    let check = || -> Result<()> {
        check()?;
        if device.is_lost() {
            return Err(failed(wgpu::PollError::DeviceLost(
                wgpu::DeviceLostReason::Parent,
                "Parent device is lost".into(),
            )));
        }
        Ok(())
    };
    let deadline = budget.map(|time| Instant::now() + time);
    let mut last_probe = stop.map(|_| Instant::now());
    check()?;
    let flush = |probe| {
        let result = flush(probe);
        check()?;
        result
    };
    let target = match submission {
        Some(target) => target,
        None => flush(false)?,
    };
    loop {
        if stop.is_some_and(|requested| requested()) {
            return Ok(false);
        }
        let slice = if stop.is_some() { STOP_POLL } else { PROBE };
        let timeout = deadline.map_or(slice, |end| {
            slice.min(end.saturating_duration_since(Instant::now()))
        });
        match device.poll(wgpu::PollType::Wait {
            submission_index: Some(target.clone()),
            timeout: Some(timeout),
        }) {
            Ok(_) => {
                check()?;
                return Ok(true);
            }
            Err(wgpu::PollError::Timeout) => {
                check()?;
                if last_probe.is_none_or(|last| last.elapsed() >= PROBE) {
                    // Metal reports command buffer failures through completion handlers.
                    #[cfg(target_os = "macos")]
                    let probe = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.is_none();
                    #[cfg(not(target_os = "macos"))]
                    let probe = true;
                    if probe {
                        flush(true)?;
                    }
                    if let Some(last) = &mut last_probe {
                        *last = Instant::now();
                    }
                }
                if deadline.is_some_and(|end| Instant::now() >= end) {
                    return Err(wgpu::PollError::Timeout.into());
                }
            }
            Err(error) => return Err(failed(error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_and_cancelled_targets_need_no_extra_submissions() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let target = queue.submit([]);
        for cancel in [false, true] {
            let complete = wait(
                &device,
                Some(target.clone()),
                None,
                Some(&|| cancel),
                || Ok(()),
                |_| panic!("unexpected flush"),
                Into::into,
            )
            .unwrap();
            assert_eq!(complete, !cancel);
        }
    }

    #[test]
    fn failed_flush_returns_the_submission_error() {
        let (device, _) = wgpu::Device::noop(&Default::default());
        let error = wait(
            &device,
            None,
            None,
            None,
            || Ok(()),
            |_| {
                Err(wgpu::Error::OutOfMemory {
                    source: Box::new(std::io::Error::from(std::io::ErrorKind::OutOfMemory)),
                }
                .into())
            },
            Into::into,
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref(),
            Some(wgpu::Error::OutOfMemory { .. })
        ));
    }

    #[test]
    fn invalidated_device_cannot_report_a_successful_map() {
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let target = queue.submit([]);
        device.destroy();
        let error = wait(
            &device,
            Some(target),
            None,
            None,
            || Ok(()),
            |_| panic!("submitted to a lost device"),
            Into::into,
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref(),
            Some(wgpu::PollError::DeviceLost(..))
        ));
    }
}
