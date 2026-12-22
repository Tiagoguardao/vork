//! A frame budget requests an interactive preview, including on repeated views.
//! Time and camera pose can repeat during playback or across windows. Only
//! the caller knows when to request a full-quality still without a budget.

use anyhow::{Result, ensure};
use crate::shot::worker::PreviewInputs;

/// Default minimum resolution scale floor per side (matching Blender 4x divider,
/// Unreal 25% screen percentage floor, Unity 0.25 minScale, and viewer requirements).
pub const DEFAULT_MIN_SCALE: f64 = 0.25;

/// Discrete resolution scale rungs from full resolution down to the default floor.
/// Using discrete rungs lets `Transients` hit its size-keyed cache across switches
/// and avoids VRAM churn during motion.
const SCALE_RUNGS: &[f64] = &[1.0, 0.75, 0.5, 0.35, 0.25];

/// Minimum render dimension per side in pixels (matches viewer ceiling minimum).
const MIN_DIMENSION_PX: u32 = 16;

/// Per-request frame-time budget attached to a session raster render.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrameBudget {
    /// Target render frame time in milliseconds (finite, > 0).
    pub target_ms: f64,
    /// Optional minimum resolution scale per side in `(0.0, 1.0]`. Defaults to `0.25`.
    #[serde(default)]
    pub min_scale: Option<f64>,
}

impl FrameBudget {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.target_ms.is_finite() && self.target_ms > 0.0,
            "frame_budget.target_ms must be a finite positive number"
        );
        if let Some(floor) = self.min_scale {
            ensure!(
                floor.is_finite() && floor > 0.0 && floor <= 1.0,
                "frame_budget.min_scale must be in (0, 1]"
            );
        }
        Ok(self)
    }

    pub fn effective_min_scale(self) -> f64 {
        self.min_scale.unwrap_or(DEFAULT_MIN_SCALE)
    }
}

/// Quality tier selected for one frame along the raster preview ladder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTier {
    /// Direct lighting only (no GI/AO, ray reflections, subsurface blur, or OIDN).
    Direct,
    /// Full secondary effects (GI, reflections, subsurface) without OIDN denoising.
    Indirect,
    /// Full profile quality (all effects and denoising enabled).
    #[default]
    Final,
}

/// Per-frame pass/uniform overrides applied without reinstalling the scene or
/// recompiling shaders. All fields default to `false` (unbudgeted renders are
/// completely unaffected).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeOverrides {
    pub skip_indirect: bool,
    pub skip_reflections: bool,
    pub skip_subsurface: bool,
    pub skip_denoise: bool,
}

impl RealtimeOverrides {
    pub fn for_tier(tier: RealtimeTier, has_secondary: bool, has_denoise: bool) -> Self {
        match tier {
            RealtimeTier::Direct => Self {
                skip_indirect: has_secondary,
                skip_reflections: has_secondary,
                skip_subsurface: has_secondary,
                skip_denoise: has_denoise,
            },
            RealtimeTier::Indirect => Self {
                skip_indirect: false,
                skip_reflections: false,
                skip_subsurface: false,
                skip_denoise: has_denoise,
            },
            RealtimeTier::Final => Self::default(),
        }
    }
}

/// Reply payload reported under `result.frame_budget` for budgeted session renders.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FrameBudgetReport {
    pub target_ms: f64,
    pub frame_ms: f64,
    pub scale: f64,
    pub resolution: [u32; 2],
    pub target_resolution: [u32; 2],
    pub tier: RealtimeTier,
    pub samples: u32,
    pub target_samples: u32,
    pub shaders_pending: usize,
    pub refined: bool,
}

/// Shared preview calibration for a profile and requested film.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PreviewKey {
    pub revision: u64,
    pub profile: String,
    pub target_resolution: [u32; 2],
}

/// Planned per-frame execution parameters produced by [`Controller::plan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramePlan {
    pub scale: f64,
    pub samples: u32,
    pub tier: RealtimeTier,
    pub overrides: RealtimeOverrides,
}

/// Compute scaled render dimensions from ceiling `target` and `scale`, clamped
/// to `[min_scale, 1.0]` and at least `MIN_DIMENSION_PX` (or `target` if smaller).
/// Intermediate downscaled sizes round to even numbers so half-res passes align.
pub fn scaled_resolution(target: [u32; 2], scale: f64, min_scale: f64) -> ([u32; 2], f64) {
    let clamped = scale.clamp(min_scale.clamp(0.01, 1.0), 1.0);
    if clamped >= 0.999 {
        return (target, 1.0);
    }
    let scale_side = |dim: u32| -> u32 {
        let floor = ((f64::from(dim) * min_scale).ceil() as u32)
            .max(MIN_DIMENSION_PX.min(dim))
            .min(dim);
        let raw = ((f64::from(dim) * clamped).round() as u32).clamp(floor, dim);
        // Round to even when strictly between floor and target.
        let even = if raw < dim && raw > floor && raw % 2 == 1 {
            (raw + 1).min(dim)
        } else {
            raw
        };
        even.max(1)
    };
    let w = scale_side(target[0]);
    let h = scale_side(target[1]);
    // A shot edit may change the film before delivery. Keep the rung
    // even if this particular grid already hits both pixel floors.
    ([w, h], clamped)
}

fn rungs_for(min_scale: f64) -> Vec<f64> {
    let floor = min_scale.clamp(0.01, 1.0);
    let mut rungs: Vec<f64> = SCALE_RUNGS.iter().copied().filter(|&r| r >= floor + 1e-6).collect();
    rungs.push(floor);
    rungs
}

fn next_lower_rung(current: f64, min_scale: f64) -> f64 {
    let rungs = rungs_for(min_scale);
    for &rung in &rungs {
        if rung < current - 1e-6 {
            return rung;
        }
    }
    *rungs.last().unwrap_or(&min_scale)
}

fn predicted_rung(current_scale: f64, frame_ms: f64, target_ms: f64, min_scale: f64) -> f64 {
    let rungs = rungs_for(min_scale);
    if frame_ms <= target_ms {
        return current_scale.clamp(min_scale, 1.0);
    }
    // Raster cost scales roughly as pixels^0.8 (side^1.6) due to fixed geometry/dispatch overhead.
    let desired = current_scale * ((target_ms * 0.85) / frame_ms.max(0.1)).powf(1.0 / 1.6);
    for &rung in &rungs {
        if rung <= desired + 1e-6 {
            return rung;
        }
    }
    *rungs.last().unwrap_or(&min_scale)
}

/// Number of recently used preview calibrations to retain.
const PREVIEW_LRU_CAPACITY: usize = 8;

#[derive(Clone, Copy, Debug)]
struct LockedScale {
    scale: f64,
    target_ms: f64,
    samples_fast: bool,
    over_budget_streak: u32,
}

struct Moving {
    revision: u64,
    profile: String,
    target: [u32; 2],
    inputs: Option<PreviewInputs>,
    locked: Option<LockedScale>,
    // The first draw can include pipeline setup. Use its estimate only on
    // a return visit, never to resize ongoing playback in this revision.
    cold: bool,
}

impl Moving {
    fn matches(&self, key: &PreviewKey) -> bool {
        self.profile == key.profile && self.target == key.target_resolution
    }
}

/// Stateful per-session frame-budget controller owned by `Worker`.
#[derive(Default)]
pub struct Controller {
    moving: Vec<Moving>,
}

impl Controller {
    pub(crate) fn select(&mut self, key: &PreviewKey, inputs: Option<&PreviewInputs>) {
        let found = self.moving.iter().position(|m| m.matches(key) && match (&m.inputs, inputs) {
            (Some(old), Some(new)) => old.matches(new, m.revision == key.revision),
            // A per-shot rewrite still uses the open film’s rung within this revision.
            (_, None) => m.revision == key.revision,
            _ => false,
        });
        let mut entry = if let Some(index) = found {
            self.moving.remove(index)
        } else {
            Moving { revision: key.revision, profile: key.profile.clone(), target: key.target_resolution,
                inputs: None, locked: None, cold: false }
        };
        if entry.revision != key.revision {
            entry.revision = key.revision;
            entry.cold = false;
        }
        self.moving.retain(|m| m.revision != key.revision || !m.matches(key));
        if self.moving.len() >= PREVIEW_LRU_CAPACITY { self.moving.remove(0); }
        self.moving.push(entry);
    }

    /// Only a successful frame knows the compiler inputs of its installed world.
    pub(crate) fn published(&mut self, inputs: PreviewInputs) {
        self.moving.last_mut().expect("planned frame").inputs = Some(inputs);
    }

    fn movement(&mut self, key: &PreviewKey) -> &mut Moving {
        if !self.moving.last().is_some_and(|m| m.revision == key.revision && m.matches(key)) {
            self.select(key, None);
        }
        self.moving.last_mut().unwrap()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn plan(
        &mut self,
        key: &PreviewKey,
        budget: FrameBudget,
        target_samples: u32,
        has_secondary: bool,
        has_denoise: bool,
    ) -> FramePlan {
        let min_scale = budget.effective_min_scale();
        let movement = self.movement(key);
        let tier = if has_secondary || has_denoise {
            RealtimeTier::Direct
        } else {
            RealtimeTier::Final
        };
        let locked = movement.locked.filter(|_| !movement.cold).filter(|entry| {
            // Re-calibrate if the requested budget shifted substantially (e.g. 33 ms -> 16 ms).
            (entry.target_ms - budget.target_ms).abs() / budget.target_ms.max(1.0) <= 0.25
        });
        let (scale, samples_fast) = match locked {
            Some(entry) => (entry.scale.clamp(min_scale, 1.0), entry.samples_fast),
            None => (1.0, false),
        };
        let samples = if scale >= 0.999 && target_samples >= 2 && samples_fast {
            2
        } else {
            1
        };
        let overrides = RealtimeOverrides::for_tier(tier, has_secondary, has_denoise);
        FramePlan { scale, samples, tier, overrides }
    }

    pub fn observe(
        &mut self,
        key: PreviewKey,
        budget: FrameBudget,
        plan: &FramePlan,
        delivered: Option<&vork_scene::Render>,
        frame_ms: f64,
        shaders_pending: usize,
        shaders_pending_before: usize,
        target_samples: u32,
        calibrate: bool,
    ) -> FrameBudgetReport {
        let min_scale = budget.effective_min_scale();
        let target_samples = target_samples.max(1);
        let movement = self.movement(&key);

        if calibrate || movement.locked.is_none() {
            let existing = movement.locked.filter(|_| !movement.cold).filter(|entry| {
                (entry.target_ms - budget.target_ms).abs() / budget.target_ms.max(1.0) <= 0.25
            });
            match existing {
                None => {
                    // First moving frame for this scene/budget: jump directly to the
                    // predicted rung and lock it for the movement.
                    let next_scale = predicted_rung(plan.scale, frame_ms, budget.target_ms, min_scale);
                    let samples_fast = next_scale >= 0.999 && frame_ms < budget.target_ms * 0.45;
                    let estimate = LockedScale {
                        scale: next_scale,
                        target_ms: budget.target_ms,
                        samples_fast,
                        over_budget_streak: 0,
                    };
                    movement.locked = Some(estimate);
                    movement.cold = !calibrate;
                }
                Some(mut entry) => {
                    // Hold steady during movement: never step UP mid-play; only step DOWN
                    // if consistently over budget or on a severe spike.
                    if frame_ms > budget.target_ms * 1.15 {
                        entry.over_budget_streak += 1;
                        if entry.over_budget_streak >= 2 || frame_ms > budget.target_ms * 1.6 {
                            if entry.samples_fast && plan.samples > 1 {
                                entry.samples_fast = false;
                            } else {
                                entry.scale = next_lower_rung(entry.scale, min_scale);
                            }
                            entry.over_budget_streak = 0;
                        }
                    } else {
                        entry.over_budget_streak = 0;
                    }
                    movement.locked = Some(entry);
                }
            }
        }

        // Without a rendered world the request is the only known film.
        let (target_resolution, resolution) = delivered.map_or_else(
            || (key.target_resolution, scaled_resolution(key.target_resolution, plan.scale, min_scale).0),
            |render| (render.camera_film(), render.resolution),
        );
        let full_size = resolution == target_resolution;
        let refined = full_size
            && plan.tier == RealtimeTier::Final
            && plan.samples >= target_samples
            && shaders_pending == 0
            && shaders_pending_before == 0;

        FrameBudgetReport {
            target_ms: budget.target_ms,
            frame_ms,
            scale: if full_size { 1.0 } else { plan.scale },
            resolution,
            target_resolution,
            tier: plan.tier,
            samples: plan.samples,
            target_samples,
            shaders_pending,
            refined,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> PreviewKey {
        PreviewKey {
            revision: 1,
            profile: "std/final".into(),
            target_resolution: [1920, 1080],
        }
    }

    #[test]
    fn pixel_floors_preserve_the_selected_rung() {
        assert_eq!(scaled_resolution([16, 1920], 0.5, 0.25), ([16, 960], 0.5));
        assert_eq!(scaled_resolution([1920, 16], 0.5, 0.25), ([960, 16], 0.5));
        assert_eq!(scaled_resolution([16, 16], 0.5, 0.25), ([16, 16], 0.5));
        assert_eq!(scaled_resolution([1920, 22], 0.25, 0.25), ([480, 16], 0.25));
        assert_eq!(scaled_resolution([1920, 1088], 0.35, 0.35), ([672, 381], 0.35));
    }

    #[test]
    fn validation_enforces_positive_target_and_unit_floor() {
        assert!(FrameBudget { target_ms: 33.3, min_scale: None }.validate().is_ok());
        assert!(FrameBudget { target_ms: 16.6, min_scale: Some(0.25) }.validate().is_ok());
        assert!(FrameBudget { target_ms: 0.0, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: -5.0, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: f64::NAN, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: 33.3, min_scale: Some(0.0) }.validate().is_err());
        assert!(FrameBudget { target_ms: 33.3, min_scale: Some(1.5) }.validate().is_err());
    }

    #[test]
    fn moving_scale_evicts_the_least_recently_used_target() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 10., min_scale: None };
        let target = |n: usize| PreviewKey { target_resolution: [640 + n as u32, 360], ..key() };
        for n in (0..PREVIEW_LRU_CAPACITY).chain([0, PREVIEW_LRU_CAPACITY]) {
            let k = target(n);
            let plan = ctrl.plan(&k, budget, 1, false, false);
            ctrl.observe(k, budget, &plan, None, 100., 0, 0, 1, true);
        }
        let mut moving = |n| ctrl.plan(&target(n), budget, 1, false, false).scale;
        assert!(moving(0) < 1.);
        assert_eq!(moving(1), 1.);
    }

    #[test]
    fn moving_locks_predicted_scale_and_holds_steady_through_movement() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: Some(0.25) };

        // Frame 0 (first move): probes at 1.0x Direct, takes 97 ms (Car Chase M4-like).
        let k0 = key();
        let p0 = ctrl.plan(&k0, budget, 8, true, true);
        assert_eq!(p0.scale, 1.0);
        assert_eq!(p0.tier, RealtimeTier::Direct);
        assert_eq!(p0.samples, 1);
        let r0 = ctrl.observe(k0, budget, &p0, None, 97.0, 0, 0, 8, true);
        assert!(!r0.refined);
        assert_eq!(r0.resolution, [1920, 1080]);

        // Frame 1: immediately jumps to predicted lower rung (0.35x -> 672x378) and holds it.
        let k1 = key();
        let p1 = ctrl.plan(&k1, budget, 8, true, true);
        assert!(p1.scale <= 0.5 && p1.scale >= 0.25, "unexpected scale {}", p1.scale);
        let locked_res = ctrl.observe(k1, budget, &p1, None, 18.0, 0, 0, 8, true).resolution;

        // Frame 2..5: even though 18 ms is well under 33.3 ms, scale is HELD steady mid-movement!
        for _ in 2..=5 {
            let ki = key();
            let pi = ctrl.plan(&ki, budget, 8, true, true);
            assert_eq!(ctrl.observe(ki, budget, &pi, None, 18.0, 0, 0, 8, true).resolution, locked_res, "must hold one size through a movement");
        }
    }

    #[test]
    fn pending_shaders_prevent_marking_refined() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: None };
        let k = PreviewKey {
            revision: 1,
            profile: "std/previs".into(),
            target_resolution: [1280, 720],
        };
        let p = ctrl.plan(&k, budget, 1, false, false);
        let r = ctrl.observe(k.clone(), budget, &p, None, 10.0, 2, 2, 1, true);
        assert!(!r.refined);
        assert_eq!(r.shaders_pending, 2);

        // Even if shaders finish mid-frame (pending_before=1, pending_after=0),
        // the frame may have used the fallback and must not report refined yet.
        let p_mid = ctrl.plan(&k, budget, 1, false, false);
        let r_mid = ctrl.observe(k.clone(), budget, &p_mid, None, 10.0, 0, 1, 1, true);
        assert!(!r_mid.refined);
        assert_eq!(r_mid.shaders_pending, 0);

        let p2 = ctrl.plan(&k, budget, 1, false, false);
        let r2 = ctrl.observe(k, budget, &p2, None, 10.0, 0, 0, 1, true);
        assert!(r2.refined);
        assert_eq!(r2.shaders_pending, 0);
    }

    #[test]
    fn min_scale_floor_is_never_violated() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 16.0, min_scale: Some(0.25) };
        for _ in 0..8 {
            let ki = key();
            let pi = ctrl.plan(&ki, budget, 8, true, true);
            let size = ctrl.observe(ki, budget, &pi, None, 100.0, 0, 0, 8, true).resolution;
            assert!(size[0] >= 480 && size[1] >= 270, "violated 0.25 floor: {size:?}");
        }
    }

    #[test]
    fn repeated_direct_previews_keep_the_calibrated_sample_count() {
        for (elapsed, expected) in [(2.0, 2), (50.0, 1)] {
            let mut ctrl = Controller::default();
            let budget = FrameBudget { target_ms: 10.0, min_scale: None };
            let first = ctrl.plan(&key(), budget, 8, false, false);
            ctrl.observe(key(), budget, &first, None, elapsed, 0, 0, 8, true);
            let repeat = ctrl.plan(&key(), budget, 8, false, false);
            assert_eq!(repeat.samples, expected);
            assert_eq!(repeat.scale < 1.0, elapsed > budget.target_ms);
        }
    }
}
