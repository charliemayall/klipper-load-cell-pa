# lcpa - Sweep bd step-response estimator (numpy-only)
#
# Copyright (C) 2026  lcpa contributors
# Algorithm derived from PrusaPATuner by CNCKitchen (AGPL-3.0):
# https://github.com/CNCKitchen/PrusaPATuner
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
#
# Goal: pick the pressure-advance K whose melt-force tracks a slow/fast/slow
# extrusion square-wave most cleanly. Wrong K overshoots on the rise (too
# little PA) or undershoots / oozes on the fall (too much). This file scores
# each cycle, medians those scores per K, and reports k_opt at the cost valley.
#
# Motion (built in sweep.py, consumed here):
#   for each K: set PA, then CYCLES of (fast leg, slow leg). Lookahead
#   callbacks stamp the exact print-time of each slow->fast (rise) and
#   fast->slow (fall). One "segment" is one of those cycles:
#
#     t_start          t_rise                    t_fall                     t_end
#        |-- slow ------|-- fast -----------------|-- slow --------------------|
#        |  baseline    |  rise, peak, plateau   |  fall, trough, recover       |
#
#   t_start = t_rise - slow_half_s, t_end = t_fall + slow_half_s.
#
# Pipeline: per-cycle metrics -> median across cycles of that K -> scale each
# metric to [0, 1] across the K grid -> weighted sum -> parabolic refine of
# the discrete min. Metrics in BD_DEFAULT_WEIGHTS drive k_opt; the rest are
# diagnostics / exclusion gates only.
#
# Estimator-only: no UI window traces, command waves, or force baselines.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# NB: numpy 1 vs 2; trapz renamed trapezoid in 2.0.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


# Names stored on every cycle. Only BD_DEFAULT_WEIGHTS enter the cost;
# the others are diagnostics or exclusion gates.
#   baseline_*     slow-leg force just before the commanded rise (tare + noise)
#   rise_delay     time from commanded rise to the force peak
#   rise_error_area  integral |plateau - force| over the whole fast leg
#   rise_slope     peak / rise_delay (recorded, not scored)
#   overshoot      peak above the settled high plateau, noise-floored
#   high_level     settled fast-leg force (absolute, not tared)
#   plateau_slope   d(force)/dt on the settled high-leg
#   plateau_creep  |slope| * plateau duration (recorded, not scored)
#   fall_delay     time from observed fall-start to the force trough
#   fall_error_area  integral |force| from fall-start back to tared zero
#   undershoot     how far the trough goes below the tared zero
#   tail_area      leftover |force| after the fall has finished
#   settling_time  delay until force stays inside 3-sigma of baseline for 100 ms
BD_METRIC_NAMES: tuple[str, ...] = (
    "baseline_median",
    "baseline_noise_std",
    "rise_delay",
    "rise_error_area",
    "rise_slope",
    "overshoot",
    "high_level",
    "plateau_slope",
    "plateau_creep",
    "fall_delay",
    "fall_error_area",
    "undershoot",
    "tail_area",
    "settling_time",
)

# Lower is better. Overshoot/undershoot are the classic too-low / too-high
# PA symptoms, so they weigh 2x. Unlisted names are measured but not scored.
BD_DEFAULT_WEIGHTS: dict[str, float] = {
    "rise_error_area": 1.0,
    "overshoot": 2.0,
    "undershoot": 2.0,
    "tail_area": 1.0,
    "plateau_slope": 0.5,
    "rise_delay": 1.0,
    "fall_delay": 1.0,
    "settling_time": 0.5,
}


@dataclass
class BdSegment:
    """One slow-fast-slow cycle at a single K.

    Times are capture-relative. t_rise/t_fall are commanded (lookahead);
    metrics then find observed peak/trough around those stamps.
    excluded=True drops the cycle from the per-K median but keeps it
    in n_segments_total (the report's segs column is included/total).
    """

    k: float
    seg_idx: int  # cycle index within this K, 0 .. CYCLES-1
    t_start: float
    t_rise: float
    t_fall: float
    t_end: float
    n_samples: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    excluded: bool = False
    exclusion_reasons: list[str] = field(default_factory=list)


@dataclass
class BdKResult:
    """Median metrics for one K after dropping excluded cycles."""

    k: float
    n_segments_total: int
    n_segments_included: int
    medians: dict[str, float] = field(default_factory=dict)
    normalised: dict[str, float] = field(default_factory=dict)


@dataclass
class SweepAnalysis:
    """Full-sweep result. k_opt is the PA to apply, or None if no K passed."""

    bd_per_k: list[BdKResult]  # one row per K, same order as the sweep grid
    sample_rate_hz: float
    notes: list[str] = field(default_factory=list)
    k_opt: float | None = None


def _nan_metrics() -> dict[str, float]:
    return {name: float("nan") for name in BD_METRIC_NAMES}


def _bd_segment(
    force_t: NDArray[np.floating],
    force_y: NDArray[np.floating],
    k: float,
    seg_idx: int,
    t_start: float,
    t_rise: float,
    t_fall: float,
    t_end: float,
    slow_half_s: float,
    fast_half_s: float,
    dropout_t: NDArray[np.floating],
) -> BdSegment:
    """Score one low-high-low step. Numeric path matches PrusaPATuner bd.

    Order: quality gates -> tare to the pre-rise slow-leg -> locate observed
    rise/fall edges from a coarse high-leg median -> peak, plateau, trough ->
    fill metrics -> maybe exclude. Dropout / low-rate flags exclude but still
    fill metrics; n<20 and a missing baseline abort (nothing to score).
    """
    metrics = _nan_metrics()
    excluded = False
    reasons: list[str] = []

    mask = (force_t >= t_start) & (force_t <= t_end)
    t = force_t[mask]
    y = force_y[mask]
    n = int(len(t))

    def early(ex: bool = True) -> BdSegment:
        # Abort: not enough samples to measure. Caller still records the cycle.
        return BdSegment(
            k=k,
            seg_idx=seg_idx,
            t_start=t_start,
            t_rise=t_rise,
            t_fall=t_fall,
            t_end=t_end,
            n_samples=n,
            metrics=metrics,
            excluded=ex,
            exclusion_reasons=reasons,
        )

    if n < 20:
        excluded = True
        reasons.append(f"only {n} samples in segment window")
        return early()

    # Dropouts in the rise/plateau/fall (not the far tails) poison the metrics.
    if len(dropout_t):
        in_seg = (dropout_t >= t_start) & (dropout_t <= t_end)
        if in_seg.any():
            crit_lo = t_rise - 0.1 * slow_half_s
            crit_hi = t_fall + 0.5 * slow_half_s
            crit_mask = in_seg & (dropout_t >= crit_lo) & (dropout_t <= crit_hi)
            if crit_mask.any():
                t_first = float(dropout_t[crit_mask][0])
                reasons.append(
                    f"dropout at t={t_first - t_start:.2f}s (segment-rel) "
                    f"in critical region"
                )
                excluded = True

    # Below ~40 Hz a 0.25 s fast leg is ~10 samples; edge times become luck.
    seg_duration = max(t_end - t_start, 1e-9)
    if n / seg_duration < 40.0:
        reasons.append(f"low sample rate {n / seg_duration:.0f}Hz (expected >=40Hz)")
        excluded = True

    # R1: late slow-leg, just before the commanded rise. Tare everything to this.
    t0_r1 = t_start + 0.15 * slow_half_s
    t1_r1 = t_rise - 0.05 * slow_half_s
    r1_mask = (t >= t0_r1) & (t <= t1_r1)
    if int(r1_mask.sum()) < 4:
        reasons.append("baseline window too narrow")
        return early(True)

    baseline_median = float(np.median(y[r1_mask]))
    baseline_noise_std = float(np.std(y[r1_mask]))
    metrics["baseline_median"] = baseline_median
    metrics["baseline_noise_std"] = baseline_noise_std
    y_tared = y - baseline_median

    # Coarse high-leg median: only used to set 90%/10% completion thresholds.
    # Trim the first half of the fast leg (rise still happening) and a sliver
    # before the commanded fall.
    coarse_high_lo = t_rise + 0.5 * fast_half_s
    coarse_high_hi = t_fall - 0.05 * fast_half_s
    coarse_high_mask = (t >= coarse_high_lo) & (t <= coarse_high_hi)
    coarse_high_tared = (
        float(np.median(y_tared[coarse_high_mask]))
        if int(coarse_high_mask.sum()) >= 3
        else float("nan")
    )

    # Observed edges (may lag the commanded t_rise / t_fall):
    #   t_rise_end   first sample that reaches 90% of coarse high
    #   t_fall_start first sample that leaves 90% and stays down for 50 ms
    #   t_fall_end   first sample that reaches 10% of coarse high
    t_rise_end: float | None = None
    t_fall_start: float | None = None
    t_fall_end: float | None = None
    if np.isfinite(coarse_high_tared) and coarse_high_tared > 0:
        rise_thr = 0.90 * coarse_high_tared
        fall_thr = 0.10 * coarse_high_tared
        rise_window = np.where((t >= t_rise) & (t <= t_rise + 0.5 * fast_half_s))[0]
        for idx in rise_window:
            if y_tared[idx] >= rise_thr:
                t_rise_end = float(t[idx])
                break
        # Fall search starts near commanded t_fall, but never during the rise.
        fall_start_search_lo = max(
            t_rise_end + 0.05 if t_rise_end is not None else t_rise + 0.3 * fast_half_s,
            t_fall - 0.3 * fast_half_s,
        )
        fall_start_window = np.where(
            (t >= fall_start_search_lo) & (t <= t_fall + 0.1 * fast_half_s)
        )[0]
        for idx in fall_start_window:
            if y_tared[idx] >= rise_thr:
                continue
            # Require 50 ms below 90% so a single noise dip is not "the fall".
            sustain_end_t = float(t[idx]) + 0.05
            future_mask = (t > t[idx]) & (t <= sustain_end_t)
            future_y = y_tared[future_mask]
            if len(future_y) == 0 or not np.any(future_y >= rise_thr):
                t_fall_start = float(t[idx])
                break
        fall_end_anchor = t_fall_start if t_fall_start is not None else t_fall
        fall_window = np.where(
            (t >= fall_end_anchor) & (t <= fall_end_anchor + 0.5 * slow_half_s)
        )[0]
        for idx in fall_window:
            if y_tared[idx] <= fall_thr:
                t_fall_end = float(t[idx])
                break

    # Peak just after the rise (overshoot lives here). Window is short so a
    # later plateau bump is not mistaken for the step peak.
    peak_search_hi = (
        (t_rise_end + 0.10 * fast_half_s)
        if t_rise_end is not None
        else (t_rise + 0.20 * fast_half_s)
    )
    peak_mask = (t >= t_rise) & (t <= peak_search_hi)
    t_peak: float | None = None
    peak_idx_global: int | None = None
    if int(peak_mask.sum()) >= 2:
        local = np.where(peak_mask)[0]
        peak_idx_global = int(local[int(np.argmax(y_tared[local]))])
        t_peak = float(t[peak_idx_global])

    # Settled high-leg, after the rise and before the fall. high_level is the
    # target the rise/fall error areas are measured against.
    plateau_settle_margin = max(0.030, 0.10 * fast_half_s)
    plateau_pre_fall_margin = max(0.020, 0.10 * fast_half_s)
    if t_rise_end is not None:
        plateau_t_lo = t_rise_end + plateau_settle_margin
    elif t_peak is not None:
        plateau_t_lo = max(t_peak, t_rise) + plateau_settle_margin
    else:
        plateau_t_lo = t_rise + 0.5 * fast_half_s
    if t_fall_start is not None:
        plateau_t_hi = t_fall_start - plateau_pre_fall_margin
    else:
        plateau_t_hi = t_fall - plateau_pre_fall_margin
    plateau_mask = (t >= plateau_t_lo) & (t <= plateau_t_hi)
    n_plat = int(plateau_mask.sum())
    high_level_tared = float("nan")
    if n_plat >= 3:
        high_level_tared = float(np.median(y_tared[plateau_mask]))
        metrics["high_level"] = high_level_tared + baseline_median
        plateau_t = t[plateau_mask]
        plateau_y = y_tared[plateau_mask]
        if n_plat >= 4 and (plateau_t[-1] - plateau_t[0]) > 1e-6:
            slope, _ = np.polyfit(plateau_t, plateau_y, 1)
            metrics["plateau_slope"] = float(slope)
            # Total drift over the plateau (slope * duration). Recorded, not scored.
            metrics["plateau_creep"] = float(
                abs(slope) * (plateau_t[-1] - plateau_t[0])
            )

    # Overshoot = peak above the settled plateau, minus 2-sigma noise so we
    # don't score sensor jitter as PA error.
    if (
        t_peak is not None
        and peak_idx_global is not None
        and np.isfinite(high_level_tared)
    ):
        peak_value = float(y_tared[peak_idx_global])
        plateau_noise_std = baseline_noise_std
        if n_plat >= 6:
            plateau_noise_std = float(np.std(y_tared[plateau_mask] - high_level_tared))
        noise_floor = 2.0 * max(plateau_noise_std, baseline_noise_std)
        metrics["overshoot"] = max(0.0, peak_value - high_level_tared - noise_floor)

    # Delay is to the peak, not to the 90% crossing. A late spike costs more
    # than a rise that reaches 90% on time then rings.
    if t_peak is not None and peak_idx_global is not None:
        metrics["rise_delay"] = max(0.0, float(t_peak) - t_rise)
        denom = max(float(t_peak) - t_rise, 1e-9)
        metrics["rise_slope"] = float(y_tared[peak_idx_global]) / denom
    # |plateau - force| from commanded rise until fall starts. Slow/ringy
    # rises accumulate area even if the eventual peak is fine.
    if np.isfinite(high_level_tared):
        rise_window_hi = t_fall_start if t_fall_start is not None else t_fall
        rise_window_mask = (t >= t_rise) & (t <= rise_window_hi)
        if int(rise_window_mask.sum()) >= 2:
            rw_t = t[rise_window_mask]
            rw_y = y_tared[rise_window_mask]
            metrics["rise_error_area"] = float(
                _trapezoid(np.abs(high_level_tared - rw_y), rw_t)
            )

    # Trough just after the fall (undershoot / extra extrusion lives here).
    trough_search_lo = t_fall_start if t_fall_start is not None else t_fall
    trough_search_hi = (
        (t_fall_end + 0.30 * slow_half_s)
        if t_fall_end is not None
        else (t_fall + 0.5 * slow_half_s)
    )
    trough_mask = (t >= trough_search_lo) & (t <= trough_search_hi)
    t_trough: float | None = None
    trough_idx_global: int | None = None
    if int(trough_mask.sum()) >= 2:
        local = np.where(trough_mask)[0]
        trough_idx_global = int(local[int(np.argmin(y_tared[local]))])
        t_trough = float(t[trough_idx_global])

    fall_anchor = t_fall_start if t_fall_start is not None else t_fall
    if t_trough is not None:
        metrics["fall_delay"] = max(0.0, float(t_trough) - fall_anchor)
    # |force| from fall start to t_end vs the tared zero (slow-leg baseline).
    fall_window_mask = (t >= fall_anchor) & (t <= t_end)
    if int(fall_window_mask.sum()) >= 2:
        fw_t = t[fall_window_mask]
        fw_y = y_tared[fall_window_mask]
        metrics["fall_error_area"] = float(_trapezoid(np.abs(fw_y), fw_t))

    if t_trough is not None and trough_idx_global is not None:
        trough_value = float(y_tared[trough_idx_global])
        metrics["undershoot"] = max(0.0, -trough_value)

    # After the fall has completed: leftover force (ooze / slow mode) and
    # how long until we stay inside 3-sigma of baseline for 100 ms.
    recov_settle_margin = max(0.030, 0.05 * slow_half_s)
    if t_fall_end is not None:
        recov_t_lo = t_fall_end + recov_settle_margin
    elif t_trough is not None:
        recov_t_lo = float(t_trough) + 0.10 * slow_half_s
    else:
        recov_t_lo = float("inf")
    if np.isfinite(recov_t_lo):
        recov_t_hi = t_end - 0.05 * slow_half_s
        recov_mask = (t >= recov_t_lo) & (t <= recov_t_hi)
        if int(recov_mask.sum()) >= 2:
            rt = t[recov_mask]
            ry = y_tared[recov_mask]
            metrics["tail_area"] = float(_trapezoid(np.abs(ry), rt))
            tol = max(3.0 * baseline_noise_std, 1e-9)
            settle_t = float("nan")
            settle_anchor = (
                float(t_trough)
                if t_trough is not None
                else (t_fall_end if t_fall_end is not None else t_fall)
            )
            post_mask = (t >= settle_anchor) & (t <= t_end)
            pt = t[post_mask]
            py = y_tared[post_mask]
            if len(pt) >= 2:
                ok = np.abs(py) < tol
                start_idx: int | None = None
                for i in range(len(pt)):
                    if not ok[i]:
                        start_idx = None
                        continue
                    if start_idx is None:
                        start_idx = i
                    # First instant that begins a 100 ms in-band run,
                    # reported relative to commanded t_fall.
                    if pt[i] - pt[start_idx] >= 0.10:
                        settle_t = float(pt[start_idx]) - t_fall
                        break
            metrics["settling_time"] = settle_t

    # Exclusion: step smaller than noise, or a trough so deep it is a spike.
    # Excluded cycles still exist (n_segments_total) but skip the median.
    if np.isfinite(high_level_tared) and baseline_noise_std > 0:
        leg_delta = high_level_tared
        if leg_delta < 3.0 * baseline_noise_std:
            reasons.append(
                f"rise {leg_delta:.1f} below 3*noise " f"{3 * baseline_noise_std:.1f}"
            )
            excluded = True
        if leg_delta > 0 and baseline_noise_std > 0.30 * leg_delta:
            reasons.append(
                f"baseline noise {baseline_noise_std:.1f} > 30% of leg "
                f"delta {leg_delta:.1f}"
            )
            excluded = True
    if (
        t_trough is not None
        and trough_idx_global is not None
        and baseline_noise_std > 0
    ):
        trough_value = float(y_tared[trough_idx_global])
        if (
            np.isfinite(high_level_tared)
            and high_level_tared > 3.0 * baseline_noise_std
            and abs(trough_value) > 5.0 * high_level_tared
        ):
            reasons.append(
                f"fall to {trough_value:.1f} more than 5x leg delta - "
                f"likely noise spike"
            )
            excluded = True

    return BdSegment(
        k=k,
        seg_idx=seg_idx,
        t_start=t_start,
        t_rise=t_rise,
        t_fall=t_fall,
        t_end=t_end,
        n_samples=n,
        metrics=metrics,
        excluded=excluded,
        exclusion_reasons=reasons,
    )


def _aggregate_per_k(
    segments_by_k: dict[float, list[BdSegment]],
) -> list[BdKResult]:
    """Median of each metric across non-excluded cycles of that K."""
    out: list[BdKResult] = []
    for k, segs in segments_by_k.items():
        included = [s for s in segs if not s.excluded]
        medians: dict[str, float] = {}
        for name in BD_METRIC_NAMES:
            vals = [s.metrics.get(name, float("nan")) for s in included]
            if not vals:
                medians[name] = float("nan")
                continue
            arr = np.asarray(vals, dtype=float)
            medians[name] = (
                float("nan") if np.isnan(arr).all() else float(np.nanmedian(arr))
            )
        out.append(
            BdKResult(
                k=float(k),
                n_segments_total=len(segs),
                n_segments_included=len(included),
                medians=medians,
            )
        )
    return out


def _normalise(per_k: list[BdKResult]) -> None:
    """Scale each metric by its max |median| across K so weights are unitless.

    Without this, rise_delay (seconds) and overshoot (force units) cannot share
    a weighted sum. A K with NaN on a metric stays NaN and later fails the cost.
    """
    for name in BD_METRIC_NAMES:
        vals = np.asarray(
            [r.medians.get(name, float("nan")) for r in per_k], dtype=float
        )
        finite_abs = np.abs(vals[np.isfinite(vals)])
        denom = float(finite_abs.max()) if len(finite_abs) else 0.0
        for r, v in zip(per_k, vals):
            if denom > 0 and np.isfinite(v):
                r.normalised[name] = float(v / denom)
            else:
                r.normalised[name] = float("nan")


def _cost(per_k: list[BdKResult], weights: dict[str, float]) -> NDArray[np.floating]:
    """Weighted sum of the scores in `weights`. Any NaN metric -> that K is NaN."""
    cost = np.zeros(len(per_k), dtype=float)
    for i, r in enumerate(per_k):
        total = 0.0
        any_nan = False
        for name, w in weights.items():
            v = r.normalised.get(name, float("nan"))
            if not np.isfinite(v):
                any_nan = True
                break
            if name in ("overshoot", "undershoot"):
                v = max(0.0, v)
            total += w * v
        cost[i] = float("nan") if any_nan else total
    return cost


def _argmin_parabolic(
    k_values: NDArray[np.floating],
    cost: NDArray[np.floating],
) -> float | None:
    """Discrete argmin, then 3-point parabola if the min is interior.

    The K grid is coarse (default 0.01). The vertex of a parabola through
    (k[i-1], k[i], k[i+1]) interpolates between steps. Edge minima and
    downward-opening fits fall back to the discrete k.
    """
    if len(k_values) == 0 or len(cost) == 0:
        return None
    finite = np.isfinite(cost)
    if not finite.any():
        return None
    k_f = k_values[finite].astype(float)
    c_f = cost[finite].astype(float)
    i = int(np.argmin(c_f))
    if len(c_f) < 3 or i == 0 or i == len(c_f) - 1:
        return float(k_f[i])
    x0, x1, x2 = float(k_f[i - 1]), float(k_f[i]), float(k_f[i + 1])
    y0, y1, y2 = float(c_f[i - 1]), float(c_f[i]), float(c_f[i + 1])
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0:
        return float(x1)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a <= 0:
        return float(x1)
    vertex = -b / (2.0 * a)
    return float(max(min(vertex, x2), x0))


def _dropouts(seg_t: NDArray[np.floating], seg_y: NDArray[np.floating]) -> list[float]:
    """Timestamps where a long sample gap coincides with a large force jump.

    A gap alone can be a collector hiccup; a jump alone can be the real step.
    Both together usually means a dropped chunk of the capture.
    """
    if len(seg_t) < 10:
        return []
    dt_intervals = np.diff(seg_t)
    median_dt = float(np.median(dt_intervals))
    time_gap_thresh = max(10.0 * median_dt, 0.050)
    time_gap_mask = dt_intervals > time_gap_thresh
    plateau_spread = float(np.percentile(seg_y, 90) - np.percentile(seg_y, 10))
    # No real slow/fast delta -> "jumps" are noise; don't call them dropouts.
    if plateau_spread > 50.0:
        force_jumps = np.abs(np.diff(seg_y)) > 0.5 * plateau_spread
        dropout_mask = time_gap_mask & force_jumps
    else:
        dropout_mask = np.zeros_like(time_gap_mask)
    return [float(seg_t[i]) for i in (np.where(dropout_mask)[0] + 1)]


def analyse_sweep(
    t_rel: NDArray[np.floating] | list[float],
    force_y: NDArray[np.floating] | list[float],
    k_values: list[float],
    windows: list[tuple[float, float]],
    transitions: list[tuple[list[float], list[float]]],
    slow_half_s: float,
    fast_half_s: float,
) -> SweepAnalysis:
    """Score every cycle, then return k_opt at the cost-valley minimum.

    k_values[i] was active during windows[i]; transitions[i] is
    (rising_times, falling_times) for that K, already relative to capture t0.
    """
    notes: list[str] = []
    t_rel_a = np.asarray(t_rel, dtype=float)
    force_a = np.asarray(force_y, dtype=float)
    finite = np.isfinite(t_rel_a) & np.isfinite(force_a)
    if not finite.all():
        t_rel_a, force_a = t_rel_a[finite], force_a[finite]
    if len(t_rel_a) < 10:
        return SweepAnalysis(bd_per_k=[], sample_rate_hz=0.0, notes=["too few samples"])

    in_rate = (len(t_rel_a) - 1) / (t_rel_a[-1] - t_rel_a[0])
    segments_by_k: dict[float, list[BdSegment]] = {}
    coverages: list[float] = []
    dropouts_n: list[int] = []
    nsamples: list[int] = []
    MIN_COVERAGE = 0.5  # fraction of expected samples present in this K's window
    MAX_DROPOUT_FRAC = 0.05

    for seg_idx, k in enumerate(k_values):
        t_lo, t_hi = windows[seg_idx]
        rising, falling = transitions[seg_idx]
        rising_a = np.asarray(rising, dtype=float)
        falling_a = np.asarray(falling, dtype=float)
        mask = (t_rel_a >= t_lo) & (t_rel_a <= t_hi)
        seg_t = t_rel_a[mask]
        seg_y = force_a[mask]
        expected_n = max(1.0, (t_hi - t_lo) * max(in_rate, 1.0))
        coverage = min(1.0, len(seg_t) / expected_n)
        coverages.append(coverage)
        dlist = _dropouts(seg_t, seg_y)
        dropouts_n.append(len(dlist))
        nsamples.append(len(seg_t))
        dropout_abs = np.asarray(dlist, dtype=float)

        if len(seg_t) < 8:
            notes.append(f"K={k:.4f}: only {len(seg_t)} samples, skipping")
            segments_by_k[k] = []
            continue

        # Pair each commanded rise with the following fall. The scored
        # window is one slow-leg before the rise through one slow-leg after
        # the fall, sliced from the full capture (not just this K's window).
        bd_segs: list[BdSegment] = []
        for c in range(min(len(rising_a), len(falling_a))):
            t_rise = float(rising_a[c])
            t_fall = float(falling_a[c])
            if t_fall <= t_rise:
                continue
            bd_segs.append(
                _bd_segment(
                    force_t=t_rel_a,
                    force_y=force_a,
                    k=float(k),
                    seg_idx=c,
                    t_start=t_rise - slow_half_s,
                    t_rise=t_rise,
                    t_fall=t_fall,
                    t_end=t_fall + slow_half_s,
                    slow_half_s=float(slow_half_s),
                    fast_half_s=float(fast_half_s),
                    dropout_t=dropout_abs,
                )
            )
        segments_by_k[k] = bd_segs

    # A K only competes for k_opt if its capture is dense enough and enough
    # cycles survived exclusion. Thin / dropout-y Ks still appear in bd_per_k.
    cov_arr = np.asarray(coverages, dtype=float)
    drop_frac = np.asarray(dropouts_n, dtype=float) / np.maximum(
        1, np.asarray(nsamples, dtype=float)
    )
    quality_mask = (cov_arr >= MIN_COVERAGE) & (drop_frac <= MAX_DROPOUT_FRAC)

    bd_by_k = {r.k: r for r in _aggregate_per_k(segments_by_k)}
    bd_per_k = [
        bd_by_k.get(
            k,
            BdKResult(
                k=k,
                n_segments_total=0,
                n_segments_included=0,
                medians={n: float("nan") for n in BD_METRIC_NAMES},
            ),
        )
        for k in k_values
    ]
    _normalise(bd_per_k)
    bd_quality = np.array(
        [
            quality_mask[i]
            and bd_per_k[i].n_segments_included
            >= max(2, bd_per_k[i].n_segments_total // 2)
            for i in range(len(bd_per_k))
        ],
        dtype=bool,
    )
    bd_cost = _cost(bd_per_k, BD_DEFAULT_WEIGHTS)
    if bd_quality.any():
        ks = np.asarray([r.k for r in bd_per_k], dtype=float)[bd_quality]
        k_opt = _argmin_parabolic(ks, bd_cost[bd_quality])
    else:
        k_opt = None

    total_segs = sum(r.n_segments_total for r in bd_per_k)
    total_incl = sum(r.n_segments_included for r in bd_per_k)
    if total_segs:
        notes.append(
            f"bd: {total_incl}/{total_segs} segments included across {len(bd_per_k)} K values"
        )
    if in_rate < 100:
        notes.append(
            f"incoming sample rate only {in_rate:.0f} Hz; analysis may be noisy"
        )

    return SweepAnalysis(
        bd_per_k=bd_per_k, sample_rate_hz=float(in_rate), notes=notes, k_opt=k_opt
    )
