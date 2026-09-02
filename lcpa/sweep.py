# lcpa - Sweep pressure-advance estimator (K-sweep, force-tracking)
#
# Copyright (C) 2026  lcpa contributors
# Motion shape + analysis derived from PrusaPATuner by CNCKitchen (AGPL-3.0):
# https://github.com/CNCKitchen/PrusaPATuner
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
#
# Captures the in-air square wave; sweep_bd.py scores it and returns k_opt.
#
# Motion: for each K on [KSTART, KEND], set PA then extrude slow/fast/slow
# for CYCLES cycles. Force should track those steps; the K with the cleanest
# tracking is the answer.
#
# Klipper only applies PA on moves that also have X/Y, so each leg couples a
# tiny axis wobble (not real travel). Exact rise/fall times come from
# print-time lookahead callbacks, not from detecting edges in the force.
from __future__ import annotations

import gc
import logging
import re
import statistics
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from . import sweep_bd
from .sweep_search import UndershootKnee
from .types import (
    CaptureMeta,
    Kind,
    LastResult,
    SweepLast,
    SweepPerKRow,
    SweepStats,
)

if TYPE_CHECKING:
    from klippy.gcode import GCodeCommand

    from . import LCPA


def register_commands(pa: LCPA) -> None:
    pa.gcode.register_command(
        "LCPA_SWEEP", pa.cmd_LCPA_SWEEP, desc=pa.cmd_LCPA_SWEEP_help
    )


_LIST_SEP = re.compile(r"[,:;/|\s]+")


def parse_colon_list(raw: str, name: str) -> list[float]:
    """Positive floats. Prefer colons (4:8:12); commas work too."""
    raw = raw.strip().lstrip("=")
    out: list[float] = []
    seen: set[float] = set()
    for p in _LIST_SEP.split(raw):
        p = p.strip()
        if not p:
            continue
        try:
            v = float(p)
        except ValueError as e:
            raise ValueError(f"{name}: {p!r} is not a number") from e
        if v <= 0.0:
            raise ValueError(f"{name} values must be > 0 (got {v})")
        if v not in seen:
            seen.add(v)
            out.append(v)
    if not out:
        raise ValueError(f"{name} is empty")
    return out


def parse_vfrs(raw: str) -> list[float]:
    return parse_colon_list(raw, "VFRS")


def parse_accels(raw: str) -> list[float]:
    return parse_colon_list(raw, "ACCELS")


def k_window(k_grid: list[float], seed: float, kwin: float) -> list[float]:
    """k_grid clipped to [seed - kwin, seed + kwin]. Nearest point if empty."""
    lo = float(seed) - float(kwin)
    hi = float(seed) + float(kwin)
    out: list[float] = []
    seen: set[float] = set()
    for k in k_grid:
        rk = round(k, 6)
        if rk in seen:
            continue
        if lo - 1e-12 <= k <= hi + 1e-12:
            seen.add(rk)
            out.append(k)
    if out:
        return out
    if not k_grid:
        return []
    return [min(k_grid, key=lambda k: abs(k - seed))]


def extra_edge_k(
    ks: list[float],
    k_opt: float | None,
    k_grid: list[float],
    kstep: float,
) -> float | None:
    """One grid step past a window-edge K_opt, or None if already at KSTART/KEND."""
    if k_opt is None or not ks or not k_grid:
        return None
    k_lo, k_hi = min(ks), max(ks)
    edge = float(kstep) * 0.5
    probed = {round(k, 6) for k in ks}
    if k_opt <= k_lo + edge:
        below = [k for k in k_grid if round(k, 6) not in probed and k < k_lo - 1e-12]
        return max(below) if below else None
    if k_opt >= k_hi - edge:
        above = [k for k in k_grid if round(k, 6) not in probed and k > k_hi + 1e-12]
        return min(above) if above else None
    return None


def k_counts(k_grid: list[float], kwin: float, kstep: float, n_cells: int) -> list[int]:
    """K probes per cell: one full search, then local windows (plus one edge extra)."""
    if n_cells <= 0:
        return []
    n_full = len(k_grid)
    if n_cells == 1 or not k_grid:
        return [n_full] * n_cells
    widest = max(len(k_window(k_grid, s, kwin)) for s in k_grid)
    extra = 1 if kstep > 0.0 else 0
    n_win = min(n_full, widest + extra)
    return [n_full] + [n_win] * (n_cells - 1)


def orca_pa_line(k: float, vfr: float, accel: float) -> str:
    return f"{k:.4f}, {vfr:.2f}, {accel:.0f}"


def per_k_rows(res: sweep_bd.SweepAnalysis) -> list[SweepPerKRow]:
    def _f(v: float) -> float | None:
        return float(v) if v == v else None

    return [
        SweepPerKRow(
            k=float(bd.k),
            segs_inc=int(bd.n_segments_included),
            segs_tot=int(bd.n_segments_total),
            overshoot=_f(bd.medians.get("overshoot", float("nan"))),
            undershoot=_f(bd.medians.get("undershoot", float("nan"))),
        )
        for bd in res.bd_per_k
    ]


def analyse(
    arr: NDArray[np.floating],
    meta: CaptureMeta,
) -> sweep_bd.SweepAnalysis:
    # samples: [print_time, ..., ch2, ch3, ...]. Melt back-pressure is the
    # differential; the sign matches the rest of lcpa (positive = more force).
    # t_rel / windows / transitions are all relative to capture t0.
    t0 = (
        float(meta.t0)
        if meta.t0 is not None
        else (float(arr[0, 0]) if len(arr) else 0.0)
    )
    t_rel = arr[:, 0] - t0
    force = -(arr[:, 2] - arr[:, 3])
    ks = list(meta.ks or [])
    windows = list(meta.windows or [])
    trans = list(meta.transitions or [])
    n = min(len(ks), len(windows), len(trans))
    return sweep_bd.analyse_sweep(
        t_rel,
        force,
        ks[:n],
        windows[:n],
        trans[:n],
        slow_half_s=float(meta.tslow if meta.tslow is not None else 1.0),
        fast_half_s=float(meta.tfast if meta.tfast is not None else 0.25),
    )


def compute(
    pa: LCPA,
    arr: NDArray[np.floating],
    meta: CaptureMeta,
    k_opt_override: float | None = None,
    search_note: str | None = None,
) -> tuple[sweep_bd.SweepAnalysis, tuple[str, Any] | None]:
    res = analyse(arr, meta)
    if k_opt_override is not None:
        res.k_opt = float(k_opt_override)
    if search_note:
        res.notes.append(search_note)
    saved = None
    if pa.save_captures:
        stats = SweepStats(
            kind=Kind.SWEEP,
            k_opt=res.k_opt,
            sample_rate_hz=res.sample_rate_hz,
        )
        from . import capture as cap

        saved = cap.write_capture(pa.capture_dir, arr, meta, stats)
    return res, saved


def report(
    pa: LCPA,
    gcmd: GCodeCommand,
    arr: NDArray[np.floating],
    meta: CaptureMeta,
    k_opt_override: float | None = None,
    search_note: str | None = None,
    quiet: bool = False,
) -> float | None:
    if not len(arr):
        raise gcmd.error(f"lcpa sweep: no samples captured (errors={meta.errs})")
    res, saved = pa.run_off_reactor(compute, pa, arr, meta, k_opt_override, search_note)

    wob = float(meta.wobble or 0.0)
    wob_desc = (
        f"{meta.wobble_axis or '?'}-wobble {wob:.3f}mm"
        if wob > 0.0
        else "PURE-E (no PA!)"
    )
    accel = meta.accel
    accel_s = f" ACCEL={float(accel):.0f}," if accel is not None else ""
    lines = [
        f"lcpa sweep: VFR_LOW={float(meta.vfr_low or 0):.1f} "
        f"VFR={float(meta.vfr or 0):.1f} mm³/s,{accel_s} "
        f"{int(meta.cycles or 0)}x({float(meta.tslow or 0):.2f}/{float(meta.tfast or 0):.2f}s), "
        f"{len(meta.ks or [])} K, {wob_desc}, {meta.sps:.0f} SPS, errors={meta.errs}",
    ]
    if wob <= 0.0:
        lines.append("  WARNING: WOBBLE=0 -> extrude-only moves; Klipper applies NO PA")
    lines.append("  K        segs    overshoot   undershoot")

    def _num(v: float) -> str:
        return f"{v:10.1f}" if v == v else "       nan"

    for bd in res.bd_per_k:
        nseg = f"{bd.n_segments_included}/{bd.n_segments_total}"
        lines.append(
            f"  {bd.k:<7.4f}  {nseg:<6} {_num(bd.medians.get('overshoot', float('nan')))}  "
            f"{_num(bd.medians.get('undershoot', float('nan')))}"
        )
    k_opt = res.k_opt
    apply = bool(meta.apply)
    if k_opt is not None:
        lines.append(f"  Sweep K_opt = {k_opt:.4f}  =>  pressure advance = {k_opt:.4f}")
        ks = meta.ks or []
        if ks:
            k_lo, k_hi = min(ks), max(ks)
            edge = float(meta.kstep or 0.0) * 0.5
            if k_opt <= k_lo + edge:
                lines.append(
                    f"  WARNING: K_opt at LOW edge [{k_lo:.3f}, {k_hi:.3f}]; lower KSTART"
                )
            elif k_opt >= k_hi - edge:
                lines.append(
                    f"  WARNING: K_opt at HIGH edge [{k_lo:.3f}, {k_hi:.3f}]; raise KEND"
                )
    else:
        lines.append("  Sweep K_opt: none - no K passed the segment-quality gate")
    for n in res.notes:
        lines.append(f"  note: {n}")
    if k_opt is not None and k_opt >= 0.0 and wob > 0.0:
        pa.report_applied_pa(lines, k_opt, apply)
    elif apply and k_opt is not None:
        lines.append(f"  not applied: K_opt={k_opt:.4f} is not a usable PA")

    path = pa.register_capture(saved)
    if path:
        lines.append(f"capture saved: {path}")
        from .plot import try_write_plot

        html = pa.run_off_reactor(try_write_plot, path)
        if html:
            lines.append(f"plot saved: {html}")
    last = SweepLast(
        k_opt=res.k_opt,
        sample_rate_hz=res.sample_rate_hz,
        per_k=per_k_rows(res),
    )
    pa._last = LastResult(sweep=last)
    pa._invalidate_status()
    if quiet:
        logging.info("\n".join(lines))
    else:
        gcmd.respond_info("\n".join(lines), True)
    if k_opt is not None and k_opt >= 0.0:
        return float(k_opt)
    return None


def report_orca(
    pa: LCPA,
    gcmd: GCodeCommand,
    rows: list[tuple[float, float, float | None]],
    apply: bool,
) -> None:
    n_accel = len({a for _, a, _ in rows})
    axis = (
        "flow and accel"
        if n_accel > 1
        else "flow axis; accel held constant"
    )
    lines = [
        f"lcpa sweep: Orca adaptive PA ({axis})",
        "  paste into Filament -> Adaptive pressure advance measurements:",
    ]
    ok = [(vfr, accel, k) for vfr, accel, k in rows if k is not None]
    failed = [(vfr, accel) for vfr, accel, k in rows if k is None]
    if not ok:
        lines.append("  no K_opt passed the quality gate; no table")
        gcmd.respond_info("\n".join(lines), True)
        return
    for vfr, accel, k in ok:
        lines.append(f"      {orca_pa_line(k, vfr, accel)}")
    for vfr, accel in failed:
        lines.append(f"  skipped VFR={vfr:.1f} ACCEL={accel:.0f} (no K_opt)")
    med = float(statistics.median([k for _, _, k in ok]))
    lines.append(f"  fallback (median K_opt) = {med:.4f}")
    pa.report_applied_pa(lines, med, apply)
    gcmd.respond_info("\n".join(lines), True)


def _peek_k_opt(
    arr: NDArray[np.floating],
    t0: float,
    ks: list[float],
    windows: list[tuple[float, float]],
    transitions: list[tuple[list[float], list[float]]],
    tslow: float,
    tfast: float,
) -> float | None:
    if len(arr) < 20 or not ks:
        return None
    n = min(len(ks), len(windows), len(transitions))
    res = sweep_bd.analyse_sweep(
        arr[:, 0] - t0,
        -(arr[:, 2] - arr[:, 3]),
        ks[:n],
        [(a - t0, b - t0) for a, b in windows[:n]],
        [
            ([r - t0 for r in rs], [f - t0 for f in fs])
            for rs, fs in transitions[:n]
        ],
        slow_half_s=tslow,
        fast_half_s=tfast,
    )
    return res.k_opt


def _undershoot_chunk(
    arr: NDArray[np.floating],
    t0: float,
    kv: float,
    t_k0: float,
    t_k1: float,
    rising: list[float],
    falling: list[float],
    tslow: float,
    tfast: float,
) -> float:
    if len(arr) < 20:
        return 0.0
    res = sweep_bd.analyse_sweep(
        arr[:, 0] - t0,
        -(arr[:, 2] - arr[:, 3]),
        [kv],
        [(t_k0 - t0, t_k1 - t0)],
        [([r - t0 for r in rising], [f - t0 for f in falling])],
        slow_half_s=tslow,
        fast_half_s=tfast,
    )
    if not res.bd_per_k:
        return 0.0
    u = res.bd_per_k[0].medians.get("undershoot", float("nan"))
    return float(u) if u == u else 0.0


def cmd_sweep(pa: LCPA, gcmd: GCodeCommand) -> None:
    lc = pa.get_load_cell(gcmd)
    toolhead = pa.printer.lookup_object("toolhead")
    pa.check_extrude_temp(gcmd)

    vfr_low = gcmd.get_float("VFR_LOW", 2.0, above=0.0)
    raw_vfrs = gcmd.get("VFRS", "").strip()
    raw_accels = gcmd.get("ACCELS", "").strip()
    multi = bool(raw_vfrs) or bool(raw_accels)
    if raw_vfrs:
        try:
            vfrs = parse_vfrs(raw_vfrs)
        except ValueError as e:
            raise gcmd.error(f"lcpa sweep: {e}") from e
        if len(vfrs) < 2:
            raise gcmd.error(
                f"lcpa sweep: VFRS needs at least 2 flows (got {vfrs!r}). "
                "Use colons, no spaces: VFRS=4:8:12:18"
            )
    else:
        vfrs = [gcmd.get_float("VFR", 18.0, above=0.0)]
    vfrs.sort()
    accel_one = gcmd.get_float("ACCEL", 5000.0, above=0.0)
    if raw_accels:
        try:
            accels = parse_accels(raw_accels)
        except ValueError as e:
            raise gcmd.error(f"lcpa sweep: {e}") from e
        if len(accels) < 2:
            raise gcmd.error(
                f"lcpa sweep: ACCELS needs at least 2 values (got {accels!r}). "
                "Use colons, no spaces: ACCELS=1000:2000:4000"
            )
    else:
        accels = [accel_one]
    accels.sort()
    if multi:
        gcmd.respond_info(
            "lcpa sweep: VFRS="
            + ":".join(f"{v:g}" for v in vfrs)
            + " ACCELS="
            + ":".join(f"{a:g}" for a in accels),
            True,
        )
    for vfr in vfrs:
        if vfr <= vfr_low:
            raise gcmd.error(
                f"lcpa sweep: VFR must be > VFR_LOW (got VFR={vfr} VFR_LOW={vfr_low})"
            )
    slow = pa.vol_to_lin(vfr_low)
    fast_max = pa.vol_to_lin(max(vfrs))
    tslow = gcmd.get_float("TSLOW", 1.0, above=0.1, maxval=10.0)
    tfast = gcmd.get_float("TFAST", 0.25, above=0.05, maxval=10.0)
    cycles = gcmd.get_int("CYCLES", 8, minval=3, maxval=40)
    kstart = gcmd.get_float("KSTART", 0.0, minval=0.0)
    kend = gcmd.get_float("KEND", 0.08, minval=0.0)
    kstep = gcmd.get_float("KSTEP", 0.01, above=0.0)
    kwin = gcmd.get_float("KWIN", 0.02, minval=0.0)
    search_mode = gcmd.get("SEARCH", "grid").strip().lower()
    if search_mode not in ("grid", "knee"):
        raise gcmd.error("lcpa sweep: SEARCH must be grid or knee")
    if kend < kstart:
        raise gcmd.error("lcpa sweep: KEND must be >= KSTART")
    warmup = gcmd.get_float("WARMUP", 4.0, minval=1.0, maxval=30.0)
    # Single-cell default 400 mm. A VFRS/ACCELS map is several cells; don't
    # kill it on the one-flow cap unless the operator set MAXFILAMENT.
    maxmm_default = 400.0 if not multi else 2000.0
    maxmm = gcmd.get_float("MAXFILAMENT", maxmm_default, above=0.0)
    wobble_axis = gcmd.get("WOBBLEAXIS", "Y").strip().upper()
    if wobble_axis not in ("X", "Y"):
        raise gcmd.error("lcpa sweep: WOBBLEAXIS must be X or Y")
    wobble = gcmd.get_float("WOBBLE", 0.05, minval=0.0, maxval=1.0)
    apply = bool(gcmd.get_int("APPLY", 0, minval=0, maxval=1))
    prime = gcmd.get_float("PRIME", 20.0, minval=0.0)
    retract = gcmd.get_float("RETRACT", 6.0, minval=0.0)
    axis_idx = {"X": 0, "Y": 1}[wobble_axis]

    k_grid: list[float] = []
    k = kstart
    while k <= kend + 1e-9:
        k_grid.append(round(k, 6))
        k += kstep
    if search_mode == "knee" and len(k_grid) < 2:
        raise gcmd.error("lcpa sweep: SEARCH=knee needs KSTART < KEND")
    n_cells = len(vfrs) * len(accels)
    counts = k_counts(k_grid, kwin, kstep, n_cells)
    slow_mm = slow * tslow
    total_mm = prime + (warmup - 1.0) * slow_mm
    cell_vfrs = [vfr for _a in accels for vfr in vfrs]
    for vfr, n_k in zip(cell_vfrs, counts):
        fast_mm = pa.vol_to_lin(vfr) * tfast
        per_k = slow_mm + cycles * (fast_mm + slow_mm)
        total_mm += per_k * n_k
    if total_mm > maxmm:
        n_k_est = sum(counts)
        raise gcmd.error(
            f"lcpa sweep would extrude {total_mm:.0f}mm over {n_k_est} K values "
            f"(> MAXFILAMENT {maxmm:.0f})"
        )

    if wobble > 0.0:
        est = toolhead.get_status(pa.reactor.monotonic())
        if wobble_axis.lower() not in est.get("homed_axes", ""):
            raise gcmd.error(
                f"lcpa sweep: {wobble_axis} axis not homed (needed for wobble)"
            )
        extruder = toolhead.get_extruder()
        max_leg_e = max(slow * tslow * warmup, slow * tslow, fast_max * tfast)
        need_ratio = max_leg_e / wobble
        max_ratio = getattr(extruder, "max_extrude_ratio", None)
        fil_area = getattr(extruder, "filament_area", None)
        if max_ratio is not None and fil_area is not None and need_ratio > max_ratio:
            raise gcmd.error(
                f"lcpa sweep: wobble {wobble:.3f}mm with up to {max_leg_e:.2f}mm E exceeds "
                f"max_extrude_cross_section (ratio {need_ratio:.1f} > {max_ratio:.3f}). Add "
                f"'max_extrude_cross_section: {need_ratio * fil_area * 1.05:.1f}' to [extruder]."
            )

    orig_pa = pa.get_pa()
    collector = lc.get_collector()
    t0 = toolhead.get_last_move_time()
    collector.start_collecting(min_time=t0)
    wobbling = wobble > 0.0
    old_accel = (
        toolhead.get_status(pa.reactor.monotonic()).get("max_accel")
        if wobbling
        else None
    )

    def _leg(e_amt: float, dur: float, target: float) -> None:
        # One square-wave half: E plus a tiny axis nudge so Klipper PA runs.
        if wobbling:
            f = (wobble / dur) * 60.0
            pa.gcode.run_script_from_command(
                f"G1 {wobble_axis}{target:.4f} E{e_amt:.4f} F{f:.2f}"
            )
        else:
            pa.gcode.run_script_from_command(
                f"G1 E{e_amt:.4f} F{(e_amt / dur) * 60.0:.0f}"
            )

    per_k_s = tslow + cycles * (tfast + tslow)
    gc.collect()
    pa.set_busy(
        "sweep",
        0.5 + sum(counts) * per_k_s + (warmup - 1.0) * tslow,
    )
    warmed = [False]
    stashed: list[Any] = []
    last_k: float | None = None
    k_at_vfr: dict[float, float] = {}
    try:
        pa.save_gcode_state()
        toolhead.dwell(0.5)
        pa.gcode.run_script_from_command("G90")
        pa.gcode.run_script_from_command("M83")
        cur_accel: float | None = None
        if wobbling:
            pa.gcode.run_script_from_command(
                f"SET_VELOCITY_LIMIT ACCEL={accels[0]:.0f}"
            )
            cur_accel = accels[0]
        if prime > 0:
            pa.gcode.run_script_from_command(f"G1 E{prime:.4f} F{fast_max * 60.0:.0f}")
        base = toolhead.get_position()[axis_idx] if wobbling else 0.0
        hi_pos = base + wobble
        lo_pos = base
        wob = [False]

        def _next_target() -> float:
            wob[0] = not wob[0]
            return hi_pos if wob[0] else lo_pos

        is_first = True
        for accel in accels:
            if wobbling and cur_accel is not None and accel != cur_accel:
                pa.gcode.run_script_from_command(
                    f"SET_VELOCITY_LIMIT ACCEL={accel:.0f}"
                )
                cur_accel = accel
            for vfr in vfrs:
                fast = pa.vol_to_lin(vfr)
                windows: list[tuple[float, float]] = []
                transitions: list[tuple[list[float], list[float]]] = []
                n_k = [0]
                planner: UndershootKnee | None = None
                seed: float | None = None
                if is_first:
                    ks = list(k_grid)
                else:
                    seed = k_at_vfr[vfr] if vfr in k_at_vfr else last_k
                    ks = (
                        k_window(k_grid, seed, kwin)
                        if seed is not None
                        else list(k_grid)
                    )
                    t0 = toolhead.get_last_move_time()
                    collector.start_collecting(min_time=t0)
                use_knee = is_first and search_mode == "knee"
                if multi:
                    seed_s = "-" if seed is None else f"{seed:.4f}"
                    gcmd.respond_info(
                        f"lcpa sweep: VFR={vfr:g} ACCEL={accel:g} "
                        f"seed={seed_s} nK={len(ks)}",
                        True,
                    )

                def _run_k(
                    kv: float,
                    *,
                    _fast: float = fast,
                ) -> tuple[float, float, list[float], list[float]]:
                    # One K: set PA, slow lead-in, then CYCLES of fast then slow.
                    # Callbacks fire at print-time of the upcoming move; those stamps
                    # are the commanded t_rise / t_fall that sweep_bd scores around.
                    pa.set_pa(kv)
                    t_k0 = toolhead.get_last_move_time()
                    rising: list[float] = []
                    falling: list[float] = []
                    lead = tslow * (warmup if not warmed[0] else 1.0)
                    _leg(slow * lead, lead, _next_target())
                    warmed[0] = True
                    for _ in range(cycles):
                        toolhead.register_lookahead_callback(
                            lambda pt, a=rising: a.append(pt)
                        )
                        _leg(_fast * tfast, tfast, _next_target())
                        toolhead.register_lookahead_callback(
                            lambda pt, a=falling: a.append(pt)
                        )
                        _leg(slow * tslow, tslow, _next_target())
                    t_k1 = toolhead.get_last_move_time()
                    windows.append((t_k0, t_k1))
                    transitions.append((rising, falling))
                    n_k[0] += 1
                    return t_k0, t_k1, rising, falling

                if not use_knee:
                    for kv in ks:
                        _run_k(kv)
                    t_end = toolhead.get_last_move_time()
                    samples, errs = collector.collect_until(t_end)
                    samples = np.asarray(samples, dtype=float)
                    if not is_first:
                        peek = _peek_k_opt(
                            samples, t0, ks, windows, transitions, tslow, tfast
                        )
                        ek = extra_edge_k(ks, peek, k_grid, kstep)
                        if ek is not None:
                            collector.start_collecting(min_time=windows[-1][1])
                            _run_k(ek)
                            extra_s, extra_e = collector.collect_until(
                                toolhead.get_last_move_time()
                            )
                            extra_arr = np.asarray(extra_s, dtype=float)
                            if extra_arr.size:
                                samples = (
                                    np.concatenate([samples, extra_arr], axis=0)
                                    if samples.size
                                    else extra_arr
                                )
                            ks = list(ks) + [ek]
                            if extra_e:
                                errs = list(errs or []) + (
                                    extra_e
                                    if isinstance(extra_e, list)
                                    else [extra_e]
                                )
                else:
                    planner = UndershootKnee(ks)
                    parts: list[NDArray[np.floating]] = []
                    err_acc: list[Any] = []
                    while True:
                        kv = planner.next_k()
                        if kv is None or n_k[0] >= len(ks):
                            break
                        t_k0, t_k1, rising, falling = _run_k(kv)
                        chunk, chunk_errs = collector.collect_until(t_k1)
                        arr_k = np.asarray(chunk, dtype=float)
                        parts.append(arr_k)
                        if chunk_errs:
                            err_acc.extend(
                                chunk_errs
                                if isinstance(chunk_errs, list)
                                else [chunk_errs]
                            )
                        planner.observe(
                            kv,
                            _undershoot_chunk(
                                arr_k,
                                t0,
                                kv,
                                t_k0,
                                t_k1,
                                rising,
                                falling,
                                tslow,
                                tfast,
                            ),
                        )
                        if planner.next_k() is not None:
                            collector.start_collecting(min_time=t_k1)
                    samples = np.concatenate(parts, axis=0) if parts else np.zeros((0, 4))
                    errs = err_acc
                    ks = list(planner.probes)
                if planner is not None:
                    k_live = planner.k_opt()
                else:
                    k_live = _peek_k_opt(
                        np.asarray(samples, dtype=float),
                        t0,
                        ks,
                        windows,
                        transitions,
                        tslow,
                        tfast,
                    )
                if k_live is not None:
                    last_k = k_live
                    k_at_vfr[vfr] = k_live
                stashed.append(
                    (vfr, accel, samples, errs, ks, windows, transitions, t0, planner)
                )
                is_first = False
        if retract > 0:
            pa.gcode.run_script_from_command(
                f"G1 E-{retract:.4f} F{fast_max * 60.0:.0f}"
            )
    finally:
        pa.clear_busy()
        pa.release_collector(collector)
        try:
            pa.set_pa(orig_pa)
        except Exception:
            logging.exception("lcpa sweep: failed to restore PA")
        if wobbling and old_accel:
            try:
                pa.gcode.run_script_from_command(
                    f"SET_VELOCITY_LIMIT ACCEL={old_accel:.0f}"
                )
            except Exception:
                logging.exception("lcpa sweep: failed to restore accel")
        try:
            pa.restore_gcode_state(move=wobbling)
        except Exception:
            logging.exception("lcpa sweep: gcode-state restore failed")

    rows: list[tuple[float, float, float | None]] = []
    for vfr, accel, samples, errs, ks, windows, transitions, t0, planner in stashed:
        meta = pa.base_meta(lc, Kind.SWEEP)
        meta.vfr = vfr
        meta.vfr_low = vfr_low
        meta.tslow = tslow
        meta.tfast = tfast
        meta.cycles = cycles
        meta.orig_pa = orig_pa
        meta.ks = ks
        meta.kstep = kstep
        meta.warmup = warmup
        meta.t0 = t0
        meta.errs = errs
        meta.prime = prime
        meta.retract = retract
        meta.wobble = wobble
        meta.wobble_axis = wobble_axis
        meta.accel = accel
        meta.apply = False if multi else apply
        # Print-time -> capture-relative so analyse_sweep can slice force by t_rel.
        meta.windows = [(a - t0, b - t0) for a, b in windows]
        meta.transitions = [
            ([r - t0 for r in rs], [f - t0 for f in fs]) for rs, fs in transitions
        ]
        k_opt = report(
            pa,
            gcmd,
            np.asarray(samples, dtype=float),
            meta,
            k_opt_override=planner.k_opt() if planner is not None else None,
            search_note=planner.note() if planner is not None else None,
            quiet=multi,
        )
        rows.append((vfr, accel, k_opt))
    if multi:
        report_orca(pa, gcmd, rows, apply)
