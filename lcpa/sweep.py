# lcpa - Sweep pressure-advance estimator (K-sweep, force-tracking)
#
# Copyright (C) 2026  lcpa contributors
# Motion shape + analysis derived from PrusaPATuner by CNCKitchen (AGPL-3.0):
# https://github.com/CNCKitchen/PrusaPATuner
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
#
# Klipper only applies PA when a move has X/Y motion, so each leg couples a tiny
# axis wobble. Exact transition times come from print-time lookahead callbacks.
from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from . import sweep_bd
from .types import CaptureMeta, SweepLast, SweepPerKRow, SweepStats

if TYPE_CHECKING:
    from klippy.gcode import GCodeCommand

    from . import LCPA


def register_commands(pa: LCPA) -> None:
    pa.gcode.register_command(
        "LCPA_SWEEP", pa.cmd_LCPA_SWEEP, desc=pa.cmd_LCPA_SWEEP_help)


def per_k_rows(res: sweep_bd.SweepAnalysis) -> list[SweepPerKRow]:
    def _f(v: float) -> float | None:
        return float(v) if v == v else None

    return [{
        "k": float(bd.k),
        "segs_inc": int(bd.n_segments_included),
        "segs_tot": int(bd.n_segments_total),
        "overshoot": _f(bd.medians.get("overshoot", float("nan"))),
        "undershoot": _f(bd.medians.get("undershoot", float("nan"))),
    } for bd in res.bd_per_k]


def analyse(
    arr: NDArray[np.floating], meta: CaptureMeta,
) -> sweep_bd.SweepAnalysis:
    t_rel = arr[:, 0] - float(meta["t0"])
    force = -(arr[:, 2] - arr[:, 3])
    return sweep_bd.analyse_sweep(
        t_rel, force, list(meta["ks"]), list(meta["windows"]),
        list(meta["transitions"]),
        slow_half_s=float(meta["tslow"]), fast_half_s=float(meta["tfast"]))


def compute(
    pa: LCPA, arr: NDArray[np.floating], meta: CaptureMeta,
) -> tuple[sweep_bd.SweepAnalysis, tuple[str, Any] | None]:
    res = analyse(arr, meta)
    saved = None
    if pa.save_captures:
        stats: SweepStats = {
            "kind": "sweep",
            "k_opt": res.k_opt,
            "sample_rate_hz": res.sample_rate_hz,
        }
        from . import capture as cap
        saved = cap.write_capture(pa.capture_dir, arr, meta, stats)
    return res, saved


def report(
    pa: LCPA, gcmd: GCodeCommand, arr: NDArray[np.floating], meta: CaptureMeta,
) -> None:
    if not len(arr):
        raise gcmd.error(
            "lcpa sweep: no samples captured (errors=%s)" % (meta["errs"],))
    res, saved = pa.run_off_reactor(compute, pa, arr, meta)

    wob = float(meta.get("wobble") or 0.0)
    wob_desc = ("%s-wobble %.3fmm" % (meta.get("wobble_axis", "?"), wob)
                if wob > 0.0 else "PURE-E (no PA!)")
    lines = [
        "lcpa sweep: VFR_LOW=%.1f VFR=%.1f mm³/s, %dx(%.2f/%.2fs), %d K, %s, "
        "%.0f SPS, errors=%s"
        % (meta["vfr_low"], meta["vfr"], meta["cycles"], meta["tslow"],
           meta["tfast"], len(meta["ks"]), wob_desc, meta["sps"], meta["errs"]),
    ]
    if wob <= 0.0:
        lines.append(
            "  WARNING: WOBBLE=0 -> extrude-only moves; Klipper applies NO PA")
    lines.append("  K        segs    overshoot   undershoot")

    def _num(v: float) -> str:
        return "%10.1f" % v if v == v else "       nan"

    for bd in res.bd_per_k:
        nseg = "%d/%d" % (bd.n_segments_included, bd.n_segments_total)
        lines.append(
            "  %-7.4f  %-6s %s  %s"
            % (bd.k, nseg,
               _num(bd.medians.get("overshoot", float("nan"))),
               _num(bd.medians.get("undershoot", float("nan")))))
    k_opt = res.k_opt
    if k_opt is not None:
        lines.append(
            "  Sweep K_opt = %.4f  =>  pressure advance = %.4f"
            % (k_opt, k_opt))
        ks = meta["ks"]
        edge = float(meta["kstep"]) * 0.5
        if k_opt <= ks[0] + edge:
            lines.append(
                "  WARNING: K_opt at LOW edge [%.3f, %.3f]; lower KSTART"
                % (ks[0], ks[-1]))
        elif k_opt >= ks[-1] - edge:
            lines.append(
                "  WARNING: K_opt at HIGH edge [%.3f, %.3f]; raise KEND"
                % (ks[0], ks[-1]))
    else:
        lines.append(
            "  Sweep K_opt: none -- no K passed the segment-quality gate")
    for n in res.notes:
        lines.append("  note: %s" % n)
    if k_opt is not None and k_opt >= 0.0 and wob > 0.0:
        pa.report_applied_pa(lines, k_opt, bool(meta.get("apply", True)))
    elif bool(meta.get("apply", True)) and k_opt is not None:
        lines.append(
            "  not applied: K_opt=%.4f is not a usable PA" % k_opt)

    path = pa.register_capture(saved)
    if path:
        lines.append("capture saved: %s" % path)
    last: SweepLast = {
        "k_opt": res.k_opt,
        "sample_rate_hz": res.sample_rate_hz,
        "per_k": per_k_rows(res),
    }
    pa._last = {"sweep": last}
    pa._invalidate_status()
    gcmd.respond_info("\n".join(lines), True)


def cmd_sweep(pa: LCPA, gcmd: GCodeCommand) -> None:
    lc = pa.get_load_cell(gcmd)
    toolhead = pa.printer.lookup_object("toolhead")
    pa.check_extrude_temp(gcmd)

    vfr = gcmd.get_float("VFR", 18.0, above=0.0)
    vfr_low = gcmd.get_float("VFR_LOW", 2.0, above=0.0)
    fast = pa.vol_to_lin(vfr)
    slow = pa.vol_to_lin(vfr_low)
    if fast <= slow:
        raise gcmd.error("lcpa sweep: VFR must be > VFR_LOW")
    tslow = gcmd.get_float("TSLOW", 1.0, above=0.1, maxval=10.0)
    tfast = gcmd.get_float("TFAST", 0.25, above=0.05, maxval=10.0)
    cycles = gcmd.get_int("CYCLES", 8, minval=3, maxval=40)
    kstart = gcmd.get_float("KSTART", 0.01, minval=0.0)
    kend = gcmd.get_float("KEND", 0.08, minval=0.0)
    kstep = gcmd.get_float("KSTEP", 0.01, above=0.0)
    if kend < kstart:
        raise gcmd.error("lcpa sweep: KEND must be >= KSTART")
    warmup = gcmd.get_float("WARMUP", 4.0, minval=1.0, maxval=30.0)
    maxmm = gcmd.get_float("MAXFILAMENT", 400.0, above=0.0)
    wobble_axis = gcmd.get("WOBBLEAXIS", "Y").strip().upper()
    if wobble_axis not in ("X", "Y"):
        raise gcmd.error("lcpa sweep: WOBBLEAXIS must be X or Y")
    wobble = gcmd.get_float("WOBBLE", 0.05, minval=0.0)
    accel = gcmd.get_float("ACCEL", 1000.0, above=0.0)
    apply = bool(gcmd.get_int("APPLY", 1, minval=0, maxval=1))
    prime = gcmd.get_float("PRIME", 20.0, minval=0.0)
    retract = gcmd.get_float("RETRACT", 6.0, minval=0.0)
    axis_idx = {"X": 0, "Y": 1}[wobble_axis]

    ks: list[float] = []
    k = kstart
    while k <= kend + 1e-9:
        ks.append(round(k, 6))
        k += kstep
    slow_mm = slow * tslow
    fast_mm = fast * tfast
    per_k = slow_mm + cycles * (fast_mm + slow_mm)
    total_mm = per_k * len(ks) + (warmup - 1.0) * slow_mm + prime
    if total_mm > maxmm:
        raise gcmd.error(
            "lcpa sweep would extrude %.0fmm over %d K values "
            "(> MAXFILAMENT %.0f)" % (total_mm, len(ks), maxmm))

    if wobble > 0.0:
        est = toolhead.get_status(pa.reactor.monotonic())
        if wobble_axis.lower() not in est.get("homed_axes", ""):
            raise gcmd.error(
                "lcpa sweep: %s axis not homed (needed for wobble)"
                % wobble_axis)
        extruder = toolhead.get_extruder()
        max_leg_e = max(slow * tslow * warmup, slow * tslow, fast * tfast)
        need_ratio = max_leg_e / wobble
        max_ratio = getattr(extruder, "max_extrude_ratio", None)
        fil_area = getattr(extruder, "filament_area", None)
        if (max_ratio is not None and fil_area is not None
                and need_ratio > max_ratio):
            raise gcmd.error(
                "lcpa sweep: wobble %.3fmm with up to %.2fmm E exceeds "
                "max_extrude_cross_section (ratio %.1f > %.3f). Add "
                "'max_extrude_cross_section: %.1f' to [extruder]."
                % (wobble, max_leg_e, need_ratio, max_ratio,
                   need_ratio * fil_area * 1.05))

    orig_pa = pa.get_pa()
    windows: list[tuple[float, float]] = []
    transitions: list[tuple[list[float], list[float]]] = []
    collector = lc.get_collector()
    t0 = toolhead.get_last_move_time()
    collector.start_collecting(min_time=t0)
    wobbling = wobble > 0.0
    old_accel = (toolhead.get_status(pa.reactor.monotonic()).get("max_accel")
                 if wobbling else None)

    def _leg(e_amt: float, dur: float, target: float) -> None:
        if wobbling:
            f = (wobble / dur) * 60.0
            pa.gcode.run_script_from_command(
                "G1 %s%.4f E%.4f F%.2f" % (wobble_axis, target, e_amt, f))
        else:
            pa.gcode.run_script_from_command(
                "G1 E%.4f F%.0f" % (e_amt, (e_amt / dur) * 60.0))

    gc.collect()
    pa.set_busy(
        "sweep",
        0.5 + len(ks) * (tslow + cycles * (tfast + tslow))
        + (warmup - 1.0) * tslow)
    try:
        pa.save_gcode_state()
        toolhead.dwell(0.5)
        pa.gcode.run_script_from_command("G90")
        pa.gcode.run_script_from_command("M83")
        if wobbling:
            pa.gcode.run_script_from_command(
                "SET_VELOCITY_LIMIT ACCEL=%.0f" % accel)
        if prime > 0:
            pa.gcode.run_script_from_command(
                "G1 E%.4f F%.0f" % (prime, fast * 60.0))
        base = toolhead.get_position()[axis_idx] if wobbling else 0.0
        hi_pos = base + wobble
        lo_pos = base
        wob = [False]

        def _next_target() -> float:
            wob[0] = not wob[0]
            return hi_pos if wob[0] else lo_pos

        for ki, kv in enumerate(ks):
            pa.set_pa(kv)
            t_k0 = toolhead.get_last_move_time()
            rising: list[float] = []
            falling: list[float] = []
            lead = tslow * (warmup if ki == 0 else 1.0)
            _leg(slow * lead, lead, _next_target())
            for _ in range(cycles):
                toolhead.register_lookahead_callback(
                    lambda pt, a=rising: a.append(pt))
                _leg(fast * tfast, tfast, _next_target())
                toolhead.register_lookahead_callback(
                    lambda pt, a=falling: a.append(pt))
                _leg(slow * tslow, tslow, _next_target())
            t_k1 = toolhead.get_last_move_time()
            windows.append((t_k0, t_k1))
            transitions.append((rising, falling))
        t_end = toolhead.get_last_move_time()
        samples, errs = collector.collect_until(t_end)
        if retract > 0:
            pa.gcode.run_script_from_command(
                "G1 E-%.4f F%.0f" % (retract, fast * 60.0))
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
                    "SET_VELOCITY_LIMIT ACCEL=%.0f" % old_accel)
            except Exception:
                logging.exception("lcpa sweep: failed to restore accel")
        try:
            pa.restore_gcode_state(move=wobbling)
        except Exception:
            logging.exception("lcpa sweep: gcode-state restore failed")

    meta = pa.base_meta(lc, "sweep")
    meta.update({
        "vfr": vfr, "vfr_low": vfr_low, "tslow": tslow, "tfast": tfast,
        "cycles": cycles, "orig_pa": orig_pa, "ks": ks, "kstep": kstep,
        "warmup": warmup, "t0": t0, "errs": errs, "prime": prime,
        "retract": retract, "wobble": wobble, "wobble_axis": wobble_axis,
        "accel": accel, "apply": apply,
        "windows": [(a - t0, b - t0) for a, b in windows],
        "transitions": [
            ([r - t0 for r in rs], [f - t0 for f in fs])
            for rs, fs in transitions],
    })
    report(pa, gcmd, np.asarray(samples, dtype=float), meta)
