# lcpa - decay-tau pressure-advance estimator
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
#
# optimal PA = melt time constant tau. Pulse+stop at PA=0; force relaxes
# ~exp(-t/tau). Early-window fit isolates the PA-relevant fast mode.
from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from .types import (
    CaptureMeta,
    Confidence,
    DecayLast,
    DecayStats,
    Kind,
    LastResult,
)

if TYPE_CHECKING:
    from klippy.gcode import GCodeCommand
    from klippy.toolhead import ToolHead

    from . import LCPA

DEFAULT_WINDOW = 0.14


class DecayParams(TypedDict):
    vfr: float
    flow: float
    pulse: float
    off: float
    pulses: int
    pa: float
    window: float
    snrmin: float
    prime: float
    warmup: int
    maxmm: float
    retract: float
    apply: bool


class DecayFit(TypedDict):
    tau: float
    snr: float
    spread: float
    slack: float
    n_used: int
    conf: Confidence
    window_used: float


def register_commands(pa: LCPA) -> None:
    pa.gcode.register_command(
        "LCPA_DECAY", pa.cmd_LCPA_DECAY, desc=pa.cmd_LCPA_DECAY_help)


def parse_params(pa: LCPA, gcmd: GCodeCommand) -> DecayParams:
    vfr = gcmd.get_float("VFR", 18.0, above=0.0)
    flow = pa.vol_to_lin(vfr)
    excit = gcmd.get_float("EXCITATION", 0.27, above=0.0)
    pulse = gcmd.get_float("PULSE", None, above=0.0)
    if pulse is None:
        pulse = excit * flow
    p: DecayParams = {
        "vfr": vfr,
        "flow": flow,
        "pulse": pulse,
        "off": gcmd.get_float("OFF", 0.5, above=0.1, maxval=5.0),
        "pulses": gcmd.get_int("PULSES", 20, minval=3, maxval=200),
        "pa": gcmd.get_float("PA", 0.0, minval=0.0),
        "window": gcmd.get_float("WINDOW", DEFAULT_WINDOW, above=0.0, maxval=0.5),
        "snrmin": gcmd.get_float("SNRMIN", 4.0, minval=0.0),
        "prime": gcmd.get_float("PRIME", 20.0, minval=0.0),
        "warmup": gcmd.get_int("WARMUP", 10, minval=0, maxval=100),
        "maxmm": gcmd.get_float("MAXFILAMENT", 250.0, above=0.0),
        "retract": gcmd.get_float("RETRACT", 6.0, minval=0.0),
        "apply": bool(gcmd.get_int("APPLY", 0, minval=0, maxval=1)),
    }
    total = (p["pulses"] + p["warmup"]) * p["pulse"] + p["prime"]
    if total > p["maxmm"]:
        raise gcmd.error(
            f"lcpa decay would extrude {total:.0f}mm (> MAXFILAMENT {p['maxmm']:.0f})")
    return p


def expected_s(p: DecayParams) -> float:
    return (p["prime"] / p["flow"]
            + (p["warmup"] + p["pulses"]) * (p["pulse"] / p["flow"] + p["off"]))


def fit_tau(
    te: NDArray[np.floating],
    fe: NDArray[np.floating],
    window: float,
    taumax: float = 0.25,
) -> tuple[float, float, float, float] | None:
    """Grid tau; vectorized lstsq for A,C. Returns (tau, A, C, rms) or None."""
    m = te <= window
    te_w, fe_w = te[m], fe[m]
    if len(te_w) < 6:
        return None
    taus = np.linspace(0.005, taumax, 300)
    # For each tau: solve [exp(-t/tau), 1] @ [A, C] = fe via normal equations.
    ones = np.ones_like(te_w)
    best: tuple[float, float, float, float] | None = None
    # pony: O(n_tau * n_samples) dense grid; upgrade to golden-section if needed.
    for tau in taus:
        e = np.exp(-te_w / tau)
        # 2x2 normal eqs
        s_ee = float(e @ e)
        s_e = float(e @ ones)
        s_ef = float(e @ fe_w)
        s_f = float(ones @ fe_w)
        n = float(len(te_w))
        det = s_ee * n - s_e * s_e
        if abs(det) < 1e-18:
            continue
        a = (s_ef * n - s_e * s_f) / det
        c = (s_ee * s_f - s_e * s_ef) / det
        if a <= 0:
            continue
        resid = fe_w - (a * e + c)
        ss = float(resid @ resid)
        if best is None or ss < best[0]:
            best = (ss, float(tau), float(a), float(c))
    if best is None:
        return None
    ss, tau, amp, c = best
    return tau, amp, c, (ss / len(te_w)) ** 0.5


def fold_decay(
    stops: list[float],
    t: NDArray[np.floating],
    force: NDArray[np.floating],
    off: float,
    nb: int = 140,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    edges = np.linspace(0.0, off, nb + 1)
    acc = np.zeros(nb)
    cnt = np.zeros(nb)
    for st in stops:
        m = (t >= st) & (t < st + off)
        if not m.any():
            continue
        tail = (t >= st + off - 0.1) & (t < st + off)
        base = float(force[tail].mean()) if tail.any() else 0.0
        idx = np.clip(np.searchsorted(edges, t[m] - st) - 1, 0, nb - 1)
        np.add.at(acc, idx, force[m] - base)
        np.add.at(cnt, idx, 1.0)
    g = cnt > 0
    return (0.5 * (edges[:-1] + edges[1:]))[g], acc[g] / cnt[g]


def estimate_decay(arr: NDArray[np.floating], meta: CaptureMeta) -> DecayFit | None:
    stops = meta.stops or []
    off = float(meta.off or 0.5)
    if len(arr) < 20 or len(stops) < 4:
        return None
    t = arr[:, 0]
    force = -(arr[:, 2] - arr[:, 3])
    amps: list[float] = []
    for st in stops:
        e = (t >= st) & (t < st + 0.03)
        l = (t >= st + off - 0.1) & (t < st + off)
        amps.append(
            float(force[e].mean() - force[l].mean())
            if e.any() and l.any() else float("nan"))
    amps_a = np.asarray(amps, dtype=float)
    med = float(np.nanmedian(amps_a))
    mad = float(np.nanmedian(np.abs(amps_a - med))) + 1e-9
    keep = ((np.abs(amps_a - med) <= 3.0 * 1.4826 * mad)
            & (amps_a > 0) & ~np.isnan(amps_a))
    good = [stops[i] for i in range(len(stops)) if keep[i]]
    if len(good) < 4:
        return None
    te, fe = fold_decay(good, t, force, off)
    window = float(meta.window or DEFAULT_WINDOW)
    r = fit_tau(te, fe, window)
    if r is None:
        return None
    tau, amp, _c, rms = r
    snr = amp / rms if rms > 0 else 0.0
    a, b = window, min(window + 0.15, off - 0.05)
    shelf = fe[(te >= a) & (te <= b)]
    slack = (float(np.clip(shelf, 0, None).mean() / amp)
             if len(shelf) and amp > 0 else 0.0)
    taus: list[float] = []
    ng = 4 if len(good) >= 8 else 2
    for gi in range(ng):
        grp = good[gi::ng]
        if len(grp) >= 2:
            tg, fg = fold_decay(grp, t, force, off)
            rg = fit_tau(tg, fg, window)
            if rg is not None and 0.004 < rg[0] < 0.2:
                taus.append(rg[0])
    spread = float(np.std(taus)) if len(taus) >= 2 else float("nan")
    conf: Confidence
    if snr >= 10 and spread < 0.006 and slack < 0.12:
        conf = Confidence.HIGH
    elif snr >= 5 and (np.isnan(spread) or spread < 0.012) and slack < 0.20:
        conf = Confidence.MED
    else:
        conf = Confidence.LOW
    return {
        "tau": float(tau), "snr": float(snr), "spread": spread,
        "slack": float(slack), "n_used": len(good), "conf": conf,
        "window_used": float(window),
    }


def capture_decay(
    pa: LCPA, lc: Any, toolhead: ToolHead, p: DecayParams, gcmd: GCodeCommand,
) -> tuple[NDArray[np.floating], CaptureMeta]:
    orig_pa = pa.get_pa()
    stops: list[float] = []
    collector = None
    pa.save_gcode_state()
    try:
        pa.set_pa(p["pa"])
        collector = lc.get_collector()
        t0 = toolhead.get_last_move_time()
        collector.start_collecting(min_time=t0)
        pa.gcode.run_script_from_command("M83")
        if p["prime"] > 0:
            pa.gcode.run_script_from_command(
                f"G1 E{p['prime']:.4f} F{p['flow'] * 60.0:.0f}")
        for _ in range(p["warmup"]):
            pa.gcode.run_script_from_command(
                f"G1 E{p['pulse']:.4f} F{p['flow'] * 60.0:.0f}")
            toolhead.dwell(p["off"])
        for _ in range(p["pulses"]):
            pa.gcode.run_script_from_command(
                f"G1 E{p['pulse']:.4f} F{p['flow'] * 60.0:.0f}")
            toolhead.register_lookahead_callback(lambda pt: stops.append(pt))
            toolhead.dwell(p["off"])
        t_end = toolhead.get_last_move_time()
        samples, errs = collector.collect_until(t_end)
        if p["retract"] > 0:
            pa.gcode.run_script_from_command(
                f"G1 E-{p['retract']:.4f} F{p['flow'] * 60.0:.0f}")
    finally:
        pa.release_collector(collector)
        try:
            pa.set_pa(orig_pa)
        except Exception:
            logging.exception("lcpa decay: PA restore failed")
        try:
            pa.restore_gcode_state(move=False)
        except Exception:
            logging.exception("lcpa decay: gcode-state restore failed")
    stops.sort()
    meta = pa.base_meta(lc, Kind.DECAY)
    meta.vfr = p["vfr"]
    meta.excitation_s = p["pulse"] / p["flow"]
    meta.pulse = p["pulse"]
    meta.off = p["off"]
    meta.pulses = p["pulses"]
    meta.pa = p["pa"]
    meta.prime = p["prime"]
    meta.warmup = p["warmup"]
    meta.window = p["window"]
    meta.retract = p["retract"]
    meta.stops = stops
    meta.apply = p["apply"]
    meta.snrmin = p["snrmin"]
    meta.t0 = t0
    meta.errs = errs
    return np.asarray(samples, dtype=float), meta


def compute(
    pa: LCPA, arr: NDArray[np.floating], meta: CaptureMeta,
) -> tuple[DecayFit | None, tuple[str, Any] | None]:
    res = estimate_decay(arr, meta)
    saved = None
    if pa.save_captures:
        if res is None:
            stats: DecayStats | dict[str, Any] = {
                "kind": "decay", "failed": True,
            }
        else:
            stats = DecayStats(
                kind=Kind.DECAY, tau=res["tau"], snr=res["snr"],
                spread=res["spread"], slack=res["slack"],
                n_used=res["n_used"], conf=res["conf"],
                window_used=res["window_used"],
            )
        from . import capture as cap
        saved = cap.write_capture(pa.capture_dir, arr, meta, stats)
    return res, saved


def report(
    pa: LCPA, gcmd: GCodeCommand, meta: CaptureMeta, res: DecayFit, saved: Any,
) -> None:
    tau, snr, spread = res["tau"], res["snr"], res["spread"]
    conf, slack = res["conf"], res["slack"]
    lines = [
        f"lcpa decay: {meta.pulses} pulses, {res['n_used']} usable, "
        f"VFR={float(meta.vfr or 0):.1f} mm³/s, PA-during={float(meta.pa or 0):.3f}, "
        f"errors={meta.errs}",
        f"  folded SNR={snr:.1f}, group spread=+/-{spread:.4f}, "
        f"slow-tail slack={slack:.2f}",
        f"  tau = {tau:.4f} s  =>  pressure advance = {tau:.4f}  "
        f"[{conf} confidence]",
    ]
    if conf == Confidence.LOW:
        lines.append(
            "  LOW confidence: raise PULSES/OFF or check for a hanging blob")
    elif slack >= 0.12:
        lines.append(
            "  note: elevated slow-tail slack - possible nozzle ooze/blob")
    pa.report_applied_pa(
        lines, tau, bool(meta.apply) if meta.apply is not None else False)
    path = pa.register_capture(saved)
    if path:
        lines.append(f"capture saved: {path}")
        from .plot import try_write_plot
        html = try_write_plot(path)
        if html:
            lines.append(f"plot saved: {html}")
    last = DecayLast(
        tau=tau, spread=spread, slack=slack,
        n_used=res["n_used"], conf=conf, snr=snr,
    )
    pa._last = LastResult(decay=last)
    pa._invalidate_status()
    gcmd.respond_info("\n".join(lines), True)


def cmd_decay(pa: LCPA, gcmd: GCodeCommand) -> None:
    lc = pa.get_load_cell(gcmd)
    toolhead = pa.printer.lookup_object("toolhead")
    pa.check_extrude_temp(gcmd)
    p = parse_params(pa, gcmd)
    gc.collect()
    pa.set_busy("decay", expected_s(p))
    try:
        arr, meta = capture_decay(pa, lc, toolhead, p, gcmd)
        res, saved = pa.run_off_reactor(compute, pa, arr, meta)
        if res is None:
            path = pa.register_capture(saved)
            extra = f"; capture saved: {path}" if path else ""
            if path:
                from .plot import try_write_plot
                html = try_write_plot(path)
                if html:
                    extra += f"; plot saved: {html}"
            raise gcmd.error(
                f"lcpa decay: insufficient/unfittable data "
                f"(errors={meta.errs}){extra}")
        report(pa, gcmd, meta, res, saved)
    finally:
        pa.clear_busy()
