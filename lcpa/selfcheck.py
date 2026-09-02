# lcpa - runnable estimator self-check (no test framework)
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

import sys
import tempfile

import numpy as np

from lcpa.decay import fit_tau, fold_decay
from lcpa.sweep import analyse
from lcpa.sweep_bd import SweepAnalysis, analyse_sweep
from lcpa.sweep_search import UndershootKnee
from lcpa.types import CaptureMeta


def _check_decay_fit() -> None:
    # Synthetic exp decay: A=100, C=0, tau=0.04 over early window.
    tau_true = 0.04
    te = np.linspace(0.0, 0.14, 80)
    fe = 100.0 * np.exp(-te / tau_true)
    r = fit_tau(te, fe, window=0.14)
    assert r is not None, "fit_tau returned None on clean exp"
    tau, amp, c, rms = r
    assert abs(tau - tau_true) < 0.003, f"tau={tau:.5f} want ~{tau_true:.5f}"
    assert amp > 50, f"amp too small: {amp}"
    assert rms < 1.0, f"rms too high: {rms}"
    _ = c


def _check_fold() -> None:
    # Two identical pulses at t=1 and t=2; fold should recover shape.
    t = np.linspace(0, 3, 600)
    force = np.zeros_like(t)
    for st in (1.0, 2.0):
        m = (t >= st) & (t < st + 0.5)
        force[m] = 50.0 * np.exp(-(t[m] - st) / 0.05)
    te, fe = fold_decay([1.0, 2.0], t, force, off=0.5)
    assert len(te) > 10
    assert float(fe[0]) > float(fe[-1])


def _check_sweep_empty() -> None:
    res = analyse_sweep(
        t_rel=[0.0, 0.1], force_y=[0.0, 0.0],
        k_values=[0.02], windows=[(0.0, 0.1)],
        transitions=[([], [])], slow_half_s=1.0, fast_half_s=0.25)
    assert res.k_opt is None
    assert "too few samples" in res.notes[0]


def _synthetic_valley(cycles: int) -> SweepAnalysis:
    ks = [0.02, 0.03, 0.04, 0.05, 0.06]
    dt = 0.002
    t_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    windows: list[tuple[float, float]] = []
    transitions: list[tuple[list[float], list[float]]] = []
    t_cursor = 0.0
    slow_half, fast_half = 0.4, 0.25
    for k in ks:
        t_lo = t_cursor
        rising: list[float] = []
        falling: list[float] = []
        n_lead = int(slow_half / dt)
        t_seg = t_cursor + np.arange(n_lead) * dt
        y_seg = np.full(n_lead, 10.0)
        t_parts.append(t_seg)
        y_parts.append(y_seg)
        t_cursor = float(t_seg[-1] + dt)
        for _ in range(cycles):
            rising.append(t_cursor)
            n_f = int(fast_half / dt)
            t_f = t_cursor + np.arange(n_f) * dt
            over = 40.0 * abs(k - 0.04) + 5.0
            y_f = np.full(n_f, 30.0)
            y_f[: max(1, n_f // 8)] = 30.0 + over
            t_parts.append(t_f)
            y_parts.append(y_f)
            t_cursor = float(t_f[-1] + dt)
            falling.append(t_cursor)
            n_s = int(slow_half / dt)
            t_s = t_cursor + np.arange(n_s) * dt
            under = 20.0 * abs(k - 0.04)
            y_s = np.full(n_s, 10.0)
            y_s[: max(1, n_s // 10)] = 10.0 - under
            t_parts.append(t_s)
            y_parts.append(y_s)
            t_cursor = float(t_s[-1] + dt)
        windows.append((t_lo, t_cursor))
        transitions.append((rising, falling))
    t_rel = np.concatenate(t_parts)
    force = np.concatenate(y_parts)
    rng = np.random.default_rng(0)
    force = force + rng.normal(0, 0.2, size=force.shape)
    return analyse_sweep(
        t_rel, force, ks, windows, transitions,
        slow_half_s=slow_half, fast_half_s=fast_half)


def _check_sweep_synthetic_valley() -> None:
    res = _synthetic_valley(cycles=6)
    assert res.k_opt is not None, "expected a k_opt on synthetic valley"
    assert abs(res.k_opt - 0.04) < 0.015, f"k_opt={res.k_opt:.4f} want ~0.04"


def _check_sweep_three_cycles() -> None:
    res = _synthetic_valley(cycles=3)
    assert res.k_opt is not None, "CYCLES=3 should still yield k_opt"
    assert abs(res.k_opt - 0.04) < 0.015, f"k_opt={res.k_opt:.4f} want ~0.04"


def _check_analyse_partial_meta() -> None:
    arr = np.zeros((12, 4))
    arr[:, 0] = np.linspace(0.0, 1.0, 12)
    meta = CaptureMeta()
    res = analyse(arr, meta)
    assert res.k_opt is None


def _check_knee_search() -> None:
    ks = [round(i * 0.01, 6) for i in range(9)]
    # Undershoot from capture_20260829-144412 (K=0..0.08).
    us = [504.0, 450.0, 3315.0, 11620.0, 7332.0, 16417.0, 18747.0, 22245.0, 28170.0]
    s = UndershootKnee(ks)
    n = 0
    while True:
        k = s.next_k()
        if k is None:
            break
        s.observe(k, us[ks.index(k)])
        n += 1
        assert n <= len(ks)
    assert s.k_opt() == 0.02, f"knee={s.k_opt()} want 0.02"
    assert n < len(ks), f"knee used the full grid ({n})"

    flat = UndershootKnee(ks)
    for k in (ks[0], ks[-1]):
        assert flat.next_k() == k
        flat.observe(k, 500.0)
    assert flat.next_k() is None
    assert flat.k_opt() is None


def _check_orca_vfrs() -> None:
    from lcpa.sweep import (
        extra_edge_k,
        k_counts,
        k_window,
        orca_pa_line,
        parse_accels,
        parse_vfrs,
    )

    assert parse_vfrs("4, 8, 12, 18") == [4.0, 8.0, 12.0, 18.0]
    assert parse_vfrs("4:8:12:18") == [4.0, 8.0, 12.0, 18.0]
    assert parse_vfrs("4,4,8") == [4.0, 8.0]
    assert parse_accels("1000:2000:4000") == [1000.0, 2000.0, 4000.0]
    try:
        parse_vfrs("  ,  ")
        raise AssertionError("empty VFRS should fail")
    except ValueError:
        pass
    try:
        parse_accels("0:1000")
        raise AssertionError("ACCELS <= 0 should fail")
    except ValueError:
        pass
    line = orca_pa_line(0.036, 4.0, 1000.0)
    a, b, c = (float(x) for x in line.split(","))
    assert (a, b, c) == (0.036, 4.0, 1000.0), line

    grid = [round(i * 0.01, 6) for i in range(9)]
    assert k_window(grid, 0.04, 0.02) == [0.02, 0.03, 0.04, 0.05, 0.06]
    assert k_window(grid, 0.0, 0.02) == [0.0, 0.01, 0.02]
    assert k_window(grid, 0.08, 0.02) == [0.06, 0.07, 0.08]
    assert k_window(grid, 0.04, 0.0) == [0.04]
    assert k_window(grid, 0.044, 0.001) == [0.04]
    w = k_window(grid + grid, 0.04, 0.02)
    assert w == [0.02, 0.03, 0.04, 0.05, 0.06]
    assert extra_edge_k([0.02, 0.03, 0.04], 0.02, grid, 0.01) == 0.01
    assert extra_edge_k([0.02, 0.03, 0.04], 0.04, grid, 0.01) == 0.05
    assert extra_edge_k([0.02, 0.03, 0.04], 0.03, grid, 0.01) is None
    assert extra_edge_k([0.0, 0.01, 0.02], 0.0, grid, 0.01) is None
    assert extra_edge_k([0.06, 0.07, 0.08], 0.08, grid, 0.01) is None
    # 1 full grid + local windows (widest 5 + 1 edge extra)
    assert k_counts(grid, 0.02, 0.01, 1) == [9]
    assert k_counts(grid, 0.02, 0.01, 4) == [9, 6, 6, 6]
    assert k_counts(grid, 0.02, 0.01, 12) == [9] + [6] * 11


def _check_capture_path(tmp: str) -> None:
    from lcpa.capture import next_capture_path

    a = next_capture_path(tmp, "20260902-095942")
    assert a.endswith("capture_20260902-095942.npz"), a
    with open(a, "wb"):
        pass
    b = next_capture_path(tmp, "20260902-095942")
    assert b.endswith("capture_20260902-095942_1.npz"), b
    assert a != b


def _check_plot() -> None:
    try:
        import plotly  # type: ignore[unresolved-import]  # noqa: F401
    except ImportError:
        return
    from lcpa.plot import selfcheck as plot_selfcheck
    plot_selfcheck()


def main() -> int:
    _check_decay_fit()
    _check_fold()
    _check_sweep_empty()
    _check_sweep_synthetic_valley()
    _check_sweep_three_cycles()
    _check_analyse_partial_meta()
    _check_knee_search()
    _check_orca_vfrs()
    with tempfile.TemporaryDirectory() as tmp:
        _check_capture_path(tmp)
    _check_plot()
    print("lcpa selfcheck: ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as e:
        print("lcpa selfcheck FAILED:", e, file=sys.stderr)
        raise SystemExit(1) from e
