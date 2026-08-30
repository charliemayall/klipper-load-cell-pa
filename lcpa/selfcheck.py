# lcpa - runnable estimator self-check (no test framework)
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

import sys

import numpy as np

from lcpa.decay import fit_tau, fold_decay
from lcpa.sweep_bd import analyse_sweep
from lcpa.sweep_search import UndershootKnee


def _check_decay_fit() -> None:
    # Synthetic exp decay: A=100, C=0, tau=0.04 over early window.
    tau_true = 0.04
    te = np.linspace(0.0, 0.14, 80)
    fe = 100.0 * np.exp(-te / tau_true)
    r = fit_tau(te, fe, window=0.14)
    assert r is not None, "fit_tau returned None on clean exp"
    tau, amp, c, rms = r
    assert abs(tau - tau_true) < 0.003, "tau=%.5f want ~%.5f" % (tau, tau_true)
    assert amp > 50, "amp too small: %s" % amp
    assert rms < 1.0, "rms too high: %s" % rms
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


def _check_sweep_synthetic_valley() -> None:
    # Build a crude force trace: overshoot grows with |K - 0.04|.
    ks = [0.02, 0.03, 0.04, 0.05, 0.06]
    dt = 0.002
    t_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    windows: list[tuple[float, float]] = []
    transitions: list[tuple[list[float], list[float]]] = []
    t_cursor = 0.0
    slow_half, fast_half = 0.4, 0.25
    cycles = 6
    for k in ks:
        t_lo = t_cursor
        rising: list[float] = []
        falling: list[float] = []
        # leading slow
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
            # step to high with overshoot proportional to |k-0.04|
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
    # add tiny noise so std gates don't trip oddly
    rng = np.random.default_rng(0)
    force = force + rng.normal(0, 0.2, size=force.shape)
    res = analyse_sweep(
        t_rel, force, ks, windows, transitions,
        slow_half_s=slow_half, fast_half_s=fast_half)
    assert res.k_opt is not None, "expected a k_opt on synthetic valley"
    assert abs(res.k_opt - 0.04) < 0.015, "k_opt=%.4f want ~0.04" % res.k_opt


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
    assert s.k_opt() == 0.02, "knee=%s want 0.02" % s.k_opt()
    assert n < len(ks), "knee used the full grid (%d)" % n

    flat = UndershootKnee(ks)
    for k in (ks[0], ks[-1]):
        assert flat.next_k() == k
        flat.observe(k, 500.0)
    assert flat.next_k() is None
    assert flat.k_opt() is None


def main() -> int:
    _check_decay_fit()
    _check_fold()
    _check_sweep_empty()
    _check_sweep_synthetic_valley()
    _check_knee_search()
    print("lcpa selfcheck: ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as e:
        print("lcpa selfcheck FAILED:", e, file=sys.stderr)
        raise SystemExit(1) from e
