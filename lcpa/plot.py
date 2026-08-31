# lcpa - optional plotly capture plots (host-side, not a printer dep)
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .decay import DEFAULT_WINDOW, fit_tau, fold_decay
from .sweep import analyse
from .types import (
    CaptureMeta,
    Confidence,
    DecayStats,
    Kind,
    SweepStats,
    capture_meta_from_dict,
    to_dict,
)

_PLOTLY_HINT = (
    "plotly is required for plotting. Install with `uv sync --extra plot` "
    "or run `uv run --extra plot python -m lcpa.plot ...`"
)


def _import_plotly() -> tuple[Any, Any]:
    try:
        import plotly.graph_objects as go  # type: ignore[unresolved-import]
        from plotly.subplots import make_subplots  # type: ignore[unresolved-import]
    except ImportError as e:
        raise ImportError(_PLOTLY_HINT) from e
    return go, make_subplots


def _force(arr: NDArray[np.floating]) -> NDArray[np.floating]:
    return -(arr[:, 2] - arr[:, 3])


def _t_rel(arr: NDArray[np.floating], t0: float | None) -> NDArray[np.floating]:
    return arr[:, 0] - (float(t0) if t0 is not None else float(arr[0, 0]))


def _cmd_square(
    t: NDArray[np.floating],
    rising: list[float],
    falling: list[float],
) -> NDArray[np.floating]:
    y = np.zeros_like(t, dtype=float)
    for t_r, t_f in zip(rising, falling):
        y[(t >= t_r) & (t < t_f)] = 1.0
    return y


# Turbo-ish, low K = purple/blue, high K = yellow/red. Shared by plotly and SVG.
_TURBO = (
    "#30123b", "#4145ab", "#4777ef", "#3b9ddd",
    "#37c5d6", "#5ae4b5", "#a5ef5c", "#f3e55d",
    "#fda938", "#e83e2c", "#7a0403",
)
_K_WINDOW_HALF = 2  # grid steps either side of k_opt on the overlay


def _k_colors(n: int) -> list[str]:
    if n <= 0:
        return []
    last = len(_TURBO) - 1
    if n == 1:
        return [_TURBO[last // 2]]
    return [_TURBO[int(round(i * last / (n - 1)))] for i in range(n)]


def _nearest_k_idx(ks: list[float], k_opt: float | None) -> int | None:
    if not ks:
        return None
    if k_opt is None:
        return len(ks) // 2
    return int(np.argmin([abs(k - k_opt) for k in ks]))


def _k_window_idx(ks: list[float], k_opt: float | None, half: int = _K_WINDOW_HALF) -> list[int]:
    """Indices of K values around k_opt (the recommended window)."""
    mid = _nearest_k_idx(ks, k_opt)
    if mid is None:
        return []
    lo = max(0, mid - half)
    hi = min(len(ks), mid + half + 1)
    return list(range(lo, hi))


def _window_slice(
    t: NDArray[np.floating],
    y: NDArray[np.floating],
    t0: float,
    t1: float,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    m = (t >= t0) & (t <= t1)
    return t[m] - t0, y[m]


def _decimate(
    t: NDArray[np.floating],
    y: NDArray[np.floating],
    n: int = 2000,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    if len(t) <= n:
        return t, y
    step = max(1, len(t) // n)
    return t[::step], y[::step]


def plot_sweep(arr: NDArray[np.floating], meta: CaptureMeta) -> Any:
    go, make_subplots = _import_plotly()
    res = analyse(arr, meta)
    t = _t_rel(arr, meta.t0)
    y = _force(arr)
    ks = list(meta.ks or [])
    windows = list(meta.windows or [])
    trans = list(meta.transitions or [])
    colors = _k_colors(len(ks))
    opt_i = _nearest_k_idx(ks, res.k_opt)
    widx = _k_window_idx(ks, res.k_opt)
    kstr = f"{res.k_opt:.4f}" if res.k_opt is not None else "n/a"
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "full sweep",
            f"K window around k_opt={kstr}",
        ),
        vertical_spacing=0.12,
    )
    for i, (t0, t1) in enumerate(windows):
        if i >= len(colors):
            break
        fig.add_vrect(
            x0=t0, x1=t1,
            fillcolor=colors[i],
            opacity=0.12,
            line_width=0,
            layer="below",
            row=1, col=1,
        )
        if opt_i is not None and i == opt_i:
            fig.add_vrect(
                x0=t0, x1=t1,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color="crimson", width=1.4),
                row=1, col=1,
            )
    fig.add_trace(
        go.Scatter(
            x=t, y=y, mode="lines",
            line=dict(color="#262626", width=1),
            name="force",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.update_yaxes(title_text="force (counts)", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=1)

    ylo: float | None = None
    yhi: float | None = None
    overlays: list[tuple[float, NDArray[np.floating], NDArray[np.floating], str]] = []
    for i in widx:
        if i >= len(windows):
            continue
        t0, t1 = windows[i]
        tt, yy = _window_slice(t, y, t0, t1)
        overlays.append((ks[i], tt, yy, colors[i]))
        if len(yy):
            lo, hi = float(np.min(yy)), float(np.max(yy))
            ylo = lo if ylo is None else min(ylo, lo)
            yhi = hi if yhi is None else max(yhi, hi)
    pad = 0.05 * ((yhi - ylo) if ylo is not None and yhi is not None else 1.0)
    yrange = (
        [ylo - pad, yhi + pad]
        if ylo is not None and yhi is not None
        else None
    )
    for k, tt, yy, col in overlays:
        fig.add_trace(
            go.Scatter(
                x=tt, y=yy, mode="lines",
                line=dict(color=col, width=1.4),
                name=f"K={k:.4f}",
            ),
            row=2, col=1,
        )
    cmd_i = opt_i if opt_i in widx else (widx[len(widx) // 2] if widx else None)
    if cmd_i is not None and cmd_i < len(windows) and yrange is not None:
        t0, t1 = windows[cmd_i]
        tt, _yy = _window_slice(t, y, t0, t1)
        rising, falling = trans[cmd_i] if cmd_i < len(trans) else ([], [])
        cmd = _cmd_square(
            tt + t0,
            list(rising),
            list(falling),
        )
        lo, hi = yrange[0], yrange[1]
        fig.add_trace(
            go.Scatter(
                x=tt, y=lo + cmd * (hi - lo), mode="lines",
                line=dict(color="#666666", width=1, dash="dash"),
                name="command",
            ),
            row=2, col=1,
        )
    fig.update_xaxes(title_text="s in K window", row=2, col=1)
    fig.update_yaxes(title_text="force (counts)", row=2, col=1)
    if yrange is not None:
        fig.update_yaxes(range=yrange, row=2, col=1)
    title = f"kind=sweep  T={meta.hotend_target}  k_opt={kstr}"
    if res.notes:
        title = f"{title}<br><sup>{'; '.join(res.notes)}</sup>"
    fig.update_layout(title=title, height=860, width=1100, template="plotly_white")
    return fig


def _svg_poly(
    xs: NDArray[np.floating],
    ys: NDArray[np.floating],
    x0: float, y0: float, w: float, h: float,
    xr: tuple[float, float],
    yr: tuple[float, float],
) -> str:
    xmin, xmax = xr
    ymin, ymax = yr
    dx = (xmax - xmin) or 1.0
    dy = (ymax - ymin) or 1.0
    xs, ys = _decimate(xs, ys)
    pts: list[str] = []
    for x, y in zip(xs, ys):
        px = x0 + (float(x) - xmin) / dx * w
        py = y0 + (1.0 - (float(y) - ymin) / dy) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts) if pts else "0,0"


def sweep_static_html(arr: NDArray[np.floating], meta: CaptureMeta) -> str:
    """Two-panel SVG HTML. Used when plotly is missing (printer has numpy only)."""
    res = analyse(arr, meta)
    t = _t_rel(arr, meta.t0)
    y = _force(arr)
    ks = list(meta.ks or [])
    windows = list(meta.windows or [])
    colors = _k_colors(len(ks))
    opt_i = _nearest_k_idx(ks, res.k_opt)
    widx = _k_window_idx(ks, res.k_opt)
    kstr = f"{res.k_opt:.4f}" if res.k_opt is not None else "n/a"
    tmin, tmax = (float(t[0]), float(t[-1])) if len(t) else (0.0, 1.0)
    ymin, ymax = (float(np.min(y)), float(np.max(y))) if len(y) else (0.0, 1.0)
    if ymin == ymax:
        ymax = ymin + 1.0
    pad = 0.05 * (ymax - ymin)
    yr1 = (ymin - pad, ymax + pad)
    xr1 = (tmin, tmax if tmax > tmin else tmin + 1.0)

    overlays: list[tuple[float, NDArray[np.floating], NDArray[np.floating], str]] = []
    ylo: float | None = None
    yhi: float | None = None
    tmax2 = 0.0
    for i in widx:
        if i >= len(windows):
            continue
        t0, t1 = windows[i]
        tt, yy = _window_slice(t, y, t0, t1)
        overlays.append((ks[i], tt, yy, colors[i]))
        if len(tt):
            tmax2 = max(tmax2, float(tt[-1]))
        if len(yy):
            lo, hi = float(np.min(yy)), float(np.max(yy))
            ylo = lo if ylo is None else min(ylo, lo)
            yhi = hi if yhi is None else max(yhi, hi)
    if ylo is None or yhi is None:
        ylo, yhi = yr1
    if ylo == yhi:
        yhi = ylo + 1.0
    pad2 = 0.05 * (yhi - ylo)
    yr2 = (ylo - pad2, yhi + pad2)
    xr2 = (0.0, tmax2 if tmax2 > 0 else 1.0)

    p1 = (60.0, 56.0, 1000.0, 280.0)
    p2 = (60.0, 420.0, 1000.0, 280.0)
    rects = []
    for i, (t0, t1) in enumerate(windows):
        if i >= len(colors):
            break
        x0 = p1[0] + (t0 - xr1[0]) / (xr1[1] - xr1[0]) * p1[2]
        x1 = p1[0] + (t1 - xr1[0]) / (xr1[1] - xr1[0]) * p1[2]
        stroke = ' stroke="crimson" stroke-width="1.5"' if i == opt_i else ""
        rects.append(
            f'<rect x="{x0:.1f}" y="{p1[1]}" width="{max(x1 - x0, 1):.1f}" '
            f'height="{p1[3]}" fill="{colors[i]}" opacity="0.12"{stroke}/>'
        )
    force1 = _svg_poly(t, y, *p1, xr1, yr1)
    lines2 = []
    legend = []
    for j, (k, tt, yy, col) in enumerate(overlays):
        lines2.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="1.5" '
            f'points="{_svg_poly(tt, yy, *p2, xr2, yr2)}"/>'
        )
        legend.append(
            f'<rect x="1080" y="{420 + j * 18}" width="10" height="10" fill="{col}"/>'
            f'<text x="1094" y="{429 + j * 18}" font-size="11" '
            f'font-family="sans-serif">K={k:.4f}</text>'
        )
    notes = "; ".join(res.notes) if res.notes else ""
    title = f"kind=sweep  T={meta.hotend_target}  k_opt={kstr}"
    if notes:
        title = f"{title}  {notes}"
    return (
        "<!doctype html><meta charset=utf-8>"
        f"<title>{title}</title>"
        "<svg xmlns='http://www.w3.org/2000/svg' width='1200' height='760' "
        "style='background:#fff'>"
        f"<text x='60' y='24' font-size='16' font-family='sans-serif'>{title}</text>"
        f"<text x='60' y='48' font-size='12' font-family='sans-serif'>full sweep</text>"
        f"{''.join(rects)}"
        f"<polyline fill='none' stroke='#262626' stroke-width='1' points='{force1}'/>"
        f"<text x='60' y='408' font-size='12' font-family='sans-serif'>"
        f"K window around k_opt={kstr}</text>"
        f"{''.join(lines2)}{''.join(legend)}"
        "</svg>"
    )


def plot_decay(
    arr: NDArray[np.floating],
    meta: CaptureMeta,
    stats: dict[str, Any],
) -> Any:
    go, make_subplots = _import_plotly()
    t = arr[:, 0]
    y = _force(arr)
    t0 = float(meta.t0) if meta.t0 is not None else float(t[0])
    stops = [float(s) for s in (meta.stops or [])]
    tau_raw = stats.get("tau", "?")
    tau_s = f"{tau_raw:.4f}" if isinstance(tau_raw, (int, float)) else str(tau_raw)
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.14)
    fig.add_trace(
        go.Scatter(
            x=t - t0, y=y, mode="lines",
            line=dict(color="#262626", width=1),
            name="force",
            showlegend=False,
        ),
        row=1, col=1,
    )
    for st in stops:
        fig.add_vline(
            x=st - t0,
            line=dict(color="crimson", width=1),
            opacity=0.6,
            row=1, col=1,
        )
    fig.update_yaxes(title_text="force (counts)", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=1)

    off = float(meta.off or 0.5)
    window = float(meta.window or DEFAULT_WINDOW)
    te, fe = fold_decay(stops, t, y, off)
    fig.add_trace(
        go.Scatter(
            x=te, y=fe, mode="lines",
            line=dict(color="#262626", width=1.5),
            name="folded",
        ),
        row=2, col=1,
    )
    fit = fit_tau(te, fe, window)
    if fit is not None:
        tau, amp, c, _rms = fit
        tf = np.linspace(0.0, window, 80)
        fig.add_trace(
            go.Scatter(
                x=tf, y=amp * np.exp(-tf / tau) + c, mode="lines",
                line=dict(color="crimson", width=2),
                name=f"fit tau={tau:.4f}",
            ),
            row=2, col=1,
        )
        fig.add_vline(
            x=window,
            line=dict(color="#999999", dash="dot", width=1),
            row=2, col=1,
        )
    fig.update_xaxes(title_text="s after stop", row=2, col=1)
    fig.update_yaxes(title_text="folded force", row=2, col=1)
    fig.update_layout(
        title=f"kind=decay  T={meta.hotend_target}  tau={tau_s}",
        height=700,
        width=1000,
        template="plotly_white",
    )
    return fig


def plot_capture(path: Path) -> Path:
    z = np.load(path, allow_pickle=False)
    meta = capture_meta_from_dict(json.loads(str(z["meta"])))
    stats = json.loads(str(z["stats"]))
    arr = z["samples"]
    kind = meta.kind.value if meta.kind else "?"
    out = path.with_suffix(".html")
    if kind == Kind.SWEEP.value:
        try:
            fig = plot_sweep(arr, meta)
            fig.write_html(str(out), include_plotlyjs=True)
        except ImportError:
            out.write_text(sweep_static_html(arr, meta), encoding="utf-8")
        return out
    if kind == Kind.DECAY.value:
        fig = plot_decay(arr, meta, stats)
        fig.write_html(str(out), include_plotlyjs=True)
        return out
    raise ValueError(f"unknown kind {kind!r} in {path}")


def try_write_plot(npz_path: str) -> str | None:
    """Static SVG HTML next to the npz. Never plotly.

    Called from the Klipper extra after a capture. Plotly in klippy-env
    would write a multi-MB bundle on the reactor and MCU-starve the host
    (Timer too close). Interactive plots: `python -m lcpa.plot` on a computer.
    """
    try:
        path = Path(npz_path)
        z = np.load(path, allow_pickle=False)
        meta = capture_meta_from_dict(json.loads(str(z["meta"])))
        arr = z["samples"]
        if meta.kind != Kind.SWEEP:
            return None
        out = path.with_suffix(".html")
        out.write_text(sweep_static_html(arr, meta), encoding="utf-8")
        return str(out)
    except Exception:
        logging.exception("lcpa: plot failed")
        return None


def _write_synthetic_sweep(path: Path) -> None:
    t = np.linspace(0.0, 3.0, 150)
    counts = -100.0 * np.sin(2.0 * np.pi * t)
    arr = np.column_stack([t, np.zeros_like(t), counts, np.zeros_like(t)])
    meta = CaptureMeta(
        kind=Kind.SWEEP,
        t0=0.0,
        hotend_target=220.0,
        tslow=0.4,
        tfast=0.25,
        ks=[0.02, 0.04, 0.06],
        windows=[(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)],
        transitions=[
            ([0.2, 0.6], [0.4, 0.8]),
            ([1.2, 1.6], [1.4, 1.8]),
            ([2.2, 2.6], [2.4, 2.8]),
        ],
    )
    stats = SweepStats(kind=Kind.SWEEP, k_opt=0.04, sample_rate_hz=50.0)
    np.savez(path, samples=arr, meta=json.dumps(to_dict(meta)),
             stats=json.dumps(to_dict(stats)))


def _write_synthetic_decay(path: Path) -> None:
    t = np.linspace(0.0, 2.5, 250)
    stops = [0.5, 1.0, 1.5, 2.0]
    force = np.zeros_like(t)
    for st in stops:
        m = (t >= st) & (t < st + 0.4)
        force[m] = 80.0 * np.exp(-(t[m] - st) / 0.05)
    arr = np.column_stack([t, np.zeros_like(t), -force, np.zeros_like(t)])
    meta = CaptureMeta(
        kind=Kind.DECAY,
        t0=0.0,
        hotend_target=220.0,
        stops=stops,
        off=0.5,
        window=DEFAULT_WINDOW,
    )
    stats = DecayStats(
        kind=Kind.DECAY, tau=0.05, snr=20.0, spread=0.001,
        slack=0.05, n_used=4, conf=Confidence.HIGH,
        window_used=DEFAULT_WINDOW,
    )
    np.savez(path, samples=arr, meta=json.dumps(to_dict(meta)),
             stats=json.dumps(to_dict(stats)))


def selfcheck() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sweep_p = root / "sweep.npz"
        decay_p = root / "decay.npz"
        _write_synthetic_sweep(sweep_p)
        _write_synthetic_decay(decay_p)
        hs = plot_capture(sweep_p)
        hd = plot_capture(decay_p)
        assert hs.is_file() and hs.stat().st_size > 1000, f"empty sweep html: {hs}"
        assert hd.is_file() and hd.stat().st_size > 1000, f"empty decay html: {hd}"
        sweep_html = hs.read_text()
        assert "kind=sweep" in sweep_html
        assert "full sweep" in sweep_html
        assert "K window around" in sweep_html
        assert "kind=decay" in hd.read_text()
        z = np.load(sweep_p, allow_pickle=False)
        meta = capture_meta_from_dict(json.loads(str(z["meta"])))
        static = sweep_static_html(z["samples"], meta)
        assert "<svg" in static and "K window around" in static
        assert _k_window_idx([0.02, 0.03, 0.04, 0.05, 0.06], 0.04) == [0, 1, 2, 3, 4]
        assert _k_window_idx([0.02, 0.03, 0.04, 0.05, 0.06], 0.02) == [0, 1, 2]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m lcpa.plot <capture.npz>...", file=sys.stderr)
        return 1
    for a in args:
        out = plot_capture(Path(a))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
