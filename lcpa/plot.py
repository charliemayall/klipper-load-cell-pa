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


def _import_plotly() -> tuple[Any, Any, Any]:
    try:
        import plotly.graph_objects as go  # type: ignore[unresolved-import]
        from plotly.colors import sample_colorscale  # type: ignore[unresolved-import]
        from plotly.subplots import make_subplots  # type: ignore[unresolved-import]
    except ImportError as e:
        raise ImportError(_PLOTLY_HINT) from e
    return go, make_subplots, sample_colorscale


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


def _gallery_idx(ks: list[float], k_opt: float | None) -> list[int]:
    n = len(ks)
    if n == 0:
        return []
    mid = (
        int(np.argmin([abs(k - k_opt) for k in ks]))
        if k_opt is not None
        else n // 2
    )
    out: list[int] = []
    for i in (0, mid, n - 1):
        if i not in out:
            out.append(i)
    return out


def _span_row(n: int) -> list[Any]:
    if n == 1:
        return [{}]
    return [{"colspan": n}] + [None] * (n - 1)


def plot_sweep(arr: NDArray[np.floating], meta: CaptureMeta) -> Any:
    go, make_subplots, sample_colorscale = _import_plotly()
    res = analyse(arr, meta)
    t = _t_rel(arr, meta.t0)
    y = _force(arr)
    ks = list(meta.ks or [])
    windows = list(meta.windows or [])
    trans = list(meta.transitions or [])
    gidx = _gallery_idx(ks, res.k_opt)
    n_gal = max(len(gidx), 1)
    kstr = f"{res.k_opt:.4f}" if res.k_opt is not None else "n/a"
    gal_titles = [f"K={ks[i]:.4f}" for i in gidx] or [""]
    fig = make_subplots(
        rows=3,
        cols=n_gal,
        specs=[_span_row(n_gal), [{} for _ in range(n_gal)], _span_row(n_gal)],
        subplot_titles=[""] + gal_titles + [""],
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )
    n_k = max(len(ks) - 1, 1)
    colors = sample_colorscale("Viridis", [i / n_k for i in range(len(ks))])
    k_opt = res.k_opt
    nearest = (
        min(abs(kk - k_opt) for kk in ks)
        if k_opt is not None and ks
        else None
    )
    marked = False
    for i, ((t0, t1), k) in enumerate(zip(windows, ks)):
        fig.add_vrect(
            x0=t0,
            x1=t1,
            fillcolor=colors[i],
            opacity=0.12,
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
        if nearest is not None and k_opt is not None and abs(k - k_opt) == nearest:
            fig.add_vrect(
                x0=t0,
                x1=t1,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color="crimson", width=1.4),
                row=1,
                col=1,
            )
            marked = True
    fig.add_trace(
        go.Scatter(
            x=t, y=y, mode="lines",
            line=dict(color="#262626", width=1),
            name="force",
            showlegend=False,
        ),
        row=1, col=1,
    )
    if marked:
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(symbol="square-open", color="crimson", size=10),
                name="k_opt window",
            ),
            row=1, col=1,
        )
    fig.update_yaxes(title_text="force (counts)", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=1)

    ymin: float | None = None
    ymax: float | None = None
    slices: list[tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]] = []
    for i in gidx:
        t0, t1 = windows[i]
        m = (t >= t0) & (t <= t1)
        if not m.any():
            slices.append((t[m], y[m], np.array([], dtype=float)))
            continue
        yy = y[m]
        ylo, yhi = float(np.min(yy)), float(np.max(yy))
        ymin = ylo if ymin is None else min(ymin, ylo)
        ymax = yhi if ymax is None else max(ymax, yhi)
        rising, falling = trans[i] if i < len(trans) else ([], [])
        cmd = _cmd_square(t[m], rising, falling)
        slices.append((t[m] - t0, yy, cmd))
    pad = 0.05 * ((ymax - ymin) if ymin is not None and ymax is not None else 1.0)
    yrange = (
        [ymin - pad, ymax + pad]
        if ymin is not None and ymax is not None
        else None
    )
    for j, (tt, yy, cmd) in enumerate(slices):
        col = j + 1
        lo, hi = (float(np.min(yy)), float(np.max(yy))) if len(yy) else (0.0, 1.0)
        if hi == lo:
            hi = lo + 1.0
        fig.add_trace(
            go.Scatter(
                x=tt, y=yy, mode="lines",
                line=dict(color="#1a1a1a", width=1),
                name="force",
                showlegend=False,
            ),
            row=2, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=tt, y=lo + cmd * (hi - lo), mode="lines",
                line=dict(color="#666666", width=1, dash="dash"),
                name="command",
                showlegend=(j == 0),
            ),
            row=2, col=col,
        )
        fig.update_xaxes(title_text="s in window", row=2, col=col)
        fig.update_yaxes(title_text="force" if j == 0 else None, row=2, col=col)
        if yrange is not None:
            fig.update_yaxes(range=yrange, row=2, col=col)

    kv = [bd.k for bd in res.bd_per_k]
    over = [bd.medians.get("overshoot", np.nan) for bd in res.bd_per_k]
    under = [bd.medians.get("undershoot", np.nan) for bd in res.bd_per_k]
    fig.add_trace(
        go.Scatter(x=kv, y=over, mode="lines+markers", name="overshoot"),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=kv, y=under, mode="lines+markers", name="undershoot",
            marker=dict(symbol="square"),
        ),
        row=3, col=1,
    )
    if res.k_opt is not None:
        fig.add_vline(
            x=res.k_opt,
            line=dict(color="crimson", dash="dash"),
            row=3, col=1,
        )
    fig.update_xaxes(title_text="K", row=3, col=1)
    fig.update_yaxes(title_text="counts", row=3, col=1)
    title = f"kind=sweep  T={meta.hotend_target}  k_opt={kstr}"
    if res.notes:
        title = f"{title}<br><sup>{'; '.join(res.notes)}</sup>"
    fig.update_layout(title=title, height=900, width=1100, template="plotly_white")
    return fig


def plot_decay(
    arr: NDArray[np.floating],
    meta: CaptureMeta,
    stats: dict[str, Any],
) -> Any:
    go, make_subplots, _scale = _import_plotly()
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
    _import_plotly()
    z = np.load(path, allow_pickle=False)
    meta = capture_meta_from_dict(json.loads(str(z["meta"])))
    stats = json.loads(str(z["stats"]))
    arr = z["samples"]
    kind = meta.kind.value if meta.kind else "?"
    if kind == Kind.SWEEP.value:
        fig = plot_sweep(arr, meta)
    elif kind == Kind.DECAY.value:
        fig = plot_decay(arr, meta, stats)
    else:
        raise ValueError(f"unknown kind {kind!r} in {path}")
    out = path.with_suffix(".html")
    fig.write_html(str(out), include_plotlyjs=True)
    return out


def try_write_plot(npz_path: str) -> str | None:
    """Write HTML next to npz. None if plotly is missing or the plot fails."""
    try:
        return str(plot_capture(Path(npz_path)))
    except ImportError:
        logging.debug("lcpa: plotly not installed, skip HTML")
        return None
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
        assert "kind=sweep" in hs.read_text()
        assert "kind=decay" in hd.read_text()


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
