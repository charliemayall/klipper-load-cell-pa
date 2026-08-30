# Mac-only capture plotter. Not part of the Klipper extra.
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from lcpa.decay import DEFAULT_WINDOW, fit_tau, fold_decay
from lcpa.sweep import analyse
from lcpa.types import Kind, capture_meta_from_dict


def _force(arr: np.ndarray) -> np.ndarray:
    return -(arr[:, 2] - arr[:, 3])


def _t_rel(arr: np.ndarray, t0: float | None) -> np.ndarray:
    return arr[:, 0] - (float(t0) if t0 is not None else float(arr[0, 0]))


def _cmd_square(t: np.ndarray, rising: list, falling: list) -> np.ndarray:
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


def _plot_sweep(fig, arr, meta, res) -> None:
    import matplotlib.pyplot as plt

    t = _t_rel(arr, meta.t0)
    y = _force(arr)
    ks = list(meta.ks or [])
    windows = list(meta.windows or [])
    trans = list(meta.transitions or [])
    gs = fig.add_gridspec(3, max(len(_gallery_idx(ks, res.k_opt)), 1),
                          height_ratios=[1.3, 1.1, 0.9], hspace=0.42, wspace=0.25)
    ax_full = fig.add_subplot(gs[0, :])
    cmap = plt.cm.viridis
    marked = False
    for i, ((t0, t1), k) in enumerate(zip(windows, ks)):
        c = cmap(i / max(len(ks) - 1, 1))
        ax_full.axvspan(t0, t1, color=c, alpha=0.12, lw=0)
        if res.k_opt is not None and abs(k - res.k_opt) == min(
            abs(kk - res.k_opt) for kk in ks
        ):
            ax_full.axvspan(t0, t1, facecolor="none", edgecolor="crimson",
                            lw=1.4, label="k_opt window" if not marked else None)
            marked = True
    ax_full.plot(t, y, color="0.15", lw=0.6)
    ax_full.set_ylabel("force (counts)")
    ax_full.set_title("kind=sweep  T=%s  k_opt=%s" % (
        meta.hotend_target,
        "%.4f" % res.k_opt if res.k_opt is not None else "n/a"))
    if marked:
        ax_full.legend(loc="upper right", fontsize=8)

    gidx = _gallery_idx(ks, res.k_opt)
    axes = [fig.add_subplot(gs[1, j]) for j in range(len(gidx))]
    ymin, ymax = None, None
    for ax, i in zip(axes, gidx):
        t0, t1 = windows[i]
        m = (t >= t0) & (t <= t1)
        if not m.any():
            continue
        yy = y[m]
        ymin = float(yy.min()) if ymin is None else min(ymin, float(yy.min()))
        ymax = float(yy.max()) if ymax is None else max(ymax, float(yy.max()))
    for j, (ax, i) in enumerate(zip(axes, gidx)):
        t0, t1 = windows[i]
        m = (t >= t0) & (t <= t1)
        tt, yy = t[m] - t0, y[m]
        rising, falling = trans[i]
        cmd = _cmd_square(t[m], rising, falling)
        lo, hi = (float(yy.min()), float(yy.max())) if len(yy) else (0.0, 1.0)
        if hi == lo:
            hi = lo + 1.0
        ax.plot(tt, yy, color="0.1", lw=0.8)
        ax.plot(tt, lo + cmd * (hi - lo), color="0.4", ls="--", lw=0.9)
        ax.set_title("K=%.4f" % ks[i], fontsize=10)
        ax.set_xlabel("s in window")
        if j == 0:
            ax.set_ylabel("force")
        if ymin is not None and ymax is not None:
            pad = 0.05 * (ymax - ymin or 1.0)
            ax.set_ylim(ymin - pad, ymax + pad)

    ax_bd = fig.add_subplot(gs[2, :])
    kv = [bd.k for bd in res.bd_per_k]
    over = [bd.medians.get("overshoot", np.nan) for bd in res.bd_per_k]
    under = [bd.medians.get("undershoot", np.nan) for bd in res.bd_per_k]
    ax_bd.plot(kv, over, "o-", label="overshoot")
    ax_bd.plot(kv, under, "s-", label="undershoot")
    if res.k_opt is not None:
        ax_bd.axvline(res.k_opt, color="crimson", ls="--", label="k_opt")
    ax_bd.set_xlabel("K")
    ax_bd.set_ylabel("counts")
    ax_bd.legend(fontsize=8)
    if res.notes:
        ax_bd.set_title("; ".join(res.notes), fontsize=9)


def _plot_decay(fig, arr, meta, stats) -> None:
    t = arr[:, 0]
    y = _force(arr)
    t0 = float(meta.t0) if meta.t0 is not None else float(t[0])
    stops = [float(s) for s in (meta.stops or [])]
    gs = fig.add_gridspec(2, 1, hspace=0.35)
    ax = fig.add_subplot(gs[0])
    ax.plot(t - t0, y, color="0.15", lw=0.6)
    for st in stops:
        ax.axvline(st - t0, color="crimson", lw=0.6, alpha=0.6)
    ax.set_ylabel("force (counts)")
    ax.set_title("kind=decay  T=%s  tau=%s" % (
        meta.hotend_target, stats.get("tau", "?")))

    ax2 = fig.add_subplot(gs[1])
    off = float(meta.off or 0.5)
    window = float(meta.window or DEFAULT_WINDOW)
    te, fe = fold_decay(stops, t, y, off)
    ax2.plot(te, fe, color="0.15", lw=1.0, label="folded")
    fit = fit_tau(te, fe, window)
    if fit is not None:
        tau, amp, c, _rms = fit
        tf = np.linspace(0.0, window, 80)
        ax2.plot(tf, amp * np.exp(-tf / tau) + c, color="crimson",
                 lw=1.2, label="fit tau=%.4f" % tau)
        ax2.axvline(window, color="0.6", ls=":", lw=0.8)
    ax2.set_xlabel("s after stop")
    ax2.set_ylabel("folded force")
    ax2.legend(fontsize=8)


def plot_one(path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(path, allow_pickle=False)
    meta = capture_meta_from_dict(json.loads(str(z["meta"])))
    stats = json.loads(str(z["stats"]))
    arr = z["samples"]
    kind = meta.kind.value if meta.kind else "?"
    out = path.with_suffix(".png")
    if kind == Kind.SWEEP.value:
        fig = plt.figure(figsize=(12, 9))
        _plot_sweep(fig, arr, meta, analyse(arr, meta))
    elif kind == Kind.DECAY.value:
        fig = plt.figure(figsize=(10, 7))
        _plot_decay(fig, arr, meta, stats)
    else:
        raise SystemExit("unknown kind %r in %s" % (kind, path))
    fig.suptitle(path.name, fontsize=11, y=0.99)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:
        root = Path(__file__).resolve().parents[2] / "captures" / "printer"
        paths = sorted(root.glob("capture_*.npz"))
    if not paths:
        print("usage: plot_capture.py <capture.npz>...", file=sys.stderr)
        return 1
    for p in paths:
        out = plot_one(p)
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
