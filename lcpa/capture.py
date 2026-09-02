# lcpa - capture persistence (save / index / delete)
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

import glob
import json
import logging
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .types import (
    CaptureMeta,
    CaptureSummary,
    DecayStats,
    Kind,
    SweepStats,
    capture_meta_from_dict,
    to_dict,
)

if TYPE_CHECKING:
    from klippy.gcode import GCodeCommand

    from . import LCPA

CAPTURES_INDEX_MAX = 50


def capture_time(path: str) -> float:
    try:
        return time.mktime(time.strptime(
            os.path.basename(path), "capture_%Y%m%d-%H%M%S.npz"))
    except Exception:
        return os.path.getmtime(path)


def capture_summary(
    path: str, meta: CaptureMeta, stats: dict[str, Any],
) -> CaptureSummary:
    kind = meta.kind
    result: float | None
    if kind == Kind.DECAY:
        raw = stats.get("tau")
    elif kind == Kind.SWEEP:
        raw = stats.get("k_opt")
    else:
        raw = None
    if raw is not None and raw == raw:
        result = float(raw)
    else:
        result = None
    vfr = meta.vfr
    return CaptureSummary(
        file=os.path.basename(path),
        kind=kind,
        time=capture_time(path),
        hotend=meta.hotend,
        hotend_target=meta.hotend_target,
        vfr=float(vfr) if vfr is not None else None,
        result=result,
        confidence=stats.get("conf"),
    )


def next_capture_path(capture_dir: str, stamp: str) -> str:
    """capture_<stamp>.npz, then _1, _2, ... if that second already exists."""
    path = os.path.join(capture_dir, f"capture_{stamp}.npz")
    n = 0
    while os.path.exists(path):
        n += 1
        path = os.path.join(capture_dir, f"capture_{stamp}_{n}.npz")
    return path


def write_capture(
    capture_dir: str,
    arr: NDArray[np.floating],
    meta: CaptureMeta,
    stats: DecayStats | SweepStats | dict[str, Any],
) -> tuple[str, CaptureSummary] | None:
    try:
        os.makedirs(capture_dir, exist_ok=True)
        path = next_capture_path(capture_dir, time.strftime("%Y%m%d-%H%M%S"))
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, samples=arr, meta=json.dumps(to_dict(meta)),
                     stats=json.dumps(to_dict(stats)))
        os.replace(tmp, path)
        return path, capture_summary(path, meta, to_dict(stats))
    except Exception:
        logging.exception("lcpa: failed to save capture")
        return None


def find_capture(capture_dir: str, capture: str | None) -> str:
    if not capture or capture == "latest":
        files = sorted(glob.glob(os.path.join(capture_dir, "capture_*.npz")))
        if not files:
            raise ValueError(f"lcpa: no saved captures in {capture_dir}")
        return files[-1]
    for cand in (capture, os.path.join(capture_dir, capture),
                 os.path.join(capture_dir, capture + ".npz")):
        if os.path.exists(cand):
            return cand
    raise ValueError(f"lcpa: capture not found: {capture}")


def refresh_index(capture_dir: str) -> list[CaptureSummary]:
    files = sorted(
        glob.glob(os.path.join(capture_dir, "capture_*.npz")),
        reverse=True)[:CAPTURES_INDEX_MAX]
    index: list[CaptureSummary] = []
    for path in files:
        try:
            data = np.load(path, allow_pickle=False)
            meta = capture_meta_from_dict(json.loads(str(data["meta"])))
            stats = (json.loads(str(data["stats"]))
                     if "stats" in data.files else {})
            index.append(capture_summary(path, meta, stats))
        except Exception:
            logging.exception("lcpa: skipping unreadable capture %s", path)
    return index


def register_commands(pa: LCPA) -> None:
    pa.gcode.register_command(
        "LCPA_DELETE", pa.cmd_LCPA_DELETE, desc=pa.cmd_LCPA_DELETE_help)


def cmd_delete(pa: LCPA, gcmd: GCodeCommand) -> None:
    capture = gcmd.get("CAPTURE")
    try:
        path = find_capture(pa.capture_dir, capture)
    except ValueError as e:
        raise gcmd.error(str(e)) from e
    os.remove(path)
    base = os.path.basename(path)
    pa._captures_index = [e for e in pa._captures_index if e.file != base]
    pa._invalidate_status()
    gcmd.respond_info(f"lcpa: deleted {base}", True)
