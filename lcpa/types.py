# lcpa - shared typed contracts
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any


class Kind(str, Enum):
    DECAY = "decay"
    SWEEP = "sweep"


class Confidence(str, Enum):
    HIGH = "HIGH"
    MED = "MED"
    LOW = "LOW"

    def __str__(self) -> str:
        return str(self.value)


class ActivityState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"


@dataclass
class ActivityStatus:
    state: ActivityState
    method: str | None = None
    started: float | None = None
    expected_s: float | None = None


@dataclass
class CaptureSummary:
    file: str
    kind: Kind | None = None
    time: float = 0.0
    material: str | None = None
    brand: str | None = None
    hotend: str | None = None
    notes: str | None = None
    hotend_target: float | None = None
    vfr: float | None = None
    result: float | None = None
    confidence: Confidence | str | None = None


@dataclass
class SweepPerKRow:
    k: float
    segs_inc: int
    segs_tot: int
    overshoot: float | None = None
    undershoot: float | None = None


@dataclass
class SweepLast:
    k_opt: float | None
    sample_rate_hz: float
    per_k: list[SweepPerKRow]


@dataclass
class DecayLast:
    tau: float
    spread: float
    slack: float
    n_used: int
    conf: Confidence
    snr: float


@dataclass
class LastResult:
    sweep: SweepLast | None = None
    decay: DecayLast | None = None


@dataclass
class CaptureMeta:
    schema_version: int = 1
    lcpa_version: str = ""
    klipper_version: str = ""
    kind: Kind | None = None
    sensor: str = ""
    sps: float = 0.0
    hotend_target: float | None = None
    hotend_temp: float | None = None
    filament_area: float = 0.0
    material: str | None = None
    brand: str | None = None
    hotend: str | None = None
    notes: str | None = None
    # decay
    vfr: float | None = None
    excitation_s: float | None = None
    pulse: float | None = None
    off: float | None = None
    pulses: int | None = None
    pa: float | None = None
    prime: float | None = None
    warmup: float | None = None  # decay: pulse count; sweep: first-leg multiplier
    window: float | None = None
    retract: float | None = None
    stops: list[float] | None = None
    apply: bool | None = None
    snrmin: float | None = None
    t0: float | None = None
    errs: Any = None
    # sweep
    vfr_low: float | None = None
    tslow: float | None = None
    tfast: float | None = None
    cycles: int | None = None
    orig_pa: float | None = None
    ks: list[float] | None = None
    kstep: float | None = None
    wobble: float | None = None
    wobble_axis: str | None = None
    accel: float | None = None
    windows: list[tuple[float, float]] | None = None
    transitions: list[tuple[list[float], list[float]]] | None = None


@dataclass
class DecayStats:
    kind: Kind
    tau: float
    snr: float
    spread: float
    slack: float
    n_used: int
    conf: Confidence
    window_used: float


@dataclass
class SweepStats:
    kind: Kind
    k_opt: float | None
    sample_rate_hz: float


def to_dict(obj: Any, *, omit_none: bool = False) -> Any:
    """Serialize dataclasses / enums for JSON and get_status."""
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {}
        for f in fields(obj):
            val = getattr(obj, f.name)
            if omit_none and val is None:
                continue
            out[f.name] = to_dict(val, omit_none=omit_none)
        return out
    if isinstance(obj, dict):
        return {k: to_dict(v, omit_none=omit_none) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_dict(v, omit_none=omit_none) for v in obj]
    if isinstance(obj, tuple):
        return [to_dict(v, omit_none=omit_none) for v in obj]
    return obj


def _enum_or(val: Any, enum_cls: type[Enum]) -> Any:
    if val is None or isinstance(val, enum_cls):
        return val
    return enum_cls(val)


def capture_meta_from_dict(d: dict[str, Any]) -> CaptureMeta:
    meta = CaptureMeta()
    for f in fields(CaptureMeta):
        if f.name not in d:
            continue
        val = d[f.name]
        if f.name == "kind":
            val = _enum_or(val, Kind)
        setattr(meta, f.name, val)
    return meta


def _self_check() -> None:
    idle = ActivityStatus(state=ActivityState.IDLE)
    assert to_dict(idle)["state"] == "idle"
    running = ActivityStatus(
        state=ActivityState.RUNNING, method="sweep",
        started=1.0, expected_s=2.0)
    assert to_dict(running)["method"] == "sweep"
    meta = CaptureMeta(kind=Kind.DECAY, vfr=18.0, stops=[1.0, 2.0])
    roundtrip = capture_meta_from_dict(to_dict(meta))
    assert roundtrip.kind == Kind.DECAY and roundtrip.stops == [1.0, 2.0]
    last = LastResult(decay=DecayLast(
        tau=0.05, spread=0.001, slack=0.1, n_used=10,
        conf=Confidence.HIGH, snr=12.0))
    assert "sweep" not in to_dict(last, omit_none=True)
    assert to_dict(last, omit_none=True)["decay"]["conf"] == "HIGH"
    assert f"{Confidence.HIGH}" == "HIGH"


_self_check()
