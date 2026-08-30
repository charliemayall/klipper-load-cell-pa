# lcpa - shared typed contracts
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any, List, Optional, Tuple, Union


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
    method: Optional[str] = None
    started: Optional[float] = None
    expected_s: Optional[float] = None


@dataclass
class CaptureSummary:
    file: str
    kind: Optional[Kind] = None
    time: float = 0.0
    material: Optional[str] = None
    brand: Optional[str] = None
    hotend: Optional[str] = None
    notes: Optional[str] = None
    hotend_target: Optional[float] = None
    vfr: Optional[float] = None
    result: Optional[float] = None
    confidence: Optional[Union[Confidence, str]] = None


@dataclass
class ProfileEntry:
    pa: float
    material: str
    brand: Optional[str] = None
    temp: int = 0
    updated: str = ""
    source: str = ""


@dataclass
class SweepPerKRow:
    k: float
    segs_inc: int
    segs_tot: int
    overshoot: Optional[float] = None
    undershoot: Optional[float] = None


@dataclass
class SweepLast:
    k_opt: Optional[float]
    sample_rate_hz: float
    per_k: List[SweepPerKRow]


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
    sweep: Optional[SweepLast] = None
    decay: Optional[DecayLast] = None


@dataclass
class CaptureMeta:
    schema_version: int = 1
    lcpa_version: str = ""
    klipper_version: str = ""
    kind: Optional[Kind] = None
    sensor: str = ""
    sps: float = 0.0
    hotend_target: Optional[float] = None
    hotend_temp: Optional[float] = None
    filament_area: float = 0.0
    material: Optional[str] = None
    brand: Optional[str] = None
    hotend: Optional[str] = None
    notes: Optional[str] = None
    # decay
    vfr: Optional[float] = None
    excitation_s: Optional[float] = None
    pulse: Optional[float] = None
    off: Optional[float] = None
    pulses: Optional[int] = None
    pa: Optional[float] = None
    prime: Optional[float] = None
    warmup: Optional[float] = None  # decay: pulse count; sweep: first-leg multiplier
    window: Optional[float] = None
    retract: Optional[float] = None
    stops: Optional[List[float]] = None
    apply: Optional[bool] = None
    snrmin: Optional[float] = None
    t0: Optional[float] = None
    errs: Any = None
    # sweep
    vfr_low: Optional[float] = None
    tslow: Optional[float] = None
    tfast: Optional[float] = None
    cycles: Optional[int] = None
    orig_pa: Optional[float] = None
    ks: Optional[List[float]] = None
    kstep: Optional[float] = None
    wobble: Optional[float] = None
    wobble_axis: Optional[str] = None
    accel: Optional[float] = None
    windows: Optional[List[Tuple[float, float]]] = None
    transitions: Optional[List[Tuple[List[float], List[float]]]] = None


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
    k_opt: Optional[float]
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


def profile_entry_from_dict(d: dict[str, Any]) -> ProfileEntry:
    return ProfileEntry(
        pa=float(d["pa"]),
        material=str(d["material"]),
        brand=d.get("brand"),
        temp=int(d.get("temp", 0)),
        updated=str(d.get("updated", "")),
        source=str(d.get("source", "")),
    )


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
    assert "%s" % Confidence.HIGH == "HIGH"


_self_check()
