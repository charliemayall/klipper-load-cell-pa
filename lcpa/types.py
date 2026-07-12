# lcpa - shared typed contracts
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

from typing import Literal, TypedDict

Kind = Literal["decay", "sweep"]
Confidence = Literal["HIGH", "MED", "LOW"]


class ActivityIdle(TypedDict):
    state: Literal["idle"]


class ActivityRunning(TypedDict):
    state: Literal["running"]
    method: str
    started: float
    expected_s: float


ActivityStatus = ActivityIdle | ActivityRunning


class CaptureSummary(TypedDict):
    file: str
    kind: Kind | None
    time: float
    material: str | None
    brand: str | None
    hotend: str | None
    notes: str | None
    hotend_target: float | None
    vfr: float | None
    result: float | None
    confidence: str | None


class ProfileEntry(TypedDict):
    pa: float
    material: str
    brand: str | None
    temp: int
    updated: str
    source: str


class SweepPerKRow(TypedDict):
    k: float
    segs_inc: int
    segs_tot: int
    overshoot: float | None
    undershoot: float | None


class SweepLast(TypedDict):
    k_opt: float | None
    sample_rate_hz: float
    per_k: list[SweepPerKRow]


class DecayLast(TypedDict):
    tau: float
    spread: float
    slack: float
    n_used: int
    conf: Confidence
    snr: float


class LastResult(TypedDict, total=False):
    sweep: SweepLast
    decay: DecayLast


class CaptureMeta(TypedDict, total=False):
    schema_version: int
    lcpa_version: str
    klipper_version: str
    kind: Kind
    sensor: str
    sps: float
    hotend_target: float | None
    hotend_temp: float | None
    filament_area: float
    material: str | None
    brand: str | None
    hotend: str | None
    notes: str | None
    # decay
    vfr: float
    excitation_s: float
    pulse: float
    off: float
    pulses: int
    pa: float
    prime: float
    warmup: float  # decay: pulse count; sweep: first-leg multiplier
    window: float
    retract: float
    stops: list[float]
    apply: bool
    snrmin: float
    t0: float
    errs: object
    # sweep
    vfr_low: float
    tslow: float
    tfast: float
    cycles: int
    orig_pa: float
    ks: list[float]
    kstep: float
    wobble: float
    wobble_axis: str
    accel: float
    windows: list[tuple[float, float]]
    transitions: list[tuple[list[float], list[float]]]


class DecayStats(TypedDict):
    kind: Literal["decay"]
    tau: float
    snr: float
    spread: float
    slack: float
    n_used: int
    conf: Confidence
    window_used: float


class SweepStats(TypedDict):
    kind: Literal["sweep"]
    k_opt: float | None
    sample_rate_hz: float
