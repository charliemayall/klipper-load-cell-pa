# lcpa - load-cell pressure-advance calibration for Klipper
#
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations
from pathlib import Path

import logging
import math
import os
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from . import capture as capture_mod
from . import decay as decay_mod
from . import profiles as profiles_mod
from . import sweep as sweep_mod
from .types import (
    ActivityState,
    ActivityStatus,
    CaptureMeta,
    CaptureSummary,
    Kind,
    LastResult,
    ProfileEntry,
    to_dict,
)

if TYPE_CHECKING:
    from klippy.configfile import ConfigWrapper
    from klippy.gcode import GCodeCommand, GCodeDispatch
    from klippy.klippy import Printer
    from klippy.reactor import Reactor

__version__ = "0.1.0"
SCHEMA_VERSION = 1
CONFIG_DIR = Path.home() / "printer_data" / "config" / "lcpa"

_DEFAULT_FILAMENT_AREA = math.pi * (1.75 / 2) ** 2

_T = TypeVar("_T")


class LCPA:
    def __init__(self, config: ConfigWrapper) -> None:
        self.printer: Printer = config.get_printer()
        self.reactor: Reactor = self.printer.get_reactor()
        self.gcode: GCodeDispatch = self.printer.lookup_object("gcode")
        self.name = config.get_name()
        # NB: defaults must be JSON types (str, not Path). Kalico copies them
        # into configfile.settings; json.dumps(default=return-same-object)
        # then reports Path as "Circular reference detected" and shuts down.
        self.profile_path = os.path.expanduser(
            config.get("profile_path", str(CONFIG_DIR / "profiles.json"))
        )
        self.capture_dir = os.path.expanduser(
            config.get("capture_dir", str(CONFIG_DIR / "captures"))
        )
        self.save_captures = config.getboolean("save_captures", True)
        self.hotend_default = config.get("hotend", None)

        self._load_cell: Any | None = None
        self._profiles: dict[str, ProfileEntry] = profiles_mod.load_profiles(
            self.profile_path
        )
        self._last = LastResult()
        self._activity = ActivityStatus(state=ActivityState.IDLE)
        self._captures_index: list[CaptureSummary] = []
        self._status_cached: dict[str, Any] = {}
        self._status_dirty = True

        self.printer.register_event_handler("klippy:ready", self._handle_ready)
        self.printer.register_event_handler("load_cell:tare", self._on_lc_event)
        self.printer.register_event_handler("load_cell:calibrate", self._on_lc_event)

        capture_mod.register_commands(self)
        decay_mod.register_commands(self)
        sweep_mod.register_commands(self)
        profiles_mod.register_commands(self)

    # -- command thin wrappers (gcode binds methods on self) -----------------
    cmd_LCPA_SWEEP_help = (
        "Calibrate pressure advance by sweeping K with an in-air asymmetric "
        "slow/fast extrusion square wave (recommended). SEARCH=knee bisects "
        "the undershoot onset instead of walking the full K grid."
    )
    cmd_LCPA_DECAY_help = (
        "Calibrate pressure advance from post-stop melt-force decay " "(experimental)."
    )
    cmd_LCPA_SET_help = "Store a pressure-advance profile"
    cmd_LCPA_APPLY_help = "Apply a stored pressure-advance profile"
    cmd_LCPA_FORGET_help = "Delete a stored profile"
    cmd_LCPA_LIST_help = "List stored pressure-advance profiles"
    cmd_LCPA_DELETE_help = "Delete a saved capture file"

    def cmd_LCPA_SWEEP(self, gcmd: GCodeCommand) -> None:
        sweep_mod.cmd_sweep(self, gcmd)

    def cmd_LCPA_DECAY(self, gcmd: GCodeCommand) -> None:
        decay_mod.cmd_decay(self, gcmd)

    def cmd_LCPA_SET(self, gcmd: GCodeCommand) -> None:
        profiles_mod.cmd_set(self, gcmd)

    def cmd_LCPA_APPLY(self, gcmd: GCodeCommand) -> None:
        profiles_mod.cmd_apply(self, gcmd)

    def cmd_LCPA_FORGET(self, gcmd: GCodeCommand) -> None:
        profiles_mod.cmd_forget(self, gcmd)

    def cmd_LCPA_LIST(self, gcmd: GCodeCommand) -> None:
        profiles_mod.cmd_list(self, gcmd)

    def cmd_LCPA_DELETE(self, gcmd: GCodeCommand) -> None:
        capture_mod.cmd_delete(self, gcmd)

    # -- load cell -----------------------------------------------------------
    def _handle_ready(self) -> None:
        self.reactor.register_callback(self._refresh_captures_index)
        if self._load_cell is not None:
            return
        probe = self.printer.lookup_object("probe", None)
        if probe is not None and hasattr(probe, "_load_cell"):
            self._load_cell = probe._load_cell
        else:
            lc = self.printer.lookup_object("load_cell", None)
            if lc is not None:
                self._load_cell = lc

    def _on_lc_event(self, load_cell: Any) -> None:
        self._load_cell = load_cell

    def _refresh_captures_index(self, eventtime: float | None = None) -> None:
        self._captures_index = capture_mod.refresh_index(self.capture_dir)
        self._invalidate_status()

    def get_load_cell(self, gcmd: GCodeCommand) -> Any:
        if self._load_cell is None:
            self._handle_ready()
        if self._load_cell is None:
            raise gcmd.error(
                "lcpa: no load cell found; requires [load_cell] or " "[load_cell_probe]"
            )
        return self._load_cell

    @staticmethod
    def release_collector(collector: Any | None) -> None:
        if collector is None:
            return
        try:
            collector.is_started = False
        except Exception:
            logging.exception("lcpa: collector release failed")

    # -- toolhead / PA -------------------------------------------------------
    def check_extrude_temp(self, gcmd: GCodeCommand) -> None:
        extruder = self.printer.lookup_object("toolhead").get_extruder()
        status = extruder.get_status(self.reactor.monotonic())
        if not status.get("can_extrude", False):
            raise gcmd.error(
                "lcpa: extruder too cold to extrude (%.1fC)"
                % (status.get("temperature", 0.0),)
            )

    def get_pa(self) -> float:
        extruder = self.printer.lookup_object("toolhead").get_extruder()
        return float(
            extruder.get_status(self.reactor.monotonic()).get("pressure_advance", 0.0)
        )

    def set_pa(self, value: float) -> None:
        self.gcode.run_script_from_command("SET_PRESSURE_ADVANCE ADVANCE=%.6f" % value)

    def save_gcode_state(self, name: str = "lcpa") -> None:
        self.gcode.run_script_from_command("SAVE_GCODE_STATE NAME=%s" % name)

    def restore_gcode_state(self, name: str = "lcpa", move: bool = False) -> None:
        self.gcode.run_script_from_command(
            "RESTORE_GCODE_STATE NAME=%s%s" % (name, " MOVE=1" if move else "")
        )

    def set_busy(self, method: str, expected_s: float) -> None:
        self._activity = ActivityStatus(
            state=ActivityState.RUNNING,
            method=method,
            started=float(self.reactor.monotonic()),
            expected_s=float(expected_s),
        )

    def clear_busy(self) -> None:
        self._activity = ActivityStatus(state=ActivityState.IDLE)

    @staticmethod
    def pa_command(value: float) -> str:
        return "SET_PRESSURE_ADVANCE ADVANCE=%.4f" % value

    def report_applied_pa(
        self,
        lines: list[str],
        value: float,
        apply: bool,
    ) -> None:
        if apply:
            self.set_pa(value)
            lines.append("  applied live: pressure advance = %.4f" % value)
        lines.append(
            "  to make it permanent, paste into your slicer's " "filament start g-code:"
        )
        lines.append("      %s" % self.pa_command(value))

    # -- filament / meta -----------------------------------------------------
    def filament_area(self) -> float:
        try:
            area = getattr(
                self.printer.lookup_object("toolhead").get_extruder(),
                "filament_area",
                None,
            )
            if area:
                return float(area)
        except Exception:
            pass
        return _DEFAULT_FILAMENT_AREA

    def vol_to_lin(self, mm3_s: float) -> float:
        return float(mm3_s) / self.filament_area()

    def lin_to_vol(self, mm_s: float) -> float:
        return float(mm_s) * self.filament_area()

    def _software_version(self) -> str:
        try:
            return str(self.printer.get_start_args().get("software_version", "?"))
        except Exception:
            return "?"

    def _sensor_type(self, lc: Any) -> str:
        sensor = getattr(lc, "sensor", None)
        return type(sensor).__name__ if sensor is not None else "?"

    def _hotend_status(self) -> tuple[float | None, float | None]:
        try:
            est = (
                self.printer.lookup_object("toolhead")
                .get_extruder()
                .get_status(self.reactor.monotonic())
            )
            return est.get("target"), est.get("temperature")
        except Exception:
            return None, None

    def base_meta(self, lc: Any, kind: Kind) -> CaptureMeta:
        target, temp = self._hotend_status()
        return CaptureMeta(
            schema_version=SCHEMA_VERSION,
            lcpa_version=__version__,
            klipper_version=self._software_version(),
            kind=kind,
            sensor=self._sensor_type(lc),
            sps=float(lc.sensor.get_samples_per_second()),
            hotend_target=target,
            hotend_temp=temp,
            filament_area=self.filament_area(),
            hotend=self.hotend_default,
        )

    # -- off-reactor ---------------------------------------------------------
    def run_off_reactor(
        self,
        fn: Callable[..., _T],
        *args: Any,
    ) -> _T:
        # Heavy compute/IO must not block the reactor (heater PWM / "Timer too close").
        comp = self.reactor.completion()

        def worker() -> None:
            try:
                res: tuple[BaseException | None, _T | None] = (None, fn(*args))
            except BaseException as e:
                res = (e, None)
            self.reactor.async_complete(comp, res)

        threading.Thread(target=worker, name="lcpa-offload", daemon=True).start()
        err, out = comp.wait()
        if err is not None:
            raise err
        return out  # type: ignore[return-value]

    def register_capture(
        self,
        saved: tuple[str, CaptureSummary] | None,
    ) -> str | None:
        if not saved:
            return None
        path, summary = saved
        self._captures_index.insert(0, summary)
        del self._captures_index[capture_mod.CAPTURES_INDEX_MAX :]
        self._invalidate_status()
        return path

    def _invalidate_status(self) -> None:
        self._status_dirty = True

    def get_status(self, eventtime: float) -> dict[str, Any]:
        if self._status_dirty:
            self._status_cached = {
                "profiles": {k: to_dict(v) for k, v in self._profiles.items()},
                "captures": [to_dict(c) for c in self._captures_index],
                "last": to_dict(self._last, omit_none=True),
            }
            self._status_dirty = False
        return dict(
            self._status_cached,
            version=__version__,
            has_load_cell=self._load_cell is not None,
            load_cell_name=getattr(self._load_cell, "name", None),
            filament_area=self.filament_area(),
            activity={**to_dict(self._activity), "now": float(eventtime)},
        )


def load_config(config: ConfigWrapper) -> LCPA:
    return LCPA(config)
