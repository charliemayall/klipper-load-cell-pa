# lcpa - per-(material, temperature) PA profile store
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING

from .types import ProfileEntry, profile_entry_from_dict, to_dict

if TYPE_CHECKING:
    from klippy.gcode import GCodeCommand

    from . import LCPA


def profile_key(material: str, temp: float, brand: str | None = None) -> str:
    name = str(material).strip().upper()
    if brand and str(brand).strip():
        name = "%s %s" % (name, str(brand).strip().upper())
    return "%s@%d" % (name, int(round(float(temp))))


def load_profiles(path: str) -> dict[str, ProfileEntry]:
    try:
        with open(path) as f:
            raw = json.load(f)
        return {str(k): profile_entry_from_dict(v) for k, v in raw.items()}
    except (OSError, ValueError):
        return {}


def save_profiles(path: str, profiles: dict[str, ProfileEntry]) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({k: to_dict(v) for k, v in profiles.items()},
                  f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def register_commands(pa: LCPA) -> None:
    g = pa.gcode
    g.register_command("LCPA_LIST", pa.cmd_LCPA_LIST, desc=pa.cmd_LCPA_LIST_help)
    g.register_command("LCPA_APPLY", pa.cmd_LCPA_APPLY,
                       desc=pa.cmd_LCPA_APPLY_help)
    g.register_command("LCPA_SET", pa.cmd_LCPA_SET, desc=pa.cmd_LCPA_SET_help)
    g.register_command("LCPA_FORGET", pa.cmd_LCPA_FORGET,
                       desc=pa.cmd_LCPA_FORGET_help)


def cmd_set(pa: LCPA, gcmd: GCodeCommand) -> None:
    material = gcmd.get("MATERIAL")
    brand = gcmd.get("BRAND", None)
    temp = gcmd.get_float("TEMP")
    pa_val = gcmd.get_float("PA", minval=0.0)
    key = profile_key(material, temp, brand)
    entry = ProfileEntry(
        pa=pa_val,
        material=material.upper(),
        brand=brand.strip() if brand else None,
        temp=int(round(temp)),
        updated=time.strftime("%Y-%m-%d %H:%M:%S"),
        source="manual",
    )
    pa._profiles[key] = entry
    save_profiles(pa.profile_path, pa._profiles)
    pa._invalidate_status()
    gcmd.respond_info("lcpa: stored %s -> PA %.4f" % (key, pa_val), True)


def cmd_apply(pa: LCPA, gcmd: GCodeCommand) -> None:
    material = gcmd.get("MATERIAL")
    brand = gcmd.get("BRAND", None)
    temp = gcmd.get_float("TEMP")
    key = profile_key(material, temp, brand)
    prof = pa._profiles.get(key)
    if prof is None:
        else_macro = gcmd.get("ELSE", None)
        if else_macro:
            fwd = "%s MATERIAL=%s TEMP=%s" % (else_macro, material, gcmd.get("TEMP"))
            if brand:
                fwd += " BRAND=%s" % brand
            gcmd.respond_info(
                "lcpa: no profile for %s -- running ELSE macro %s"
                % (key, else_macro), True)
            pa.gcode.run_script_from_command(fwd)
            return
        raise gcmd.error(
            "lcpa: no profile for %s (have: %s)"
            % (key, ", ".join(sorted(pa._profiles)) or "none"))
    pa_val = prof.pa
    pa.gcode.run_script_from_command(
        "SET_PRESSURE_ADVANCE ADVANCE=%.4f" % pa_val)
    gcmd.respond_info("lcpa: applied %s -> PA %.4f" % (key, pa_val), True)


def cmd_forget(pa: LCPA, gcmd: GCodeCommand) -> None:
    key = profile_key(
        gcmd.get("MATERIAL"), gcmd.get_float("TEMP"), gcmd.get("BRAND", None))
    if pa._profiles.pop(key, None) is None:
        raise gcmd.error("lcpa: no profile for %s" % key)
    save_profiles(pa.profile_path, pa._profiles)
    pa._invalidate_status()
    gcmd.respond_info("lcpa: forgot %s" % key, True)


def cmd_list(pa: LCPA, gcmd: GCodeCommand) -> None:
    if not pa._profiles:
        gcmd.respond_info("lcpa: no stored profiles", True)
        return
    lines = ["lcpa profiles:"]
    for key in sorted(pa._profiles):
        p = pa._profiles[key]
        lines.append("  %-14s PA %.4f  (%s, %s)"
                     % (key, p.pa, p.source or "?", p.updated or "?"))
    gcmd.respond_info("\n".join(lines), True)
