# lcpa

Load-cell pressure-advance calibration for Klipper. It is a console extra: you run g-code, read the result, and paste `SET_PRESSURE_ADVANCE` into your slicer's filament start g-code. There is no profile store and no web UI.

**Sweep** (`LCPA_SWEEP`) is the method to use. It sets a sequence of K values, extrudes an in-air slow/fast square wave at each one, and scores how well melt force tracks those steps. `K_opt` is the K at the cost valley.

**Decay** (`LCPA_DECAY`) is experimental. It pulses the extruder at PA=0, fits the post-stop force decay, and reports tau as pressure advance.

You park the nozzle in free air. lcpa does not home, does not move to a dock, and does not change live PA unless you pass `APPLY=1`.

## Install

Needs a working `[load_cell]` or `[load_cell_probe]`, and numpy in the Klipper venv.

1. Copy or symlink the inner package (`lcpa/` next to this README) to `~/klipper/klippy/extras/lcpa`. After that, `~/klipper/klippy/extras/lcpa/__init__.py` must exist.
2. Install numpy: `~/klippy-env/bin/pip install numpy`
3. Add `[lcpa]` to `printer.cfg`. Sweep also needs a raised extrude-cross-section (see below).
4. Restart the Klipper service: `systemctl restart klipper`. A Mainsail RESTART / FIRMWARE_RESTART does not reload extras.

```ini
[lcpa]
# capture_dir: ~/printer_data/config/lcpa/captures
# save_captures: True
# hotend: Bondtech INDX

[extruder]
max_extrude_cross_section: 200
```

`max_extrude_cross_section: 200` is required for Sweep. Sweep couples a tiny XY wobble to a large E so Klipper will apply PA (Klipper ignores PA on extrude-only moves). The stock limit (~0.64) will abort Sweep and print the value to set. Decay does not need it.

## Config keys

| Key | Default | Meaning |
| --- | --- | --- |
| `capture_dir` | `~/printer_data/config/lcpa/captures` | Where `.npz` captures are written |
| `save_captures` | `True` | Write a capture after Sweep or Decay |
| `hotend` | unset | Label stored on every capture |

There is no `profile_path`. Filament diameter comes from the extruder (`filament_area`); if that is missing, lcpa assumes 1.75 mm.

## Workflow

1. Home XY (Sweep's wobble needs it). Park the nozzle in free air, not over the bed. Heat until the extruder can extrude. Optionally disable jam / filament-force detection so in-air extrusion does not trip it.
2. Run `LCPA_SWEEP`. Defaults are fine for a first run.
3. Read `K_opt` in the console table. Copy the printed `SET_PRESSURE_ADVANCE ADVANCE=...` line into the slicer's filament start g-code.
4. Optional: `scp` the `.npz` off the printer and plot it (see [Captures and plots](#captures-and-plots)). The HTML square-wave gallery is for inspecting the trace, not required to pick a K.

Live PA is restored when the command finishes. `APPLY` defaults to 0, so the printer's PA is unchanged unless you pass `APPLY=1`.

## LCPA_SWEEP

For each K on `[KSTART, KEND]`, set PA, then extrude `CYCLES` of fast then slow. A 0.05 mm wobble on `WOBBLEAXIS` travels with each E leg so Klipper actually applies pressure advance.

**`WOBBLE=0` means Klipper applies no PA.** The moves are extrude-only, the K sweep does nothing, and `K_opt` is not a usable PA. Leave wobble at the default unless you are debugging motion.

Sweep needs the wobble axis homed. You still park in free air yourself.

### Parameters

Defaults below are the release defaults (`KSTART=0.0`, `APPLY=0`).

| Param | Default | Meaning |
| --- | --- | --- |
| `VFR` | 18.0 | Fast-leg volumetric flow, mm³/s |
| `VFR_LOW` | 2.0 | Slow-leg volumetric flow, mm³/s. Must be `< VFR` |
| `TSLOW` | 1.0 | Slow-leg duration, s (0.1-10) |
| `TFAST` | 0.25 | Fast-leg duration, s (0.05-10) |
| `CYCLES` | 8 | Fast/slow pairs per K (3-40) |
| `KSTART` | 0.0 | First K |
| `KEND` | 0.08 | Last K (must be `>= KSTART`) |
| `KSTEP` | 0.01 | K grid spacing |
| `SEARCH` | `grid` | `grid` walks every K and picks the cost-valley `K_opt`. `knee` probes fewer K values and reports the undershoot-onset knee instead |
| `WARMUP` | 4.0 | Slow lead-in on the first K, as a multiple of `TSLOW` (1-30) |
| `MAXFILAMENT` | 400.0 | Abort if estimated extrusion (mm of filament) would exceed this |
| `WOBBLEAXIS` | `Y` | Axis for the PA-enabling dither: `X` or `Y` |
| `WOBBLE` | 0.05 | Dither amplitude, mm. `0` disables PA (see warning above) |
| `ACCEL` | 1000.0 | Accel used during wobble; restored afterwards |
| `APPLY` | 0 | `1` writes `K_opt` to live PA after the run. `0` leaves live PA alone |
| `PRIME` | 20.0 | Prime extrusion before the first K, mm of filament. `0` skips |
| `RETRACT` | 6.0 | Retract after the last K, mm. `0` skips |

### How to read the Sweep table

The console prints one row per K: included/total cycles (`segs`), median **overshoot**, median **undershoot**.

- Overshoot is the force peak above the fast-leg plateau after the slow-to-fast rise. High overshoot with low undershoot means too little PA.
- Undershoot is how far the trough goes below the tared baseline after the fast-to-slow fall. High undershoot means too much PA (the nozzle dumps extra melt).
- `K_opt` is the valley of a cost that weights overshoot and undershoot heaviest. On `SEARCH=grid` it can sit between grid steps. That number is the pressure advance to use.
- `segs` like `3/8` means most cycles at that K were dropped (thin capture or dropouts). That K still appears in the table but may not compete for `K_opt`. If no K passes the quality gate, the command reports no `K_opt`.
- **LOW edge** / **HIGH edge** warnings mean `K_opt` is at the end of the grid you ran. Lower `KSTART` or raise `KEND` and run again. `KSTART=0` is the default so a low-PA filament is not stuck on the low wall.
- Paste the printed `SET_PRESSURE_ADVANCE ADVANCE=...` line into the slicer. lcpa does not remember it for you.

`SEARCH=knee` is a shorter path: it bisects until undershoot jumps to about 3x the `KSTART` floor, and reports that knee as `K_opt`. Use `grid` unless you already know you want the knee.

## LCPA_DECAY

Experimental. Pulse+stop at PA=0, fold the post-stop force, fit `A * exp(-t/tau) + C` on the early window. The reported tau is the pressure-advance value.

Decay is extrude-only. It does not need XY homed or `max_extrude_cross_section`.

### Parameters

| Param | Default | Meaning |
| --- | --- | --- |
| `VFR` | 18.0 | Pulse volumetric flow, mm³/s |
| `EXCITATION` | 0.27 | Pulse duration, s, used when `PULSE` is omitted. Converted to filament mm as `EXCITATION * linear_flow` |
| `PULSE` | `EXCITATION * flow` | Filament extruded per pulse, mm. Overrides `EXCITATION` when set |
| `OFF` | 0.5 | Dwell after each pulse, s (0.1-5) |
| `PULSES` | 20 | Counted pulses in the fit (3-200) |
| `PA` | 0.0 | Pressure advance during the pulses. Leave at 0; the fit assumes a PA-off excitation |
| `WINDOW` | 0.14 | Early-window length for the exponential fit, s (max 0.5) |
| `SNRMIN` | 4.0 | Written onto the capture. The fit ignores it; confidence uses the SNR cuts below |
| `PRIME` | 20.0 | Prime before warmup, mm. `0` skips |
| `WARMUP` | 10 | Discarded pulses before the counted ones (0-100). Not the same unit as Sweep's `WARMUP` |
| `MAXFILAMENT` | 250.0 | Abort if estimated extrusion would exceed this, mm |
| `RETRACT` | 6.0 | Retract after the last pulse, mm. `0` skips |
| `APPLY` | 0 | `1` writes tau to live PA after the run. `0` leaves live PA alone |

### How to read the Decay report

- **tau** is the pressure advance, in seconds. Paste `SET_PRESSURE_ADVANCE ADVANCE=<tau>`.
- **SNR** is folded-signal amplitude over fit RMS. Higher is a cleaner exponential.
- **spread** is the standard deviation of tau across pulse groups. Large spread means the pulses do not agree.
- **slack** is leftover force in the slow tail, as a fraction of amplitude. High slack (the console warns at 0.12) often means nozzle ooze or a hanging blob.
- **confidence** is `HIGH`, `MED`, or `LOW`. HIGH needs SNR >= 10, spread < 0.006, slack < 0.12. MED needs SNR >= 5, spread < 0.012, slack < 0.20. Anything else is LOW: raise `PULSES` / `OFF`, or check for a hanging blob.

Prefer Sweep when the two methods disagree.

## LCPA_DELETE

Deletes a saved capture file.

| Param | Default | Meaning |
| --- | --- | --- |
| `CAPTURE` | required | Basename, path, or `latest` |

Example: `LCPA_DELETE CAPTURE=latest`

## Captures and plots

Captures land at `~/printer_data/config/lcpa/captures/capture_YYYYMMDD-HHMMSS.npz` when `save_captures` is on. Calibration does not depend on plotting them.

On a machine with this repo and the plot extra:

```bash
scp printer:~/printer_data/config/lcpa/captures/capture_YYYYMMDD-HHMMSS.npz .
uv run --extra plot python -m lcpa.plot capture_YYYYMMDD-HHMMSS.npz
```

That writes `capture_YYYYMMDD-HHMMSS.html` next to the `.npz`. Sweep HTML includes a square-wave gallery (first K, `K_opt`, last K) plus overshoot/undershoot vs K.

If plotly is installed in the printer's Klipper venv, Sweep and Decay may also write HTML next to the capture. That is optional. You do not need plotly on the printer to calibrate.

## Development

From the repo root (not required on the printer):

```bash
uv sync
uv run ty check
uv run python -m lcpa.selfcheck
```

`uv sync --extra plot` adds plotly for `python -m lcpa.plot`. The printer does not need it.

License is AGPL-3.0-or-later. Lineage and credits: [CREDITS.md](CREDITS.md).
