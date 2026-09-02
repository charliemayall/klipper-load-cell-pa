# lcpa

Load-cell pressure-advance calibration for Klipper. You park the nozzle in free air, run one g-code command, and paste the printed `SET_PRESSURE_ADVANCE` line into your slicer's filament start g-code.

There is no web UI and no profile store. The printer's live PA is left alone unless you pass `APPLY=1`.

**Sweep** (`LCPA_SWEEP`) is the command to use. It tries a grid of K values with a slow/fast extrusion square wave and picks the K whose melt force tracks those steps most cleanly.

**Decay** (`LCPA_DECAY`) is experimental. Prefer Sweep if the two disagree.

## Requirements

- Klipper (or Kalico) with a working [`[load_cell]`](https://www.klipper3d.org/Config_Reference.html#load_cell) or [`[load_cell_probe]`](https://www.klipper3d.org/Config_Reference.html#load_cell_probe)
- numpy in Klipper's Python venv (`install.sh` installs it; stock Klipper does not ship it)

## Install

On the printer (SSH):

```bash
git clone https://github.com/charliemayall/klipper-load-cell-pa.git ~/lcpa
cd ~/lcpa
./install.sh
```

The script links the extra into `~/klipper/klippy/extras/lcpa`, installs numpy if needed, and writes `~/printer_data/config/lcpa.cfg` if you do not already have a `[lcpa]` section.

Add to `printer.cfg`:

```ini
[include lcpa.cfg]

[extruder]
max_extrude_cross_section: 200
```

`max_extrude_cross_section: 200` goes on your existing `[extruder]` block. Sweep moves a lot of filament with a 0.05 mm XY wobble so Klipper will apply PA (it ignores PA on extrude-only moves). The stock limit (~0.64) will abort Sweep and print the value to set. Decay does not need it.

Restart the Klipper **service**. A Mainsail RESTART / FIRMWARE_RESTART does not reload extras:

```bash
sudo systemctl restart klipper
```

Optional `[lcpa]` keys (all of these have defaults):

| Key             | Default                               | Meaning                              |
| --------------- | ------------------------------------- | ------------------------------------ |
| `capture_dir`   | `~/printer_data/config/lcpa/captures` | Where `.npz` captures are written    |
| `save_captures` | `True`                                | Write a capture after Sweep or Decay |
| `hotend`        | unset                                 | Label stored on every capture        |

Filament diameter comes from the extruder. If that is missing, lcpa assumes 1.75 mm.

To update later: `cd ~/lcpa && git pull && ./install.sh`, then restart the Klipper service again. `install.sh` registers Moonraker's update manager on the first install, so Mainsail/Fluidd can pull and restart for you.

## First calibration

Do this idle, not mid-print. Have somewhere for a noodle to fall: a default Sweep uses about 200 mm of filament.

1. Home XY (Sweep's wobble needs a homed axis). Jog the nozzle to a free-air spot, clear of the bed and clips. Stay a few mm inside the XY limits. lcpa does not home and does not move to a dock.
2. Heat until the extruder can extrude (`M109` or your usual). If jam / filament-force detection treats in-air extrusion as a print fault, turn that off for the run.
3. In the console: `LCPA_SWEEP`
4. Copy the printed `SET_PRESSURE_ADVANCE ADVANCE=...` line into the slicer's filament start g-code for that filament.

Defaults are the right first run. Live PA is restored when the command finishes.

If the console says `K_opt` is at the LOW or HIGH edge of the grid, widen the range and run again (`KSTART=0` is already the low end; raise `KEND` if it sat on 0.08).

## If it fails

| Message                       | Fix                                                                                                                                    |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `unknown command: LCPA_SWEEP` | Extra did not load. Confirm `~/klipper/klippy/extras/lcpa/__init__.py` exists and you restarted the **service**, not Mainsail RESTART. |
| `no load cell`                | `[load_cell]` or `[load_cell_probe]` is missing or not streaming.                                                                      |
| `extruder too cold`           | Heat first.                                                                                                                            |
| `Y axis not homed` (or X)     | Home, then park. Do not home after parking. Or `WOBBLEAXIS=X` if that axis is the one you homed.                                       |
| `max_extrude_cross_section`   | Add `max_extrude_cross_section: 200` under `[extruder]`, restart the service.                                                          |
| `WOBBLE=0` warning            | Stop. Extrude-only moves get no PA, so the K sweep is meaningless. Leave wobble at the default.                                        |
| Hit a Y/X limit               | Park further inside the bed and retry, or `WOBBLEAXIS=X`.                                                                              |

## How to read the Sweep table

One row per K: included/total cycles (`segs`), median overshoot, median undershoot.

Overshoot is the force peak above the fast-leg plateau (too little PA). Undershoot is how far the trough drops below the slow-leg baseline after the fast-to-slow fall (too much PA). `K_opt` is the cost-valley of those scores. That number is the pressure advance to paste.

`segs` like `3/8` means most cycles at that K were dropped. That K may not compete for `K_opt`. If no K passes the quality gate, the command reports no `K_opt`.

## LCPA_SWEEP

For each K on `[KSTART, KEND]`, set PA, then extrude `CYCLES` of fast then slow. A 0.05 mm wobble on `WOBBLEAXIS` travels with each E leg.

| Param         | Default | Meaning                                                                                                                          |
| ------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `VFR`         | 18.0    | Fast-leg volumetric flow, mm³/s. Ignored if `VFRS` is set                                                                        |
| `VFRS`        | unset   | Fast-leg flows, mm³/s, colon-separated (`VFRS=4:8:12:18`). No spaces. First cell is a full `SEARCH`; later cells use `KWIN`. Prints an Orca adaptive-PA table. Each must be `> VFR_LOW` |
| `VFR_LOW`     | 2.0     | Slow-leg volumetric flow, mm³/s. Must be `< VFR` (and `<` every `VFRS` value)                                                    |
| `TSLOW`       | 1.0     | Slow-leg duration, s (0.1-10)                                                                                                    |
| `TFAST`       | 0.25    | Fast-leg duration, s (0.05-10)                                                                                                   |
| `CYCLES`      | 8       | Fast/slow pairs per K (3-40)                                                                                                     |
| `KSTART`      | 0.0     | First K                                                                                                                          |
| `KEND`        | 0.08    | Last K (must be `>= KSTART`)                                                                                                     |
| `KSTEP`       | 0.01    | K grid spacing                                                                                                                   |
| `KWIN`        | 0.02    | Local K half-width around the previous `K_opt` for every cell after the first                                                    |
| `SEARCH`      | `grid`  | `grid` walks every K. `knee` bisects for the undershoot onset instead (first cell only when `VFRS`/`ACCELS` is set)              |
| `WARMUP`      | 4.0     | Slow lead-in on the first K, as a multiple of `TSLOW` (1-30)                                                                     |
| `MAXFILAMENT` | 400.0   | Abort if estimated extrusion (mm of filament) would exceed this. Default is 2000 when `VFRS` or `ACCELS` is set. Estimate is 1 full search plus a local window (with one edge extra) per later cell |
| `WOBBLEAXIS`  | `Y`     | Axis for the PA-enabling dither: `X` or `Y`                                                                                      |
| `WOBBLE`      | 0.05    | Dither amplitude, mm. `0` disables PA                                                                                            |
| `ACCEL`       | 5000.0  | Accel used during wobble; restored afterwards. Ignored if `ACCELS` is set                                                        |
| `ACCELS`      | unset   | Wobble accels, colon-separated (`ACCELS=1000:2000:4000`). Unset = single `ACCEL`. This is Sweep wobble accel, not print-line accel |
| `APPLY`       | 0       | `1` writes `K_opt` to live PA after the run. With `VFRS`/`ACCELS`, that is the median of successful `K_opt`s                      |
| `PRIME`       | 20.0    | Prime before the first K, mm of filament. `0` skips                                                                              |
| `RETRACT`     | 6.0     | Retract after the last K, mm. `0` skips                                                                                          |

`SEARCH=knee` is a shorter path. Use `grid` unless you already know you want the knee.

### Orca adaptive pressure advance (`VFRS`)

Orca wants a table of `PA, volumetric_flow, accel` and interpolates per feature. Sweep does not take print speed; flow is `line_width × layer_height × print_speed`. The first cell (lowest VFR, lowest accel) runs `SEARCH` on `KSTART..KEND`. Later cells walk K in `k_seed ± KWIN` instead of the full grid. `ACCELS` is Sweep wobble accel (`SET_VELOCITY_LIMIT`), not print-line acceleration. Unset `ACCELS` keeps a constant third column. Colons, no spaces: commas in g-code often become a malformed command.

```gcode
LCPA_SWEEP VFRS=4:8:12:18 SEARCH=knee
LCPA_SWEEP VFRS=4:8:12:18 ACCELS=1000:2000:4000 SEARCH=knee
```

Paste the printed block into Filament -> Adaptive pressure advance measurements. The median `K_opt` is the fallback value for the ordinary pressure-advance field (`APPLY=1` writes that median live). A cell with no `K_opt` is skipped, not guessed. This is in-air force tracking, not an Ellis-pattern corner read.

## LCPA_DECAY

Experimental. Pulse+stop at PA=0, fold the post-stop force, fit `A * exp(-t/tau) + C` on the early window. Tau is the pressure-advance value. Decay is extrude-only: no XY home, no `max_extrude_cross_section`.

| Param         | Default | Meaning                                                                                 |
| ------------- | ------- | --------------------------------------------------------------------------------------- |
| `VFR`         | 18.0    | Pulse volumetric flow, mm³/s                                                            |
| `EXCITATION`  | 0.27    | Pulse duration, s. Filament per pulse is `EXCITATION * linear_flow`                     |
| `OFF`         | 0.5     | Dwell after each pulse, s (0.1-5)                                                       |
| `PULSES`      | 20      | Counted pulses in the fit (3-200)                                                       |
| `WINDOW`      | 0.14    | Early-window length for the exponential fit, s (max 0.5)                                |
| `PRIME`       | 20.0    | Prime before warmup, mm. `0` skips                                                      |
| `WARMUP`      | 10      | Discarded pulses before the counted ones (0-100). Not the same unit as Sweep's `WARMUP` |
| `MAXFILAMENT` | 250.0   | Abort if estimated extrusion would exceed this, mm                                      |
| `RETRACT`     | 6.0     | Retract after the last pulse, mm. `0` skips                                             |
| `APPLY`       | 0       | `1` writes tau to live PA after the run                                                 |

Tau is the pressure advance. SNR is folded amplitude over fit RMS. Spread is tau disagreement across pulse groups. Slack is leftover slow-tail force; the console warns at 0.12 (often a blob). Confidence is `HIGH` / `MED` / `LOW` from those scores. LOW: raise `PULSES` / `OFF`, or wipe the nozzle.

## LCPA_DELETE

Deletes a saved capture. `CAPTURE` is required: basename, path, or `latest`.

```gcode
LCPA_DELETE CAPTURE=latest
```

## Captures and plots

Captures land at `~/printer_data/config/lcpa/captures/capture_YYYYMMDD-HHMMSS.npz`. You do not need them to pick a K.

On a computer with this repo:

```bash
scp printer:~/printer_data/config/lcpa/captures/capture_YYYYMMDD-HHMMSS.npz .
uv run --extra plot python -m lcpa.plot capture_YYYYMMDD-HHMMSS.npz
```

Sweep writes `capture_YYYYMMDD-HHMMSS.html` next to the `.npz` on the printer. Open it from the Mainsail file browser, or copy it off:

```bash
scp printer:~/printer_data/config/lcpa/captures/capture_YYYYMMDD-HHMMSS.html .
```

The HTML has two figures: the full sweep (K bands, crimson outline on `K_opt`), then the force traces for K values around `K_opt`, colour-coded. Plotly makes that interactive when it is installed (`uv run --extra plot python -m lcpa.plot capture.npz` on a computer); without plotly the same two figures are a static SVG inside the HTML. Calibration does not need the plot.

## Development

From this repo (not required on the printer):

```bash
uv sync
uv run ty check
uv run python -m lcpa.selfcheck
```

`uv sync --extra plot` adds plotly for `python -m lcpa.plot`.

License is AGPL-3.0-or-later. Lineage and credits: [CREDITS.md](CREDITS.md).
