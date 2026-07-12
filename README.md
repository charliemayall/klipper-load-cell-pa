# lcpa

Load-cell pressure-advance calibration for Klipper. Console-only Klipper extra
(no web UI). Clean-break successor ideas from autopa; Sweep is the recommended
method.

## Dev

```bash
uv sync
uv run ty check
uv run python -m lcpa.selfcheck
```

## Printer install

1. Link or copy the `lcpa/` package into `~/klipper/klippy/extras/lcpa`.
2. Install numpy into the Klipper venv: `~/klippy-env/bin/pip install numpy`.
3. Add `[lcpa]` to `printer.cfg` and restart Klipper (`systemctl restart klipper`).

```ini
[lcpa]
```

## Commands

| Command | Purpose |
| --- | --- |
| `LCPA_SWEEP` | Calibrate PA via K-sweep force tracking (recommended) |
| `LCPA_DECAY` | Calibrate PA via melt-force decay (experimental) |
| `LCPA_SET` / `LCPA_APPLY` / `LCPA_LIST` / `LCPA_FORGET` | Profile store |
| `LCPA_DELETE` | Delete a saved capture |
