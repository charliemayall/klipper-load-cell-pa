#!/usr/bin/env bash
# lcpa installer. Run ON the printer from the repo root:
#
#   git clone https://github.com/charliemayall/klipper-load-cell-pa.git ~/lcpa
#   cd ~/lcpa && ./install.sh
#
# Idempotent. Safe to re-run after a git pull.
#   * symlinks this package into ~/klipper/klippy/extras/lcpa
#   * installs numpy into Klipper's venv if missing
#   * registers Moonraker's update manager when this checkout has a git origin
#
# It does not restart Klipper. Do that yourself when the printer is idle.
#
#   --no-moonraker     skip the Moonraker update-manager step
#   KLIPPER=<dir>      klipper checkout    (default ~/klipper)
#   KLIPPER_ENV=<dir>  klipper python venv (default ~/klippy-env)
#   CONFIG_DIR=<dir>   printer config dir  (default ~/printer_data/config)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$REPO/lcpa"
KLIPPER="${KLIPPER:-$HOME/klipper}"
KLIPPER_ENV="${KLIPPER_ENV:-$HOME/klippy-env}"
EXTRAS="$KLIPPER/klippy/extras/lcpa"
CONFIG_DIR="${CONFIG_DIR:-$HOME/printer_data/config}"
MOONRAKER_CONF="$CONFIG_DIR/moonraker.conf"

NO_MOONRAKER=0
for opt in "$@"; do
  case "$opt" in
    --no-moonraker) NO_MOONRAKER=1 ;;
    *) echo "unknown option: $opt" >&2; exit 2 ;;
  esac
done

if [ ! -d "$REPO/.git" ]; then
  echo "error: $REPO is not a git clone" >&2
  echo "       git clone https://github.com/charliemayall/klipper-load-cell-pa.git ~/lcpa" >&2
  echo "       cd ~/lcpa && ./install.sh" >&2
  exit 1
fi
if [ ! -f "$PKG/__init__.py" ]; then
  echo "error: package not found at $PKG/__init__.py" >&2
  echo "       clone the repo (not just the inner lcpa/ package) and run ./install.sh from the repo root" >&2
  exit 1
fi
if [ ! -d "$KLIPPER/klippy/extras" ]; then
  echo "error: klipper not found at $KLIPPER (override with KLIPPER=...)" >&2
  exit 1
fi

# -- 1. extra -----------------------------------------------------------------
if [ -e "$EXTRAS" ] && [ ! -L "$EXTRAS" ]; then
  echo "replacing copied $EXTRAS with a symlink"
  rm -rf "$EXTRAS"
fi
ln -sfn "$PKG" "$EXTRAS"
echo "ok: $EXTRAS -> $PKG"

# -- 2. numpy -----------------------------------------------------------------
PY="$KLIPPER_ENV/bin/python"
PIP="$KLIPPER_ENV/bin/pip"
if [ ! -x "$PY" ]; then
  echo "warning: klipper venv not found at $KLIPPER_ENV (override KLIPPER_ENV=...)"
  echo "         install numpy yourself: <venv>/bin/pip install numpy"
elif "$PY" -c 'import numpy' 2>/dev/null; then
  echo "ok: numpy already present in $KLIPPER_ENV"
else
  echo "numpy not found in $KLIPPER_ENV - installing (may take a few minutes)"
  "$PIP" install numpy
  echo "ok: numpy installed"
fi

# -- 3. moonraker update manager ----------------------------------------------
ORIGIN="$(git -C "$REPO" config --get remote.origin.url 2>/dev/null || true)"
MOON_BLOCK="# >>> lcpa >>> (managed by lcpa install.sh - do not edit)
[update_manager lcpa]
type: git_repo
path: $REPO
origin: $ORIGIN
primary_branch: main
managed_services: klipper
# <<< lcpa <<<"

print_moonraker_snippet() {
  echo
  echo "To get one-click updates in Mainsail/Fluidd, add this to moonraker.conf"
  echo "and restart Moonraker:"
  echo
  echo "$MOON_BLOCK"
}

if [ "$NO_MOONRAKER" = 1 ]; then
  :
elif [ -z "$ORIGIN" ]; then
  echo "ok: no git origin - skipping Moonraker update manager"
  echo "    (clone from a remote, then re-run ./install.sh to register updates)"
elif [ ! -f "$MOONRAKER_CONF" ]; then
  echo "moonraker: $MOONRAKER_CONF not found (override CONFIG_DIR=...)"
  print_moonraker_snippet
else
  tmp="$(mktemp)"
  { sed '/>>> lcpa >>>/,/<<< lcpa <<</d' "$MOONRAKER_CONF"
    printf '\n%s\n' "$MOON_BLOCK"
  } > "$tmp"
  cp "$MOONRAKER_CONF" "$MOONRAKER_CONF.lcpa-bak"
  mv "$tmp" "$MOONRAKER_CONF"
  echo "ok: moonraker update-manager registered ($MOONRAKER_CONF; backup .lcpa-bak)"
  echo "    restart Moonraker once: sudo systemctl restart moonraker"
fi

# -- 4. config checks ---------------------------------------------------------
if [ -d "$CONFIG_DIR" ]; then
  if ! grep -R --include='*.cfg' -qsE '^\[lcpa\]' "$CONFIG_DIR" 2>/dev/null; then
    snippet="$CONFIG_DIR/lcpa.cfg"
    if [ ! -f "$snippet" ]; then
      printf '%s\n' '[lcpa]' '# hotend: Bondtech INDX' > "$snippet"
      echo "ok: wrote $snippet"
    fi
    echo
    echo "TODO: add this line to printer.cfg:"
    echo "    [include lcpa.cfg]"
  else
    echo "ok: [lcpa] already in config"
  fi
  if ! grep -R --include='*.cfg' -qsE '^[[:space:]]*max_extrude_cross_section:' "$CONFIG_DIR" 2>/dev/null; then
    echo
    echo "TODO: add this under [extruder] in printer.cfg (Sweep needs it):"
    echo "    max_extrude_cross_section: 200"
  fi
fi

echo
echo "Restart Klipper so it loads the extra (Mainsail RESTART is not enough):"
echo "    sudo systemctl restart klipper"
echo
echo "Then in the console, after the nozzle is hot and parked in free air:"
echo "    LCPA_SWEEP"
echo "Paste the printed SET_PRESSURE_ADVANCE line into your slicer."
echo "Full instructions: $REPO/README.md"
