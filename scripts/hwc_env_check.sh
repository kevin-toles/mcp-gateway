#!/bin/sh
# HWC pre-spawn environment check (ETDI-1.0.3144, AC-ETDI-1.0.767). Run from the service's
# folder by its services.toml spawn line, before the service starts:
#   sh ${POC_ROOT}/mcp-gateway/scripts/hwc_env_check.sh refuse|flag
# A missing venv is drift too. HWC never creates a venv or installs anything: that needs
# the user's yes, so the report prints the command for the user to run.
mode="$1"
case "$mode" in refuse|flag) ;; *) echo "HWC env check: mode must be refuse or flag, got '$mode'" >&2; exit 64 ;; esac
if [ ! -x .venv/bin/python ]; then
  if [ "$mode" = refuse ]; then verdict="refusing the spawn"; else verdict="flagged, spawn continues"; fi
  echo "HWC env check: $PWD/.venv is missing, $verdict" >&2
  echo "  fix (needs the user's yes; HWC never installs): cd $PWD && python3 -m venv .venv && .venv/bin/pip install -e ." >&2
  [ "$mode" = refuse ] && exit 78
  exit 0
fi
exec .venv/bin/python -I "$(dirname "$0")/hwc_env_check.py" --mode "$mode" --project "$PWD"
