#!/bin/sh
# ETDI-1.0.3240 RED stub: runs the command without reading the env file.
shift
[ "${1:-}" = "--" ] && shift
exec "$@"
