#!/usr/bin/env bash
# start jbproxy using config.json (override with JB_PROXY_CONFIG=/path/to/config.json or --config)
# Falls back to config.kimi.json when no local config.json exists.
DIR="$(cd "$(dirname "$0")" && pwd)"
CFG="${JB_PROXY_CONFIG:-$DIR/config.json}"
if [ ! -f "$CFG" ] && [ -z "$JB_PROXY_CONFIG" ] && [ -f "$DIR/config.kimi.json" ]; then
  CFG="$DIR/config.kimi.json"
fi
exec python3 "$DIR/jbproxy.py" --config "$CFG" "$@"
