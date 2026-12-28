#!/usr/bin/env bash
# Install the Pi coding agent into this repository's .tools directory.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PREFIX="$ROOT/.tools"
NODE_BIN="${NODE_BIN:-}"
if [[ -z "$NODE_BIN" ]]; then
  if command -v node >/dev/null 2>&1; then
    NODE_BIN="$(command -v node)"
  fi
fi
if [[ -z "${NODE_BIN}" ]]; then
  echo "Node.js 22.19+ is required to install Pi." >&2
  exit 1
fi
export PATH="$(dirname "$NODE_BIN"):${PATH}"
if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required to install Pi." >&2
  exit 1
fi
mkdir -p "$PREFIX"
npm install --prefix "$PREFIX" --ignore-scripts @earendil-works/pi-coding-agent@1.12.0
"$PREFIX/node_modules/.bin/pi" --version
echo "Pi installed at $PREFIX/node_modules/.bin/pi"
