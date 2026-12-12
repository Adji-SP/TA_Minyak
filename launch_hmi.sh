#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$repo_dir"

python=./.venv-aish/bin/python
if [[ ! -x "$python" ]]; then
    python=./.venv/bin/python
fi
if [[ ! -x "$python" ]]; then
    printf '%s\n' 'Set up the HMI environment from this checkout first:' \
        '  python3 -m venv .venv-aish' \
        '  .venv-aish/bin/python -m pip install -r aish_hmi/requirements.txt' >&2
    exit 1
fi

# An SSH shell can launch the HMI on the Pi's shared desktop.
export DISPLAY="${DISPLAY:-:0}"
if [[ "$DISPLAY" == ":0" && -z "${XAUTHORITY:-}" && -r "$HOME/.Xauthority" ]]; then
    export XAUTHORITY="$HOME/.Xauthority"
fi

exec "$python" -m aish_hmi \
    --config aish_hmi/config.pi.json \
    --state "${AISH_STATE_DIR:-$HOME/.local/share/aish-hmi}" \
    "$@"
