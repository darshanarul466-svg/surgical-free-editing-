#!/usr/bin/env bash
# The Arch side of the Qwen Coder run. Opus and the eight Haikus run here, with your own Claude sign-in; Kaggle
# only trains and scores, asks this box for each round's decisions, and streams its events here for gfs-viz.
#
#   ./arch/stream.sh setup     first time: Python venv with the Agent SDK, the stream key, the viewer
#   ./arch/stream.sh           start the receiver (with Opus and the Haikus), a Cloudflare tunnel and the viewer,
#                              and print the two values to paste into the Kaggle notebook's secrets
#   ./arch/stream.sh replay runs/live-20261212-1530    open a finished run in the viewer again
#
# Your Claude sign-in: CLAUDE_CODE_OAUTH_TOKEN in the repo's .env (the same one tiny-net uses), or `claude` signed
# in on this machine. It never leaves this box; Kaggle gets only the tunnel address and the stream key.
# Optional: LEAD_EFFORT=high HAIKU_EFFORT=low MAX_USD=20 ./arch/stream.sh
# Needs: python3, cloudflared (sudo pacman -S cloudflared), and cargo to build the viewer once.
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"   # the qwen-coder folder
cd "$here"

VIZ="${GFS_VIZ:-../viz/gfs-viz/target/release/gfs-viz}"
PORT="${GFS_PORT:-8787}"
ENV_FILE=.env
VENV=../.venv
PY=$VENV/bin/python

die() { echo "stream.sh: $*" >&2; exit 1; }

make_key() {
    if [[ -f "$ENV_FILE" ]] && grep -q '^GFS_STREAM_KEY=.\{24,\}' "$ENV_FILE"; then
        return
    fi
    key=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
    umask 077
    echo "GFS_STREAM_KEY=$key" >> "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    echo "Made a new stream key in qwen-coder/.env (it never goes to GitHub)."
}

load_key() {
    [[ -f "$ENV_FILE" ]] || die "no .env yet: run ./arch/stream.sh setup first"
    perms=$(stat -c %a "$ENV_FILE")
    [[ "${perms: -2}" == "00" ]] || echo "stream.sh: warning: .env can be read by other users; run chmod 600 .env" >&2
    GFS_STREAM_KEY=$(grep -m1 '^GFS_STREAM_KEY=' "$ENV_FILE" | cut -d= -f2- | tr -d '\r')
    [[ ${#GFS_STREAM_KEY} -ge 24 ]] || die "GFS_STREAM_KEY in .env is missing or too short: run ./arch/stream.sh setup"
    export GFS_STREAM_KEY
}

case "${1:-}" in
setup)
    command -v python3 >/dev/null || die "python3 is missing: sudo pacman -S python"
    [[ -d "$VENV" ]] || python3 -m venv --system-site-packages "$VENV"
    "$PY" -m pip install --upgrade claude-agent-sdk
    make_key
    if [[ ! -x "$VIZ" ]]; then
        command -v cargo >/dev/null || die "cargo is missing: sudo pacman -S rustup base-devel && rustup default stable"
        (cd ../viz/gfs-viz && cargo build --release -j 2)
    fi
    command -v cloudflared >/dev/null || echo "Still needed: sudo pacman -S cloudflared"
    echo "Setup done. Next: ./arch/stream.sh"
    exit 0
    ;;
replay)
    [[ -n "${2:-}" ]] || die "usage: ./arch/stream.sh replay runs/<run folder>"
    [[ -x "$VIZ" ]] || die "viewer not built yet: run ./arch/stream.sh setup"
    exec "$VIZ" --replay --play "$2"
    ;;
"") ;;
*) die "unknown option $1 (use setup, replay or nothing)" ;;
esac

load_key
# the Claude sign-in for Opus and the Haikus: only these KEY=VALUE lines are read from the repo's .env
if [[ -f ../.env ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?(CLAUDE_CODE_OAUTH_TOKEN|ANTHROPIC_API_KEY)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        k="${BASH_REMATCH[2]}"; v="${BASH_REMATCH[3]}"
        v="${v%"${v##*[![:space:]]}"}"
        if [[ "$v" =~ ^\"(.*)\"$ || "$v" =~ ^\'(.*)\'$ ]]; then v="${BASH_REMATCH[1]}"; fi
        [[ -z "$v" || "$v" == paste-your-* ]] && continue
        export "$k=$v"
    done < ../.env
fi
[[ -x "$PY" ]] || die "no Python venv yet: run ./arch/stream.sh setup"
command -v cloudflared >/dev/null || die "cloudflared is missing: sudo pacman -S cloudflared"
[[ -x "$VIZ" ]] || die "viewer not built yet: run ./arch/stream.sh setup"

out="runs/live-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

brain_args=(--brain --lead-effort "${LEAD_EFFORT:-high}" --haiku-effort "${HAIKU_EFFORT:-low}")
[[ -n "${MAX_USD:-}" ]] && brain_args+=(--max-usd "$MAX_USD")
"$PY" -u arch/receiver.py --port "$PORT" --out "$out" "${brain_args[@]}" > >(tee "$out/receiver.log") 2>&1 &
pids+=($!)
sleep 2
kill -0 "${pids[0]}" 2>/dev/null || die "receiver did not start, see $out/receiver.log"

# A quick tunnel: no Cloudflare account. Its address changes every time this script starts.
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$out/tunnel.log" 2>&1 &
pids+=($!)
url=""
for _ in $(seq 1 60); do
    url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$out/tunnel.log" | head -1 || true)
    [[ -n "$url" ]] && break
    sleep 1
done
[[ -n "$url" ]] || die "no tunnel address after a minute, see $out/tunnel.log"

"$VIZ" "$out" >"$out/viewer.log" 2>&1 &
pids+=($!)

cat <<MSG

Receiver on 127.0.0.1:$PORT, saving to qwen-coder/$out
Paste these two into the Kaggle notebook (Add-ons > Secrets):

  GFS_STREAM_URL = $url
  GFS_STREAM_KEY = (the value after GFS_STREAM_KEY= in qwen-coder/.env)

The address is new each time this script starts, so update GFS_STREAM_URL after a restart.
Opus and the Haikus answer from this box; what they do and cost prints below.
The viewer is open. Press Ctrl+C here to stop the receiver and the tunnel.
MSG
wait "${pids[0]}"
