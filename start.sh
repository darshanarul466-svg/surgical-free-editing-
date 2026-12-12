#!/usr/bin/env bash
# One command for the Arch box: load your key from .env, open the Rust viewer,
# start the Opus + 8 Haiku run on the tiny network (it learns to play Snake).
#
#   ./start.sh setup          first time: Python venv + Agent SDK, build the viewer
#   ./start.sh                run the team for 10 rounds with the viewer open
#   ./start.sh --rounds 3     any run.py option works (see python3 run.py -h)
#   ./start.sh --editor rules free baseline, no key needed
#   ./start.sh --task digits  the older handwritten-digits task instead of Snake
#   NO_VIZ=1 ./start.sh       run without opening the viewer
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

VIZ=viz/gfs-viz/target/release/gfs-viz
PY=.venv/bin/python

die() { echo "start.sh: $*" >&2; exit 1; }

if [[ "${1:-}" == "setup" ]]; then
    command -v python3 >/dev/null || die "python3 is missing: sudo pacman -S python python-numpy"
    [[ -d .venv ]] || python3 -m venv --system-site-packages .venv
    .venv/bin/pip install --upgrade claude-agent-sdk
    command -v cargo >/dev/null || die "cargo is missing: sudo pacman -S rustup base-devel && rustup default stable"
    (cd viz/gfs-viz && cargo build --release -j 2)
    [[ -f .env ]] || { cp .env.example .env; chmod 600 .env; echo "Made .env from .env.example: paste your token into it."; }
    echo "Setup done. Next: put your token in .env, then ./start.sh"
    exit 0
fi

# Load .env without running it as a script: only KEY=VALUE lines for the keys below.
if [[ -f .env ]]; then
    perms=$(stat -c %a .env)
    [[ "${perms: -2}" == "00" ]] || echo "start.sh: warning: .env can be read by other users; run chmod 600 .env" >&2
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?(CLAUDE_CODE_OAUTH_TOKEN|ANTHROPIC_API_KEY|ANTHROPIC_BASE_URL)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        key="${BASH_REMATCH[2]}"; val="${BASH_REMATCH[3]}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then val="${BASH_REMATCH[1]}"; fi
        [[ -z "$val" || "$val" == paste-your-* ]] && continue
        export "$key=$val"
    done < .env
fi

# Default run: the team. Any arguments go to run.py.
args=("$@")
[[ ${#args[@]} -gt 0 ]] || args=(--rounds 10)
editor=""; task=snake
for ((i = 0; i < ${#args[@]}; i++)); do
    [[ "${args[i]}" == --editor ]] && editor="${args[i+1]:-}"
    [[ "${args[i]}" == --editor=* ]] && editor="${args[i]#--editor=}"
    [[ "${args[i]}" == --task ]] && task="${args[i+1]:-}"
    [[ "${args[i]}" == --task=* ]] && task="${args[i]#--task=}"
done
# No --editor given: the team, as the comment at the top says.
[[ -n "$editor" ]] || { editor=team; args=(--editor team "${args[@]}"); }

[[ -x "$PY" ]] || die "no .venv yet: run ./start.sh setup first"
if [[ "$editor" == team ]]; then
    has_tok=${CLAUDE_CODE_OAUTH_TOKEN:+1}; has_key=${ANTHROPIC_API_KEY:+1}
    if [[ -z "$has_tok" && -z "$has_key" ]]; then
        die "no key found. Put CLAUDE_CODE_OAUTH_TOKEN=... in .env (see .env.example; make one with: claude setup-token)"
    fi
    if [[ -n "$has_tok" && -n "$has_key" ]]; then
        die "both CLAUDE_CODE_OAUTH_TOKEN and ANTHROPIC_API_KEY are set; the API key would be billed. Keep one (unset ANTHROPIC_API_KEY to use your plan)"
    fi
fi

if [[ -z "${NO_VIZ:-}" && ! -x "$VIZ" ]]; then
    die "viewer not built yet: run ./start.sh setup (or NO_VIZ=1 ./start.sh to skip it)"
fi

out="runs/${task}-${editor}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
: > "$out/events.jsonl"

if [[ -z "${NO_VIZ:-}" ]]; then
    "$VIZ" "$out/events.jsonl" >"$out/viewer.log" 2>&1 &
    echo "Viewer open (pid $!), following $out/events.jsonl. Close its window when you're done."
fi

echo "Run folder: $out"
exec "$PY" run.py "${args[@]}" --out "$out"
