#!/bin/bash
# Live mode with the v2 engine: the OpenAI Realtime gateway (live/sophon_live) in front of mac_v2/, in one process. With
# SOPHON_MAC_V2_TOOLS=1 declared tools go through the tool path (mac_v2/README.md, "Function calling"); without it they are ignored.
# Install first with bash mac_v2/install.sh.
#   bash mac_v2/start_live.sh                 # English, gateway on 127.0.0.1:8780
#   LANG_=zh bash mac_v2/start_live.sh        # Chinese (with en, a German reply still gets the German codec tag)
# env: SOPHON_HOME (default ~/sophon-mac-v2), SOPHON_MODELS (model folder; default $SOPHON_HOME/models), LANG_ (zh|en, default en),
#      LIVE_PORT, LIVE_HOST (default 127.0.0.1; name one interface's address, never 0.0.0.0 on a shared network),
#      SOPHON_LIVE_REALTIME_KEYS_FILE (one key per line: /v1/realtime then needs Authorization: Bearer <key>; unset, it needs none),
#      SOPHON_LIVE_ASR (the input transcript model, default mlx-community/Qwen3-ASR-0.6B-8bit; set it empty for none),
#      SOPHON_MAC_V2_DIR (another folder with a v2 engine.py; default this folder),
#      SOPHON_MAC_V2_TOOLS (1: function calling for sessions that declare tools; default off),
#      SOPHON_MLX_VOICE (a built-in voice, default chelsie, or a 3-12 s recording of the voice to clone: /path/my_voice.wav)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; H="${SOPHON_HOME:-$HOME/sophon-mac-v2}"
PY="$H/.venv/bin/python"; [ -x "$PY" ] || { echo "no Python environment at $H/.venv: run bash mac_v2/install.sh first"; exit 1; }
M="${SOPHON_MODELS:-$H/models}"; [ -d "$M/thinker_mlx" ] || { echo "no v2 model at $M: run bash mac_v2/install.sh first"; exit 1; }
export SOPHON_MAC_VERSION=2 SOPHON_LIVE_LANG="${LANG_:-en}"
cd "$HERE/../live"
exec "$PY" -m sophon_live.gateway --engine mlx --mlx-root "$M" --mlx-lang "${LANG_:-en}" --asr "${SOPHON_LIVE_ASR-mlx-community/Qwen3-ASR-0.6B-8bit}" \
  --host "${LIVE_HOST:-127.0.0.1}" --port "${LIVE_PORT:-8780}" --mlx-voice "${SOPHON_MLX_VOICE:-chelsie}"
