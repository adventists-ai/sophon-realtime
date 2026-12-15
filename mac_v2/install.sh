#!/bin/bash
# Sophon-Realtime v2 for Mac (Apple silicon, MLX): the Python environment and the weights for mac_v2/.
#   bash mac_v2/install.sh                  # into ~/sophon-mac-v2 (.venv and models/); auto-detects whether Hugging Face is reachable
#   SOPHON_HOME=/path bash mac_v2/install.sh
#   SOPHON_MODELS=/path bash mac_v2/install.sh   # the model folder (default $SOPHON_HOME/models)
#   SOPHON_SRC=hf|ms bash mac_v2/install.sh      # force the weight source (ms = ModelScope and a PyPI mirror, for mainland China)
# The code runs from this checkout (mac_v2/, and live/ for the gateway): only the environment and the weights go to SOPHON_HOME.
# The v1 install (mac/install.sh, ~/sophon-mac) is separate and unaffected: v2 pins newer MLX packages.
set -euo pipefail
H="${SOPHON_HOME:-$HOME/sophon-mac-v2}"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="${SOPHON_MODELS:-$H/models}"
REPO_HF="adventists-ai/Sophon-Realtime-v2-29B-MLX"; REPO_MS="AdventistsAI/Sophon-Realtime-v2-29B-MLX"
say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# --- checks -------------------------------------------------------------------------------------------------------------------------
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "needs a Mac with Apple silicon (M1 or later)."
MAJ=$(sw_vers -productVersion | cut -d. -f1); [ "$MAJ" -ge 14 ] || die "needs macOS 14 or later."
MEM=$(( $(sysctl -n hw.memsize) / 1073741824 ))
[ "$MEM" -ge 32 ] || die "needs at least 32 GB of unified memory (this Mac has ${MEM} GB); the 29B model uses about 23 GB while talking. The v1 4B model fits 16 GB Macs: SIZE=4B bash mac/install.sh"
[ "$MEM" -ge 48 ] || echo "Note: ${MEM} GB should fit (about 23 GB in use while talking) but has not been tested; close other apps before starting."
mkdir -p "$H" "$M"
if [ ! -f "$M/.complete" ]; then
  FREE=$(df -g "$M" | awk 'NR==2{print $4}')
  [ "$FREE" -ge 20 ] || die "needs about 20 GB of free disk for the model (~19 GB); ${FREE} GB free at $M."
fi

SRC="${SOPHON_SRC:-}"
if [ -z "$SRC" ]; then curl -s -m 6 -o /dev/null https://huggingface.co && SRC=hf || SRC=ms; fi
if [ "$SRC" = ms ]; then
  export UV_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple" PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
  echo "Using ModelScope and the Tsinghua PyPI mirror."
fi

# --- python environment ----------------------------------------------------------------------------------------------------------------
say "Python environment ($H/.venv)"
UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
  if /usr/bin/python3 -c 'import sys; sys.exit(0)' >/dev/null 2>&1; then
    /usr/bin/python3 -m venv "$H/.boot" && "$H/.boot/bin/pip" install -q uv && UV="$H/.boot/bin/uv"
  else
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$H/.boot/bin" INSTALLER_NO_MODIFY_PATH=1 sh && UV="$H/.boot/bin/uv"
  fi
fi
[ -x "$UV" ] || die "could not install uv."
[ -x "$H/.venv/bin/python" ] || "$UV" venv -q --python 3.12 "$H/.venv"
# the engine's packages (as the model card lists them), then the gateway's (live/: websockets, aiohttp, onnxruntime) and the downloaders
"$UV" pip install -q --python "$H/.venv/bin/python" mlx==0.32.5 mlx-lm==0.32.2 mlx-audio==0.6.9 mlx-whisper transformers soundfile numpy scipy \
  sounddevice livekit websockets aiohttp onnxruntime huggingface_hub modelscope

# --- weights ---------------------------------------------------------------------------------------------------------------------------
if [ ! -f "$M/.complete" ]; then
  say "Downloading the v2 29B model (~19 GB, once; run again to resume if interrupted)"
  if [ "$SRC" = hf ]; then
    "$H/.venv/bin/hf" download "$REPO_HF" --local-dir "$M" || die "download failed; run the installer again to resume."
  else
    "$H/.venv/bin/modelscope" download --model "$REPO_MS" --local_dir "$M" || die "download failed; run the installer again to resume."
  fi
  for f in thinker_mlx/model.safetensors.index.json talker/model.safetensors ear/ear.safetensors; do
    [ -f "$M/$f" ] || die "the download has no $f; run the installer again."
  done
  touch "$M/.complete"
fi

# --- check and commands ----------------------------------------------------------------------------------------------------------------
say "Checking the environment"
(cd "$HERE" && "$H/.venv/bin/python" -c "import engine, lang_tag, websockets, aiohttp, onnxruntime") || die "the engine does not import in $H/.venv (see the error above)."
cat > "$H/sophon-v2" <<EOS
#!/bin/bash
export SOPHON_MODELS="$M"
exec "$H/.venv/bin/python" "$HERE/live.py" --root "$M" "\$@"
EOS
chmod +x "$H/sophon-v2"
say "Done"
echo "Talk to it:   $H/sophon-v2            (--lang zh, --no-aec with a headset, --list for audio devices)"
echo "Model folder: $M   (the root for sim.py and infer.py)"
