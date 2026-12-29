#!/bin/bash
# Sophon-Realtime v2: one command starts the three processes (27B thinker on vLLM, Sophon-TTS-Flash on vLLM-Omni, the gateway) and serves ws://HOST:PORT/v1/realtime.
# usage: ./serve.sh [--voices DIR] [--gpu 0] [--port 8000] [--root DIR] [--tts-gpu N] [--thinker-mem 0.85 | --thinker-kv GB] [--tts-config FILE | --tts-mem GB] [--max-seqs N] [--logs DIR] [--no-warmup] [--no-identity] [--no-vision] [--live] [--live-port N] [--live-asr ID|DIR]
#   --voices   directory of reference recordings for voice cloning (clone_<name>.wav; default: voices/ next to this script)
#   --root     directory holding thinker/ (DuplexJev-27B) and talker/ (Sophon-TTS-Flash); default: the directory of this script
#   --tts-gpu  put the speech model on another GPU (default: same GPU as the thinker; one 80 GB card is enough)
#   --thinker-kv GB   give the thinker a fixed KV cache of GB gigabytes instead of a share of the card (small cards: memory = weights + GB)
#   --tts-config FILE   vLLM-Omni deploy config for the speech model (default on a shared GPU: deploy/sophon_tts_flash_1gpu.yaml)
#   --tts-mem GB        memory budget of the speech model's first stage in GB (the second stage gets 2 GB); the config is written for the size of your card
# With the 4-bit weights (thinker/config.json has a quantization_config) the defaults are --thinker-kv 2 --max-seqs 8 and --tts-mem 3.4 (4-bit speech model) or 5.4:
# about 28 GB in total, i.e. one 32 GB card, or two 24 GB cards with --tts-gpu.
# On a shared GPU the speech model is started first: vLLM budgets --gpu-memory-utilization against the whole device, and the speech model takes about 9.5 GB, so the thinker (started second) asks for 0.85 of the card (0.90 when it has the card to itself).
# The speech server runs with plugins/ on its PYTHONPATH (text is streamed into it while the speaker writes) and shares the directory $SOPHON_TTS_MAILBOX (default /dev/shm/sophon_tts) with the gateway.
# vision/ holds the picture reader (visual.safetensors and its configs). serve.sh lays it over thinker/ in $LOGS/thinker_vision (symlinks, no copy)
# and starts the thinker from there; thinker/ itself stays the plain speech model, so other scripts that read it keep working. --no-vision skips it.
# --live also starts the Live gateway (live/sophon_live) in front of the Sophon gateway, on port PORT+3 (or --live-port): the GPT-Live session protocol
# (wss /v1/live/sessions) and a second OpenAI Realtime endpoint (/v1/realtime) with OpenAI-style function calling and Silero VAD, for clients such as LiveKit Agents.
# It transcribes what the user says with Qwen3-ASR-0.6B (about 2 GB on the thinker's GPU; downloaded on first start; --live-asr picks another copy, "" turns transcripts off).
# adapters/identity is a LoRA used for the speaker's requests only (who it is, who made it); --no-identity starts without it.
# The gateway runs with the settings in v2/release.env; a variable set in the environment wins (e.g. BACKCHANNEL=0 bash serve.sh ...).
# Stop with Ctrl-C (or kill the serve.sh process): the three children are stopped with it.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$HERE"; VOICES="$HERE/voices"; GPU=0; PORT=8000; TTSGPU=""; TMEM=""; LOGS=""; TKV=""; TTSCFG=""; SEQS=""; TTSMEM=""; WARM=1; IDENT=1; VIS=1; LIVE=0; LVP=""; LASR="Qwen/Qwen3-ASR-0.6B-hf"
while [ $# -gt 0 ]; do case "$1" in
  --voices) VOICES="$2"; shift 2;; --gpu) GPU="$2"; shift 2;; --port) PORT="$2"; shift 2;; --root) ROOT="$2"; shift 2;; --tts-gpu) TTSGPU="$2"; shift 2;;
  --thinker-mem) TMEM="$2"; shift 2;; --thinker-kv) TKV="$2"; shift 2;; --tts-config) TTSCFG="$2"; shift 2;; --max-seqs) SEQS="$2"; shift 2;; --tts-mem) TTSMEM="$2"; shift 2;; --no-warmup) WARM=0; shift;; --no-identity) IDENT=0; shift;; --no-vision) VIS=0; shift;; --live) LIVE=1; shift;; --live-port) LIVE=1; LVP="$2"; shift 2;; --live-asr) LIVE=1; LASR="$2"; shift 2;; --logs) LOGS="$2"; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
TTSGPU="${TTSGPU:-$GPU}"; ROOT="$(cd "$ROOT" && pwd)"
if grep -q quantization_config "$ROOT/thinker/config.json" 2>/dev/null; then                 # 4-bit package: small-card defaults
  [ -z "$TMEM$TKV" ] && TKV=2; SEQS="${SEQS:-8}"
  if [ -z "$TTSCFG$TTSMEM" ]; then if grep -q quantization_config "$ROOT/talker/config.json" 2>/dev/null; then TTSMEM=3.4; else TTSMEM=5.4; fi; fi
fi
SEQS="${SEQS:-64}"; if [ -z "$TMEM" ]; then if [ "$TTSGPU" = "$GPU" ]; then TMEM=0.85; else TMEM=0.90; fi; fi; LOGS="${LOGS:-$ROOT/logs}"; LP=$((PORT + 1)); TP=$((PORT + 2)); mkdir -p "$LOGS"
T="$ROOT/thinker"; K="$ROOT/talker"
[ -f "$T/config.json" ] || { echo "missing $T (DuplexJev-27B)"; exit 1; }; [ -f "$K/config.json" ] || { echo "missing $K (Sophon-TTS-Flash)"; exit 1; }
if [ -n "$TTSMEM" ]; then                                                                    # vLLM-Omni takes shares of the card, so turn GB into shares of this card
  TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$TTSGPU" | head -1)
  F0=$(awk -v m="$TTSMEM" -v t="$TOT" 'BEGIN{printf "%.4f", m * 1024 / t}'); F1=$(awk -v t="$TOT" 'BEGIN{printf "%.4f", 2.0 * 1024 / t}')
  TTSCFG="$LOGS/tts_deploy.yaml"; sed "s/gpu_memory_utilization: 0\.08\$/gpu_memory_utilization: $F0/; s/gpu_memory_utilization: 0\.14\$/gpu_memory_utilization: $F1/" "$HERE/deploy/sophon_tts_flash_1gpu.yaml" > "$TTSCFG"
fi
PIDS=()
stop() { trap - INT TERM EXIT; for p in "${PIDS[@]}"; do kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null; done; }
trap 'stop; exit 130' INT TERM; trap stop EXIT
export SOPHON_VOICES="$VOICES" VLLM_DISABLE_COMPILE_CACHE=1 DJ_ALIGN=0 SOPHON_TTS_MAILBOX="${SOPHON_TTS_MAILBOX:-/dev/shm/sophon_tts}"; mkdir -p "$SOPHON_TTS_MAILBOX"
LORA=(); SPEAK=""; if [ "$IDENT" = 1 ] && [ -f "$ROOT/adapters/identity/adapter_config.json" ]; then LORA=(--enable-lora --lora-modules "sophon-identity=$ROOT/adapters/identity" --max-lora-rank 32 --max-loras 2); SPEAK=sophon-identity; fi
wait_up() { # name url pid
  for i in $(seq 240); do curl -sf -m 2 "$2" > /dev/null && return 0; kill -0 "$3" 2>/dev/null || { echo "$1 exited, see $LOGS/$1.log"; return 1; }; sleep 5; done; echo "$1 did not come up in 20 min, see $LOGS/$1.log"; return 1; }
echo "[1/3] speech (Sophon-TTS-Flash) on GPU $TTSGPU, port $TP ..."
if [ -n "$TTSCFG" ]; then DC=(--deploy-config "$TTSCFG"); elif [ "$TTSGPU" = "$GPU" ]; then DC=(--deploy-config "$HERE/deploy/sophon_tts_flash_1gpu.yaml"); else DC=(); fi
# with --thinker-kv the KV size is fixed in bytes; the 0.2 only has to pass the free-memory check vLLM does at startup
if [ -n "$TKV" ]; then MEMARG=(--kv-cache-memory-bytes $(( TKV * 1024 * 1024 * 1024 )) --gpu-memory-utilization 0.2); else MEMARG=(--gpu-memory-utilization $TMEM); fi
CUDA_VISIBLE_DEVICES=$TTSGPU PYTHONPATH="$HERE/plugins${PYTHONPATH:+:$PYTHONPATH}" setsid vllm serve "$K" --omni --host 127.0.0.1 --port $TP --trust-remote-code "${DC[@]}" > "$LOGS/talker.log" 2>&1 < /dev/null &
PIDS+=($!)
wait_up talker "http://127.0.0.1:$TP/health" "${PIDS[0]}" || exit 1
echo "[2/3] thinker (DuplexJev-27B) on GPU $GPU, port $LP ..."
if [ "$VIS" = 1 ] && [ -f "$ROOT/vision/config.json" ]; then                               # thinker + vision/ laid over it, as symlinks
  TV="$LOGS/thinker_vision"; rm -rf "$TV"; mkdir -p "$TV"
  for f in "$T"/*; do ln -s "$f" "$TV/"; done
  for f in "$ROOT/vision"/*; do rm -f "$TV/$(basename "$f")"; ln -s "$f" "$TV/"; done
  T="$TV"
fi
MM=(--limit-mm-per-prompt '{"audio": 6}'); grep -q vision_config "$T/config.json" && MM=(--limit-mm-per-prompt '{"image": 2, "audio": 6}')   # vision: the thinker also reads pictures
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$HERE/djv${PYTHONPATH:+:$PYTHONPATH}" setsid vllm serve "$T" --served-model-name sophon-thinker --host 127.0.0.1 --port $LP --max-model-len 16384 "${MEMARG[@]}" --max-num-seqs $SEQS \
  --trust-remote-code --chat-template-content-format string --chat-template "$T/chat_template_cowork.jinja" "${MM[@]}" "${LORA[@]}" > "$LOGS/thinker.log" 2>&1 < /dev/null &
PIDS+=($!)
wait_up thinker "http://127.0.0.1:$LP/v1/models" "${PIDS[1]}" || exit 1
echo "[3/3] gateway on port $PORT ..."
LLM="http://127.0.0.1:$LP" TTS="ws://127.0.0.1:$TP/v1/audio/speech/stream" PORT=$PORT SPEAK_MODEL="${SPEAK_MODEL:-$SPEAK}" setsid python "$HERE/gateway.py" > "$LOGS/gateway.log" 2>&1 < /dev/null &
PIDS+=($!)
for i in $(seq 30); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null && break; sleep 1; done
curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null || { echo "gateway failed, see $LOGS/gateway.log"; exit 1; }
if [ "$LIVE" = 1 ]; then
  LVP="${LVP:-$((PORT + 3))}"; echo "[+] Live gateway on port $LVP ..."
  CUDA_VISIBLE_DEVICES=$GPU SOPHON_LIVE_ENGINE=v2 SOPHON_LIVE_V2_FINAL_IDLE_S="${SOPHON_LIVE_V2_FINAL_IDLE_S:-2}" SOPHON_LIVE_ASR="$LASR" PYTHONPATH="$HERE/live${PYTHONPATH:+:$PYTHONPATH}" setsid python -m sophon_live.gateway --engine-type v2 --port $LVP \
    --engine "ws://127.0.0.1:$PORT/v1/realtime" > "$LOGS/live.log" 2>&1 < /dev/null &
  PIDS+=($!)
  for i in $(seq 120); do curl -sf -m 2 "http://127.0.0.1:$LVP/health" > /dev/null && break; kill -0 "${PIDS[3]}" 2>/dev/null || break; sleep 5; done
  curl -sf -m 2 "http://127.0.0.1:$LVP/health" > /dev/null || { echo "Live gateway failed, see $LOGS/live.log"; exit 1; }
fi
if [ "$WARM" = 1 ]; then echo "warming up ..."; python "$HERE/warmup.py" $PORT $TP 2>&1 | tail -1; fi
echo "Sophon-Realtime v2 is ready: ws://0.0.0.0:$PORT/v1/realtime   (logs in $LOGS)"
[ "$LIVE" = 1 ] && echo "Live: ws://0.0.0.0:$LVP/v1/live/sessions and ws://0.0.0.0:$LVP/v1/realtime (test page: http://0.0.0.0:$LVP/)"
wait
