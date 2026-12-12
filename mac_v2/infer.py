"""Sophon-Realtime v2 (27B) on Apple silicon (MLX), minimal offline inference: one spoken question in, a spoken answer out.
The audio goes straight into the model (no speech-to-text step); the model thinks, answers in text, and the talker speaks the answer.

    python infer.py MODEL_DIR question.wav [--no-think] [--out reply.wav] [--lang english|chinese] [--voice NAME]

MODEL_DIR holds thinker_mlx/ (mlx_lm), ear/ (audio tower + projector) and, optionally, talker/ (mlx-audio qwen3_tts).
This is not the realtime full-duplex engine: no turn-taking, no interruption, one question per run."""
import argparse, os, sys, time, numpy as np, mlx.core as mx, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlx_ear import load_ear, embed_audio
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("wav"); ap.add_argument("--no-think", action="store_true"); ap.add_argument("--out", default="reply.wav")
ap.add_argument("--lang", default="english"); ap.add_argument("--voice", default=None); ap.add_argument("--max-tokens", type=int, default=1200); ap.add_argument("--system", default=None)
a = ap.parse_args(); R = a.root; T0 = time.time()
lm, tok = load(f"{R}/thinker_mlx"); ear, fe = load_ear(f"{R}/ear", mx.bfloat16); AUD = tok.convert_tokens_to_ids("<|audio|>")
tts = None
if os.path.isdir(f"{R}/talker"):
    from mlx_audio.tts.utils import load_model
    tts = load_model(f"{R}/talker")
print(f"loaded in {time.time() - T0:.1f} s, {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
x, sr = sf.read(a.wav, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
if sr != 16000:
    n = int(len(x) * 16000 / sr); x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
t0 = time.time(); e, _ = embed_audio(ear, fe, x)
msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": "<|audio|>"}]
s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=not a.no_think)
ids, embs = [], []
for j, p in enumerate(s.split("<|audio|>")):
    tk = tok.encode(p, add_special_tokens=False)
    if tk: ids += tk; embs.append(lm.model.embed_tokens(mx.array(tk)))
    if j == 0: ids += [AUD] * e.shape[0]; embs.append(e.astype(embs[0].dtype))
out = ""; first = None; last = None
for r in stream_generate(lm, tok, mx.array(ids), max_tokens=a.max_tokens, sampler=make_sampler(temp=0.0), input_embeddings=mx.concatenate(embs)):
    if first is None: first = time.time() - t0
    out += r.text; last = r
think, _, ans = out.rpartition("</think>"); ans = ans.strip(); t_text = time.time() - t0
print(f"question {len(x) / 16000:.1f} s of audio; first token {first:.2f} s; {last.generation_tokens} tokens at {last.generation_tps:.1f} tok/s; text done {t_text:.1f} s")
if think.strip(): print("THINKING:", think.strip().replace("\n", " ")[:800])
print("ANSWER:", ans)
if tts is not None and ans:
    t1 = time.time(); kw = {"voice": a.voice} if a.voice else {}; chunks = []; f1 = None
    for r in tts.generate(text=ans.replace("*", ""), lang_code=a.lang, stream=True, streaming_interval=0.32, temperature=0.7, max_tokens=2000, **kw):
        if f1 is None: f1 = time.time() - t1
        chunks.append(np.array(r.audio))
    y = np.concatenate(chunks); sf.write(a.out, y, tts.sample_rate); d = len(y) / tts.sample_rate
    print(f"speech: first chunk {f1:.2f} s, {d:.1f} s of audio in {time.time() - t1:.1f} s (RTF {(time.time() - t1) / d:.2f}) -> {a.out}; peak memory {mx.get_peak_memory() / 1e9:.1f} GB")
