"""Per-session input noise suppression for GPT-Live sessions (off unless the session asks for it).

session.start  audio.input.noise_reduction = {"type": "near_field"}  (the field name of the OpenAI Realtime API) turns it on for
that session; without the field nothing changes. WebRTC noise suppression on 10 ms frames: no look-ahead, about 0.1 % of a CPU
core per session.

What it is for: a device with a loud steady noise floor (fan, motor; about -40 dBFS in our recordings). On the raw audio the
models answered 2 of 9 utterances spoken at such a device, with suppression 9 of 9. The other side of it: once the noise is gone
the models also hear people talking nearby and answer them, so this stays opt-in per session.

The library (pip install webrtc-noise-gain) is optional. SOPHON_LIVE_NS_LIB may point at a directory that holds it (pip --target),
and when it cannot be loaded a session that asks for noise reduction simply runs without it."""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

log = logging.getLogger("sophon_live")
NS_LEVEL = int(os.environ.get("SOPHON_LIVE_NS_LEVEL", "2") or 2)        # WebRTC NS level 0-4; 2 is the one we evaluated
NS_LIB = os.environ.get("SOPHON_LIVE_NS_LIB", "")
_cls = None


def _load():
    global _cls
    if _cls is None:
        try:
            if NS_LIB and NS_LIB not in sys.path:
                sys.path.append(NS_LIB)
            from webrtc_noise_gain import AudioProcessor
            _cls = AudioProcessor
        except Exception as e:  # noqa: BLE001
            log.warning("noise suppression unavailable (%r): sessions that ask for it run without", e); _cls = False
    return _cls or None


def wanted(sess: dict) -> bool:
    nr = ((sess.get("audio") or {}).get("input") or {}).get("noise_reduction")
    if isinstance(nr, dict):
        return (nr.get("type") or "near_field") not in ("none", "off")
    return bool(nr)


class NoiseSuppressor:
    """16 kHz float32 in, 16 kHz float32 out; whole 10 ms frames only, the remainder (< 10 ms) waits for the next chunk."""

    def __init__(self, level: int = NS_LEVEL):
        cls = _load()
        if cls is None:
            raise RuntimeError("webrtc_noise_gain not available")
        self.ap = cls(0, max(0, min(4, level))); self.level = level
        self.rem = np.zeros(0, np.int16)

    def feed(self, a: np.ndarray) -> np.ndarray:
        x = np.clip(a * 32768.0, -32768, 32767).astype(np.int16)
        if self.rem.size:
            x = np.concatenate([self.rem, x])
        n = x.size // 160
        self.rem = x[n * 160:].copy()
        if not n:
            return np.zeros(0, np.float32)
        out = np.empty(n * 160, np.int16)
        for i in range(n):
            out[i * 160:(i + 1) * 160] = np.frombuffer(self.ap.Process10ms(x[i * 160:(i + 1) * 160].tobytes()).audio, np.int16)
        return out.astype(np.float32) / 32768.0


def make(sess: dict, sid: str = ""):
    if not wanted(sess):
        return None
    try:
        ns = NoiseSuppressor()
        log.info("session %s noise_reduction on (webrtc ns level %d)", sid, ns.level)
        return ns
    except Exception as e:  # noqa: BLE001
        log.warning("session %s asked for noise_reduction but it is unavailable: %r", sid, e)
        return None
