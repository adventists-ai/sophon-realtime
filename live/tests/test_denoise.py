"""Per-session input noise suppression (sophon_live/denoise.py). The library test is skipped when webrtc-noise-gain is not installed.\nRun: python3 -m pytest -q live/tests"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pytest
from sophon_live import denoise

def test_wanted():
    assert not denoise.wanted({})
    assert not denoise.wanted({"audio": {"input": {"noise_reduction": None}}})
    assert not denoise.wanted({"audio": {"input": {"noise_reduction": {"type": "none"}}}})
    assert denoise.wanted({"audio": {"input": {"noise_reduction": {"type": "near_field"}}}})
    assert denoise.make({}, "s") is None

def test_unavailable_library_runs_without(monkeypatch):
    monkeypatch.setattr(denoise, "_cls", False)
    assert denoise.make({"audio": {"input": {"noise_reduction": {"type": "near_field"}}}}, "s") is None

def test_frames_and_noise_floor():
    if denoise._load() is None:
        pytest.skip("webrtc_noise_gain not installed")
    ns = denoise.NoiseSuppressor(2); rng = np.random.default_rng(0)
    noise = (rng.standard_normal(16000 * 6) * 0.01).astype(np.float32)          # -40 dBFS
    out = []; i = 0
    for n in (1600, 1000, 77, 3, 1600, 2400) * 40:                               # odd chunk sizes: nothing lost, nothing invented
        c = noise[i:i + n]; i += len(c)
        if not len(c): break
        out.append(ns.feed(c))
    o = np.concatenate(out)
    assert i - 160 < o.size <= i and o.size % 160 == 0
    rms = lambda x: float(np.sqrt((x ** 2).mean()))
    assert rms(o[-16000:]) < rms(noise[-16000:]) * 0.5                            # floor at least 6 dB lower once settled
