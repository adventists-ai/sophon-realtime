"""Telephony audio in the v2 engine: G.711 mu-law / A-law codecs (v2/engine/gateway.py).

The expected hashes were computed with Python 3.12's audioop (the G.711 reference tables):
ulaw2lin / alaw2lin over all 256 codes, and lin2ulaw / lin2alaw over every 7th int16 value.
Run: python3 -m unittest v2.tests.test_g711   (numpy only; the gateway's other imports are not needed)
"""
import hashlib, os, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _codec_namespace():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("_G711_DEC = {}")
    j = s.index("\ndef ", s.index("def g711_codec"))
    ns = {"np": np}
    exec(s[i:j], ns)
    return ns


class G711(unittest.TestCase):
    ns = _codec_namespace()
    x = np.concatenate([np.arange(-32768, 32768, 7, dtype=np.int32), [32767]]).astype(np.int16)

    def test_decode_tables_match_reference(self):
        for codec, want in (("ulaw", "3dab54339e520bb2"), ("alaw", "e04788d110e58ff8")):
            pcm = np.round(self.ns["g711_dec"](bytes(range(256)), codec) * 32768).astype("<i2").tobytes()
            self.assertEqual(hashlib.sha256(pcm).hexdigest()[:16], want, codec)

    def test_encode_matches_reference(self):
        for codec, want in (("ulaw", "157505acf0994175"), ("alaw", "bd02d7e5f58dc878")):
            self.assertEqual(hashlib.sha256(self.ns["g711_enc"](self.x, codec)).hexdigest()[:16], want, codec)

    def test_round_trip(self):
        for codec in ("ulaw", "alaw"):
            y = self.ns["g711_dec"](self.ns["g711_enc"](self.x, codec), codec) * 32768
            snr = 10 * np.log10((self.x.astype(float) ** 2).mean() / ((self.x - y) ** 2).mean())
            self.assertGreater(snr, 35, codec)

    def test_format_names(self):
        c = self.ns["g711_codec"]
        self.assertEqual(c({"type": "audio/pcmu"}), "ulaw")
        self.assertEqual(c("g711_alaw"), "alaw")
        self.assertIsNone(c({"type": "audio/pcm", "rate": 24000}))
        self.assertIsNone(c(None))


if __name__ == "__main__":
    unittest.main()
