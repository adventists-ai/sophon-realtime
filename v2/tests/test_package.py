"""The package files (v2/package): settings loading, the 24 GB card config serve.sh writes, and what build.py copies. Run: python3 -m pytest -q v2/tests"""
import importlib.util, os, re, subprocess, sys, tempfile, unittest

V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _mod(name):
    s = importlib.util.spec_from_file_location("pkg_" + name, os.path.join(V2, "package", name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


class Package(unittest.TestCase):
    def test_settings_do_not_override_the_environment(self):
        env = {"FALLBACK": "3"}; _mod("gateway").load(os.path.join(V2, "release.env"), env)
        self.assertEqual(env["FALLBACK"], "3"); self.assertEqual(env["TURN_THRS"], "0.7,0.6,0.5,0.35,0.25,0.15"); self.assertIn(env["BACKCHANNEL"], ("0", "1"))

    def test_every_setting_is_read_by_the_engine(self):
        env = {}; _mod("gateway").load(os.path.join(V2, "release.env"), env)
        code = open(os.path.join(V2, "engine", "gateway.py"), encoding="utf-8").read() + open(os.path.join(V2, "core", "turn.py"), encoding="utf-8").read()
        for k in env: self.assertRegex(code, r"""["']%s["']""" % k)

    def test_speech_config_on_a_24_gb_card(self):
        """HF 29B-4bit discussion 2: 3.4 GB of 24 GB is 0.1417, whose 0.14 the second substitution used to replace again"""
        line = next(x for x in open(os.path.join(V2, "package", "serve.sh"), encoding="utf-8") if "tts_deploy.yaml" in x and "sed " in x)
        expr = re.search(r'sed ("s/.*?") "', line).group(1)
        r = subprocess.run(["bash", "-c", "F0=0.1417; F1=0.0833; sed " + expr], input="  gpu_memory_utilization: 0.08\n  gpu_memory_utilization: 0.14\n", capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout, "  gpu_memory_utilization: 0.1417\n  gpu_memory_utilization: 0.0833\n")

    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "live", "sophon_live_v2")); os.makedirs(os.path.join(d, "thinker")); _mod("build").build(d)
            for f in ("gateway.py", "serve.sh", "v2/release.env", "v2/core/turn.py", "v2/engine/gateway.py", "v2/engine/prompts/backchannel.txt", "live/sophon_live/gateway.py", "eval/bba_realtime.py"):
                self.assertTrue(os.path.exists(os.path.join(d, f)), f)
            self.assertFalse(os.path.exists(os.path.join(d, "live", "sophon_live_v2"))); self.assertTrue(os.path.isdir(os.path.join(d, "thinker")))
            self.assertFalse(any(x.startswith("mlx_") for x in os.listdir(os.path.join(d, "live", "sophon_live"))))


if __name__ == "__main__": unittest.main()
