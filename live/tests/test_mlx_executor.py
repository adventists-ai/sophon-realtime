"""The Mac engine as its own computer-use executor (sophon_live/mlx_executor.py, mac_v2/make_executor_dir.py).
No model: the directory maker on stand-in files, and the weight sharing on tiny MLX modules (skipped without MLX).
Run from live/: python3 -m unittest discover -s tests -q"""
import importlib.util, json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
spec = importlib.util.spec_from_file_location("make_executor_dir", os.path.join(HERE, "..", "..", "mac_v2", "make_executor_dir.py"))
make_executor_dir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_executor_dir)

VISION = {"image_token_id": 1, "video_token_id": 2, "vision_start_token_id": 3, "vision_end_token_id": 4,
          "vision_config": {"depth": 27}, "architectures": ["DuplexJevVision35ForConditionalGeneration"], "text_config": {"x": 0}}


class MakeExecutorDir(unittest.TestCase):
    def test_the_directory_links_the_thinker_and_adds_the_vision_tower(self):
        with tempfile.TemporaryDirectory() as tmp:
            thinker, vision, out = (os.path.join(tmp, p) for p in ("models/thinker_mlx", "vision", "out"))
            os.makedirs(thinker); os.makedirs(vision)
            json.dump({"model_type": "qwen3_5", "text_config": {"hidden_size": 8}, "quantization": {"bits": 4}},
                      open(os.path.join(thinker, "config.json"), "w"))
            json.dump({"weight_map": {"language_model.model.norm.weight": "model-00001.safetensors"}},
                      open(os.path.join(thinker, "model.safetensors.index.json"), "w"))
            for name in ("model-00001.safetensors", "tokenizer.json"):
                open(os.path.join(thinker, name), "w").write("x")
            json.dump(VISION, open(os.path.join(vision, "config.json"), "w"))
            json.dump({"weight_map": {"model.visual.blocks.0.attn.qkv.weight": "visual.safetensors",
                                      "model.language_model.norm.weight": "model-00001.safetensors"}},
                      open(os.path.join(vision, "model.safetensors.index.json"), "w"))
            json.dump({"size": {"longest_edge": 16777216, "shortest_edge": 65536}}, open(os.path.join(vision, "preprocessor_config.json"), "w"))
            for name in ("visual.safetensors", "video_preprocessor_config.json"):
                open(os.path.join(vision, name), "w").write("x")

            make_executor_dir.make(os.path.join(tmp, "models"), vision, out, 576000)

            self.assertTrue(os.path.islink(os.path.join(out, "model-00001.safetensors")))
            self.assertTrue(os.path.islink(os.path.join(out, "visual.safetensors")))
            config = json.load(open(os.path.join(out, "config.json")))
            self.assertEqual(config["text_config"], {"hidden_size": 8})   # the thinker's, quantization included
            self.assertEqual(config["quantization"], {"bits": 4})
            self.assertEqual(config["vision_config"], {"depth": 27})
            self.assertEqual(config["architectures"], ["Qwen3_5ForConditionalGeneration"])
            index = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
            self.assertEqual(index, {"language_model.model.norm.weight": "model-00001.safetensors",
                                     "model.visual.blocks.0.attn.qkv.weight": "visual.safetensors"})
            pre = json.load(open(os.path.join(out, "preprocessor_config.json")))
            self.assertEqual(pre["size"], {"longest_edge": 576000, "shortest_edge": 65536})


try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    mx = None


@unittest.skipIf(mx is None, "needs MLX")
class SharedWeights(unittest.TestCase):
    def test_the_language_part_uses_the_engines_arrays(self):
        from sophon_live.mlx_executor import shared_weights
        engine, vlm = nn.Linear(4, 4), nn.Linear(4, 4)
        engine.rope = mx.zeros(2)      # an extra array the vision-language model does not have is left out
        pairs = shared_weights(vlm, engine)
        self.assertEqual(sorted(k for k, _ in pairs), ["bias", "weight"])
        vlm.load_weights(pairs, strict=False)
        self.assertIs(vlm.weight, engine.weight)

    def test_a_different_checkpoint_is_refused(self):
        from sophon_live.mlx_executor import shared_weights
        with self.assertRaises(RuntimeError):
            shared_weights(nn.Linear(4, 4), nn.Linear(4, 8))           # shape
        with self.assertRaises(RuntimeError):
            shared_weights(nn.Linear(4, 4), nn.Linear(4, 4, bias=False))  # missing


if __name__ == "__main__":
    unittest.main()
