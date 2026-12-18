"""Make the directory mlx-vlm loads for live/sophon_live/mlx_executor.py: the Mac package's thinker (linked, not copied) plus the
DuplexJev-27B vision tower from the GPU release.

    hf download adventists-ai/Sophon-Realtime-v2-29B --include "vision/*" --local-dir ~/sophon-v2-vision
    python mac_v2/make_executor_dir.py ~/sophon-mac-v2/models ~/sophon-v2-vision/vision ~/sophon-mac-v2/executor

--max-pixels caps a screenshot's size before it reaches the model (default 576000, about 960x600: about 1400 prompt tokens a step
on an M4 Pro; at 368640 steps were 3x faster but clicks landed off target)."""
import argparse
import json
import os

VISION_KEYS = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id", "vision_config")


def merged_config(thinker: dict, vision: dict) -> dict:
    config = dict(thinker)
    for key in VISION_KEYS:
        config[key] = vision[key]
    config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    config["model_type"] = "qwen3_5"
    return config


def merged_index(thinker: dict, vision: dict) -> dict:
    weights = dict(thinker["weight_map"])
    weights.update({k: "visual.safetensors" for k in vision["weight_map"] if "visual" in k})
    return {"metadata": {}, "weight_map": weights}


def make(models: str, vision: str, out: str, max_pixels: int) -> None:
    thinker = os.path.join(models, "thinker_mlx")
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(thinker):
        if name not in ("config.json", "model.safetensors.index.json") and not os.path.exists(os.path.join(out, name)):
            os.symlink(os.path.abspath(os.path.join(thinker, name)), os.path.join(out, name))
    for name in ("visual.safetensors", "video_preprocessor_config.json"):
        if not os.path.exists(os.path.join(out, name)):
            os.symlink(os.path.abspath(os.path.join(vision, name)), os.path.join(out, name))
    load = lambda p: json.load(open(p))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(merged_config(load(os.path.join(thinker, "config.json")), load(os.path.join(vision, "config.json"))), f, indent=1)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump(merged_index(load(os.path.join(thinker, "model.safetensors.index.json")),
                               load(os.path.join(vision, "model.safetensors.index.json"))), f)
    pre = load(os.path.join(vision, "preprocessor_config.json"))
    pre.setdefault("size", {})["longest_edge"] = max_pixels
    with open(os.path.join(out, "preprocessor_config.json"), "w") as f:
        json.dump(pre, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", help="the Mac package's model folder (holds thinker_mlx/)")
    ap.add_argument("vision", help="the vision/ folder of adventists-ai/Sophon-Realtime-v2-29B")
    ap.add_argument("out", help="the directory to make")
    ap.add_argument("--max-pixels", type=int, default=576000)
    a = ap.parse_args()
    make(a.models, a.vision, a.out, a.max_pixels)
    print("made", a.out)
