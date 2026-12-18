"""The v2 Mac engine as its own computer-use executor: the thinker the engine already holds, plus the DuplexJev-27B vision tower,
served as an OpenAI Chat Completions endpoint (mlx-vlm's server) from the engine process.

The language weights are the engine's own arrays, so this costs the vision tower's memory (0.9 GB), not a second copy of the 27B
(two copies do not fit the GPU memory of a 48 GB Mac next to the talker). The directory is made by mac_v2/make_executor_dir.py.
Needs mlx-vlm (tested with 0.8.5). Started by the Live gateway with --mlx-executor DIR; off unless given."""
import logging
import threading
import time

log = logging.getLogger("sophon_live.mlx_executor")


def shared_weights(vlm_language_model, engine_language_model) -> list:
    """(name, array) pairs that make the vision-language model's language part use the engine's arrays.
    Raises when a weight the vision-language model needs is not in the engine (a different checkpoint)."""
    from mlx.utils import tree_flatten
    want = dict(tree_flatten(vlm_language_model.parameters()))
    have = [(k, v) for k, v in tree_flatten(engine_language_model.parameters()) if k in want]
    missing = sorted(set(want) - {k for k, _ in have})
    if missing:
        raise RuntimeError(f"{len(missing)} language weights are not in the engine, for example {missing[:3]}")
    mismatched = [k for k, v in have if v.shape != want[k].shape or v.dtype != want[k].dtype]
    if mismatched:
        raise RuntimeError(f"{len(mismatched)} language weights differ in shape or type, for example {mismatched[:3]}")
    return have


def start(engine_model, vlm_dir: str, port: int, host: str = "127.0.0.1") -> threading.Thread:
    """Serve /v1/chat/completions (with images) on host:port from a thread of this process."""
    def run():
        try:
            import mlx.core as mx
            import uvicorn
            import mlx_vlm.server.generation as generation
            from mlx_vlm.server import app
            from mlx_vlm.server.runtime import runtime
            from mlx_vlm.server.runtime_config import RuntimeConfig
            from mlx_vlm.utils import load
            t = time.time()
            vlm, processor = load(vlm_dir, lazy=True)      # lazy: the language weights from disk are never read
            vlm.language_model.load_weights(shared_weights(vlm.language_model, engine_model.language_model), strict=False)
            mx.eval(vlm.vision_tower.parameters())
            log.info("executor on %s:%d ready in %.1f s (vision tower loaded; language weights shared with the engine)",
                     host, port, time.time() - t)
            generation.load = lambda *a, **k: (vlm, processor)   # every request gets the shared model, whatever it names
            runtime.config = RuntimeConfig.from_env()
            uvicorn.run(app, host=host, port=port, workers=1, server_header=False, log_level="warning")
        except Exception:
            log.exception("the executor endpoint did not start")
    thread = threading.Thread(target=run, daemon=True, name="mlx-executor")
    thread.start()
    return thread
