"""Puts this repository's runtime into a Sophon-Realtime v2 package directory (29B or 29B-4bit): python3 v2/package/build.py PACKAGE_DIR
Copies v2/ (core, engine, release.env, README), the Live gateway and the launcher scripts; weights, prompts/, plugins/, deploy/ and djv/ are not touched."""
import os, shutil, sys

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def build(dst, src=SRC):
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    for d, ign in (("v2/core", skip), ("v2/engine", skip), ("live/sophon_live", shutil.ignore_patterns("__pycache__", "*.pyc", "mlx_*.py"))):   # mlx_*: the Mac engines
        shutil.rmtree(os.path.join(dst, d), ignore_errors=True); shutil.copytree(os.path.join(src, d), os.path.join(dst, d), ignore=ign)
    shutil.rmtree(os.path.join(dst, "live", "sophon_live_v2"), ignore_errors=True)   # the name of the Live gateway in the packages up to v2.0.3
    for f in ("release.env", "README.md"): shutil.copy2(os.path.join(src, "v2", f), os.path.join(dst, "v2", f))
    for f in ("gateway.py", "serve.sh", "warmup.py", "client_example.py", "eval/bba_realtime.py"):
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True); shutil.copy2(os.path.join(src, "v2", "package", f), os.path.join(dst, f))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]): sys.exit(__doc__)
    build(sys.argv[1]); print("runtime copied into", sys.argv[1])
