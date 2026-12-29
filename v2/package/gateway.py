"""Sophon-Realtime v2 gateway: starts the engine in v2/engine/gateway.py with the released settings (v2/release.env).
Everything is an environment variable; one that is already set wins over the file. The list is at the top of v2/engine/gateway.py and in v2/README.md."""
import os, runpy

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, env):
    """KEY=VALUE lines -> env, without touching what is already set"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                k, v = line.split("=", 1); env.setdefault(k.strip(), v.strip())


if __name__ == "__main__":
    load(os.path.join(HERE, "v2", "release.env"), os.environ)
    for k, f in (("SYSF", "system_en.txt"), ("ABOUTF", "about.txt")):          # prompts/ next to this file is the copy to edit
        os.environ.setdefault(k, os.path.join(HERE, "prompts", f))
    runpy.run_path(os.path.join(HERE, "v2", "engine", "gateway.py"), run_name="__main__")
