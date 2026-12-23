"""Shared defaults and local-only network access for DialGen."""
import json
import os
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
RECIPE = json.loads((ROOT / "config/recipe.json").read_text(encoding="utf-8"))
EXPORT = RECIPE["export"]
PRESETS = {k: tuple(v) if v else None for k, v in EXPORT["presets"].items()}
os.environ.update(ARGOS_MODEL_PROVIDER="OPENNMT", ARGOS_CHUNK_TYPE="DEFAULT",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_DATASETS_OFFLINE="1")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


_local = build_opener(ProxyHandler({}), NoRedirect())


def local_open(request, timeout):
    if request.type != "http" or request.host not in ("127.0.0.1:8188", "127.0.0.1:11434"):
        raise ValueError("Only local ComfyUI and Ollama are allowed")
    return _local.open(request, timeout=timeout)


def video_options(parser):
    parser.add_argument("--preset", choices=PRESETS, default=EXPORT["default_preset"])
    parser.add_argument("--fps", type=int, choices=(25,), default=EXPORT["fps"])
