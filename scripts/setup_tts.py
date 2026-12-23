"""Windows inference setup. Run with venv_tts only, after installing dependencies."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if Path(sys.prefix).resolve() != ROOT / "venv_tts":
    raise SystemExit("Use venv_tts/Scripts/python.exe")

# CosyVoice2-EU 0.2.8 imports English and Chinese normalizers unconditionally.
# PyNini requires OpenFst on Windows. French inference uses neither normalizer.
frontend = Path(sys.prefix) / "Lib/site-packages/cosyvoice/cli/frontend.py"
source = frontend.read_text(encoding="utf-8")
if "from tn.chinese.normalizer" in source:
    start = source.index("try:\n    import ttsfrd")
    end = source.index("from cosyvoice.utils.file_utils", start)
    source = source[:start] + "use_ttsfrd = False\n\n" + source[end:]
    source = source.replace("ZhNormalizer(remove_erhua=False, full_to_half=False, overwrite_cache=True)", "None")
    source = source.replace("EnNormalizer()", "None")
    if "ZhNormalizer(" in source or "EnNormalizer(" in source:
        raise RuntimeError("Unexpected frontend version")
    frontend.write_text(source, encoding="utf-8")

from huggingface_hub import snapshot_download

snapshot_download("hi-paris/CosyVoice2-0.5B-EU", revision="6ebd3b08b49bfafe7d280a76600b40622a20f52f",
                  local_dir=ROOT / "models/CosyVoice2-EU",
                  allow_patterns=["CosyVoice-BlankEN/*", "campplus.onnx", "speech_tokenizer_v2.onnx",
                                  "llm.pt", "flow.pt", "hift.pt", "cosyvoice2.yaml"])
