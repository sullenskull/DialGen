"""Batch EN → FR dubbing. Kokoro is local. Edge sends French text to Microsoft."""
import argparse
import asyncio
from collections import Counter
from functools import cache
import json
import re
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import Request

from recipe import RECIPE, ROOT, local_open
from tts_expressive import check_duration

import numpy as np
import soundfile as sf

OUT = ROOT / "output" / "temp"
MODELS = ROOT / "models"
FORMATS = {".mp4", ".mov", ".mkv", ".mp3", ".wav"}
AUDIO = RECIPE["audio"]
VOICE_DIR = ROOT / "assets/voices"
TTS_PYTHON = ROOT / "venv_tts/Scripts/python.exe"
STYLES = [("Chaleureux et naturel (Reels)", "warm"), ("Dynamique et enthousiaste", "bright"),
          ("Posé et professionnel", "calm")]


def expressive_voices():
    return tuple("expressive:" + wav.stem for wav in sorted(
        VOICE_DIR.glob("*.wav"), key=lambda p: (p.stem != "default_fr", p.name.casefold()))
        if wav.is_file() and wav.resolve().parent == VOICE_DIR.resolve())


EDGE_VOICES = (
    "fr-FR-YvetteNeural",
    "fr-CA-SylvieNeural",
    "fr-FR-VivienneMultilingualNeural",
    "fr-FR-DeniseNeural",
    "fr-FR-EloiseNeural",
    "fr-BE-CharlineNeural",
    "fr-CH-ArianeNeural",
)


def edge_catalog():
    """Resolve the current service names without sending any user text."""
    import edge_tts

    async def fetch():
        return await asyncio.wait_for(edge_tts.list_voices(), timeout=6)

    try:
        rows = asyncio.run(fetch())
    except Exception as exc:
        raise RuntimeError("Catalogue Edge inaccessible. Réessayez ou choisissez Kokoro.") from exc
    return {row["ShortName"]: row["Name"] for row in rows if row["ShortName"] in EDGE_VOICES}


@cache
def local_voices():
    with np.load(MODELS / "Kokoro-82M/voices-v1.0.bin", allow_pickle=False) as bank:
        return tuple(sorted(v for v in bank.files if v.startswith(("ff_", "fm_"))))


def engine_for(voice):
    if voice in expressive_voices():
        return "expressive"
    if voice in EDGE_VOICES:
        return "edge"
    if voice in local_voices():
        return "kokoro"
    raise ValueError(f"Unknown French voice: {voice}")


PROMPT = (
    "Traduis le sens de ce discours anglais en un français de France oral, naturel, "
    "fluide et percutant, sans anglicismes. Reste strictement fidèle à chaque phrase. "
    "Conserve tous les détails et les pronoms : I = je, we = nous, you = vous. "
    "Ne transforme jamais un témoignage personnel en argument commercial. "
    "N'ajoute rien. Reformule librement la syntaxe : coupe les longues phrases, "
    "évite les suites de participes présents, les mots anglais et les calques. "
    "Emploie plusieurs phrases simples, spontanées, comme dans une conversation. "
    "Exprime les idées implicites en contexte plutôt que de traduire mot à mot. "
    "Garde les noms propres. Renvoie uniquement le discours traduit."
)
# CTranslate2 needs the cuBLAS and cuDNN DLLs shipped with the CUDA torch wheel.
if os.name == "nt":
    dlls = Path(sys.prefix) / "Lib/site-packages/torch/lib"
    os.environ["PATH"] = str(dlls) + os.pathsep + os.environ["PATH"]


def convert(source, dest, *options):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-i", str(source),
        "-map", "0:a:0", "-map_metadata", "-1", *options, str(dest)
    ], check=True)


def extract(source, work):
    container = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=format_name",
        "-of", "csv=p=0", "-protocol_whitelist", "file", str(source)
    ], text=True).strip()
    print(f"Container: {container}")
    if container not in {"mp3", "wav"}:
        mp3 = work / "source.mp3"
        convert(source, mp3, "-c:a", "libmp3lame", "-b:a", "192k")
        print("MP3: 192 kb/s")
        source = mp3
    wav = work / "source.wav"
    convert(source, wav, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le")
    print("WAV: 24000 Hz mono")
    return wav


@cache
def whisper():
    from faster_whisper import WhisperModel

    folder = MODELS / "faster-whisper-large-v3-turbo"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return WhisperModel(str(folder), local_files_only=True,
                        device="cuda", compute_type="float16")


def transcribe(wav):
    segments, _ = whisper().transcribe(str(wav), language="en")
    text = " ".join(s.text.strip() for s in segments).strip()
    if not text:
        raise ValueError("No English speech detected")
    return text


def ollama(path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    request = Request("http://127.0.0.1:11434/api/" + path, body,
                      {"Content-Type": "application/json"})
    with local_open(request, timeout=600 if body else 4) as response:
        return json.load(response)


def translate(english):
    try:
        names = {m["name"] for m in ollama("tags")["models"]
                 if not m.get("remote_host") and not m.get("remote_model") and m.get("size", 0) > 0}
        model = next((name for prefix in ("qwen3.8:", "qwen2.5:", "llama3", "qwen3:")
                      for name in sorted(names) if name.startswith(prefix) and "cloud" not in name.lower()), None)
        if not model:
            raise ValueError("No compatible local Ollama model")
        print("Ollama:", model)
        messages = [{"role": "system", "content": PROMPT}]
        review = (
            "Relis ta traduction en la comparant à l'anglais phrase par phrase. "
            "Corrige les contresens, les omissions et la grammaire. Remplace les "
            "traductions littérales maladroites par ce que dirait une personne "
            "francophone dans cette situation. Vérifie le sens précis des verbes, "
            "des négations et des expressions en contexte. Évite les répétitions. "
            "Remplace tous les anglicismes sauf les noms propres : look devient "
            "tenue, shopping devient achats, planning devient programme. "
            "Privilégie le français parlé : par exemple, « Quand je manque "
            "d'inspiration » plutôt que « Quand je suis bloqué » pour un choix créatif. "
            "Utilise des questions indirectes naturelles, sans calquer l'anglais. "
            "Renvoie uniquement la version française finale prête à être lue."
        )
        for instruction in (english, review):
            messages.append({"role": "user", "content": instruction})
            result = ollama("chat", {
                "model": model, "stream": False, "think": False,
                "options": {"temperature": 0, "num_ctx": max(4096, 2 * len(english))},
                "messages": messages,
            })
            french = result["message"]["content"].strip()
            if not french or french == english or result.get("done_reason") == "length":
                raise ValueError("Incomplete Ollama translation")
            messages.append({"role": "assistant", "content": french})
        return french
    except (OSError, KeyError, ValueError) as error:
        print(f"Ollama: {error}. Using Argos EN → FR.", file=sys.stderr)
        from argostranslate import translate as argos

        return argos.translate(english, "en", "fr").strip()


@cache
def kokoro():
    from kokoro_onnx import Kokoro

    folder = MODELS / "Kokoro-82M"
    return Kokoro(str(folder / "kokoro-v1.0.onnx"), str(folder / "voices-v1.0.bin"))


def synthesize_kokoro(text, voice, speed, dest):
    from phonemizer import phonemize

    model = kokoro()  # Configures the bundled eSpeak library.
    # Otherwise eSpeak's (en)/(fr) markers around brands are read aloud.
    phones = phonemize(text, language="fr-fr", language_switch="remove-flags",
                       preserve_punctuation=True, with_stress=True, strip=True)
    samples, rate = model.create(phones, voice=voice, is_phonemes=True, speed=speed)
    peak = np.max(np.abs(samples))
    if not np.isfinite(peak) or peak < 0.001:
        raise ValueError("Invalid Kokoro audio")
    sf.write(dest, samples / max(1, peak / 0.97), rate, subtype="PCM_16")


def oral_style(text):
    """Mark spoken pauses without changing the editable translation."""
    text = re.sub(r"(^|[.!?]\s+)(en fait|au fond|tout d'abord|ensuite|en revanche|finalement|"
                  r"pourtant|d'ailleurs|bien sûr|pour finir)[ \t]+(?=\w)",
                  r"\1\2, ", text, flags=re.I | re.M)
    text = re.sub(r"[,;]\s+(?=(?:mais|et là|pourtant|alors|donc|parce que)\b)",
                  "... ", text, flags=re.I)
    return re.sub(r"\b(incroyable|génial|formidable|super|magnifique|bravo|fantastique)\.(?=\s|$)",
                  r"\1 !", text, flags=re.I)


def synthesize(text, voice, speed, work, pitch=AUDIO.get("pitch_hz", 4),
               dynamic=AUDIO.get("dynamic_style", False), style=AUDIO.get("style", "warm"),
               temperature=AUDIO.get("temperature", .7),
               comma_pause_ms=AUDIO.get("comma_pause_ms", 120),
               period_pause_ms=AUDIO.get("period_pause_ms", 300)):
    if not text.strip():
        raise ValueError("Empty translation")
    dest = work / "translated_speech_fr.wav"
    engine = engine_for(voice)
    dest.unlink(missing_ok=True)
    if engine == "expressive":
        if not TTS_PYTHON.is_file():
            raise RuntimeError("Environnement venv_tts absent.")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["VIRTUAL_ENV"] = str(TTS_PYTHON.parents[1])
        # Do not let the parent torch DLLs override the worker's CUDA libraries.
        paths = [p for p in env["PATH"].split(os.pathsep)
                 if p and not Path(p).is_relative_to(ROOT / "venv")]
        env["PATH"] = os.pathsep.join([str(TTS_PYTHON.parent), *paths])
        result = subprocess.run([
            str(TTS_PYTHON), "-I", "-u", "-X", "utf8", str(ROOT / "scripts/tts_expressive.py"),
            "--voice", voice.split(":", 1)[1], "--style", style,
            "--temperature", str(temperature), "--speed", str(speed),
            "--comma-pause-ms", str(int(comma_pause_ms)), "--period-pause-ms", str(int(period_pause_ms)),
            "--output", str(dest.resolve())
        ], cwd=ROOT, env=env, input=text.encode("utf-8"), stderr=subprocess.PIPE)
        if result.returncode:
            dest.unlink(missing_ok=True)
            lines = result.stderr.decode("utf-8", "replace").strip().splitlines()
            message = lines[-1] if lines else f"code {result.returncode}"
            raise RuntimeError(f"Synthèse CosyVoice interrompue. {message}")
        if not dest.is_file():
            raise RuntimeError("CosyVoice n’a produit aucun fichier audio.")
    elif engine == "edge":
        import edge_tts

        name = edge_catalog().get(voice)
        if not name:
            raise ValueError(f"{voice} indisponible chez Edge. Sélectionnez une autre voix.")
        if dynamic:
            text = oral_style(text)

        rate = f"{round((speed - 1) * 100):+d}%"
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            mp3 = Path(tmp) / "edge.mp3"
            request = edge_tts.Communicate(text, voice=name, rate=rate, pitch=f"{int(pitch):+d}Hz")
            print(f"Edge · {voice} · {rate} · {int(pitch):+d}Hz")
            request.save_sync(str(mp3))
            convert(mp3, dest, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le")
    else:
        synthesize_kokoro(text, voice, speed, dest)
    info = sf.info(dest)
    if info.channels != 1 or info.samplerate != 24000 or not info.frames:
        dest.unlink(missing_ok=True)
        raise ValueError("Invalid French WAV")
    if engine == "expressive":
        try:
            check_duration(text, info.duration)
        except ValueError:
            dest.unlink(missing_ok=True)
            raise
    print(f"{engine} / {voice}: {info.duration:.6f} s, {dest.stat().st_size} bytes")


def process(source, folder, voice, speed, style, temperature, comma_pause_ms, period_pause_ms):
    print("Source:", source)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        work = Path(directory)
        english = transcribe(extract(source, work))
        print("EN:", english)
        french = translate(english)
        print("FR:", french)
        synthesize(french, voice, speed, work, style=style, temperature=temperature,
                   comma_pause_ms=comma_pause_ms, period_pause_ms=period_pause_ms)
        folder.mkdir(exist_ok=True)
        for file in work.iterdir():
            file.replace(folder / file.name)
        print("Output:", folder / "translated_speech_fr.wav")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path)
    group.add_argument("--input-dir", type=Path)
    parser.add_argument("--source-lang", choices=["en"], default="en")
    parser.add_argument("--target-lang", choices=["fr"], default="fr")
    parser.add_argument("--tts-engine", choices=["kokoro", "edge", "expressive"])
    parser.add_argument("--voice", choices=expressive_voices() + local_voices() + EDGE_VOICES)
    parser.add_argument("--speech-rate", type=float, default=AUDIO["speech_rate"])
    parser.add_argument("--style", choices=[key for _, key in STYLES], default=AUDIO.get("style", "warm"))
    parser.add_argument("--temperature", type=float, default=AUDIO.get("temperature", .7))
    parser.add_argument("--comma-pause-ms", type=int, default=AUDIO.get("comma_pause_ms", 120))
    parser.add_argument("--period-pause-ms", type=int, default=AUDIO.get("period_pause_ms", 300))
    args = parser.parse_args()
    if not 0.5 <= args.speech_rate <= 2:
        parser.error("Use a speech rate between 0.5 and 2")
    if not args.voice:
        args.voice = AUDIO["voice"]
        if args.tts_engine and args.tts_engine != engine_for(args.voice):
            args.voice = {"edge": EDGE_VOICES[0], "kokoro": "ff_siwis",
                          "expressive": "expressive:default_fr"}[args.tts_engine]
    if args.tts_engine and args.tts_engine != engine_for(args.voice):
        parser.error("Voice and TTS engine do not match")
    if engine_for(args.voice) == "expressive" and not (
            .85 <= args.speech_rate <= 1.25 and .3 <= args.temperature <= 1):
        parser.error("Expected speed 0.85–1.25 and temperature 0.3–1.0")
    if args.input_dir and not args.input_dir.is_dir():
        parser.error("Input directory does not exist")
    paths = [args.input] if args.input else sorted(args.input_dir.iterdir())
    sources = [p for p in paths if p.is_file() and p.suffix.lower() in FORMATS]
    if not sources:
        parser.error("No supported files")
    counts = Counter(p.stem.casefold() for p in sources)
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    for source in sources:
        name = source.name if counts[source.stem.casefold()] > 1 else source.stem
        try:
            process(source, OUT / name, args.voice, args.speech_rate, args.style, args.temperature,
                    args.comma_pause_ms, args.period_pause_ms)
        except Exception as error:
            print(f"{source}: {type(error).__name__}: {error}", file=sys.stderr)
            failures += 1
    print(f"{len(sources) - failures}/{len(sources)} OK")
    return int(bool(failures))


if __name__ == "__main__":
    # Redirected Windows batch logs otherwise default to the ANSI code page.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", line_buffering=True)
    sys.exit(main())
