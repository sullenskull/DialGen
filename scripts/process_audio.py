"""Batch EN → FR dubbing. Only the optional Edge engine sends text online."""
import argparse
import asyncio
from collections import Counter
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "temp"
MODELS = ROOT / "models"
FORMATS = {".mp4", ".mov", ".mkv", ".mp3", ".wav"}
VOICES = {
    "kokoro": ("ff_siwis",),
    "edge": ("fr-FR-VivienneMultilingualNeural", "fr-FR-DeniseNeural"),
}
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
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source),
        "-map", "0:a:0", "-map_metadata", "-1", *options, str(dest)
    ], check=True)


def extract(source, work):
    container = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=format_name",
        "-of", "csv=p=0", str(source)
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
    return WhisperModel(str(folder) if folder.is_dir() else "large-v3-turbo",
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
    with urlopen(request, timeout=600 if body else 4) as response:
        return json.load(response)


def translate(english):
    try:
        names = {m["name"] for m in ollama("tags")["models"] if not m.get("remote_host")}
        model = next((name for prefix in ("qwen3.8:", "qwen2.5:", "llama3", "qwen3:")
                      for name in sorted(names) if name.startswith(prefix) and "cloud" not in name), None)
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


def synthesize(text, engine, voice, work):
    if not text:
        raise ValueError("Empty translation")
    dest = work / "translated_speech_fr.wav"
    if engine == "edge":
        import edge_tts

        mp3 = work / "edge.mp3"
        asyncio.run(edge_tts.Communicate(text, voice).save(str(mp3)))
        convert(mp3, dest, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le")
        mp3.unlink()
    else:
        from phonemizer import phonemize

        model = kokoro()  # Configures the bundled eSpeak library.
        # Otherwise eSpeak's (en)/(fr) markers around brands are read aloud.
        phones = phonemize(text, language="fr-fr", language_switch="remove-flags",
                           preserve_punctuation=True, with_stress=True, strip=True)
        samples, rate = model.create(phones, voice=voice, is_phonemes=True, speed=0.92)
        peak = np.max(np.abs(samples))
        if not np.isfinite(peak) or peak < 0.001:
            raise ValueError("Invalid Kokoro audio")
        sf.write(dest, samples / max(1, peak / 0.97), rate, subtype="PCM_16")
    info = sf.info(dest)
    if info.channels != 1 or info.samplerate != 24000 or not info.frames:
        raise ValueError("Invalid French WAV")
    print(f"{engine} / {voice}: {info.duration:.6f} s, {dest.stat().st_size} bytes")


def process(source, folder, engine, voice):
    print("Source:", source)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        work = Path(directory)
        english = transcribe(extract(source, work))
        print("EN:", english)
        french = translate(english)
        print("FR:", french)
        synthesize(french, engine, voice, work)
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
    parser.add_argument("--tts-engine", choices=VOICES, default="kokoro")
    parser.add_argument("--voice", choices=sum(VOICES.values(), ()))
    args = parser.parse_args()
    voices = VOICES[args.tts_engine]
    voice = args.voice or voices[0]
    if voice not in voices:
        parser.error(f"{args.tts_engine} supports {voices}")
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
            process(source, OUT / name, args.tts_engine, voice)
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
