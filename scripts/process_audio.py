"""Local English audio to French voice clone. Run with the DialGen venv."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
MODELS = ROOT / "models"
WHISPER = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
TTS = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
VENV = Path(sys.prefix)
os.environ["PATH"] = os.pathsep.join(map(str, [
    VENV / "sox-14.4.2", VENV / "Lib/site-packages/torch/lib", os.environ["PATH"]
]))


def weights(repo):
    folder = MODELS / repo.split("/")[-1]
    return str(folder) if folder.is_dir() else repo


def detect_source():
    candidates = [p for p in (ROOT / "input").iterdir()
                  if p.is_file() and p.suffix.lower() in
                  {".mp3", ".mp4", ".mov", ".wav", ".m4a", ".webm", ".mkv", ".aac", ".flac", ".ogg"}]
    if len(candidates) != 1:
        raise SystemExit("Specify one audio/video path or place one source in input/.")
    return candidates[0]


def extract(source, work):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source),
        "-map", "0:a:0", "-c:a", "libmp3lame", "-b:a", "256k", str(work / "source.mp3"),
        "-map", "0:a:0", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
        str(work / "source.wav")
    ], check=True)


def transcribe(work, terms):
    from faster_whisper import WhisperModel

    model = WhisperModel(weights(WHISPER), device="cuda", compute_type="float16")
    segments, _ = model.transcribe(str(work / "source.wav"), language="en", word_timestamps=True)
    words = [word for segment in segments for word in segment.words]
    if not words:
        raise ValueError("No speech detected")

    def corrected(items):
        text = "".join(w.word for w in items).strip()
        for old, new in terms:
            text = re.sub(r"\b" + re.escape(old) + r"\b", lambda _: new, text)
        return text

    samples, sr = sf.read(work / "source.wav", dtype="float32")
    # Prefer a complete sentence with reliable words and no long internal pauses.
    choices = []
    for i, first in enumerate(words):
        start = max(0, first.start - 0.1)
        for j in range(i, len(words)):
            end = min(len(samples) / sr, words[j].end + 0.12)
            if end - start > 10:
                break
            if end - start < 5:
                continue
            group = words[i:j+1]
            score = sum(w.probability for w in group) / len(group)
            score += int(i == 0 or words[i-1].word.endswith((".", "!", "?")))
            score += int(words[j].word.endswith((".", "!", "?")))
            score -= max((b.start - a.end for a, b in zip(group, group[1:])), default=0)
            choices.append((score, start, end, corrected(group)))
    if not choices:
        raise ValueError("Need at least five seconds of speech")
    _, start, end, prompt = max(choices)
    clip = samples[round(start * sr):round(end * sr)]
    sf.write(work / "voice_sample.wav", clip, sr)
    print(f"Reference {start:.2f}-{end:.2f}s: {prompt}")
    return corrected(words), prompt


def translate(english):
    instruction = (
        "Translate this English speech into natural spoken French for dubbing. "
        "Preserve every idea, first-person perspective, proper names and brands. "
        "Use vous for the audience. Keep it concise and idiomatic. Keep the meaning of each sentence exactly. Return only the French speech."
    )
    body = {"model": "qwen3.8:27b", "think": False, "stream": False, "keep_alive": 0,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": english}]}
    request = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=240) as response:
        result = json.load(response)
    french = result["message"]["content"].strip()
    if not french or result.get("done_reason") == "length" or french == english:
        raise ValueError("Invalid or incomplete translation")
    return french


def synthesize(work, prompt, french):
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.manual_seed(42)
    model = Qwen3TTSModel.from_pretrained(
        weights(TTS), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    audio, sr = sf.read(work / "voice_sample.wav", dtype="float32")
    waves, rate = model.generate_voice_clone(
        text=french, language="French", ref_audio=(audio, sr), ref_text=prompt,
        non_streaming_mode=True, temperature=0.7
    )
    wave = np.asarray(waves[0])
    if wave.ndim != 1 or rate != 24000 or not np.isfinite(wave).all() or np.max(abs(wave)) < 0.01:
        raise ValueError("Invalid synthesized speech")
    wave = wave * (0.95 / np.max(abs(wave)))
    sf.write(work / "translated_speech_fr.wav", wave, rate, subtype="PCM_16")
    print(f"FR audio: {len(wave)} samples, {rate} Hz, {len(wave)/rate:.6f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--term", nargs=2, action="append", default=[], metavar=("HEARD", "SPELLING"))
    args = parser.parse_args()
    source = args.source or detect_source()
    print("Source:", source)
    target = OUT / "temp"
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        work = Path(directory)
        extract(source, work)
        english, prompt = transcribe(work, args.term)
        print("EN:", english)
        french = translate(english)
        print("FR:", french)
        synthesize(work, prompt, french)
        (work / "source.mp3").replace(OUT / (source.stem + ".mp3"))
        for name in ("voice_sample.wav", "translated_speech_fr.wav"):
            (work / name).replace(target / name)


if __name__ == "__main__":
    main()
