"""Isolated CUDA worker for French CosyVoice2-EU synthesis."""
import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "assets/voices"
STYLES = ("warm", "bright", "calm")
RATE = 24000
PAUSE = RATE // 5


def sentences(text):
    # Keep decimals and common French titles intact.
    parts = re.split(r"(?<!\bM\.)(?<!\bMme\.)(?<!\bDr\.)(?<=[.!?])\s+", text.strip())
    for i, part in enumerate(parts, 1):
        if not re.search(r"\w", part):
            raise ValueError(f"Phrase {i} vide ou sans mots.")
    return parts


def clauses(sentence):
    # Long sentences can themselves exceed the model's usable window.
    words = sentence.split()
    while len(words) > 24:
        cut = next((i for i in range(22, 8, -1) if words[i-1].endswith((",", ";", ":"))), 18)
        yield " ".join(words[:cut])
        words = words[cut:]
    yield " ".join(words)


def check_duration(text, seconds, label="Audio final"):
    words = sum(bool(re.search(r"\w", w)) for w in text.split())
    minimum = words * .35 * .70
    if not words or seconds <= 0 or seconds < minimum:
        raise ValueError(f"{label} probablement tronqué : {seconds:.2f} s pour {words} mots "
                         f"(minimum {minimum:.2f} s). Relancez la synthèse.")


def assemble(text, output, synthesize, speed=1.0):
    import numpy as np
    import soundfile as sf

    phrases = sentences(text)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        final = tmp / "joined.wav"
        with sf.SoundFile(final, "w", RATE, 1, subtype="PCM_16") as out:
            for i, sentence in enumerate(phrases, 1):
                label = f"Phrase {i}/{len(phrases)}"
                segment = tmp / f"phrase_{i:04d}.wav"
                with sf.SoundFile(segment, "w", RATE, 1, subtype="PCM_16") as part:
                    for clause in clauses(sentence):
                        wav = synthesize(clause)
                        if not wav.size or not np.isfinite(wav).all() or np.max(np.abs(wav)) < .001:
                            raise ValueError(f"{label} vide ou silencieuse. Relancez la synthèse.")
                        # Compare individual clauses at normal speed. The final
                        # guard below always uses the actual exported duration.
                        check_duration(clause, len(wav) * max(1., speed) / RATE, label)
                        part.write(wav)
                data, _ = sf.read(segment, dtype="int16")
                if i > 1:
                    out.write(np.zeros(PAUSE, dtype="int16"))
                out.write(data)
                print(f"{label} : {len(data)/RATE:.2f} s", flush=True)
        seconds = sf.info(final).duration
        check_duration(text, seconds)
        print(f"Total : {seconds:.2f} s", flush=True)
        final.replace(output)


def main():
    if Path(sys.prefix).resolve() != ROOT / "venv_tts":
        raise SystemExit("Use venv_tts/Scripts/python.exe")
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Defaults to UTF-8 stdin")
    parser.add_argument("--voice", default="default_fr")
    parser.add_argument("--style", choices=STYLES, default="warm")
    parser.add_argument("--temperature", type=float, default=.7)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = (args.text or sys.stdin.buffer.read().decode("utf-8")).strip()
    if not text or not .3 <= args.temperature <= 1 or not .85 <= args.speed <= 1.25:
        parser.error("Expected text, temperature 0.3–1 and speed 0.85–1.25")
    # French pronunciation hint for the final /t/, only on the synthesis copy.
    text = re.sub(r"\bCharlotte\b", "Char-lotte", text)
    ref = (VOICES / (args.voice + ".wav")).resolve()
    if ref.parent != VOICES.resolve() or not ref.is_file():
        parser.error("Unknown voice reference")

    if args.output.suffix.lower() != ".wav" or args.output.resolve().is_relative_to(VOICES.resolve()):
        parser.error("Choose an output WAV outside assets/voices")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.unlink(missing_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1")
    import torch
    import soundfile as sf
    import torchaudio
    from cosyvoice.cli.cosyvoice import CosyVoice2

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in venv_tts")
    print(torch.cuda.get_device_name(), args.voice, args.style, flush=True)
    samples, sr = sf.read(ref, dtype="float32", always_2d=True, frames=sf.info(ref).samplerate * 25)
    prompt = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
    if prompt.numel() < sr or not torch.isfinite(prompt).all() or prompt.abs().max() < .001:
        raise ValueError("Invalid or silent reference")
    prompt = torchaudio.functional.resample(prompt, sr, 16000)
    engine = CosyVoice2(str(ROOT / "models/CosyVoice2-EU"), final=True, backbone="blanken")
    sampler = engine.model.llm.sampling
    # Temperature applies to token log probabilities before nucleus sampling.
    top_p = {"warm": .8, "bright": .9, "calm": .7}[args.style]

    def sample(scores, *a, **kw):
        return sampler(scores / args.temperature, *a, top_p=top_p, **kw)

    engine.model.llm.sampling = sample
    # This checkpoint sometimes reads free-form style instructions aloud.
    # Use the actual reference transcript when present and never prepend directions.
    transcript = ref.with_suffix(".txt")
    prompt_text = transcript.read_text(encoding="utf-8").strip() if transcript.exists() else ""
    def synthesize(group):
        parts = []
        if args.style == "bright":
            group = re.sub(r"(?<!\.)\.(?=\s|$)", " !", group)
        elif args.style == "calm":
            group = group.replace(" !", ".").replace("!", ".")
        options = dict(speed=args.speed, text_frontend=False)
        if prompt_text:
            stream = engine.inference_zero_shot(group, prompt_text, prompt, **options)
        else:
            stream = engine.inference_cross_lingual(group, prompt, **options)
        for result in stream:
            parts.append(result["tts_speech"].detach().float().cpu().flatten())
        if not parts or not any(p.numel() for p in parts):
            return torch.empty(0).numpy()
        wav = torchaudio.functional.resample(torch.cat(parts), engine.sample_rate, RATE)
        return (wav / max(1., wav.abs().max().item() / .97)).numpy()

    assemble(text, args.output, synthesize, args.speed)


if __name__ == "__main__":
    main()
