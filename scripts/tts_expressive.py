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
FADE = RATE * 15 // 1000
PADDING = RATE * 80 // 1000
CROSSFADE = RATE * 40 // 1000
ROOM_TONE_RMS = 10 ** (-65 / 20)


def sentences(text):
    # Keep decimals and common French titles intact.
    parts = re.split(r"(?<!\bM\.)(?<!\bMme\.)(?<!\bDr\.)(?<=[.!?])(?:\s+|(?=[^\W\d_]))", text.strip())
    filtered = []
    for segment in parts:
        if not re.search(r"[A-Za-zÀ-ÿ0-9]", segment):
            continue
        filtered.append(segment)
    return filtered


def blocks(text):
    phrases = sentences(" ".join(text.split()))
    groups = []
    while phrases:
        group = phrases.pop(0)
        while len(group) < 25 or sum(bool(re.search(r"\w", w)) for w in group.split()) < 4:
            if phrases:
                group += " " + phrases.pop(0)
            else:
                if groups:
                    group = groups.pop() + " " + group
                break
        while len(group) > 180 or len(group.split()) > 26:
            # Prefer a clause boundary and leave enough context on both sides.
            cuts = [m.start() for m in re.finditer(" ", group[:181])
                    if 40 <= m.start() <= len(group) - 40
                    and 6 <= len(group[:m.start()].split()) <= 24
                    and len(group[m.end():].split()) >= 6]
            target = min(130, len(group) // 2)
            if cuts:
                cut = min(cuts, key=lambda n: (group[n-1] not in ",;:", abs(n-target)))
            else:
                cut = group.rfind(" ", 40, 180)
                if cut < 0:
                    cut = 180
            groups.append(group[:cut].strip())
            group = group[cut:].strip()
        groups.append(group)
    return [re.sub(r"\s*(?:[.!?]{2,}|…+)(?=\s|$)", ".", g) for g in groups]


def clean_audio(wav):
    import numpy as np

    if not wav.size or not np.isfinite(wav).all() or np.max(np.abs(wav)) < .001:
        raise ValueError("audio vide ou silencieux")
    active = np.flatnonzero(np.abs(wav) >= np.max(np.abs(wav)) * 10 ** (-35 / 20))
    # Keep a minimal breath padding around the detected speech.
    wav = wav[max(0, active[0]-PADDING):active[-1]+1+PADDING].copy()
    if wav.size < RATE * .35:
        raise ValueError("audio inférieur à 0,35 s après nettoyage")
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)
    wav[:FADE] *= ramp
    wav[-FADE:] *= ramp[::-1]
    return wav


def room_tone(samples):
    import numpy as np

    rng = np.random.default_rng(0)
    return rng.normal(0, ROOM_TONE_RMS, samples).astype(np.float32)


def crossfade(left, right):
    import numpy as np

    size = min(CROSSFADE, len(left), len(right))
    if not size:
        return np.concatenate((left, right))
    fade_out = np.linspace(1, 0, size, dtype=np.float32)
    fade_in = np.linspace(0, 1, size, dtype=np.float32)
    return np.concatenate((left[:-size],
                           left[-size:] * fade_out + right[:size] * fade_in,
                           right[size:]))


def join_with_pause(left, right, pause):
    import numpy as np

    if not pause:
        return crossfade(left, right)
    tone = room_tone(pause)
    size = min(CROSSFADE, len(left), len(right), len(tone) // 2)
    if not size:
        return np.concatenate((left, tone, right))
    fade_out = np.linspace(1, 0, size, dtype=np.float32)
    fade_in = np.linspace(0, 1, size, dtype=np.float32)
    left_mix = left[-size:] * fade_out + tone[:size] * fade_in
    right_mix = tone[-size:] * fade_out + right[:size] * fade_in
    return np.concatenate((left[:-size], left_mix, tone[size:-size], right_mix, right[size:]))


def check_duration(text, seconds, label="Audio final"):
    words = sum(bool(re.search(r"\w", w)) for w in text.split())
    minimum = max(.6, words * .14)
    if not words or seconds <= 0 or seconds < minimum:
        raise ValueError(f"{label} probablement tronqué : {seconds:.2f} s pour {words} mots "
                         f"(minimum {minimum:.2f} s). Relancez la synthèse.")


def check_global_duration(text, seconds):
    words = sum(bool(re.search(r"\w", w)) for w in text.split())
    expected = words * .35
    minimum = expected * .65
    if not words or seconds <= 0 or seconds < minimum:
        raise ValueError(f"Audio final probablement tronqué : {seconds:.2f} s pour {words} mots "
                         f"(minimum global {minimum:.2f} s). Relancez la synthèse.")


def assemble(text, output, synthesize, speed=1.0, temperature=.7,
             comma_pause_ms=120, period_pause_ms=300):
    import soundfile as sf

    if not 0 <= comma_pause_ms <= 800 or not 0 <= period_pause_ms <= 1500:
        raise ValueError("Durée de pause hors limites")
    phrases = blocks(text)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        final = tmp / "joined.wav"
        joined = None
        for i, sentence in enumerate(phrases, 1):
            label = f"Bloc {i}/{len(phrases)}"
            for attempt in range(3):
                temp = min(1., temperature + .15 * attempt)
                try:
                    data = clean_audio(synthesize(sentence, temp))
                    check_duration(sentence, len(data) * max(1., speed) / RATE, label)
                    break
                except ValueError as exc:
                    print(f"{label} · essai {attempt+1} à {temp:.2f} : {exc}", flush=True)
                    if attempt == 2:
                        raise ValueError(f"{label} invalide après 3 essais : {exc}") from exc
            pause = 0
            if i < len(phrases):
                pause = period_pause_ms if sentence.endswith((".", "!", "?")) else comma_pause_ms
            if joined is None:
                joined = data
            else:
                joined = join_with_pause(joined, data, RATE * pause // 1000)
            print(f"{label} : {len(data)/RATE:.2f} s ({len(data)} échantillons), pause {pause} ms", flush=True)
        sf.write(final, joined, RATE, subtype="PCM_16")
        seconds = sf.info(final).duration
        check_global_duration(text, seconds)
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
    parser.add_argument("--comma-pause-ms", type=int, default=120)
    parser.add_argument("--period-pause-ms", type=int, default=300)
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
        return sampler(scores / temperature, *a, top_p=top_p, **kw)

    engine.model.llm.sampling = sample
    # This checkpoint sometimes reads free-form style instructions aloud.
    # Use the actual reference transcript when present and never prepend directions.
    transcript = ref.with_suffix(".txt")
    prompt_text = transcript.read_text(encoding="utf-8").strip() if transcript.exists() else ""
    temperature = args.temperature

    def synthesize(group, temp):
        nonlocal temperature
        temperature = temp
        parts = []
        # The boundary type is kept by assemble. A trailing comma alone can
        # prompt the model to continue speaking beyond the supplied words.
        group = re.sub(r"[,;]$", ".", group)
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

    assemble(text, args.output, synthesize, args.speed, args.temperature,
             args.comma_pause_ms, args.period_pause_ms)


if __name__ == "__main__":
    main()
