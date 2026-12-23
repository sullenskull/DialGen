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
MAX_WORDS_PER_CHUNK = 16


def _word_count(text):
    return sum(bool(re.search(r"\w", w)) for w in text.split())


def _split_long_sentence(sentence, max_words=MAX_WORDS_PER_CHUNK):
    """Split long sentences at natural French clause boundaries."""
    if _word_count(sentence) <= max_words:
        return [sentence]

    terminal = sentence[-1] if sentence[-1] in ".!? " else ""
    body = sentence[:-1].strip() if terminal in ".!?" else sentence.strip()
    words = body.split()
    if not words:
        return [sentence]

    boundaries = []
    conjunctions = {"et", "mais", "donc", "car", "pour", "afin", "où"}
    for index, word in enumerate(words):
        if re.search(r"[,;:]$", word):
            boundaries.append(index + 1)
        elif word.casefold().strip(".,!?;:") in conjunctions:
            boundaries.append(index)

    chunks = []
    start = 0
    while len(words) - start > max_words:
        limit = start + max_words
        candidates = [boundary for boundary in boundaries
                      if start + 5 <= boundary <= limit]
        end = max(candidates) if candidates else limit
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start = end

    remaining = words[start:]
    if len(remaining) < 5 and chunks:
        needed = 5 - len(remaining)
        previous = chunks[-1].split()
        chunks[-1] = " ".join(previous[:-needed])
        remaining = previous[-needed:] + remaining
    if remaining:
        chunks.append(" ".join(remaining))

    for index, chunk in enumerate(chunks):
        if index < len(chunks) - 1 and chunk[-1] not in ",;:":
            chunks[index] = chunk + ","
    if terminal:
        chunks[-1] += terminal
    return chunks


def sentences(text):
    # Keep decimals and common French titles intact.
    parts = re.split(r"(?<!\bM\.)(?<!\bMme\.)(?<!\bDr\.)(?<=[.!?])(?:\s+|(?=[^\W\d_]))", text.strip())
    filtered = []
    for segment in parts:
        if not re.search(r"[A-Za-zÀ-ÿ0-9]", segment):
            continue
        filtered.extend(_split_long_sentence(segment.strip()))
    return filtered


def blocks(text):
    phrases = sentences(" ".join(text.split()))
    groups = []
    greeting = re.compile(r"^(?:bonjour|bonsoir|salut|coucou|hey|hello)\b", re.I)
    while phrases:
        group = phrases.pop(0)
        if len(group) < 20 and greeting.match(group) and phrases:
            group += " " + phrases.pop(0)
        groups.append(group)
    return [re.sub(r"\s*(?:[.!?]{2,}|…+)(?=\s|$)", ".", g) for g in groups]


def clean_audio(wav):
    import numpy as np

    if not wav.size or not np.isfinite(wav).all() or np.max(np.abs(wav)) < .001:
        raise ValueError("audio vide ou silencieux")
    if wav.size < RATE * .35:
        raise ValueError("audio inférieur à 0,35 s")
    wav = wav.copy()
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)
    wav[:FADE] *= ramp
    wav[-FADE:] *= ramp[::-1]
    return wav


def join_with_pause(left, right, pause):
    import numpy as np

    if not pause:
        return np.concatenate((left, right))
    fade = min(RATE * 20 // 1000, len(left), len(right))
    if not fade:
        return np.concatenate((left, np.zeros(pause, dtype=np.float32), right))
    fade_out = np.linspace(1, 0, fade, dtype=np.float32)
    fade_in = np.linspace(0, 1, fade, dtype=np.float32)
    return np.concatenate((
        left[:-fade],
        left[-fade:] * fade_out,
        np.zeros(pause - fade, dtype=np.float32),
        right[:fade] * fade_in,
        right[fade:],
    ))


def check_duration(text, seconds, label="Audio final"):
    words = _word_count(text)
    minimum = max(.55, words * .13)
    if not words or seconds <= 0 or seconds < minimum:
        raise ValueError(f"{label} probablement tronqué : {seconds:.2f} s pour {words} mots "
                         f"(minimum {minimum:.2f} s). Relancez la synthèse.")


def check_global_duration(text, seconds):
    words = _word_count(text)
    expected = words * .32
    minimum = expected * .60
    if not words or seconds <= 0 or seconds < minimum:
        raise ValueError(f"Audio final probablement tronqué : {seconds:.2f} s pour {words} mots "
                         f"(minimum global {minimum:.2f} s). Relancez la synthèse.")


def assemble(text, output, synthesize, speed=1.0, temperature=.5,
             comma_pause_ms=120, period_pause_ms=180):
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
                temp = min(1., temperature + .12 * attempt)
                try:
                    data = clean_audio(synthesize(sentence, temp))
                    check_duration(sentence, len(data) * max(1., speed) / RATE, label)
                    break
                except ValueError as exc:
                    print(f"{label} · essai {attempt+1} à {temp:.2f} : {exc}", flush=True)
                    if attempt == 2:
                        raise ValueError(f"{label} invalide après 3 essais : {exc}") from exc
            if joined is None:
                joined = data
            else:
                pause = period_pause_ms if sentence.endswith((".", "!", "?")) else comma_pause_ms
                joined = join_with_pause(joined, data, RATE * pause // 1000)
            print(f"{label} ({_word_count(sentence)} mots) : {len(data)/RATE:.2f} s", flush=True)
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
    parser.add_argument("--temperature", type=float, default=.5)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--comma-pause-ms", type=int, default=120)
    parser.add_argument("--period-pause-ms", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = (args.text or sys.stdin.buffer.read().decode("utf-8")).strip()
    if not text or not .3 <= args.temperature <= 1 or not .85 <= args.speed <= 1.25:
        parser.error("Expected text, temperature 0.3–1 and speed 0.85–1.25")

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
    reference = sf.info(ref)
    samples, sr = sf.read(ref, dtype="float32", always_2d=True,
                          frames=reference.samplerate * 5)
    prompt = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
    if prompt.numel() < sr or not torch.isfinite(prompt).all() or prompt.abs().max() < .001:
        raise ValueError("Invalid or silent reference")
    prompt = torchaudio.functional.resample(prompt, sr, 16000)
    engine = CosyVoice2(str(ROOT / "models/CosyVoice2-EU"), final=True, backbone="blanken")
    sampler = engine.model.llm.sampling
    top_p = {"warm": .8, "bright": .9, "calm": .7}[args.style]

    def sample(scores, *a, **kw):
        return sampler(scores / temperature, *a, top_p=top_p, **kw)

    engine.model.llm.sampling = sample
    prompt_text = ""
    temperature = args.temperature

    def synthesize(group, temp):
        nonlocal temperature
        temperature = temp
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        parts = []
        group = re.sub(r"\[breath\]|</?strong>", "", group, flags=re.I)
        group = re.sub(r"[«»\"]", "", group)
        group = re.sub(r"[,;:]+$", ".", group)
        if args.style == "bright":
            group = re.sub(r"(?<!\.)\.(?=\s|$)", " !", group)
        elif args.style == "calm":
            group = group.replace(" !", ".").replace("!", ".")
        # Enable text_frontend=True so French punctuation, hyphens and numbers normalize cleanly
        options = dict(speed=args.speed, text_frontend=True)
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
