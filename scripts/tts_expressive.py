"""Isolated CUDA worker for French CosyVoice2-EU synthesis."""
import argparse
import os
from pathlib import Path
import re
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "assets/voices"
STYLES = ("warm", "bright", "calm")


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
    parts = []
    chunks = (part for line in re.split(r"(?<=[.!?])\s+", text)
              for part in textwrap.wrap(line, width=280, break_on_hyphens=False))
    groups = []
    for sentence in chunks:
        if not re.search(r"[A-Za-zÀ-ÿ0-9]", sentence):
            continue
        if groups and len(groups[-1]) + len(sentence) < 280:
            groups[-1] += " " + sentence
        else:
            groups.append(sentence)
    # This checkpoint sometimes reads free-form style instructions aloud.
    # Use the actual reference transcript when present and never prepend directions.
    transcript = ref.with_suffix(".txt")
    prompt_text = transcript.read_text(encoding="utf-8").strip() if transcript.exists() else ""
    for group in groups:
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
    wav = torch.cat(parts)
    if not torch.isfinite(wav).all() or wav.abs().max() < .001:
        raise RuntimeError("Invalid or silent synthesized audio")
    wav = torchaudio.functional.resample(wav, engine.sample_rate, 24000)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    sf.write(args.output, (wav / max(1., wav.abs().max().item() / .97)).numpy(), 24000, subtype="PCM_16")


if __name__ == "__main__":
    main()
