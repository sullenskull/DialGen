"""Run Wan InfiniteTalk and RealESRGAN through the local ComfyUI API."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request
import wave

from PIL import Image

from recipe import RECIPE, ROOT, local_open, video_options
from prepare_images import TEMP, prepare

COMFY = ROOT / "ComfyUI"
API = "http://127.0.0.1:8188/api"
GRAPH = ROOT / "workflows/audio_driven_1080p.json"
RAW = TEMP / "raw_video.mp4"
PREROLL = RECIPE["facial"]["preroll_frames"]
ANALYSIS = TEMP / "analysis_16k.wav"


def audio_source(path):
    if path:
        return path.resolve()
    matches = list(TEMP.glob("*/translated_speech_fr.wav"))
    if (TEMP / "translated_speech_fr.wav").exists():
        matches.append(TEMP / "translated_speech_fr.wav")
    if len(matches) != 1:
        raise ValueError("Select exactly one French WAV with --audio")
    return matches[0]


def duration(audio):
    with wave.open(str(audio)) as f:
        if f.getframerate() != 24000 or f.getnchannels() != 1 or not f.getnframes():
            raise ValueError("Expected a non-empty 24 kHz mono WAV")
        return f.getnframes() / f.getframerate()


def api(endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(API + endpoint, data, {"Content-Type": "application/json"})
    try:
        with local_open(request, timeout=60) as response:
            return json.loads(response.read() or b"{}")
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc


@contextmanager
def server(log=None):
    child = None
    try:
        try:
            api("/system_stats")
        except URLError:
            child = subprocess.Popen([
                sys.executable, "-u", str(COMFY / "main.py"), "--listen", "127.0.0.1",
                "--port", "8188", "--offline", "--disable-auto-launch", "--disable-dynamic-vram",
                "--preview-method", "none",
            ], cwd=COMFY, stdout=log, stderr=subprocess.STDOUT)
            for _ in range(120):
                if child.poll() is not None:
                    raise RuntimeError("ComfyUI exited during startup")
                try:
                    api("/system_stats")
                    break
                except URLError:
                    time.sleep(1)
            else:
                raise TimeoutError("ComfyUI startup")
        print(api("/system_stats")["devices"][0]["name"])
        yield
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


def submit(graph):
    job = api("/prompt", {"prompt": graph})["prompt_id"]
    start = time.monotonic()
    while True:
        record = api("/history/" + job).get(job)
        if record:
            status = record["status"]
            if status["status_str"] != "success":
                for event, details in status["messages"]:
                    if event == "execution_error":
                        raise RuntimeError(f"{details['node_type']}: {details['exception_message']}")
                raise RuntimeError(str(status))
            return record["outputs"]
        if time.monotonic() - start > 6 * 3600:
            raise TimeoutError(job)
        time.sleep(1)


def analysis_audio(audio, count, fps, preroll=PREROLL):
    """Keep the original timeline. Only Wav2Vec gets compression and pre-roll."""
    if fps != 25 or not 0 <= preroll <= fps:
        raise ValueError("Use 25 fps and 0 to 25 lead-in frames")
    silence = preroll * 16000 // fps
    samples = count * 16000 // fps
    filters = ("acompressor=threshold=0.1:ratio=1.8:attack=6:release=65:makeup=1.4,"
               "dynaudnorm=framelen=80:gausssize=7:peak=0.94:maxgain=3,"
               f"aresample=16000,adelay={silence}S:all=1,apad=whole_len={samples}")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(audio),
                    "-af", filters, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(ANALYSIS)], check=True)
    with wave.open(str(ANALYSIS)) as src:
        if (src.getparams()[:4] != (1, 2, 16000, samples)
                or any(src.readframes(silence)) or not any(src.readframes(samples))):
            raise ValueError("Invalid Wav2Vec PCM timing or silent track")
    print(f"Wav2Vec: {samples} samples, {silence} leading zeros; {filters}")
    return ANALYSIS


def log_workflow(stage):
    template = json.loads(GRAPH.read_text(encoding="utf-8"))
    for key, node in stage.items():
        original = template.get(key, {}).get("inputs", {})
        for field, value in node["inputs"].items():
            old = original.get(field)
            if old != value or key in ("4", "6", "8", "9", "14"):
                change = f"{old!r} -> " if old != value else ""
                print(f"[API] {key} {node['class_type']}.{field}: {change}{value!r}")


def animate(graph, work, reference, audio, count, fps):
    # Stream each generated window to disk instead of retaining the entire
    # 1080p float tensor alongside the 14B model in system memory.
    stage = {key: value for key, value in graph.items() if int(key) <= 15}
    shutil.copyfile(reference, work / reference.name)
    stage["1"]["inputs"]["image"] = f"{work.name}/{reference.name}"
    shutil.copyfile(audio, work / audio.name)
    stage["2"]["inputs"]["audio"] = f"{work.name}/{audio.name}"
    with Image.open(reference) as image:
        width, height = (math.ceil(n / 32) * 16 for n in image.size)
    stage["6"]["inputs"].update(width=width, height=height, output_path=str(work))
    stage["8"]["inputs"].update(num_frames=count, fps=fps)
    stage["path"] = {"class_type": "PreviewAny", "inputs": {"source": ["15", 1]}}
    print(f"InfiniteTalk: {width}x{height}, {count} frames at {fps} fps")
    log_workflow(stage)
    submit(stage)
    (TEMP / "applied_workflow.json").write_text(json.dumps(stage, indent=2), encoding="utf-8")
    frames = sorted(work.glob("*_infinitetalk_output/frame_*.png"))
    if len(frames) < count or any(p.name != f"frame_{i:05}.png" for i, p in enumerate(frames)):
        raise ValueError(f"Incomplete InfiniteTalk output: {len(frames)} frames")
    # Discard only the unused tail of the final temporal window.
    return frames[:count]


def upscale(graph, frames, dest):
    stage = {k: graph[k] for k in ("17", "18", "19")}
    source = None
    for i, frame in enumerate(frames):
        relative = frame.relative_to(COMFY / "input").as_posix()
        stage[f"load{i}"] = {"class_type": "LoadImage", "inputs": {"image": relative}}
        current = [f"load{i}", 0]
        if source:
            stage[f"batch{i}"] = {"class_type": "ImageBatch",
                                 "inputs": {"image1": source, "image2": current}}
            current = [f"batch{i}", 0]
        source = current
    stage["18"]["inputs"]["image"] = source
    stage["19"]["inputs"]["filename_prefix"] = dest.name + "/frame"
    print(f"[API] 16 replaced by {len(frames)} frame loads; 17 {stage['17']['inputs']} "
          f"-> 18 {stage['18']['inputs']} -> 19 {stage['19']['inputs']}")
    results = submit(stage)["19"]["images"]
    if len(results) != len(frames):
        raise ValueError("RealESRGAN frame count mismatch")
    for result in results:
        file = dest / Path(result["filename"]).name
        with Image.open(file) as im, Image.open(frames[0]) as original:
            if im.size != tuple(2 * v for v in original.size):
                raise ValueError("Expected a neural 2x upscale")
        yield file


def encode(graph, frames, dest, fps):
    # Keep RGB lossless until the single distribution encode.
    output = dest / "raw.mp4"
    command = ["ffmpeg", "-v", "error", "-xerror", "-f", "image2pipe", "-framerate", str(fps),
               "-c:v", "png", "-i", "-", "-c:v", "libx264rgb", "-crf", "0",
               "-preset", "veryfast", "-an", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for start in range(0, len(frames), 12):
                batch = frames[start:start + 12]
                for path in upscale(graph, batch, dest):
                    with path.open("rb") as f:
                        shutil.copyfileobj(f, encoder.stdin)
                    path.unlink()
                print(f"RealESRGAN: {start + len(batch)}/{len(frames)}")
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Lossless video encoding failed")
    output.replace(RAW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    video_options(parser)
    facial = RECIPE["facial"]
    parser.add_argument("--motion-scale", type=float, default=facial["motion_scale"])
    parser.add_argument("--lip-sync-weight", type=float, default=facial["lip_sync_weight"])
    parser.add_argument("--text-cfg", type=float, default=facial["text_cfg"])
    parser.add_argument("--positive-prompt", default=facial["positive_prompt"])
    parser.add_argument("--negative-prompt", default=facial["negative_prompt"])
    parser.add_argument("--preroll-frames", type=int, choices=range(26), default=PREROLL)
    args = parser.parse_args()
    if not (0.1 <= args.motion_scale <= 2 and 0.5 <= args.lip_sync_weight <= 5 and 1 <= args.text_cfg <= 7):
        parser.error("Expected motion 0.1..2, lip sync 0.5..5, text CFG 1..7")
    fps = args.fps
    audio = audio_source(args.audio)
    count = math.ceil(duration(audio) * fps) + args.preroll_frames
    analysis = analysis_audio(audio, count, fps, args.preroll_frames)
    reference = prepare(args.preset, args.image)
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    # Keep visual reference guidance independent of text conditioning.
    restraint = 1 - args.motion_scale
    graph["4"]["inputs"]["strength_1"] = 1 + 0.3 * restraint
    graph["14"]["inputs"]["cfg"] = args.text_cfg
    graph["8"]["inputs"]["audio_scale"] = args.lip_sync_weight
    graph["9"]["inputs"].update(positive_prompt=args.positive_prompt,
                                  negative_prompt=args.negative_prompt)
    print(f"motion={args.motion_scale}, audio_scale={args.lip_sync_weight}, "
          f"cfg={args.text_cfg}, image strength={1 + 0.3 * restraint}")
    with server(), tempfile.TemporaryDirectory(dir=COMFY / "input") as work, \
            tempfile.TemporaryDirectory(dir=COMFY / "output") as dest:
        frames = animate(graph, Path(work), reference, analysis, count, fps)
        encode(graph, frames, Path(dest), fps)
    print(RAW)


if __name__ == "__main__":
    main()
