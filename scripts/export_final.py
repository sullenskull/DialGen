"""Encode a generated portrait and verify timing, facial motion and mouth articulation."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from generate_video import PREROLL, RAW, audio_source, duration, video_trim
from prepare_images import REFERENCE, detector, size
from recipe import EXPORT, ROOT, video_options


def probe(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,profile,width,height,pix_fmt,avg_frame_rate,"
        "r_frame_rate,nb_frames,duration,sample_rate,bit_rate,start_time:format=duration,bit_rate,size",
        "-of", "json", str(path)
    ])
    return json.loads(data)


def check_motion(path, count):
    capture = cv2.VideoCapture(str(path))
    previous = None
    changes, gaps, eyes = [], [], []
    try:
        with detector("face") as face:
            for index in range(count):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Decode failure at frame {index}")
                h, w = frame.shape[:2]
                ratio = 720 / max(h, w)
                frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.face_landmarks:
                    raise ValueError(f"No face detected at frame {index}")
                pts = np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0])
                                for p in result.face_landmarks[0]])
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Compare the same coordinates on adjacent frames, following the face.
                if previous is not None:
                    delta = cv2.absdiff(previous, gray)
                    row = []
                    for region in ([10, 152, 234, 454], [61, 291, 0, 17]):
                        x, y, width, height = cv2.boundingRect(pts[region].astype("float32"))
                        roi = delta[max(0, y):y + height, max(0, x):x + width]
                        row.append(float(roi.mean()))
                    changes.append(row)
                previous = gray
                # Normalized landmark distances distinguish articulation from a pan.
                gaps.append(np.linalg.norm(pts[13] - pts[14]) / np.linalg.norm(pts[61] - pts[291]))
                eyes.append(np.linalg.norm(pts[159] - pts[145]) / np.linalg.norm(pts[33] - pts[133]))
    finally:
        capture.release()
    diff = np.array(changes)
    print(f"{count} frames, {len(diff)} adjacent pairs")
    for idx, label in enumerate(("face", "mouth")):
        print(f"{label} mean absolute change: mean={diff[:, idx].mean():.4f}, "
              f"min={diff[:, idx].min():.4f}, moving={np.count_nonzero(diff[:, idx])}")
    print(f"Lip opening range: {min(gaps):.4f} to {max(gaps):.4f}")
    print(f"Eyelid opening range: {min(eyes):.4f} to {max(eyes):.4f}")
    if not np.all(np.isfinite(diff) & (diff > 0)) or np.ptp(gaps) < 0.04:
        raise ValueError("Insufficient movement or articulation")


def export(preset, audio, fps, crf, audio_bitrate, output_name=None, preroll=PREROLL):
    with Image.open(REFERENCE) as reference:
        width, height = size(preset, *reference.size)
        if reference.size != (width, height):
            raise ValueError("Generate the matching preset before export")
    seconds = duration(audio)
    count = math.ceil(seconds * fps)
    raw = probe(RAW)["streams"][0]
    if (fps != 25 or not 0 <= preroll <= fps or int(raw["nb_frames"]) != count + preroll
            or Fraction(raw["avg_frame_rate"]) != fps or Fraction(raw["r_frame_rate"]) != fps
            or raw["width"] < width or raw["height"] < height):
        raise ValueError(f"Unexpected neural output: {raw}")
    name = output_name or f"final_{preset}_1080p.mp4"
    if Path(name).name != name or not name.endswith(".mp4"):
        raise ValueError("Expected an MP4 file name under output/")
    final = ROOT / "output" / name
    with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
        target = Path(tmp) / final.name
        # Resample the unprocessed Kokoro master once. No conditioning or lead-in.
        master = Path(tmp) / "mux_48k.wav"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(audio),
            "-ar", "48000", "-c:a", "pcm_s24le", str(master)
        ], check=True)
        print(f"Video: trim {preroll} frames at {fps} fps. Audio: clean 48 kHz, no trim.")
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(RAW), "-i", str(master),
            "-map", "0:v:0", "-map", "1:a:0", "-vf",
            video_trim(preroll, preroll + count) + f",crop={width}:{height},setsar=1",
            "-fps_mode", "passthrough", "-c:v", "libx264", "-profile:v", "high",
            "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2",
            "-movie_timescale", "48000", "-movflags", "+faststart", str(target)
        ], check=True)
        meta = probe(target)
        print(json.dumps(meta, indent=2))
        pts = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "packet=pts_time", "-of", "json", str(target)
        ]))["packets"]
        if sorted(Fraction(p["pts_time"]) for p in pts) != [Fraction(i, fps) for i in range(count)]:
            raise ValueError("Non-uniform video timestamps")
        print(f"PTS verified: {count} video frames at exactly 1/{fps} s")
        video, sound = meta["streams"]
        if not (video["codec_name"] == "h264" and video["profile"] == "High"
                and video["pix_fmt"] == "yuv420p" and (video["width"], video["height"]) == (width, height)
                and Fraction(video["avg_frame_rate"]) == Fraction(video["r_frame_rate"]) == fps
                and int(video["nb_frames"]) == count and sound["codec_name"] == "aac"
                and int(sound["sample_rate"]) == 48000
                and float(video["start_time"]) == float(sound["start_time"]) == 0
                and abs(float(sound["duration"]) - seconds) < 1 / 48000
                and abs(float(video["duration"]) - seconds) < 1 / fps):
            raise ValueError("Export validation failed")
        check_motion(target, count)
        target.replace(final)
    print(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    video_options(parser)
    parser.add_argument("--crf", type=int, default=EXPORT["crf"])
    parser.add_argument("--audio-bitrate", default=EXPORT["audio_bitrate"])
    parser.add_argument("--output-name")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--preroll-frames", type=int, choices=range(26), default=PREROLL)
    args = parser.parse_args()
    export(args.preset, audio_source(args.audio), args.fps, args.crf,
           args.audio_bitrate, args.output_name, args.preroll_frames)
