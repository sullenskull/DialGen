"""Prepare a head-and-shoulders portrait without stretching the subject."""
import argparse
from pathlib import Path
from recipe import EXPORT, PRESETS, ROOT

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

TEMP = ROOT / "output" / "temp"
REFERENCE = TEMP / "prepared_ref.png"


def size(preset, width, height):
    if preset != "original":
        return PRESETS[preset]
    scale = 1080 / min(width, height)
    return tuple(round(x * scale / 2) * 2 for x in (width, height))


def detector(kind):
    face = kind == "face"
    name = "face_landmarker" if face else "pose_landmarker_full"
    path = ROOT / "models" / (name + ".task")
    if not path.exists():
        raise FileNotFoundError(f"Missing local MediaPipe model: {path}")
    base = mp.tasks.BaseOptions(model_asset_path=str(path))
    if face:
        return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=base))
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base))


def landmarks(image, face, pose):
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    faces = face.detect(frame).face_landmarks
    poses = pose.detect(frame).pose_landmarks
    if not faces or not poses or min(poses[0][i].visibility for i in (11, 12)) < 0.6:
        raise ValueError("Face or shoulders not clearly visible")
    points = faces[0] + poses[0][11:13]
    return np.array([(p.x * frame.width, p.y * frame.height) for p in points])


def frame_portrait(image, points, preset):
    h, w = image.shape[:2]
    width, height = size(preset, w, h)
    shoulders = points[-2:]
    face_height = points[152, 1] - points[10, 1]
    cx = (points[234, 0] + points[454, 0]) / 2
    top = points[10, 1] - 0.72 * face_height
    bottom = max(shoulders[:, 1]) + 0.56 * face_height
    left = min(shoulders[:, 0]) - face_height * 0.125
    right = max(shoulders[:, 0]) + face_height * 0.125
    # Fit the safe rectangle first, then move the crop towards the face.
    scale = min(width / (right - left), height / (bottom - top))
    x = np.clip(width / 2 - cx * scale, -scale * left, width - scale * right)
    y = np.clip(height * 0.435 - points[1, 1] * scale, -scale * top, height - scale * bottom)
    x = np.clip(x, min(0, width - w * scale), max(0, width - w * scale))
    y = np.clip(y, min(0, height - h * scale), max(0, height - h * scale))
    matrix = np.array([[scale, 0, x], [0, scale, y]], dtype=float)
    result = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_REPLICATE)
    # Feather only the extended margins; facial detail remains untouched.
    dx = np.maximum(x - np.arange(width), np.arange(width) - (x + w * scale))
    dy = np.maximum(y - np.arange(height), np.arange(height) - (y + h * scale))
    alpha = np.clip(np.maximum(dx[None, :], dy[:, None]) / 72, 0, 1).astype("float32")[:, :, None]
    blurred = cv2.resize(cv2.blur(cv2.resize(result, (width // 8, height // 8)), (9, 9)), (width, height))
    return np.rint(result * (1 - alpha) + blurred * alpha).astype("uint8")


def prepare(preset, source=None):
    if not source:
        for folder in (ROOT / "input", ROOT / "References"):
            files = [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
            if files:
                break
        if len(files) != 1:
            raise ValueError("Select one portrait with --image")
        source = files[0]
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Cannot read {source}")
    with detector("face") as face, detector("pose") as pose:
        points = landmarks(image, face, pose)
        result = frame_portrait(image, points, preset)
        check = landmarks(result, face, pose)
        if not (np.all(check[-2:, 0] > 0) and np.all(check[-2:, 0] < result.shape[1])):
            raise ValueError("Shoulders outside frame")
    TEMP.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(REFERENCE), result):
        raise OSError(REFERENCE)
    print(source.name, preset, result.shape[1::-1], "shoulders", check[-2:].round().tolist())
    return REFERENCE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--preset", choices=PRESETS, default=EXPORT["default_preset"])
    args = parser.parse_args()
    prepare(args.preset, args.image)
