"""Build a video of a hand writing in the air, so the tracking path can be
exercised without a camera.

A real hand photograph is moved along a scripted stroke trajectory and
composited onto a plain background.  MediaPipe then tracks it frame by frame,
exactly as it would track a live hand: the fingertip that draws the equation
comes from landmark detection, not from the script.  The script only decides
where the hand is; it never tells the engine where the fingertip is.
"""
from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import cv2
import numpy as np


def _sprite(path: str) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    # skin colour (YCrCb) is far more reliable than "not the corner colour"
    # when the photograph has a textured wall behind the hand
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[:, :, 1], ycc[:, :, 2]
    skin = ((cr > 132) & (cr < 182) & (cb > 74) & (cb < 132)).astype(np.uint8)
    if skin.mean() < 0.04:
        k = max(4, min(h, w) // 20)
        corners = np.concatenate([img[:k, :k].reshape(-1, 3), img[:k, -k:].reshape(-1, 3),
                                  img[-k:, :k].reshape(-1, 3), img[-k:, -k:].reshape(-1, 3)])
        background = np.median(corners.astype(np.float32), axis=0)
        skin = (np.linalg.norm(img.astype(np.float32) - background, axis=2) > 45).astype(np.uint8)
    mask = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == keep).astype(np.uint8)
    # fill holes: gaps between fingers and inside the palm are still hand
    filled = mask.copy()
    ff = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(filled, ff, (0, 0), 1)
    mask = mask | (1 - filled)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 0)
    return img, soft


def sprite_tip(path: str, model_path: str = "models/hand_landmarker.task") -> Tuple[float, float]:
    """Where the index fingertip sits inside a sprite, as a fraction of its size."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from mediapipe.tasks.python.vision import RunningMode

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=0.2)
    detector = vision.HandLandmarker.create_from_options(options)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    detector.close()
    if not result.hand_landmarks:
        return 0.5, 0.2
    tip = result.hand_landmarks[0][8]
    return float(tip.x), float(tip.y)


def _background(size: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    w, h = size
    grad = np.linspace(42, 20, h, dtype=np.float32)[:, None]
    frame = np.repeat(np.repeat(grad, w, axis=1)[:, :, None], 3, axis=2)
    tint = np.array([14.0, 6.0, -4.0], dtype=np.float32)
    frame = frame + tint
    noise = rng.normal(0, 2.2, (h, w, 1))
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
    return frame


def _paste(frame: np.ndarray, sprite: np.ndarray, mask: np.ndarray,
           tip_px: Tuple[float, float], point: Tuple[float, float]) -> None:
    sh, sw = sprite.shape[:2]
    x = int(round(point[0] - tip_px[0]))
    y = int(round(point[1] - tip_px[1]))
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + sw), min(fh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    patch = sprite[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    alpha = mask[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)][:, :, None]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (patch * alpha + region * (1 - alpha)).astype(np.uint8)


def _resample_path(points: Sequence[Tuple[float, float]], spacing: float) -> List[Tuple[float, float]]:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return [tuple(pts[0])] if len(pts) else []
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    if dist[-1] <= 1e-6:
        return [tuple(pts[0])]
    n = max(2, int(dist[-1] / spacing) + 1)
    target = np.linspace(0.0, dist[-1], n)
    return [(float(np.interp(t, dist, pts[:, 0])), float(np.interp(t, dist, pts[:, 1]))) for t in target]


def build(strokes: Sequence[Sequence[Tuple[float, float]]], out_path: str,
          hand_open: str, hand_closed: str, size: Tuple[int, int] = (1280, 720),
          fps: int = 30, speed: float = 520.0, pause_seconds: float = 0.45,
          sprite_height: float = 0.34, settle_frames: int = 6, seed: int = 3,
          model_path: str = "models/hand_landmarker.task",
          trace_out: str = "") -> str:
    """Render the hand writing `strokes` into an mp4."""
    rng = np.random.default_rng(seed)
    w, h = size
    open_img, open_mask = _sprite(hand_open)
    closed_img, closed_mask = _sprite(hand_closed)
    open_tip = sprite_tip(hand_open, model_path)
    closed_tip = sprite_tip(hand_closed, model_path)

    scale = sprite_height * h / open_img.shape[0]
    open_img = cv2.resize(open_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    open_mask = cv2.resize(open_mask, (open_img.shape[1], open_img.shape[0]))
    cscale = sprite_height * h / closed_img.shape[0]
    closed_img = cv2.resize(closed_img, None, fx=cscale, fy=cscale, interpolation=cv2.INTER_AREA)
    closed_mask = cv2.resize(closed_mask, (closed_img.shape[1], closed_img.shape[0]))

    open_tip_px = (open_tip[0] * open_img.shape[1], open_tip[1] * open_img.shape[0])
    closed_tip_px = (closed_tip[0] * closed_img.shape[1], closed_tip[1] * closed_img.shape[0])

    background = _background(size, rng)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("could not open a video writer (needs opencv with ffmpeg)")

    trace = []
    pause_frames = max(1, int(pause_seconds * fps))
    spacing = speed / fps
    total = 0
    start_point = strokes[0][0] if strokes and strokes[0] else (w / 2, h / 2)

    for index, stroke in enumerate(strokes):
        path = _resample_path(stroke, spacing)
        if not path:
            continue
        # lift the pen between symbols: the closed hand hovers at the start
        for _ in range(pause_frames if index else 0):
            frame = background.copy()
            _paste(frame, closed_img, closed_mask, closed_tip_px, path[0])
            writer.write(frame)
            trace.append({"frame": total, "point": list(path[0]), "pen": False})
            total += 1
        # hold still at the start of the stroke so the tracker locks on before
        # the hand starts moving
        for _ in range(settle_frames):
            frame = background.copy()
            _paste(frame, open_img, open_mask, open_tip_px, path[0])
            writer.write(frame)
            trace.append({"frame": total, "point": list(path[0]), "pen": True})
            total += 1
        for point in path:
            frame = background.copy()
            _paste(frame, open_img, open_mask, open_tip_px, point)
            writer.write(frame)
            trace.append({"frame": total, "point": list(point), "pen": True})
            total += 1
        for _ in range(pause_frames):
            frame = background.copy()
            _paste(frame, closed_img, closed_mask, closed_tip_px, path[-1])
            writer.write(frame)
            trace.append({"frame": total, "point": list(path[-1]), "pen": False})
            total += 1
    writer.release()
    if trace_out:
        import json
        with open(trace_out, "w") as fh:
            json.dump(trace, fh)
    return out_path
