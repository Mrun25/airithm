"""Hand tracking: MediaPipe landmarks in, a fingertip and a pen state out.

Two pen gestures are supported.  `index` treats an extended index finger as
pen down (the natural way to write in the air).  `pinch` uses thumb-to-index
distance, which works whatever the rest of the hand is doing.  Both use
hysteresis so the pen does not chatter on the threshold.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_MODEL = "models/hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


@dataclass
class HandSample:
    """What the tracker knows about the hand in one frame."""
    tip: Optional[Tuple[float, float]]
    pen_down: bool
    landmarks: Optional[np.ndarray] = None
    handedness: str = ""


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))


class HandTracker:
    """Thin wrapper over MediaPipe's HandLandmarker with gesture hysteresis."""

    def __init__(self, model_path: str = DEFAULT_MODEL, gesture: str = "index",
                 max_hands: int = 1, detection_confidence: float = 0.4,
                 tracking_confidence: float = 0.4, index_on: float = 1.10,
                 index_off: float = 0.95, pinch_on: float = 0.34, pinch_off: float = 0.46):
        if gesture not in ("index", "pinch"):
            raise ValueError("gesture must be 'index' or 'pinch'")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"hand landmarker model missing at {model_path}; run: "
                f"python -m airmath.cli download-data")
        from mediapipe.tasks.python import BaseOptions, vision
        from mediapipe.tasks.python.vision import RunningMode

        self._mp_vision = vision
        self.gesture = gesture
        self.index_on, self.index_off = index_on, index_off
        self.pinch_on, self.pinch_off = pinch_on, pinch_off
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._down = False

    # -- geometry ----------------------------------------------------------
    @staticmethod
    def index_ratio(landmarks: np.ndarray) -> float:
        """How far the index tip reaches compared with its middle joint."""
        return _dist(landmarks[8], landmarks[0]) / max(_dist(landmarks[6], landmarks[0]), 1e-6)

    @staticmethod
    def pinch_ratio(landmarks: np.ndarray) -> float:
        return _dist(landmarks[4], landmarks[8]) / max(_dist(landmarks[9], landmarks[0]), 1e-6)

    def _pen_state(self, landmarks: np.ndarray) -> bool:
        if self.gesture == "index":
            ratio = self.index_ratio(landmarks)
            if self._down:
                self._down = ratio > self.index_off
            else:
                self._down = ratio > self.index_on
        else:
            ratio = self.pinch_ratio(landmarks)
            if self._down:
                self._down = ratio < self.pinch_off
            else:
                self._down = ratio < self.pinch_on
        return self._down

    # -- per frame ---------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandSample:
        import mediapipe as mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int(timestamp_ms))
        if not result.hand_landmarks:
            self._down = False
            return HandSample(tip=None, pen_down=False)
        hand = result.hand_landmarks[0]
        h, w = frame_bgr.shape[:2]
        landmarks = np.array([[lm.x * w, lm.y * h, lm.z] for lm in hand], dtype=np.float64)
        tip = (float(landmarks[8][0]), float(landmarks[8][1]))
        pen_down = self._pen_state(landmarks)
        label = ""
        if result.handedness and result.handedness[0]:
            label = result.handedness[0][0].category_name
        return HandSample(tip=tip, pen_down=pen_down, landmarks=landmarks, handedness=label)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


# ------------------------------------------------------------------ sources
class FrameSource:
    """Yields (frame, HandSample) pairs."""

    def __iter__(self) -> Iterator[Tuple[np.ndarray, HandSample]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class VideoSource(FrameSource):
    """A webcam (index >= 0) or a video file (path)."""

    def __init__(self, source=0, gesture: str = "index", model_path: str = DEFAULT_MODEL,
                 stride: int = 1, max_frames: Optional[int] = None):
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"could not open video source {source!r}")
        self.tracker = HandTracker(model_path=model_path, gesture=gesture)
        self.stride = max(1, int(stride))
        self.max_frames = max_frames
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def __iter__(self):
        idx = 0
        emitted = 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            if idx % self.stride == 0:
                timestamp = int(1000.0 * idx / max(self.fps, 1e-6))
                yield frame, self.tracker.detect(frame, timestamp)
                emitted += 1
                if self.max_frames and emitted >= self.max_frames:
                    break
            idx += 1

    def close(self) -> None:
        self.capture.release()
        self.tracker.close()


class ScriptedSource(FrameSource):
    """Deterministic fingertip source: no camera, no MediaPipe.

    Used by the tests and by `--source script`, so the whole drawing,
    segmentation, recognition and evaluation path can be exercised without a
    hand in front of a lens.
    """

    def __init__(self, strokes: Sequence[Sequence[Tuple[float, float]]],
                 size: Tuple[int, int] = (1280, 720), fps: int = 25,
                 points_per_frame: int = 4, pause_frames: int = 8,
                 pen_up_between: bool = True):
        self.strokes = [list(map(tuple, s)) for s in strokes]
        self.width, self.height = size
        self.fps = fps
        self.points_per_frame = points_per_frame
        self.pause_frames = pause_frames
        self.pen_up_between = pen_up_between

    def __iter__(self):
        frame = self._background()
        for stroke_index, stroke in enumerate(self.strokes):
            if self.pen_up_between and stroke_index > 0:
                for _ in range(self.pause_frames):
                    yield self._frame(frame, None, False), HandSample(tip=None, pen_down=False)
            for i in range(0, len(stroke), self.points_per_frame):
                chunk = stroke[i:i + self.points_per_frame]
                for point in chunk:
                    yield self._frame(frame, point, True), HandSample(tip=point, pen_down=True)
            last = stroke[-1]
            for _ in range(self.pause_frames):
                yield self._frame(frame, last, False), HandSample(tip=last, pen_down=False)

    def _background(self) -> np.ndarray:
        frame = np.zeros((self.height, self.width, 3), np.uint8)
        grad = np.linspace(28, 12, self.height).astype(np.uint8)
        frame[:, :] = grad[:, None, None]
        return frame

    def _frame(self, base: np.ndarray, point, down: bool) -> np.ndarray:
        frame = base.copy()
        if point is not None:
            colour = (60, 200, 255) if down else (110, 110, 110)
            cv2.circle(frame, (int(point[0]), int(point[1])), 12, colour, 2, lineType=cv2.LINE_AA)
        return frame
