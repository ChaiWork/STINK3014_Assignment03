"""Haar Cascade face detection and Part I CNN input preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

import config


class FaceCapture:
    """Detects the primary frontal face and preprocesses it to (1, 48, 48, 1) float32."""

    def __init__(self, cascade_path: Optional[Path] = None) -> None:
        resolved = self._resolve_cascade(cascade_path)
        self.cascade = cv2.CascadeClassifier(str(resolved)) if resolved is not None else None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @staticmethod
    def _resolve_cascade(explicit: Optional[Path]) -> Optional[Path]:
        if explicit is not None and explicit.exists():
            return explicit
        for p in config.PART1_CASCADE_CANDIDATES:
            if p.exists():
                return p
        fallback = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        return fallback if fallback.exists() else None

    def detect_and_preprocess(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """Return ((1, 48, 48, 1) normalized tensor, (x, y, w, h)) or (None, None)."""
        if self.cascade is None or self.cascade.empty() or frame_bgr is None or frame_bgr.size == 0:
            return None, None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = self._clahe.apply(gray)
        faces = self.cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(40, 40),
        )
        if len(faces) == 0:
            return None, None

        # Pick largest detected face
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        roi = gray[y : y + h, x : x + w]
        if roi.size == 0:
            return None, None

        roi_resized = cv2.resize(roi, config.CNN_INPUT_SIZE)
        roi_batch = (roi_resized.astype(np.float32) / 255.0).reshape(
            1, config.CNN_INPUT_SIZE[0], config.CNN_INPUT_SIZE[1], 1
        )
        return roi_batch, (int(x), int(y), int(w), int(h))
