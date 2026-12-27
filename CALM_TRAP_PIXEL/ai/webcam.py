"""Non-blocking OpenCV webcam capture wrapper with graceful failure handling."""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np


class WebcamManager:
    """Manages OpenCV VideoCapture lifecycle safely."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self._cap: Optional[cv2.VideoCapture] = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> bool:
        self.release()
        try:
            cap = cv2.VideoCapture(self.camera_index)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._cap = None
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap = cap
            return True
        except Exception:
            self._cap = None
            return False

    def read_frame(self) -> Optional[np.ndarray]:
        if not self.is_opened:
            return None
        try:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            return frame
        except Exception:
            return None

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
