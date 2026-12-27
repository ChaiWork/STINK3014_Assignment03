"""Thread-safe asynchronous AI inference adapter supporting SIMULATION, WEBCAM, and DEMO modes."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

from ai.cnn_engine import CNNStressEngine
from ai.face_capture import FaceCapture
from ai.webcam import WebcamManager


@dataclass
class InferenceResult:
    raw_stress_prob: Optional[float] = 0.15
    predicted_label: str = "Calm"
    confidence: float = 1.0
    source_mode: str = "SIMULATION"  # SIMULATION, CNN_WEBCAM, LOADING_CNN
    face_detected: bool = False
    face_box: Optional[Tuple[int, int, int, int]] = None
    status_message: str = "Simulation Mode"


class InferenceAdapter:
    """Runs OpenCV capture + Part I CNN inference in a background daemon thread."""

    def __init__(
        self,
        mode: str = "DEMO",
        camera_index: int = 0,
        inference_hz: float = 8.0,
        model_path: Optional[Path] = None,
    ) -> None:
        self.requested_mode = mode.upper()
        self.active_mode = "SIMULATION" if self.requested_mode == "SIMULATION" else "WEBCAM"
        self.camera_index = int(camera_index)
        self.inference_interval = 1.0 / max(1.0, float(inference_hz))

        self.engine = CNNStressEngine(model_path=model_path)
        self.webcam = WebcamManager(camera_index=self.camera_index)
        self.face_capture = FaceCapture()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest = InferenceResult(
            source_mode="SIMULATION" if self.active_mode == "SIMULATION" else "LOADING_CNN",
            status_message="Simulation Mode" if self.active_mode == "SIMULATION" else "Starting Webcam + CNN...",
        )
        self._preview_frame: Optional[np.ndarray] = None

    def start(self) -> None:
        if self.active_mode == "SIMULATION":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.webcam.release()

    def set_mode(self, mode: str) -> str:
        target = mode.upper()
        if target not in ("SIMULATION", "WEBCAM"):
            return self.active_mode
        if target == "SIMULATION":
            self.active_mode = "SIMULATION"
            with self._lock:
                self._latest = InferenceResult(
                    raw_stress_prob=None,
                    predicted_label="Simulated",
                    confidence=1.0,
                    source_mode="SIMULATION",
                    status_message="Simulation Mode (Keys 1-4, 0)",
                )
        else:
            self.active_mode = "WEBCAM"
            with self._lock:
                self._latest.source_mode = "LOADING_CNN"
                self._latest.status_message = "Initializing Webcam + CNN..."
            self.start()
        return self.active_mode

    def toggle_mode(self) -> str:
        return self.set_mode("SIMULATION" if self.active_mode == "WEBCAM" else "WEBCAM")

    def toggle_tta(self) -> bool:
        self.engine.use_tta = not self.engine.use_tta
        return self.engine.use_tta

    def get_latest(self) -> InferenceResult:
        with self._lock:
            return InferenceResult(
                raw_stress_prob=self._latest.raw_stress_prob,
                predicted_label=self._latest.predicted_label,
                confidence=self._latest.confidence,
                source_mode=self._latest.source_mode,
                face_detected=self._latest.face_detected,
                face_box=self._latest.face_box,
                status_message=self._latest.status_message,
            )

    def get_preview_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._preview_frame is None:
                return None
            return self._preview_frame.copy()

    def _fallback_to_simulation(self, reason: str) -> None:
        self.active_mode = "SIMULATION"
        with self._lock:
            self._latest = InferenceResult(
                raw_stress_prob=None,
                predicted_label="Simulated",
                confidence=1.0,
                source_mode="SIMULATION",
                face_detected=False,
                face_box=None,
                status_message=reason,
            )
            self._preview_frame = None

    def _worker_loop(self) -> None:
        if not self.engine.is_loaded:
            ok_model = self.engine.load()
            if not ok_model:
                self._fallback_to_simulation(f"CNN unavailable -> Simulation ({self.engine.error_message})")
                return

        if not self.webcam.is_opened:
            ok_cam = self.webcam.open()
            if not ok_cam:
                self._fallback_to_simulation("Webcam unavailable -> Simulation Mode")
                return

        while not self._stop_event.is_set():
            if self.active_mode != "WEBCAM":
                time.sleep(0.1)
                continue

            t0 = time.perf_counter()
            frame = self.webcam.read_frame()
            if frame is None:
                self._fallback_to_simulation("Webcam read failed -> Simulation Mode")
                break

            # Mirror webcam horizontally so live preview feels natural
            frame = cv2.flip(frame, 1)

            roi_batch, box = self.face_capture.detect_and_preprocess(frame)
            prev_w, prev_h = 200, 150
            interp = cv2.INTER_AREA if frame.shape[1] >= prev_w else cv2.INTER_LINEAR
            preview = cv2.resize(frame, (prev_w, prev_h), interpolation=interp)
            scale_x = float(prev_w) / float(frame.shape[1])
            scale_y = float(prev_h) / float(frame.shape[0])

            if roi_batch is not None and box is not None:
                label, conf, stress_prob = self.engine.predict(roi_batch)
                x, y, w, h = box
                color = (0, 210, 0) if label == "Calm" else (0, 0, 240)
                cv2.rectangle(
                    preview,
                    (int(x * scale_x), int(y * scale_y)),
                    (int((x + w) * scale_x), int((y + h) * scale_y)),
                    color,
                    2,
                )
                result = InferenceResult(
                    raw_stress_prob=stress_prob,
                    predicted_label=label,
                    confidence=conf,
                    source_mode="CNN_WEBCAM",
                    face_detected=True,
                    face_box=box,
                    status_message="Live CNN Active",
                )
            else:
                result = InferenceResult(
                    raw_stress_prob=None,
                    predicted_label="NoFace",
                    confidence=0.0,
                    source_mode="CNN_WEBCAM",
                    face_detected=False,
                    face_box=None,
                    status_message="No face detected",
                )

            with self._lock:
                self._latest = result
                self._preview_frame = preview

            elapsed = time.perf_counter() - t0
            sleep_for = max(0.01, self.inference_interval - elapsed)
            self._stop_event.wait(sleep_for)
