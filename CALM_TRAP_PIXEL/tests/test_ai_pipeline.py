"""Phase 4 automated tests for AI pipeline, Part I CNN inference, and graceful fallbacks."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from ai.cnn_engine import CNNStressEngine, MockStressEngine
from ai.face_capture import FaceCapture
from ai.inference_adapter import InferenceAdapter
from ai.webcam import WebcamManager


def test_face_capture_handles_blank_frame_safely():
    fc = FaceCapture()
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    roi, box = fc.detect_and_preprocess(blank)
    assert roi is None
    assert box is None


def test_cnn_engine_loads_part1_model_and_predicts():
    engine = CNNStressEngine()
    assert engine.load() is True
    assert engine.is_loaded is True

    sample = np.random.rand(1, 48, 48, 1).astype(np.float32)
    label, conf, stress_prob = engine.predict(sample)
    assert label in ("Calm", "Stressed")
    assert 0.0 <= conf <= 1.0
    assert 0.0 <= stress_prob <= 1.0

    # Verify Flip TTA inference path
    engine.use_tta = True
    label_tta, conf_tta, stress_prob_tta = engine.predict(sample)
    assert label_tta in ("Calm", "Stressed")
    assert 0.0 <= conf_tta <= 1.0
    assert 0.0 <= stress_prob_tta <= 1.0


def test_cnn_engine_handles_missing_model_gracefully():
    engine = CNNStressEngine(model_path=Path("non_existent_model_12345.h5"))
    assert engine.load() is False
    assert engine.is_loaded is False
    assert "not found" in engine.error_message.lower()

    mock = MockStressEngine()
    label, conf, stress = mock.predict()
    assert label == "Calm" and conf == 1.0 and 0.0 <= stress < 0.30


def test_webcam_manager_handles_unavailable_camera():
    cam = WebcamManager(camera_index=99)
    assert cam.open() is False
    assert cam.is_opened is False
    assert cam.read_frame() is None
    cam.release()


def test_inference_adapter_simulation_and_fallback_never_fakes_cnn():
    adapter = InferenceAdapter(mode="SIMULATION")
    adapter.start()
    res = adapter.get_latest()
    assert res.source_mode == "SIMULATION"
    adapter.stop()

    # Fallback when model is missing must switch to SIMULATION, never CNN_WEBCAM
    fallback_adapter = InferenceAdapter(
        mode="WEBCAM",
        camera_index=99,
        model_path=Path("non_existent_model_12345.h5"),
    )
    fallback_adapter.start()
    import time
    time.sleep(0.3)
    res_fb = fallback_adapter.get_latest()
    assert res_fb.source_mode == "SIMULATION"
    fallback_adapter.stop()
