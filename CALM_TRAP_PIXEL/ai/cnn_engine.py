"""Part I CNN Stress Detection Engine (loaded once, backend-safe inference)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import numpy as np

import config


class CNNStressEngine:
    """Loads the trained Part I Keras .h5 CNN once and runs fast non-blocking inference."""

    def __init__(self, model_path: Optional[Path] = None, use_tta: bool = False) -> None:
        self.explicit_path = model_path
        self.resolved_path: Optional[Path] = None
        self.use_tta = bool(use_tta)
        self._model = None
        self._tf = None
        self.is_loaded = False
        self.error_message = ""

    @staticmethod
    def _find_default_model() -> Optional[Path]:
        for p in config.PART1_MODEL_CANDIDATES:
            if p.exists():
                return p
        return None

    def load(self) -> bool:
        """Load .h5 model once and warm up graph. Never raises on missing/corrupt model."""
        if self.explicit_path is not None:
            path = Path(self.explicit_path)
            if not path.exists():
                self.is_loaded = False
                self.error_message = f"Model file not found: {path}"
                return False
        else:
            path = self._find_default_model()
            if path is None:
                self.is_loaded = False
                self.error_message = "No Part I .h5 model found in configured paths."
                return False

        try:
            import tensorflow as tf

            self._tf = tf
            model = tf.keras.models.load_model(str(path), compile=False)
            dummy = np.zeros((1, config.CNN_INPUT_SIZE[0], config.CNN_INPUT_SIZE[1], 1), dtype=np.float32)
            _ = tf.keras.ops.convert_to_numpy(model(dummy, training=False))
            self._model = model
            self.resolved_path = path
            self.is_loaded = True
            self.error_message = ""
            return True
        except Exception as exc:
            self._model = None
            self.is_loaded = False
            self.error_message = f"Failed to load CNN model: {exc}"
            return False

    def predict(self, roi_batch: np.ndarray) -> Tuple[str, float, float]:
        """Run inference on (1, 48, 48, 1) float32 tensor.

        Returns (predicted_label, confidence, stress_probability).
        """
        if not self.is_loaded or self._model is None or self._tf is None:
            raise RuntimeError("CNNStressEngine.predict() called before model was loaded.")

        if self.use_tta:
            batch = np.concatenate([roi_batch, roi_batch[:, :, ::-1, :]], axis=0)
            preds = self._tf.keras.ops.convert_to_numpy(self._model(batch, training=False))
            probs = 0.5 * (preds[0] + preds[1])
        else:
            preds = self._tf.keras.ops.convert_to_numpy(self._model(roi_batch, training=False))
            probs = preds[0]

        class_id = int(np.argmax(probs))
        label = config.CNN_CLASS_LABELS.get(class_id, "Calm")
        confidence = float(probs[class_id])
        stress_prob = float(probs[1])
        return label, confidence, stress_prob


class MockStressEngine:
    """Explicitly labelled fallback adapter when no CNN model is available."""

    is_loaded = True

    def predict(self, _roi_batch: Optional[np.ndarray] = None) -> Tuple[str, float, float]:
        return "Calm", 1.0, 0.10
