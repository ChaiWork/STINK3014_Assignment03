"""Biofeedback coordinator linking stress predictions to gameplay constraints and alerts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

from ai.stress_processor import StressProcessor
from biofeedback.audio_alerts import BiofeedbackAudioAlerts
from biofeedback.difficulty import (
    compute_hazard_speed,
    compute_hint_visibility,
    compute_screen_shake,
    compute_tunnel_vision,
)


@dataclass
class BiofeedbackSnapshot:
    stress_intensity: float = 0.0
    tier: str = "CALM"
    tunnel_vision: float = 0.0
    hazard_speed: float = 1.0
    shake_magnitude: float = 0.0
    hint_visibility: float = 1.0
    predicted_label: str = "Calm"
    confidence: float = 1.0
    source_mode: str = "SIMULATION"
    alert_active: bool = False
    flash_timer: float = 0.0
    notice_text: str = ""


class BiofeedbackController:
    """Manages Simulation Mode, Webcam/CNN Mode inputs, smoothing, constraints, and alerts."""

    def __init__(self, audio_enabled: bool = True) -> None:
        self.processor = StressProcessor()
        self.alerts = BiofeedbackAudioAlerts(enabled=audio_enabled)
        self.simulated_stress: float = 0.15
        self._flash_timer = 0.0
        self._notice_timer = 0.0
        self._notice_text = ""

    def set_simulated_stress(self, value: float) -> None:
        self.simulated_stress = max(0.0, min(1.0, float(value)))

    def toggle_mute(self) -> bool:
        self.alerts.muted = not self.alerts.muted
        return self.alerts.muted

    def update(
        self,
        dt: float,
        external_prediction: Optional[Tuple[Optional[float], str, float, str]] = None,
    ) -> BiofeedbackSnapshot:
        """Update biofeedback state.

        external_prediction: optional (raw_stress_prob, predicted_label, confidence, source_mode).
        If None, uses Simulation Mode target.
        """
        if external_prediction is not None:
            raw_prob, label, conf, mode = external_prediction
        else:
            raw_prob = self.simulated_stress
            label = "Stressed" if raw_prob >= 0.50 else "Calm"
            conf = raw_prob if raw_prob >= 0.50 else (1.0 - raw_prob)
            mode = "SIMULATION"

        stress, tier, escalated = self.processor.process(
            raw_stress_prob=raw_prob,
            dt=dt,
            predicted_label=label,
            confidence=conf,
            source_mode=mode,
        )

        tunnel_vision = compute_tunnel_vision(stress)
        hazard_speed = compute_hazard_speed(stress)
        shake_magnitude = compute_screen_shake(stress)
        hint_visibility = compute_hint_visibility(stress)

        if self._flash_timer > 0.0:
            self._flash_timer = max(0.0, self._flash_timer - dt)
        if self._notice_timer > 0.0:
            self._notice_timer = max(0.0, self._notice_timer - dt)
            if self._notice_timer <= 0.0:
                self._notice_text = ""

        now = time.perf_counter()
        if escalated:
            self.alerts.trigger(tier, now)
            self._flash_timer = 0.85
            self._notice_timer = 2.0
            self._notice_text = (
                "! CRITICAL STRESS - MAX HAZARD SPEED !"
                if tier == "CRITICAL"
                else "ELEVATED STRESS - HAZARDS ACCELERATING"
            )
        elif tier == "CRITICAL":
            self.alerts.trigger(tier, now)

        return BiofeedbackSnapshot(
            stress_intensity=stress,
            tier=tier,
            tunnel_vision=tunnel_vision,
            hazard_speed=hazard_speed,
            shake_magnitude=shake_magnitude,
            hint_visibility=hint_visibility,
            predicted_label=self.processor.predicted_label,
            confidence=self.processor.confidence,
            source_mode=self.processor.source_mode,
            alert_active=(tier == "CRITICAL"),
            flash_timer=self._flash_timer,
            notice_text=self._notice_text,
        )

    def reset(self) -> None:
        self.processor.reset()
        self._flash_timer = 0.0
        self._notice_timer = 0.0
        self._notice_text = ""
