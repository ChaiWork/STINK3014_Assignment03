"""Temporal stress smoothing, hysteresis, and tier classification."""

from __future__ import annotations

from typing import Optional, Tuple
import config


class StressSmoothing:
    """Combines Exponential Moving Average (EMA) with rate-limited ramping."""

    def __init__(
        self,
        ema_alpha: float = 0.25,
        rise_rate: float = 0.55,
        recovery_rate: float = 0.45,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.rise_rate = float(rise_rate)
        self.recovery_rate = float(recovery_rate)
        self.ema_value = 0.0
        self.smoothed_value = 0.0

    def update(self, raw_value: float, dt: float) -> float:
        raw = max(0.0, min(1.0, float(raw_value)))
        self.ema_value = self.ema_alpha * raw + (1.0 - self.ema_alpha) * self.ema_value
        return self._step_toward(self.ema_value, dt)

    def update_missing(self, dt: float) -> float:
        """Gracefully recover toward calm when webcam/CNN prediction is temporarily missing."""
        self.ema_value = max(0.0, self.ema_value - self.recovery_rate * 0.5 * dt)
        return self._step_toward(self.ema_value, dt)

    def _step_toward(self, target: float, dt: float) -> float:
        dt = max(0.0, min(dt, 0.1))
        diff = target - self.smoothed_value
        if diff > 0:
            step = min(diff, self.rise_rate * dt)
        else:
            step = max(diff, -self.recovery_rate * dt)
        self.smoothed_value = max(0.0, min(1.0, self.smoothed_value + step))
        return self.smoothed_value

    def reset(self) -> None:
        self.ema_value = 0.0
        self.smoothed_value = 0.0


class StressProcessor:
    """Maps raw stress probability into smoothed intensity [0..1] and hysteresis-guarded tiers."""

    TIER_ORDER = {"CALM": 0, "ELEVATED": 1, "CRITICAL": 2}

    def __init__(
        self,
        smoothing: Optional[StressSmoothing] = None,
        hysteresis: float = 0.03,
    ) -> None:
        self.smoothing = smoothing or StressSmoothing()
        self.hysteresis = float(hysteresis)
        self.stress_intensity = 0.0
        self.tier = "CALM"
        self.activation_duration = 0.0
        self.recovery_duration = 0.0
        self.predicted_label = "Calm"
        self.confidence = 1.0
        self.source_mode = "SIMULATION"

    def _classify_with_hysteresis(self, value: float) -> str:
        calm_exit = config.STRESS_CALM_MAX
        calm_enter = config.STRESS_CALM_MAX - self.hysteresis
        crit_enter = config.STRESS_CRITICAL_MIN
        crit_exit = config.STRESS_CRITICAL_MIN - self.hysteresis

        if self.tier == "CALM":
            if value >= crit_enter:
                return "CRITICAL"
            if value >= calm_exit:
                return "ELEVATED"
            return "CALM"

        if self.tier == "ELEVATED":
            if value >= crit_enter:
                return "CRITICAL"
            if value < calm_enter:
                return "CALM"
            return "ELEVATED"

        # Currently CRITICAL
        if value < calm_enter:
            return "CALM"
        if value < crit_exit:
            return "ELEVATED"
        return "CRITICAL"

    def process(
        self,
        raw_stress_prob: Optional[float],
        dt: float,
        predicted_label: str = "Calm",
        confidence: float = 1.0,
        source_mode: str = "SIMULATION",
    ) -> Tuple[float, str, bool]:
        """Update smoothed stress & tier. Returns (stress_intensity, tier, tier_escalated)."""
        self.source_mode = source_mode
        if raw_stress_prob is None:
            self.stress_intensity = self.smoothing.update_missing(dt)
            self.predicted_label = "NoFace"
            self.confidence = 0.0
        else:
            self.stress_intensity = self.smoothing.update(raw_stress_prob, dt)
            self.predicted_label = predicted_label
            self.confidence = max(0.0, min(1.0, float(confidence)))

        prev_tier = self.tier
        self.tier = self._classify_with_hysteresis(self.stress_intensity)

        if self.tier == "CALM":
            self.recovery_duration += dt
            self.activation_duration = 0.0
        else:
            self.activation_duration += dt
            self.recovery_duration = 0.0

        tier_escalated = self.TIER_ORDER[self.tier] > self.TIER_ORDER[prev_tier]
        return self.stress_intensity, self.tier, tier_escalated

    def reset(self) -> None:
        self.smoothing.reset()
        self.stress_intensity = 0.0
        self.tier = "CALM"
        self.activation_duration = 0.0
        self.recovery_duration = 0.0
