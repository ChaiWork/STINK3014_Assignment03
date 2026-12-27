"""Phase 3 tests for StressSmoothing and StressProcessor hysteresis."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from ai.stress_processor import StressProcessor, StressSmoothing


def test_smoothing_prevents_abrupt_single_frame_spike():
    smoother = StressSmoothing(ema_alpha=0.25, rise_rate=0.50, recovery_rate=0.45)
    # Single 1.0 spike over 1/60s should rise gradually, not jump straight to 1.0
    val = smoother.update(1.0, dt=1 / 60)
    assert 0.0 < val < 0.10


def test_smoothing_recovers_gracefully_on_missing_predictions():
    smoother = StressSmoothing(ema_alpha=0.5, rise_rate=2.0, recovery_rate=0.5)
    for _ in range(60):
        smoother.update(0.90, dt=0.05)
    peak = smoother.smoothed_value
    assert peak > 0.75

    for _ in range(60):
        smoother.update_missing(dt=0.05)
    assert smoother.smoothed_value < 0.30


def test_stress_processor_tiers_and_hysteresis():
    proc = StressProcessor(
        smoothing=StressSmoothing(ema_alpha=1.0, rise_rate=10.0, recovery_rate=10.0),
        hysteresis=0.03,
    )
    # Below 0.30 -> CALM
    s, tier, esc = proc.process(0.25, dt=0.1)
    assert tier == "CALM" and esc is False

    # Cross 0.30 -> ELEVATED (escalated=True)
    s, tier, esc = proc.process(0.35, dt=0.1)
    assert tier == "ELEVATED" and esc is True

    # Dip to 0.28 (within hysteresis 0.27..0.30) -> stays ELEVATED
    s, tier, esc = proc.process(0.28, dt=0.1)
    assert tier == "ELEVATED" and esc is False

    # Drop below 0.27 -> returns to CALM
    s, tier, esc = proc.process(0.20, dt=0.1)
    assert tier == "CALM" and esc is False

    # Cross 0.70 -> CRITICAL (escalated=True)
    s, tier, esc = proc.process(0.85, dt=0.1)
    assert tier == "CRITICAL" and esc is True

    # Dip to 0.68 (within hysteresis 0.67..0.70) -> stays CRITICAL
    s, tier, esc = proc.process(0.68, dt=0.1)
    assert tier == "CRITICAL" and esc is False

    # Drop below 0.67 -> returns to ELEVATED
    s, tier, esc = proc.process(0.60, dt=0.1)
    assert tier == "ELEVATED" and esc is False
