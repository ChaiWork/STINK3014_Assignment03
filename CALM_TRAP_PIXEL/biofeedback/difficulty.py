"""Pure continuous mapping functions from stress intensity [0..1] to gameplay constraints."""

from __future__ import annotations

import config


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def compute_tunnel_vision(stress: float) -> float:
    """Constraint A: Radial vignette darkness intensity [0.0 .. 0.90]."""
    s = _clamp01(stress)
    if s < config.STRESS_CALM_MAX:
        return 0.0
    if s <= config.STRESS_CRITICAL_MIN:
        t = (s - config.STRESS_CALM_MAX) / (config.STRESS_CRITICAL_MIN - config.STRESS_CALM_MAX)
        return 0.55 * t
    t = (s - config.STRESS_CRITICAL_MIN) / (1.0 - config.STRESS_CRITICAL_MIN)
    return 0.55 + 0.35 * t


def compute_hazard_speed(stress: float) -> float:
    """Constraint B: Moving/timed hazard speed multiplier [1.0x .. 3.0x]."""
    s = _clamp01(stress)
    if s < config.STRESS_CALM_MAX:
        return 1.0
    if s <= config.STRESS_CRITICAL_MIN:
        t = (s - config.STRESS_CALM_MAX) / (config.STRESS_CRITICAL_MIN - config.STRESS_CALM_MAX)
        return 1.0 + 1.0 * t
    t = (s - config.STRESS_CRITICAL_MIN) / (1.0 - config.STRESS_CRITICAL_MIN)
    return 2.0 + 1.0 * t


def compute_screen_shake(stress: float) -> float:
    """Optional Constraint C: Camera shake amplitude in logical pixels [0.0 .. 3.5]."""
    s = _clamp01(stress)
    if s < config.STRESS_CALM_MAX:
        return 0.0
    if s <= config.STRESS_CRITICAL_MIN:
        t = (s - config.STRESS_CALM_MAX) / (config.STRESS_CRITICAL_MIN - config.STRESS_CALM_MAX)
        return 1.5 * t
    t = (s - config.STRESS_CRITICAL_MIN) / (1.0 - config.STRESS_CRITICAL_MIN)
    return 1.5 + 2.0 * t


def compute_hint_visibility(stress: float) -> float:
    """Optional Constraint D: Trap seam/plate hint visibility [1.0 .. 0.2]."""
    s = _clamp01(stress)
    if s < config.STRESS_CALM_MAX:
        return 1.0
    t = (s - config.STRESS_CALM_MAX) / (1.0 - config.STRESS_CALM_MAX)
    return max(0.2, 1.0 - 0.8 * t)
