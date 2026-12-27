"""Phase 3 tests for Biofeedback constraints, Simulation Mode, and visual effects."""

from __future__ import annotations

import sys
from pathlib import Path
import pygame
import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from biofeedback.controller import BiofeedbackController
from biofeedback.difficulty import (
    compute_hazard_speed,
    compute_hint_visibility,
    compute_screen_shake,
    compute_tunnel_vision,
)
from main import CalmTrapGame


def test_difficulty_constraints_match_tier_ranges():
    # Calm (< 0.30): no penalty
    assert compute_tunnel_vision(0.15) == 0.0
    assert compute_hazard_speed(0.15) == 1.0
    assert compute_screen_shake(0.15) == 0.0
    assert compute_hint_visibility(0.15) == 1.0

    # Elevated (0.30 .. 0.70): progressive scaling
    assert 0.20 < compute_tunnel_vision(0.50) < 0.35
    assert compute_hazard_speed(0.50) == pytest.approx(1.5)
    assert compute_screen_shake(0.50) > 0.0
    assert compute_hint_visibility(0.50) < 1.0

    # Critical (> 0.70): strong tunnel vision & 2.0x-3.0x hazard speed
    assert compute_tunnel_vision(0.85) > 0.65
    assert compute_hazard_speed(0.70) == pytest.approx(2.0)
    assert compute_hazard_speed(1.00) == pytest.approx(3.0)
    assert compute_tunnel_vision(1.00) == pytest.approx(0.90)


def test_controller_simulation_transitions_and_calm_recovery():
    ctrl = BiofeedbackController(audio_enabled=False)

    # Calm
    ctrl.set_simulated_stress(0.15)
    for _ in range(30):
        snap = ctrl.update(0.05)
    assert snap.tier == "CALM"
    assert snap.tunnel_vision == 0.0
    assert snap.hazard_speed == 1.0

    # Elevated
    ctrl.set_simulated_stress(0.50)
    for _ in range(40):
        snap = ctrl.update(0.05)
    assert snap.tier == "ELEVATED"
    assert 1.0 < snap.hazard_speed < 2.0
    assert snap.tunnel_vision > 0.0

    # Critical
    ctrl.set_simulated_stress(0.90)
    for _ in range(50):
        snap = ctrl.update(0.05)
    assert snap.tier == "CRITICAL"
    assert snap.alert_active is True
    assert snap.hazard_speed > 2.0

    # Return to Calm -> restores normal 1.0x speed and 0.0 tunnel vision
    ctrl.set_simulated_stress(0.00)
    for _ in range(80):
        snap = ctrl.update(0.05)
    assert snap.tier == "CALM"
    assert snap.tunnel_vision == 0.0
    assert snap.hazard_speed == 1.0


def test_game_phase3_simulation_mode_renders_tunnel_vision_headless():
    game = CalmTrapGame(headless=True)
    try:
        game.biofeedback.set_simulated_stress(0.95)
        for _ in range(100):
            game.step(1 / 60, move_dir=0)
            game.render()
        assert game.bio_snapshot.tier == "CRITICAL"
        assert game.bio_snapshot.tunnel_vision > 0.6
        assert game.hazard_speed > 2.0
    finally:
        pygame.quit()
