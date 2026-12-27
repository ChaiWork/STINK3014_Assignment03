"""Phase 2 automated tests for all 7 trap types, checkpoints, game state, and 3 levels."""

from __future__ import annotations

import sys
from pathlib import Path
import pygame

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import config
from game.checkpoint import CheckpointManager
from game.game_state import GameState
from game.level import Level
from game.player import Player
from game.trap_manager import (
    CollapsingFloorTrap,
    DisappearingPlatform,
    FakeSafePlatform,
    FallingCeilingTrap,
    HiddenSpikeTrap,
    MovingSpikeTrap,
    TrapManager,
    TriggeredTrap,
)
from main import CalmTrapGame


def test_all_three_levels_load_with_traps_and_checkpoints():
    for idx, fname in enumerate(config.LEVEL_FILES, start=1):
        lvl = Level.from_json(config.LEVELS_DIR / fname)
        assert lvl.level_id == idx
        assert len(lvl.solid_rects) >= 6
        assert len(lvl.checkpoint_defs) >= 1
        assert len(lvl.trap_defs) >= 4
        tm = TrapManager.from_defs(lvl.trap_defs)
        assert len(tm.traps) == len(lvl.trap_defs)


def test_hidden_spike_trap_triggers_becomes_lethal_and_resets():
    trap = HiddenSpikeTrap(tile_x=5, tile_y=10, detection_range=32.0)
    player = Player((5 * 16, 10 * 16 - config.PLAYER_HEIGHT))
    assert trap.is_lethal() is False

    # Move within range and advance animation
    triggered = trap.update(0.15, player, hazard_speed=1.0)
    assert triggered is True
    assert trap.is_lethal() is True
    assert trap.lethal_rect() is not None

    trap.reset()
    assert trap.triggered is False
    assert trap.is_lethal() is False


def test_disappearing_platform_vanishes_faster_with_hazard_speed_and_respawns():
    plat = DisappearingPlatform(tile_x=4, tile_y=10, width_tiles=2, delay=0.40, respawn_time=1.0)
    player = Player((4 * 16 + 4, 10 * 16 - config.PLAYER_HEIGHT))
    assert plat.is_solid() is True

    # Trigger while standing on top
    assert plat.update(0.016, player, hazard_speed=2.0) is True
    # At hazard_speed=2.0, 0.22s * 2.0 = 0.44s > delay(0.40s) -> vanishes
    plat.update(0.22, player, hazard_speed=2.0)
    assert plat.is_solid() is False

    # Respawns after respawn_time
    plat.update(1.05, player, hazard_speed=1.0)
    assert plat.is_solid() is True


def test_falling_ceiling_trap_drops_and_stops():
    trap = FallingCeilingTrap(tile_x=6, tile_y=2, stop_tile_y=10, fall_speed=200.0, detection_range=24.0)
    player = Player((6 * 16 + 2, 8 * 16))
    assert trap.triggered is False

    assert trap.update(0.016, player, hazard_speed=1.5) is True
    assert trap.is_lethal() is True

    for _ in range(40):
        trap.update(0.05, player, hazard_speed=1.5)
    assert trap.landed is True
    assert trap.is_solid() is True
    assert trap.is_lethal() is False

    trap.reset()
    assert trap.triggered is False
    assert trap.landed is False


def test_moving_spike_patrols_and_scales_with_hazard_speed():
    trap_slow = MovingSpikeTrap(start_tile=(2, 10), end_tile=(6, 10), speed=40.0)
    trap_fast = MovingSpikeTrap(start_tile=(2, 10), end_tile=(6, 10), speed=40.0)
    player = Player((0, 0))

    trap_slow.update(0.5, player, hazard_speed=1.0)
    trap_fast.update(0.5, player, hazard_speed=2.5)
    assert trap_fast.rect.x > trap_slow.rect.x
    assert trap_fast.is_lethal() is True


def test_collapsing_floor_and_triggered_dart_and_fake_platform():
    # Collapsing floor
    cfloor = CollapsingFloorTrap(tile_x=3, tile_y=10, width_tiles=2, delay=0.20)
    p = Player((3 * 16 + 2, 10 * 16 - config.PLAYER_HEIGHT))
    assert cfloor.update(0.016, p, hazard_speed=1.0) is True
    cfloor.update(0.25, p, hazard_speed=1.0)
    assert cfloor.is_solid() is False

    # Triggered dart trap (pressure plate sits at bottom of tile row 10, i.e., on floor row 11)
    dart_trap = TriggeredTrap(trigger_tile=(4, 10), origin_tile=(8, 10), dir_x=-1, speed=150.0)
    p_trig = Player((4 * 16 + 2, 11 * 16 - config.PLAYER_HEIGHT))
    assert dart_trap.update(0.016, p_trig, hazard_speed=1.0) is True
    assert dart_trap.is_lethal() is True
    start_x = dart_trap.dart_rect.x
    dart_trap.update(0.1, p_trig, hazard_speed=2.0)
    assert dart_trap.dart_rect.x < start_x

    # Fake safe platform
    fake = FakeSafePlatform(tile_x=10, tile_y=8, width_tiles=2)
    assert fake.is_solid() is False
    p_fake = Player((10 * 16 + 2, 8 * 16))
    assert fake.update(0.016, p_fake) is True
    assert fake.revealed is True


def test_checkpoint_updates_spawn_once_and_game_state_progression():
    cm = CheckpointManager.from_defs([{"x": 10, "y": 12}])
    p = Player((32, 100))
    p_at_cp = Player((10 * 16 + 2, 12 * 16 - config.PLAYER_HEIGHT))
    assert cm.update(p) is False
    assert cm.update(p_at_cp) is True
    assert p_at_cp.spawn_x == float(10 * 16 + 2)
    assert cm.update(p_at_cp) is False  # Does not re-trigger

    gs = GameState()
    assert gs.advance_level(3) is True
    assert gs.current_level_index == 1
    assert gs.advance_level(3) is True
    assert gs.current_level_index == 2
    assert gs.advance_level(3) is False
    assert gs.mode_state == "VICTORY"

    gs.reset_run()
    for _ in range(config.INITIAL_LIVES):
        gs.record_death()
    assert gs.mode_state == "GAME_OVER"


def test_game_phase2_runs_headless_with_traps():
    game = CalmTrapGame(headless=True)
    try:
        for _ in range(45):
            game.step(1 / 60, move_dir=1)
            game.render()
        assert len(game.traps.traps) >= 4
        assert len(game.checkpoints.checkpoints) >= 1
    finally:
        pygame.quit()
