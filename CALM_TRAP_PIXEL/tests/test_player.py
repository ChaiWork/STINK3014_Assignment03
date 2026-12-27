"""Phase 1 automated unit & smoke tests for CALM TRAP: PIXEL EDITION."""

from __future__ import annotations

import sys
from pathlib import Path
import pygame

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import config
from game.level import Level
from game.player import Player
from main import CalmTrapGame


def test_level_01_loads_valid_geometry():
    level = Level.from_json(config.LEVELS_DIR / "level_01.json")
    assert level.level_id == 1
    assert level.width_px >= 60 * config.TILE_SIZE
    assert level.height_px == 17 * config.TILE_SIZE
    assert len(level.solid_rects) >= 6
    assert level.exit_rect.width == 16 and level.exit_rect.height == 24


def test_player_horizontal_movement_and_facing():
    floor = [pygame.Rect(0, 100, 400, 32)]
    player = Player((50, 100 - config.PLAYER_HEIGHT))

    for _ in range(15):
        player.update(1 / 60, move_dir=1, solids=floor, level_width=400, level_height=200)
    assert player.rect.x > 50
    assert player.facing_right is True

    prev_x = player.rect.x
    for _ in range(25):
        player.update(1 / 60, move_dir=-1, solids=floor, level_width=400, level_height=200)
    assert player.rect.x < prev_x
    assert player.facing_right is False


def test_player_gravity_and_platform_collision():
    floor = [pygame.Rect(0, 160, 320, 32)]
    player = Player((40, 40))

    for _ in range(60):
        player.update(1 / 60, move_dir=0, solids=floor, level_width=320, level_height=240)

    assert player.on_ground is True
    assert player.rect.bottom == 160
    assert player.vy == 0.0


def test_player_wall_collision_blocks_penetration():
    solids = [
        pygame.Rect(0, 160, 320, 32),
        pygame.Rect(100, 128, 16, 32),
    ]
    player = Player((60, 160 - config.PLAYER_HEIGHT))

    for _ in range(45):
        player.update(1 / 60, move_dir=1, solids=solids, level_width=320, level_height=240)

    assert player.rect.right <= 100


def test_player_jump_and_variable_jump_cut():
    floor = [pygame.Rect(0, 160, 320, 32)]
    player = Player((60, 160 - config.PLAYER_HEIGHT))
    player.update(1 / 60, move_dir=0, solids=floor, level_width=320, level_height=240)
    assert player.on_ground is True

    player.queue_jump()
    player.update(1 / 60, move_dir=0, solids=floor, level_width=320, level_height=240)
    assert player.vy < 0.0
    full_vy = player.vy

    player.release_jump()
    assert player.vy > full_vy  # Less negative after early release


def test_coyote_time_and_jump_buffering():
    # Coyote time: walk off ledge, jump within COYOTE_TIME
    ledge = [pygame.Rect(0, 100, 64, 16)]
    player = Player((62, 100 - config.PLAYER_HEIGHT))
    player.update(1 / 60, move_dir=0, solids=ledge, level_width=320, level_height=240)
    assert player.on_ground is True

    # Step off edge for 5 frames (~0.083s < COYOTE_TIME=0.10s)
    for _ in range(5):
        player.update(1 / 60, move_dir=1, solids=ledge, level_width=320, level_height=240)
    assert player.on_ground is False
    assert player.coyote_timer > 0.0

    player.queue_jump()
    player.update(1 / 60, move_dir=1, solids=ledge, level_width=320, level_height=240)
    assert player.vy < 0.0

    # Jump buffering: press Space slightly before landing
    floor = [pygame.Rect(0, 160, 320, 32)]
    falling = Player((60, 138))
    falling.vy = 150.0
    falling.queue_jump()
    for _ in range(10):
        falling.update(1 / 60, move_dir=0, solids=floor, level_width=320, level_height=240)
        if falling.vy < 0:
            break
    assert falling.vy < 0.0


def test_pit_fall_death_and_respawn():
    player = Player((40, 210))
    for _ in range(40):
        player.update(1 / 60, move_dir=0, solids=[], level_width=320, level_height=200)

    assert player.alive is False
    assert player.deaths == 1

    player.respawn()
    assert player.alive is True
    assert player.rect.topleft == (40, 210)
    assert player.vx == 0.0 and player.vy == 0.0


def test_game_launches_headless_without_cnn_or_webcam():
    game = CalmTrapGame(headless=True)
    try:
        for _ in range(60):
            game.step(1 / 60, move_dir=1)
            game.render()
        assert game.player.rect.x > int(game.level.spawn_pos[0])
        assert game.player.alive is True
    finally:
        pygame.quit()
