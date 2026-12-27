"""Responsive 2D platformer player controller with coyote time and jump buffering."""

from __future__ import annotations

from typing import Iterable, Tuple
import pygame

import config
from game.collision import resolve_horizontal_collisions, resolve_vertical_collisions


class Player:
    """Pixel-art player entity with sub-pixel movement, coyote time, and jump buffering."""

    def __init__(self, spawn_pos: Tuple[float, float]) -> None:
        self.spawn_x, self.spawn_y = float(spawn_pos[0]), float(spawn_pos[1])
        self.rect = pygame.Rect(
            int(self.spawn_x),
            int(self.spawn_y),
            config.PLAYER_WIDTH,
            config.PLAYER_HEIGHT,
        )
        self.x = float(self.rect.x)
        self.y = float(self.rect.y)
        self.vx = 0.0
        self.vy = 0.0

        self.facing_right = True
        self.on_ground = False
        self.coyote_timer = 0.0
        self.jump_buffer_timer = 0.0
        self.anim_timer = 0.0
        self.alive = True
        self.deaths = 0

    def set_spawn(self, pos: Tuple[float, float]) -> None:
        self.spawn_x, self.spawn_y = float(pos[0]), float(pos[1])

    def respawn(self) -> None:
        self.x = self.spawn_x
        self.y = self.spawn_y
        self.rect.topleft = (int(self.x), int(self.y))
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = False
        self.coyote_timer = 0.0
        self.jump_buffer_timer = 0.0
        self.alive = True

    def kill(self) -> None:
        if self.alive:
            self.alive = False
            self.deaths += 1

    def queue_jump(self) -> None:
        """Buffer a jump press so pressing Space slightly before landing feels crisp."""
        self.jump_buffer_timer = config.JUMP_BUFFER_TIME

    def release_jump(self) -> None:
        """Variable jump height: releasing Space early trims upward velocity."""
        if self.vy < 0:
            self.vy *= config.JUMP_CUT_MULTIPLIER

    def update(
        self,
        dt: float,
        move_dir: int,
        solids: Iterable[pygame.Rect],
        level_width: int,
        level_height: int,
    ) -> None:
        if not self.alive:
            return

        # Clamp dt to prevent tunneling if frame stalls
        dt = min(dt, 0.05)

        # Horizontal acceleration / deceleration
        if move_dir != 0:
            self.facing_right = move_dir > 0
            accel = config.PLAYER_ACCEL if self.on_ground else config.PLAYER_AIR_ACCEL
            self.vx += move_dir * accel * dt
            if abs(self.vx) > config.PLAYER_MOVE_SPEED:
                self.vx = config.PLAYER_MOVE_SPEED * (1 if self.vx > 0 else -1)
        else:
            decel = config.PLAYER_DECEL * dt
            if abs(self.vx) <= decel:
                self.vx = 0.0
            else:
                self.vx -= decel * (1 if self.vx > 0 else -1)

        # Coyote & jump buffer timers
        if self.on_ground:
            self.coyote_timer = config.COYOTE_TIME
        else:
            self.coyote_timer = max(0.0, self.coyote_timer - dt)

        if self.jump_buffer_timer > 0.0:
            self.jump_buffer_timer = max(0.0, self.jump_buffer_timer - dt)

        # Execute buffered jump if grounded or within coyote window
        if self.jump_buffer_timer > 0.0 and self.coyote_timer > 0.0:
            self.vy = config.JUMP_VELOCITY
            self.on_ground = False
            self.coyote_timer = 0.0
            self.jump_buffer_timer = 0.0

        # Gravity
        self.vy = min(config.MAX_FALL_SPEED, self.vy + config.GRAVITY * dt)

        solid_list = list(solids)

        # Move X & resolve
        self.x += self.vx * dt
        self.x = max(0.0, min(self.x, float(level_width - self.rect.width)))
        self.rect.x = int(round(self.x))
        self.vx, hit_wall = resolve_horizontal_collisions(self.rect, self.vx, solid_list)
        if hit_wall:
            self.x = float(self.rect.x)

        # Move Y & resolve
        self.y += self.vy * dt
        self.rect.y = int(round(self.y))
        self.vy, self.on_ground, hit_ceiling = resolve_vertical_collisions(self.rect, self.vy, solid_list)
        if not self.on_ground and self.vy >= 0.0:
            # 1-px ground probe prevents sub-pixel gravity flicker while standing on a tile
            if self.rect.move(0, 1).collidelist(solid_list) != -1:
                self.on_ground = True
                self.vy = 0.0
        if self.on_ground or hit_ceiling:
            self.y = float(self.rect.y)

        # Pit fall check
        if self.rect.top > level_height + 24:
            self.kill()

        self.anim_timer += dt

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art) -> None:
        if not self.alive:
            return
        if not self.on_ground:
            if self.vy < 0:
                sprite = art.player_jump_r if self.facing_right else art.player_jump_l
            else:
                sprite = art.player_fall_r if self.facing_right else art.player_fall_l
        elif abs(self.vx) > 10.0:
            frames = art.player_run_r if self.facing_right else art.player_run_l
            sprite = frames[int(self.anim_timer * 10) % len(frames)]
        else:
            frames = art.player_idle_r if self.facing_right else art.player_idle_l
            sprite = frames[int(self.anim_timer * 2.5) % len(frames)]

        draw_x = self.rect.x - camera_offset[0]
        draw_y = self.rect.y - camera_offset[1]
        surface.blit(sprite, (draw_x, draw_y))
