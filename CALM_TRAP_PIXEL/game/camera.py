"""Smooth 2D camera with level clamping and screen-shake offset support."""

from __future__ import annotations

from typing import Tuple
import pygame

import config


class Camera:
    """Follows target smoothly within level boundaries."""

    def __init__(self, level_width: int, level_height: int) -> None:
        self.level_width = level_width
        self.level_height = level_height
        self.x = 0.0
        self.y = 0.0
        self.shake_dx = 0
        self.shake_dy = 0

    def reset(self, target_rect: pygame.Rect) -> None:
        max_x = max(0, self.level_width - config.INTERNAL_WIDTH)
        max_y = max(0, self.level_height - config.INTERNAL_HEIGHT)
        self.x = max(0.0, min(float(target_rect.centerx - config.INTERNAL_WIDTH // 2), float(max_x)))
        self.y = max(0.0, min(float(target_rect.centery - config.INTERNAL_HEIGHT // 2), float(max_y)))

    def set_shake(self, dx: int, dy: int) -> None:
        self.shake_dx = int(dx)
        self.shake_dy = int(dy)

    def update(self, dt: float, target_rect: pygame.Rect) -> None:
        max_x = max(0, self.level_width - config.INTERNAL_WIDTH)
        max_y = max(0, self.level_height - config.INTERNAL_HEIGHT)

        # Look slightly ahead horizontally for better platforming visibility
        desired_x = target_rect.centerx - config.INTERNAL_WIDTH * 0.42
        desired_y = target_rect.centery - config.INTERNAL_HEIGHT * 0.55

        desired_x = max(0.0, min(desired_x, float(max_x)))
        desired_y = max(0.0, min(desired_y, float(max_y)))

        alpha = min(1.0, config.CAMERA_SMOOTHING * dt)
        self.x += (desired_x - self.x) * alpha
        self.y += (desired_y - self.y) * alpha

    @property
    def offset(self) -> Tuple[int, int]:
        return int(round(self.x)) + self.shake_dx, int(round(self.y)) + self.shake_dy
