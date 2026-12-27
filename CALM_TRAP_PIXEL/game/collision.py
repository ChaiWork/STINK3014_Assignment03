"""Axis-separated AABB collision resolution utilities."""

from __future__ import annotations

from typing import Iterable, Tuple
import pygame


def resolve_horizontal_collisions(
    rect: pygame.Rect,
    vx: float,
    solids: Iterable[pygame.Rect],
) -> Tuple[float, bool]:
    """Resolve X-axis collisions after moving horizontally.

    Returns (updated_vx, hit_wall).
    """
    hit_wall = False
    for tile in solids:
        if rect.colliderect(tile):
            if vx > 0:
                rect.right = tile.left
                vx = 0.0
                hit_wall = True
            elif vx < 0:
                rect.left = tile.right
                vx = 0.0
                hit_wall = True
    return vx, hit_wall


def resolve_vertical_collisions(
    rect: pygame.Rect,
    vy: float,
    solids: Iterable[pygame.Rect],
) -> Tuple[float, bool, bool]:
    """Resolve Y-axis collisions after moving vertically.

    Returns (updated_vy, on_ground, hit_ceiling).
    """
    on_ground = False
    hit_ceiling = False
    for tile in solids:
        if rect.colliderect(tile):
            if vy > 0:
                rect.bottom = tile.top
                vy = 0.0
                on_ground = True
            elif vy < 0:
                rect.top = tile.bottom
                vy = 0.0
                hit_ceiling = True
    return vy, on_ground, hit_ceiling
