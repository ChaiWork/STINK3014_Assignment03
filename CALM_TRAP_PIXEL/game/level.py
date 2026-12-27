"""Data-driven level loader and tile/background renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import pygame

import config


class Level:
    """Loads level geometry, spawn/exit points, and future trap/checkpoint definitions from JSON."""

    def __init__(self, data: Dict) -> None:
        ts = config.TILE_SIZE
        self.level_id: int = int(data["id"])
        self.name: str = str(data["name"])
        self.width_tiles: int = int(data["width_tiles"])
        self.height_tiles: int = int(data["height_tiles"])
        self.width_px: int = self.width_tiles * ts
        self.height_px: int = self.height_tiles * ts

        sx, sy = data["spawn_tile"]
        self.spawn_pos: Tuple[float, float] = (
            float(sx * ts),
            float(sy * ts - config.PLAYER_HEIGHT),
        )

        ex, ey = data["exit_tile"]
        self.exit_rect: pygame.Rect = pygame.Rect(ex * ts, ey * ts - 24, 16, 24)

        self.solid_rects: List[pygame.Rect] = [
            pygame.Rect(p["x"] * ts, p["y"] * ts, p["w"] * ts, p["h"] * ts)
            for p in data.get("platforms", [])
        ]

        # Reserved for Phase 2 (traps & checkpoints)
        self.checkpoint_defs: List[Dict] = list(data.get("checkpoints", []))
        self.trap_defs: List[Dict] = list(data.get("traps", []))

    @classmethod
    def from_json(cls, path: Path) -> "Level":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def draw(
        self,
        surface: pygame.Surface,
        camera_offset: Tuple[int, int],
        art,
        elapsed_time: float,
    ) -> None:
        cam_x, cam_y = camera_offset
        ts = config.TILE_SIZE

        # Subtle parallax underground brick background
        bg_w, bg_h = art.bg_tile.get_size()
        px_offset = int(cam_x * 0.35) % bg_w
        py_offset = int(cam_y * 0.35) % bg_h
        for bx in range(-px_offset, config.INTERNAL_WIDTH + bg_w, bg_w):
            for by in range(-py_offset, config.INTERNAL_HEIGHT + bg_h, bg_h):
                surface.blit(art.bg_tile, (bx, by))

        # Draw solid platforms clipped to viewport
        for plat in self.solid_rects:
            if plat.right < cam_x or plat.left > cam_x + config.INTERNAL_WIDTH:
                continue
            if plat.bottom < cam_y or plat.top > cam_y + config.INTERNAL_HEIGHT:
                continue

            for tx in range(plat.left, plat.right, ts):
                for ty in range(plat.top, plat.bottom, ts):
                    surface.blit(art.stone_tile, (tx - cam_x, ty - cam_y))

        # Draw animated exit portal
        portal_frame = art.exit_frames[int(elapsed_time * 6) % len(art.exit_frames)]
        surface.blit(portal_frame, (self.exit_rect.x - cam_x, self.exit_rect.y - cam_y))
