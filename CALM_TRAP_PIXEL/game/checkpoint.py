"""Checkpoint system for saving mid-level respawn positions."""

from __future__ import annotations

from typing import Dict, List, Tuple
import pygame
import config


class Checkpoint:
    """Single mid-level respawn lantern."""

    def __init__(self, tile_x: int, tile_y: int) -> None:
        ts = config.TILE_SIZE
        # tile_y is the floor tile row the lantern sits upon
        self.rect = pygame.Rect(tile_x * ts, tile_y * ts - 24, 16, 24)
        self.spawn_pos: Tuple[float, float] = (
            float(tile_x * ts + 2),
            float(tile_y * ts - config.PLAYER_HEIGHT),
        )
        self.activated = False

    def reset(self) -> None:
        self.activated = False

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art) -> None:
        sprite = art.checkpoint_on if self.activated else art.checkpoint_off
        surface.blit(sprite, (self.rect.x - camera_offset[0], self.rect.y - camera_offset[1]))


class CheckpointManager:
    """Manages all checkpoints in the active level."""

    def __init__(self, checkpoints: List[Checkpoint]) -> None:
        self.checkpoints = checkpoints

    @classmethod
    def from_defs(cls, defs: List[Dict]) -> "CheckpointManager":
        cps = [Checkpoint(int(d["x"]), int(d["y"])) for d in defs]
        return cls(cps)

    def update(self, player) -> bool:
        """Returns True if a new checkpoint was activated this frame."""
        newly_activated = False
        for cp in self.checkpoints:
            if not cp.activated and player.rect.colliderect(cp.rect):
                cp.activated = True
                player.set_spawn(cp.spawn_pos)
                newly_activated = True
        return newly_activated

    def reset(self) -> None:
        for cp in self.checkpoints:
            cp.reset()

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art) -> None:
        for cp in self.checkpoints:
            cp.draw(surface, camera_offset, art)
