"""Reusable trap classes and data-driven TrapManager (7 distinct trap types)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import pygame

import config


class Trap:
    """Base class for all level hazards and deceptive platforms."""

    def __init__(self, rect: pygame.Rect, detection_range: float = 40.0) -> None:
        self.initial_rect = rect.copy()
        self.rect = rect.copy()
        self.detection_range = float(detection_range)
        self.triggered = False
        self.active = True

    def is_solid(self) -> bool:
        return False

    def is_lethal(self) -> bool:
        return False

    def lethal_rect(self) -> Optional[pygame.Rect]:
        return self.rect if self.is_lethal() else None

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        """Update trap state. Returns True if trap newly triggered this frame."""
        return False

    def reset(self) -> None:
        self.rect = self.initial_rect.copy()
        self.triggered = False
        self.active = True

    def draw(
        self,
        surface: pygame.Surface,
        camera_offset: Tuple[int, int],
        art,
        hint_visibility: float = 1.0,
    ) -> None:
        raise NotImplementedError


class HiddenSpikeTrap(Trap):
    """1. Hidden spike that pops up when the player enters detection_range."""

    def __init__(self, tile_x: int, tile_y: int, detection_range: float = 38.0) -> None:
        ts = config.TILE_SIZE
        super().__init__(pygame.Rect(tile_x * ts, tile_y * ts, ts, ts), detection_range)
        self.anim_progress = 0.0

    def is_lethal(self) -> bool:
        return self.triggered and self.anim_progress >= 0.35

    def lethal_rect(self) -> Optional[pygame.Rect]:
        if not self.is_lethal():
            return None
        # Forgiving hitbox covering the upper blades
        return pygame.Rect(self.rect.x + 2, self.rect.y + 5, self.rect.width - 4, self.rect.height - 5)

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        newly_triggered = False
        if not self.triggered:
            dist = math.hypot(
                player.rect.centerx - self.rect.centerx,
                player.rect.centery - self.rect.centery,
            )
            if dist <= self.detection_range:
                self.triggered = True
                newly_triggered = True
        if self.triggered and self.anim_progress < 1.0:
            self.anim_progress = min(1.0, self.anim_progress + dt * 5.5 * hazard_speed)
        return newly_triggered

    def reset(self) -> None:
        super().reset()
        self.anim_progress = 0.0

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        if not self.triggered:
            # Subtle floor seam hint (fades out at high stress)
            if hint_visibility > 0.25:
                alpha = int(170 * hint_visibility)
                hint = pygame.Surface((self.rect.width, 2), pygame.SRCALPHA)
                hint.fill((220, 70, 80, alpha))
                surface.blit(hint, (sx, sy + self.rect.height - 2))
            return

        visible_h = max(2, int(self.rect.height * self.anim_progress))
        crop = pygame.Rect(0, 0, self.rect.width, visible_h)
        surface.blit(art.spike_up, (sx, sy + self.rect.height - visible_h), area=crop)


class DisappearingPlatform(Trap):
    """2. Solid platform that shakes when stepped on, vanishes, and later respawns."""

    def __init__(
        self,
        tile_x: int,
        tile_y: int,
        width_tiles: int = 2,
        delay: float = 0.42,
        respawn_time: float = 2.2,
    ) -> None:
        ts = config.TILE_SIZE
        super().__init__(pygame.Rect(tile_x * ts, tile_y * ts, width_tiles * ts, ts))
        self.width_tiles = width_tiles
        self.delay = delay
        self.respawn_time = respawn_time
        self.timer = 0.0
        self.solid = True

    def is_solid(self) -> bool:
        return self.solid

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        newly_triggered = False
        if self.solid and not self.triggered:
            standing = (
                abs(player.rect.bottom - self.rect.top) <= 2
                and player.rect.right > self.rect.left
                and player.rect.left < self.rect.right
                and player.vy >= 0
            )
            if standing:
                self.triggered = True
                self.timer = 0.0
                newly_triggered = True
        elif self.triggered and self.solid:
            self.timer += dt * hazard_speed
            if self.timer >= self.delay:
                self.solid = False
                self.timer = 0.0
        elif not self.solid:
            self.timer += dt
            if self.timer >= self.respawn_time:
                self.solid = True
                self.triggered = False
                self.timer = 0.0
        return newly_triggered

    def reset(self) -> None:
        super().reset()
        self.timer = 0.0
        self.solid = True

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        ts = config.TILE_SIZE
        if not self.solid:
            # Faint ghost outline showing where platform will reappear
            ghost = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
            pygame.draw.rect(ghost, (*config.COLOR_DISAPPEAR_VEIN, 55), ghost.get_rect(), 1)
            surface.blit(ghost, (sx, sy))
            return

        jitter = int(math.sin(self.timer * 55.0) * 1.5) if self.triggered else 0
        for i in range(self.width_tiles):
            surface.blit(art.disappearing_tile, (sx + i * ts + jitter, sy))


class FallingCeilingTrap(Trap):
    """3. Overhead spiked block that drops when the player walks underneath."""

    def __init__(
        self,
        tile_x: int,
        tile_y: int,
        stop_tile_y: int = 16,
        fall_speed: float = 190.0,
        detection_range: float = 28.0,
    ) -> None:
        ts = config.TILE_SIZE
        super().__init__(pygame.Rect(tile_x * ts, tile_y * ts, ts, ts), detection_range)
        self.stop_y = stop_tile_y * ts - ts
        self.fall_speed = float(fall_speed)
        self.y_pos = float(self.rect.y)
        self.landed = False

    def is_lethal(self) -> bool:
        return self.triggered and not self.landed

    def is_solid(self) -> bool:
        return self.landed

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        newly_triggered = False
        if not self.triggered:
            in_x = abs(player.rect.centerx - self.rect.centerx) <= self.detection_range
            below = player.rect.top >= self.rect.top
            if in_x and below:
                self.triggered = True
                newly_triggered = True
        elif not self.landed:
            self.y_pos += self.fall_speed * hazard_speed * dt
            if self.y_pos >= self.stop_y:
                self.y_pos = float(self.stop_y)
                self.landed = True
            self.rect.y = int(round(self.y_pos))
        return newly_triggered

    def reset(self) -> None:
        super().reset()
        self.y_pos = float(self.initial_rect.y)
        self.landed = False

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        surface.blit(art.falling_block, (sx, sy))


class MovingSpikeTrap(Trap):
    """4. Continuously patrolling spike orb whose speed scales with stress."""

    def __init__(
        self,
        start_tile: Tuple[int, int],
        end_tile: Tuple[int, int],
        speed: float = 48.0,
    ) -> None:
        ts = config.TILE_SIZE
        x1, y1 = start_tile[0] * ts, start_tile[1] * ts
        x2, y2 = end_tile[0] * ts, end_tile[1] * ts
        super().__init__(pygame.Rect(x1, y1, ts, ts))
        self.p1 = (float(x1), float(y1))
        self.p2 = (float(x2), float(y2))
        self.speed = float(speed)
        self.dist = max(1.0, math.hypot(x2 - x1, y2 - y1))
        self.progress = 0.0
        self.direction = 1.0

    def is_lethal(self) -> bool:
        return True

    def lethal_rect(self) -> Optional[pygame.Rect]:
        return pygame.Rect(self.rect.x + 3, self.rect.y + 3, self.rect.width - 6, self.rect.height - 6)

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        step = (self.speed * hazard_speed * dt) / self.dist
        self.progress += step * self.direction
        if self.progress >= 1.0:
            self.progress = 1.0
            self.direction = -1.0
        elif self.progress <= 0.0:
            self.progress = 0.0
            self.direction = 1.0

        cx = self.p1[0] + (self.p2[0] - self.p1[0]) * self.progress
        cy = self.p1[1] + (self.p2[1] - self.p1[1]) * self.progress
        self.rect.topleft = (int(round(cx)), int(round(cy)))
        return False

    def reset(self) -> None:
        super().reset()
        self.progress = 0.0
        self.direction = 1.0

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        surface.blit(art.moving_spike, (sx, sy))


class CollapsingFloorTrap(Trap):
    """5. Cracked floor that breaks away shortly after the player steps on it."""

    def __init__(self, tile_x: int, tile_y: int, width_tiles: int = 2, delay: float = 0.28) -> None:
        ts = config.TILE_SIZE
        super().__init__(pygame.Rect(tile_x * ts, tile_y * ts, width_tiles * ts, ts))
        self.width_tiles = width_tiles
        self.delay = delay
        self.timer = 0.0
        self.y_pos = float(self.rect.y)
        self.fallen = False

    def is_solid(self) -> bool:
        return not self.fallen

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        newly_triggered = False
        if not self.triggered:
            standing = (
                abs(player.rect.bottom - self.rect.top) <= 2
                and player.rect.right > self.rect.left
                and player.rect.left < self.rect.right
                and player.vy >= 0
            )
            if standing:
                self.triggered = True
                self.timer = 0.0
                newly_triggered = True
        elif not self.fallen:
            self.timer += dt * hazard_speed
            if self.timer >= self.delay:
                self.fallen = True
        else:
            self.y_pos += 240.0 * dt
            self.rect.y = int(round(self.y_pos))
        return newly_triggered

    def reset(self) -> None:
        super().reset()
        self.timer = 0.0
        self.y_pos = float(self.initial_rect.y)
        self.fallen = False

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        if self.rect.y > config.INTERNAL_HEIGHT + 64:
            return
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        ts = config.TILE_SIZE
        jitter = int(math.sin(self.timer * 65.0) * 1.5) if (self.triggered and not self.fallen) else 0
        for i in range(self.width_tiles):
            surface.blit(art.collapsing_tile, (sx + i * ts + jitter, sy))


class TriggeredTrap(Trap):
    """6. Pressure plate that launches a fast dart projectile when stepped on."""

    def __init__(
        self,
        trigger_tile: Tuple[int, int],
        origin_tile: Tuple[int, int],
        dir_x: int = -1,
        speed: float = 175.0,
        max_distance: float = 180.0,
    ) -> None:
        ts = config.TILE_SIZE
        tx, ty = trigger_tile[0] * ts, trigger_tile[1] * ts + ts - 4
        super().__init__(pygame.Rect(tx, ty, ts, 4))
        self.trigger_rect = self.rect.copy()
        self.origin_x = float(origin_tile[0] * ts)
        self.origin_y = float(origin_tile[1] * ts + 6)
        self.dir_x = -1 if dir_x < 0 else 1
        self.speed = float(speed)
        self.max_distance = float(max_distance)
        self.dart_x = self.origin_x
        self.dart_rect = pygame.Rect(int(self.dart_x), int(self.origin_y), 10, 4)
        self.dart_active = False

    def is_lethal(self) -> bool:
        return self.dart_active

    def lethal_rect(self) -> Optional[pygame.Rect]:
        return self.dart_rect if self.dart_active else None

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        newly_triggered = False
        if not self.triggered and player.rect.colliderect(self.trigger_rect):
            self.triggered = True
            self.dart_active = True
            self.dart_x = self.origin_x
            newly_triggered = True

        if self.dart_active:
            self.dart_x += self.dir_x * self.speed * hazard_speed * dt
            self.dart_rect.x = int(round(self.dart_x))
            if abs(self.dart_x - self.origin_x) > self.max_distance:
                self.dart_active = False
        return newly_triggered

    def reset(self) -> None:
        super().reset()
        self.dart_x = self.origin_x
        self.dart_rect.topleft = (int(self.origin_x), int(self.origin_y))
        self.dart_active = False

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        cx, cy = camera_offset
        # Pressure plate
        plate_color = config.COLOR_HAZARD_RED if self.triggered else config.COLOR_ELEVATED
        if not self.triggered and hint_visibility < 0.35:
            plate_color = config.COLOR_STONE_TOP
        pygame.draw.rect(
            surface,
            plate_color,
            (self.trigger_rect.x - cx, self.trigger_rect.y - cy, self.trigger_rect.width, self.trigger_rect.height),
        )
        # Dart projectile
        if self.dart_active:
            sprite = art.dart_projectile if self.dir_x > 0 else pygame.transform.flip(art.dart_projectile, True, False)
            surface.blit(sprite, (self.dart_rect.x - cx, self.dart_rect.y - cy))


class FakeSafePlatform(Trap):
    """7. Deceptive platform that looks solid until the player touches it."""

    def __init__(self, tile_x: int, tile_y: int, width_tiles: int = 2) -> None:
        ts = config.TILE_SIZE
        super().__init__(pygame.Rect(tile_x * ts, tile_y * ts, width_tiles * ts, ts))
        self.width_tiles = width_tiles
        self.revealed = False

    def is_solid(self) -> bool:
        return False

    def update(self, dt: float, player, hazard_speed: float = 1.0, hint_visibility: float = 1.0) -> bool:
        if not self.revealed and player.rect.colliderect(self.rect):
            self.revealed = True
            self.triggered = True
            return True
        return False

    def reset(self) -> None:
        super().reset()
        self.revealed = False

    def draw(self, surface: pygame.Surface, camera_offset: Tuple[int, int], art, hint_visibility: float = 1.0) -> None:
        sx = self.rect.x - camera_offset[0]
        sy = self.rect.y - camera_offset[1]
        ts = config.TILE_SIZE
        if self.revealed:
            ghost = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
            pygame.draw.rect(ghost, (235, 64, 78, 90), ghost.get_rect(), 1)
            surface.blit(ghost, (sx, sy))
            return

        for i in range(self.width_tiles):
            surface.blit(art.stone_tile, (sx + i * ts, sy))


class TrapManager:
    """Factory, updater, collision checker, and renderer for all traps in a level."""

    def __init__(self, traps: List[Trap]) -> None:
        self.traps = traps

    @classmethod
    def from_defs(cls, defs: List[Dict]) -> "TrapManager":
        traps: List[Trap] = []
        for d in defs:
            t = d["type"]
            if t == "hidden_spike":
                traps.append(HiddenSpikeTrap(d["x"], d["y"], d.get("detection_range", 38.0)))
            elif t == "disappearing_platform":
                traps.append(
                    DisappearingPlatform(
                        d["x"], d["y"], d.get("w", 2), d.get("delay", 0.42), d.get("respawn_time", 2.2)
                    )
                )
            elif t == "falling_ceiling":
                traps.append(
                    FallingCeilingTrap(
                        d["x"], d["y"], d.get("stop_y", 16), d.get("fall_speed", 190.0), d.get("detection_range", 28.0)
                    )
                )
            elif t == "moving_spike":
                traps.append(MovingSpikeTrap(tuple(d["start"]), tuple(d["end"]), d.get("speed", 48.0)))
            elif t == "collapsing_floor":
                traps.append(CollapsingFloorTrap(d["x"], d["y"], d.get("w", 2), d.get("delay", 0.28)))
            elif t == "triggered_trap":
                traps.append(
                    TriggeredTrap(
                        tuple(d["trigger"]),
                        tuple(d["origin"]),
                        d.get("dir_x", -1),
                        d.get("speed", 175.0),
                        d.get("max_distance", 180.0),
                    )
                )
            elif t == "fake_safe_platform":
                traps.append(FakeSafePlatform(d["x"], d["y"], d.get("w", 2)))
            else:
                raise ValueError(f"Unknown trap type: {t}")
        return cls(traps)

    @property
    def solid_rects(self) -> List[pygame.Rect]:
        return [t.rect for t in self.traps if t.is_solid()]

    def update(
        self,
        dt: float,
        player,
        hazard_speed: float = 1.0,
        hint_visibility: float = 1.0,
    ) -> Tuple[bool, bool]:
        """Returns (player_killed, any_trap_newly_triggered)."""
        killed = False
        any_triggered = False
        for trap in self.traps:
            if trap.update(dt, player, hazard_speed=hazard_speed, hint_visibility=hint_visibility):
                any_triggered = True
            l_rect = trap.lethal_rect()
            if l_rect is not None and player.alive and player.rect.colliderect(l_rect):
                killed = True
        return killed, any_triggered

    def reset(self) -> None:
        for trap in self.traps:
            trap.reset()

    def draw(
        self,
        surface: pygame.Surface,
        camera_offset: Tuple[int, int],
        art,
        hint_visibility: float = 1.0,
    ) -> None:
        for trap in self.traps:
            trap.draw(surface, camera_offset, art, hint_visibility=hint_visibility)
