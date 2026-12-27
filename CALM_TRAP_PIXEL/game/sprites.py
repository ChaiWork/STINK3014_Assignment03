"""Procedural 16-bit retro pixel-art sprite and tile factory (zero external copyrighted assets)."""

from __future__ import annotations

import pygame
import config


class PixelArtBank:
    """Generates and caches crisp pixel-art surfaces at logical tile resolution."""

    def __init__(self) -> None:
        self.stone_tile = self._make_stone_tile()
        self.bg_tile = self._make_bg_brick_tile()
        self.exit_frames = [self._make_portal_frame(i) for i in range(4)]
        self.player_idle_r = [self._make_player_frame("idle", i) for i in range(2)]
        self.player_run_r = [self._make_player_frame("run", i) for i in range(4)]
        self.player_jump_r = self._make_player_frame("jump", 0)
        self.player_fall_r = self._make_player_frame("fall", 0)

        # Pre-flipped left-facing sprites
        self.player_idle_l = [pygame.transform.flip(s, True, False) for s in self.player_idle_r]
        self.player_run_l = [pygame.transform.flip(s, True, False) for s in self.player_run_r]
        self.player_jump_l = pygame.transform.flip(self.player_jump_r, True, False)
        self.player_fall_l = pygame.transform.flip(self.player_fall_r, True, False)

        # Phase 2 traps, checkpoints, projectiles & UI icons
        self.spike_up = self._make_spike_up()
        self.spike_down = pygame.transform.flip(self.spike_up, False, True)
        self.moving_spike = self._make_moving_spike()
        self.disappearing_tile = self._make_disappearing_tile()
        self.collapsing_tile = self._make_collapsing_tile()
        self.falling_block = self._make_falling_block()
        self.checkpoint_off = self._make_checkpoint(activated=False)
        self.checkpoint_on = self._make_checkpoint(activated=True)
        self.dart_projectile = self._make_dart()
        self.heart_icon = self._make_heart()

    @staticmethod
    def _make_stone_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_STONE_MID)
        # Top bevel highlight for clear platform contrast
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 0, ts, 3))
        pygame.draw.line(surf, config.COLOR_STONE_HIGHLIGHT, (1, 0), (ts - 2, 0))
        # Brick mortar seams
        pygame.draw.line(surf, config.COLOR_STONE_DARK, (0, 8), (ts, 8))
        pygame.draw.line(surf, config.COLOR_STONE_DARK, (7, 3), (7, 8))
        pygame.draw.line(surf, config.COLOR_STONE_DARK, (13, 8), (13, ts))
        pygame.draw.line(surf, config.COLOR_STONE_DARK, (3, 8), (3, ts))
        # Bottom shadow border
        pygame.draw.line(surf, config.COLOR_STONE_DARK, (0, ts - 1), (ts, ts - 1))
        return surf

    @staticmethod
    def _make_spike_up() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        for sx in (0, 8):
            pts = [(sx + 1, ts), (sx + 4, 4), (sx + 7, ts)]
            pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, pts)
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx + 3, 7), (sx + 4, 4), (sx + 5, 7)])
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 2, ts, 2))
        return surf

    @staticmethod
    def _make_moving_spike() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        c = ts // 2
        # Outer spikes
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, 0), (c - 2, 5), (c + 2, 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, ts), (c - 2, ts - 5), (c + 2, ts - 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(0, c), (5, c - 2), (5, c + 2)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(ts, c), (ts - 5, c - 2), (ts - 5, c + 2)])
        pygame.draw.circle(surf, config.COLOR_HAZARD_RED, (c, c), 5)
        pygame.draw.circle(surf, config.COLOR_HAZARD_GLOW, (c, c), 2)
        return surf

    @staticmethod
    def _make_disappearing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_STONE_DARK)
        pygame.draw.rect(surf, config.COLOR_DISAPPEAR_VEIN, (0, 0, ts, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (2, 4, ts - 4, ts - 6))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (3, 7), (12, 7))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (5, 11), (10, 11))
        return surf

    @staticmethod
    def _make_collapsing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_CRACKED_STONE)
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 0, ts, 2))
        # Jagged crack lines
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(4, 2), (7, 6), (5, 11), (8, 15)], 1)
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(11, 3), (10, 8), (13, 12)], 1)
        return surf

    @staticmethod
    def _make_falling_block() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (0, 0, ts, ts - 4))
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (1, 1, ts - 2, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 6, ts, 2))
        for sx in (1, 6, 11):
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx, ts - 4), (sx + 2, ts), (sx + 4, ts - 4)])
        return surf

    @staticmethod
    def _make_checkpoint(activated: bool) -> pygame.Surface:
        surf = pygame.Surface((16, 24), pygame.SRCALPHA)
        # Stone pole
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (6, 4, 3, 20))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (4, 21, 7, 3))
        # Lantern / flag
        lamp_color = config.COLOR_CHECKPOINT_ON if activated else config.COLOR_CHECKPOINT_OFF
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (8, 5, 7, 7))
        pygame.draw.rect(surf, lamp_color, (9, 6, 5, 5))
        if activated:
            pygame.draw.rect(surf, config.COLOR_PORTAL_INNER, (10, 7, 3, 3))
        return surf

    @staticmethod
    def _make_dart() -> pygame.Surface:
        surf = pygame.Surface((10, 4), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_HAZARD_RED, (0, 1, 8, 2))
        pygame.draw.rect(surf, config.COLOR_HAZARD_GLOW, (6, 0, 4, 4))
        return surf

    @staticmethod
    def _make_heart() -> pygame.Surface:
        surf = pygame.Surface((9, 8), pygame.SRCALPHA)
        c = config.COLOR_HEART
        pygame.draw.rect(surf, c, (1, 1, 3, 3))
        pygame.draw.rect(surf, c, (5, 1, 3, 3))
        pygame.draw.rect(surf, c, (0, 2, 9, 3))
        pygame.draw.rect(surf, c, (1, 5, 7, 1))
        pygame.draw.rect(surf, c, (2, 6, 5, 1))
        pygame.draw.rect(surf, c, (4, 7, 1, 1))
        return surf

    @staticmethod
    def _make_bg_brick_tile() -> pygame.Surface:
        surf = pygame.Surface((32, 32))
        surf.fill(config.COLOR_BG_DARK)
        pygame.draw.rect(surf, config.COLOR_BG_WALL, (1, 1, 14, 14))
        pygame.draw.rect(surf, config.COLOR_BG_WALL, (17, 1, 14, 14))
        pygame.draw.rect(surf, config.COLOR_BG_WALL, (9, 17, 14, 14))
        pygame.draw.rect(surf, config.COLOR_BG_BRICK, (1, 1, 14, 2))
        pygame.draw.rect(surf, config.COLOR_BG_BRICK, (17, 1, 14, 2))
        pygame.draw.rect(surf, config.COLOR_BG_BRICK, (9, 17, 14, 2))
        return surf

    @staticmethod
    def _make_spike_up() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        for sx in (0, 8):
            pts = [(sx + 1, ts), (sx + 4, 4), (sx + 7, ts)]
            pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, pts)
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx + 3, 7), (sx + 4, 4), (sx + 5, 7)])
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 2, ts, 2))
        return surf

    @staticmethod
    def _make_moving_spike() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        c = ts // 2
        # Outer spikes
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, 0), (c - 2, 5), (c + 2, 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, ts), (c - 2, ts - 5), (c + 2, ts - 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(0, c), (5, c - 2), (5, c + 2)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(ts, c), (ts - 5, c - 2), (ts - 5, c + 2)])
        pygame.draw.circle(surf, config.COLOR_HAZARD_RED, (c, c), 5)
        pygame.draw.circle(surf, config.COLOR_HAZARD_GLOW, (c, c), 2)
        return surf

    @staticmethod
    def _make_disappearing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_STONE_DARK)
        pygame.draw.rect(surf, config.COLOR_DISAPPEAR_VEIN, (0, 0, ts, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (2, 4, ts - 4, ts - 6))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (3, 7), (12, 7))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (5, 11), (10, 11))
        return surf

    @staticmethod
    def _make_collapsing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_CRACKED_STONE)
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 0, ts, 2))
        # Jagged crack lines
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(4, 2), (7, 6), (5, 11), (8, 15)], 1)
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(11, 3), (10, 8), (13, 12)], 1)
        return surf

    @staticmethod
    def _make_falling_block() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (0, 0, ts, ts - 4))
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (1, 1, ts - 2, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 6, ts, 2))
        for sx in (1, 6, 11):
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx, ts - 4), (sx + 2, ts), (sx + 4, ts - 4)])
        return surf

    @staticmethod
    def _make_checkpoint(activated: bool) -> pygame.Surface:
        surf = pygame.Surface((16, 24), pygame.SRCALPHA)
        # Stone pole
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (6, 4, 3, 20))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (4, 21, 7, 3))
        # Lantern / flag
        lamp_color = config.COLOR_CHECKPOINT_ON if activated else config.COLOR_CHECKPOINT_OFF
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (8, 5, 7, 7))
        pygame.draw.rect(surf, lamp_color, (9, 6, 5, 5))
        if activated:
            pygame.draw.rect(surf, config.COLOR_PORTAL_INNER, (10, 7, 3, 3))
        return surf

    @staticmethod
    def _make_dart() -> pygame.Surface:
        surf = pygame.Surface((10, 4), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_HAZARD_RED, (0, 1, 8, 2))
        pygame.draw.rect(surf, config.COLOR_HAZARD_GLOW, (6, 0, 4, 4))
        return surf

    @staticmethod
    def _make_heart() -> pygame.Surface:
        surf = pygame.Surface((9, 8), pygame.SRCALPHA)
        c = config.COLOR_HEART
        pygame.draw.rect(surf, c, (1, 1, 3, 3))
        pygame.draw.rect(surf, c, (5, 1, 3, 3))
        pygame.draw.rect(surf, c, (0, 2, 9, 3))
        pygame.draw.rect(surf, c, (1, 5, 7, 1))
        pygame.draw.rect(surf, c, (2, 6, 5, 1))
        pygame.draw.rect(surf, c, (4, 7, 1, 1))
        return surf

    @staticmethod
    def _make_portal_frame(frame_idx: int) -> pygame.Surface:
        surf = pygame.Surface((16, 24), pygame.SRCALPHA)
        pulse = frame_idx % 2
        # Stone arch
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 2, 16, 22), border_radius=4)
        pygame.draw.rect(surf, config.COLOR_BG_DARK, (2, 4, 12, 20), border_radius=3)
        # Glowing emerald energy core
        pygame.draw.ellipse(
            surf,
            config.COLOR_PORTAL_OUTER,
            (3 + pulse, 6 + pulse, 10 - 2 * pulse, 16 - 2 * pulse),
        )
        pygame.draw.ellipse(
            surf,
            config.COLOR_PORTAL_INNER,
            (5 + pulse, 9 + pulse, 6 - 2 * pulse, 10 - 2 * pulse),
        )
        return surf

    @staticmethod
    def _make_spike_up() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        for sx in (0, 8):
            pts = [(sx + 1, ts), (sx + 4, 4), (sx + 7, ts)]
            pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, pts)
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx + 3, 7), (sx + 4, 4), (sx + 5, 7)])
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 2, ts, 2))
        return surf

    @staticmethod
    def _make_moving_spike() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        c = ts // 2
        # Outer spikes
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, 0), (c - 2, 5), (c + 2, 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, ts), (c - 2, ts - 5), (c + 2, ts - 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(0, c), (5, c - 2), (5, c + 2)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(ts, c), (ts - 5, c - 2), (ts - 5, c + 2)])
        pygame.draw.circle(surf, config.COLOR_HAZARD_RED, (c, c), 5)
        pygame.draw.circle(surf, config.COLOR_HAZARD_GLOW, (c, c), 2)
        return surf

    @staticmethod
    def _make_disappearing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_STONE_DARK)
        pygame.draw.rect(surf, config.COLOR_DISAPPEAR_VEIN, (0, 0, ts, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (2, 4, ts - 4, ts - 6))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (3, 7), (12, 7))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (5, 11), (10, 11))
        return surf

    @staticmethod
    def _make_collapsing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_CRACKED_STONE)
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 0, ts, 2))
        # Jagged crack lines
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(4, 2), (7, 6), (5, 11), (8, 15)], 1)
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(11, 3), (10, 8), (13, 12)], 1)
        return surf

    @staticmethod
    def _make_falling_block() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (0, 0, ts, ts - 4))
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (1, 1, ts - 2, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 6, ts, 2))
        for sx in (1, 6, 11):
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx, ts - 4), (sx + 2, ts), (sx + 4, ts - 4)])
        return surf

    @staticmethod
    def _make_checkpoint(activated: bool) -> pygame.Surface:
        surf = pygame.Surface((16, 24), pygame.SRCALPHA)
        # Stone pole
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (6, 4, 3, 20))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (4, 21, 7, 3))
        # Lantern / flag
        lamp_color = config.COLOR_CHECKPOINT_ON if activated else config.COLOR_CHECKPOINT_OFF
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (8, 5, 7, 7))
        pygame.draw.rect(surf, lamp_color, (9, 6, 5, 5))
        if activated:
            pygame.draw.rect(surf, config.COLOR_PORTAL_INNER, (10, 7, 3, 3))
        return surf

    @staticmethod
    def _make_dart() -> pygame.Surface:
        surf = pygame.Surface((10, 4), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_HAZARD_RED, (0, 1, 8, 2))
        pygame.draw.rect(surf, config.COLOR_HAZARD_GLOW, (6, 0, 4, 4))
        return surf

    @staticmethod
    def _make_heart() -> pygame.Surface:
        surf = pygame.Surface((9, 8), pygame.SRCALPHA)
        c = config.COLOR_HEART
        pygame.draw.rect(surf, c, (1, 1, 3, 3))
        pygame.draw.rect(surf, c, (5, 1, 3, 3))
        pygame.draw.rect(surf, c, (0, 2, 9, 3))
        pygame.draw.rect(surf, c, (1, 5, 7, 1))
        pygame.draw.rect(surf, c, (2, 6, 5, 1))
        pygame.draw.rect(surf, c, (4, 7, 1, 1))
        return surf

    @staticmethod
    def _make_player_frame(state: str, idx: int) -> pygame.Surface:
        """Original 12x15 pixel-art explorer character (right-facing)."""
        surf = pygame.Surface((12, 15), pygame.SRCALPHA)
        bob = 1 if (state == "idle" and idx == 1) else 0

        # Cape / scarf fluttering behind
        cape_y = 6 + bob - (1 if state == "jump" else 0)
        pygame.draw.rect(surf, config.COLOR_PLAYER_CAPE, (0, cape_y, 3, 5))

        # Helmet / head
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (2, 0 + bob, 8, 7))
        pygame.draw.rect(surf, config.COLOR_PLAYER_BODY, (3, 1 + bob, 6, 5))
        # Visor & glowing cyan eye
        pygame.draw.rect(surf, config.COLOR_PLAYER_VISOR, (5, 2 + bob, 4, 3))
        surf.set_at((7, 3 + bob), config.COLOR_PLAYER_CAPE)
        surf.set_at((8, 3 + bob), config.COLOR_PLAYER_CAPE)

        # Torso
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (2, 6 + bob, 7, 5))
        pygame.draw.rect(surf, config.COLOR_PLAYER_CAPE, (3, 7 + bob, 5, 3))

        # Legs animated by state
        if state == "run":
            offsets = [(3, 11, 7, 12), (4, 11, 6, 11), (7, 11, 3, 12), (5, 11, 5, 11)]
            lx1, ly1, lx2, ly2 = offsets[idx % 4]
            pygame.draw.rect(surf, config.COLOR_PLAYER_BODY, (lx1, ly1, 2, 3))
            pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (lx2, ly2, 2, 3))
        elif state == "jump":
            pygame.draw.rect(surf, config.COLOR_PLAYER_BODY, (3, 10, 2, 3))
            pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (7, 11, 2, 3))
        elif state == "fall":
            pygame.draw.rect(surf, config.COLOR_PLAYER_BODY, (2, 11, 2, 4))
            pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (7, 11, 2, 4))
        else:
            pygame.draw.rect(surf, config.COLOR_PLAYER_BODY, (3, 11 + bob, 2, 4 - bob))
            pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (6, 11 + bob, 2, 4 - bob))

        return surf

    @staticmethod
    def _make_spike_up() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        for sx in (0, 8):
            pts = [(sx + 1, ts), (sx + 4, 4), (sx + 7, ts)]
            pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, pts)
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx + 3, 7), (sx + 4, 4), (sx + 5, 7)])
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 2, ts, 2))
        return surf

    @staticmethod
    def _make_moving_spike() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        c = ts // 2
        # Outer spikes
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, 0), (c - 2, 5), (c + 2, 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(c, ts), (c - 2, ts - 5), (c + 2, ts - 5)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(0, c), (5, c - 2), (5, c + 2)])
        pygame.draw.polygon(surf, config.COLOR_TRAP_METAL, [(ts, c), (ts - 5, c - 2), (ts - 5, c + 2)])
        pygame.draw.circle(surf, config.COLOR_HAZARD_RED, (c, c), 5)
        pygame.draw.circle(surf, config.COLOR_HAZARD_GLOW, (c, c), 2)
        return surf

    @staticmethod
    def _make_disappearing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_STONE_DARK)
        pygame.draw.rect(surf, config.COLOR_DISAPPEAR_VEIN, (0, 0, ts, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (2, 4, ts - 4, ts - 6))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (3, 7), (12, 7))
        pygame.draw.line(surf, config.COLOR_DISAPPEAR_VEIN, (5, 11), (10, 11))
        return surf

    @staticmethod
    def _make_collapsing_tile() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts))
        surf.fill(config.COLOR_CRACKED_STONE)
        pygame.draw.rect(surf, config.COLOR_STONE_TOP, (0, 0, ts, 2))
        # Jagged crack lines
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(4, 2), (7, 6), (5, 11), (8, 15)], 1)
        pygame.draw.lines(surf, config.COLOR_BG_DARK, False, [(11, 3), (10, 8), (13, 12)], 1)
        return surf

    @staticmethod
    def _make_falling_block() -> pygame.Surface:
        ts = config.TILE_SIZE
        surf = pygame.Surface((ts, ts), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_STONE_MID, (0, 0, ts, ts - 4))
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (1, 1, ts - 2, 2))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (0, ts - 6, ts, 2))
        for sx in (1, 6, 11):
            pygame.draw.polygon(surf, config.COLOR_HAZARD_RED, [(sx, ts - 4), (sx + 2, ts), (sx + 4, ts - 4)])
        return surf

    @staticmethod
    def _make_checkpoint(activated: bool) -> pygame.Surface:
        surf = pygame.Surface((16, 24), pygame.SRCALPHA)
        # Stone pole
        pygame.draw.rect(surf, config.COLOR_STONE_HIGHLIGHT, (6, 4, 3, 20))
        pygame.draw.rect(surf, config.COLOR_STONE_DARK, (4, 21, 7, 3))
        # Lantern / flag
        lamp_color = config.COLOR_CHECKPOINT_ON if activated else config.COLOR_CHECKPOINT_OFF
        pygame.draw.rect(surf, config.COLOR_PLAYER_OUTLINE, (8, 5, 7, 7))
        pygame.draw.rect(surf, lamp_color, (9, 6, 5, 5))
        if activated:
            pygame.draw.rect(surf, config.COLOR_PORTAL_INNER, (10, 7, 3, 3))
        return surf

    @staticmethod
    def _make_dart() -> pygame.Surface:
        surf = pygame.Surface((10, 4), pygame.SRCALPHA)
        pygame.draw.rect(surf, config.COLOR_HAZARD_RED, (0, 1, 8, 2))
        pygame.draw.rect(surf, config.COLOR_HAZARD_GLOW, (6, 0, 4, 4))
        return surf

    @staticmethod
    def _make_heart() -> pygame.Surface:
        surf = pygame.Surface((9, 8), pygame.SRCALPHA)
        c = config.COLOR_HEART
        pygame.draw.rect(surf, c, (1, 1, 3, 3))
        pygame.draw.rect(surf, c, (5, 1, 3, 3))
        pygame.draw.rect(surf, c, (0, 2, 9, 3))
        pygame.draw.rect(surf, c, (1, 5, 7, 1))
        pygame.draw.rect(surf, c, (2, 6, 5, 1))
        pygame.draw.rect(surf, c, (4, 7, 1, 1))
        return surf
