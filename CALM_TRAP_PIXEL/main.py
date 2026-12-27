"""Entry point and Phase 1 game loop for CALM TRAP: PIXEL EDITION."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional
import pygame

# Ensure CALM_TRAP_PIXEL root is on sys.path regardless of working directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from game.camera import Camera
from game.level import Level
from game.player import Player
from game.sprites import PixelArtBank


class CalmTrapGame:
    """Phase 1 playable 2D pixel-art platformer foundation."""

    def __init__(self, headless: bool = False) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        pygame.init()
        pygame.display.set_caption(config.GAME_TITLE)

        flags = 0 if headless else pygame.RESIZABLE
        self.screen = pygame.display.set_mode((config.WINDOW_WIDTH, config.WINDOW_HEIGHT), flags)
        self.canvas = pygame.Surface((config.INTERNAL_WIDTH, config.INTERNAL_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_sm = pygame.font.SysFont("consolas", 9, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 14, bold=True)

        self.art = PixelArtBank()
        self.level = Level.from_json(config.LEVELS_DIR / "level_01.json")
        self.player = Player(self.level.spawn_pos)
        self.camera = Camera(self.level.width_px, self.level.height_px)
        self.camera.reset(self.player.rect)

        self.running = True
        self.paused = False
        self.level_cleared = False
        self.elapsed_time = 0.0
        self.respawn_timer = 0.0
        self.fps = float(config.TARGET_FPS)

    def restart_level(self) -> None:
        self.player.set_spawn(self.level.spawn_pos)
        self.player.respawn()
        self.camera.reset(self.player.rect)
        self.paused = False
        self.level_cleared = False
        self.respawn_timer = 0.0

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.restart_level()
                elif event.key == pygame.K_q and self.paused:
                    self.running = False
                elif event.key == pygame.K_SPACE and not self.paused and not self.level_cleared:
                    self.player.queue_jump()
            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_SPACE:
                    self.player.release_jump()

    def _read_move_dir(self) -> int:
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        return (1 if right else 0) - (1 if left else 0)

    def step(self, dt: float, move_dir: Optional[int] = None) -> None:
        if self.paused or self.level_cleared:
            return

        self.elapsed_time += dt

        if not self.player.alive:
            self.respawn_timer -= dt
            if self.respawn_timer <= 0.0:
                self.player.respawn()
                self.camera.reset(self.player.rect)
            return

        direction = self._read_move_dir() if move_dir is None else move_dir
        self.player.update(
            dt=dt,
            move_dir=direction,
            solids=self.level.solid_rects,
            level_width=self.level.width_px,
            level_height=self.level.height_px,
        )

        if not self.player.alive:
            self.respawn_timer = 0.40
            return

        if self.player.rect.colliderect(self.level.exit_rect):
            self.level_cleared = True

        self.camera.update(dt, self.player.rect)

    def render(self) -> None:
        self.level.draw(self.canvas, self.camera.offset, self.art, self.elapsed_time)
        self.player.draw(self.canvas, self.camera.offset, self.art)

        # Minimal crisp Phase 1 HUD
        hud_bar = pygame.Surface((config.INTERNAL_WIDTH, 18), pygame.SRCALPHA)
        hud_bar.fill((12, 13, 22, 190))
        self.canvas.blit(hud_bar, (0, 0))

        left_text = self.font_sm.render(
            f"{self.level.name}   |   DEATHS: {self.player.deaths}",
            False,
            config.COLOR_TEXT_WHITE,
        )
        right_text = self.font_sm.render(
            f"A/D:MOVE  SPACE:JUMP  R:RESTART  ESC:PAUSE  |  {self.fps:4.0f} FPS",
            False,
            config.COLOR_TEXT_MUTED,
        )
        self.canvas.blit(left_text, (6, 4))
        self.canvas.blit(right_text, (config.INTERNAL_WIDTH - right_text.get_width() - 6, 4))

        if self.paused:
            self._draw_center_banner("PAUSED", "ESC: Resume   |   R: Restart   |   Q: Quit")
        elif self.level_cleared:
            self._draw_center_banner("LEVEL CLEARED!", f"Deaths: {self.player.deaths}   |   Press R to Replay")
        elif not self.player.alive:
            self._draw_center_banner("FELL!", "Respawning...", color=config.COLOR_HAZARD_RED)

        # Nearest-neighbor crisp pixel-art scaling to display surface
        win_w, win_h = self.screen.get_size()
        scaled = pygame.transform.scale(self.canvas, (win_w, win_h))
        self.screen.blit(scaled, (0, 0))
        pygame.display.flip()

    def _draw_center_banner(
        self,
        title: str,
        subtitle: str,
        color: tuple[int, int, int] = config.COLOR_PORTAL_OUTER,
    ) -> None:
        overlay = pygame.Surface((config.INTERNAL_WIDTH, config.INTERNAL_HEIGHT), pygame.SRCALPHA)
        overlay.fill((10, 11, 18, 165))
        self.canvas.blit(overlay, (0, 0))

        t_surf = self.font_md.render(title, False, color)
        s_surf = self.font_sm.render(subtitle, False, config.COLOR_TEXT_WHITE)
        cx, cy = config.INTERNAL_WIDTH // 2, config.INTERNAL_HEIGHT // 2
        self.canvas.blit(t_surf, (cx - t_surf.get_width() // 2, cy - 16))
        self.canvas.blit(s_surf, (cx - s_surf.get_width() // 2, cy + 6))

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(config.TARGET_FPS) / 1000.0
            if dt > 0:
                self.fps = self.clock.get_fps() or config.TARGET_FPS
            self.handle_events()
            self.step(dt)
            self.render()
        pygame.quit()


if __name__ == "__main__":
    CalmTrapGame().run()
