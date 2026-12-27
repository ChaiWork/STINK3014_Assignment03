"""Entry point and Phase 2 game loop for CALM TRAP: PIXEL EDITION."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional
import cv2
import pygame

# Ensure CALM_TRAP_PIXEL root is on sys.path regardless of working directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from ai.inference_adapter import InferenceAdapter
from biofeedback.controller import BiofeedbackController, BiofeedbackSnapshot
from biofeedback.visual_effects import BiofeedbackVisualEffects
from game.camera import Camera
from game.checkpoint import CheckpointManager
from game.game_state import GameState
from game.level import Level
from game.player import Player
from game.sfx import RetroSFX
from game.sprites import PixelArtBank
from game.trap_manager import TrapManager


class CalmTrapGame:
    """Phase 2 complete playable 2D pixel-art trap platformer (3 levels, 7 traps, checkpoints)."""

    def __init__(self, headless: bool = False, mode: Optional[str] = None) -> None:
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
        self.sfx = RetroSFX(enabled=not headless)
        self.state = GameState()
        self.biofeedback = BiofeedbackController(audio_enabled=not headless)
        self.bio_snapshot = BiofeedbackSnapshot()
        self.vfx = BiofeedbackVisualEffects()

        selected_mode = mode or ("SIMULATION" if headless else "DEMO")
        self.inference = InferenceAdapter(mode=selected_mode)
        self.inference.start()

        self.running = True
        self.elapsed_time = 0.0
        self.respawn_timer = 0.0
        self.fps = float(config.TARGET_FPS)
        self.hazard_speed = 1.0
        self.hint_visibility = 1.0
        self._checkpoint_notice_timer = 0.0

        self.level: Level
        self.player: Player
        self.camera: Camera
        self.traps: TrapManager
        self.checkpoints: CheckpointManager
        self._load_level(0)

    def _load_level(self, index: int) -> None:
        level_path = config.LEVELS_DIR / config.LEVEL_FILES[index]
        self.level = Level.from_json(level_path)
        self.player = Player(self.level.spawn_pos)
        self.camera = Camera(self.level.width_px, self.level.height_px)
        self.camera.reset(self.player.rect)
        self.traps = TrapManager.from_defs(self.level.trap_defs)
        self.checkpoints = CheckpointManager.from_defs(self.level.checkpoint_defs)
        self.respawn_timer = 0.0
        self._checkpoint_notice_timer = 0.0

    def restart_level(self) -> None:
        self.player.set_spawn(self.level.spawn_pos)
        self.player.respawn()
        self.checkpoints.reset()
        self.traps.reset()
        self.camera.reset(self.player.rect)
        self.state.mode_state = "PLAYING"
        self.state.level_time = 0.0
        self.respawn_timer = 0.0

    def restart_full_game(self) -> None:
        self.state.reset_run()
        self.biofeedback.reset()
        self._load_level(0)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.state.mode_state == "PLAYING":
                        self.state.mode_state = "PAUSED"
                    elif self.state.mode_state == "PAUSED":
                        self.state.mode_state = "PLAYING"
                elif event.key == pygame.K_TAB:
                    self.inference.toggle_mode()
                elif event.key == pygame.K_t:
                    self.inference.toggle_tta()
                elif event.key == pygame.K_1:
                    self.inference.set_mode("SIMULATION")
                    self.biofeedback.set_simulated_stress(0.15)
                elif event.key == pygame.K_2:
                    self.inference.set_mode("SIMULATION")
                    self.biofeedback.set_simulated_stress(0.50)
                elif event.key == pygame.K_3:
                    self.inference.set_mode("SIMULATION")
                    self.biofeedback.set_simulated_stress(0.85)
                elif event.key == pygame.K_4:
                    self.inference.set_mode("SIMULATION")
                    self.biofeedback.set_simulated_stress(1.00)
                elif event.key == pygame.K_0:
                    self.inference.set_mode("SIMULATION")
                    self.biofeedback.set_simulated_stress(0.00)
                elif event.key == pygame.K_m:
                    self.biofeedback.toggle_mute()
                elif event.key == pygame.K_r:
                    if self.state.mode_state in ("GAME_OVER", "VICTORY"):
                        self.restart_full_game()
                    else:
                        self.restart_level()
                elif event.key == pygame.K_q and self.state.mode_state in ("PAUSED", "GAME_OVER", "VICTORY"):
                    self.running = False
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and self.state.mode_state == "LEVEL_CLEAR":
                    if self.state.advance_level(len(config.LEVEL_FILES)):
                        self._load_level(self.state.current_level_index)
                elif event.key == pygame.K_SPACE and self.state.mode_state == "PLAYING":
                    if self.player.on_ground or self.player.coyote_timer > 0.0:
                        self.sfx.play_jump()
                    self.player.queue_jump()
            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_SPACE:
                    self.player.release_jump()

    def _read_move_dir(self) -> int:
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        return (1 if right else 0) - (1 if left else 0)

    def _handle_player_death(self) -> None:
        self.player.kill()
        self.sfx.play_death()
        self.state.record_death()
        if self.state.mode_state != "GAME_OVER":
            self.respawn_timer = 0.45

    def step(self, dt: float, move_dir: Optional[int] = None) -> None:
        if self.state.mode_state != "PLAYING":
            return

        self.elapsed_time += dt
        self.state.session_time += dt
        self.state.level_time += dt
        if self._checkpoint_notice_timer > 0.0:
            self._checkpoint_notice_timer = max(0.0, self._checkpoint_notice_timer - dt)

        # Update biofeedback constraints (Live CNN Webcam or Simulation Mode)
        inf = self.inference.get_latest()
        if self.inference.active_mode == "WEBCAM" and inf.source_mode == "CNN_WEBCAM":
            ext = (inf.raw_stress_prob, inf.predicted_label, inf.confidence, inf.source_mode)
            self.bio_snapshot = self.biofeedback.update(dt, external_prediction=ext)
        else:
            self.bio_snapshot = self.biofeedback.update(dt)
        self.hazard_speed = self.bio_snapshot.hazard_speed
        self.hint_visibility = self.bio_snapshot.hint_visibility
        shake_dx, shake_dy = self.vfx.compute_shake_offset(self.bio_snapshot.shake_magnitude, self.elapsed_time)
        self.camera.set_shake(shake_dx, shake_dy)

        if not self.player.alive:
            self.respawn_timer -= dt
            if self.respawn_timer <= 0.0:
                self.player.respawn()
                self.traps.reset()
                self.camera.reset(self.player.rect)
            return

        # Combine static level tiles + currently solid traps (disappearing/collapsing/landed blocks)
        combined_solids = self.level.solid_rects + self.traps.solid_rects
        direction = self._read_move_dir() if move_dir is None else move_dir

        self.player.update(
            dt=dt,
            move_dir=direction,
            solids=combined_solids,
            level_width=self.level.width_px,
            level_height=self.level.height_px,
        )

        # Check pit fall death from Player.update
        if not self.player.alive:
            self.sfx.play_death()
            self.state.record_death()
            if self.state.mode_state != "GAME_OVER":
                self.respawn_timer = 0.45
            return

        # Update traps & check hazard collision
        killed_by_trap, trap_triggered = self.traps.update(
            dt=dt,
            player=self.player,
            hazard_speed=self.hazard_speed,
            hint_visibility=self.hint_visibility,
        )
        if trap_triggered:
            self.sfx.play_trap_trigger()
        if killed_by_trap:
            self._handle_player_death()
            return

        # Checkpoints
        if self.checkpoints.update(self.player):
            self.sfx.play_checkpoint()
            self.state.record_checkpoint()
            self._checkpoint_notice_timer = 1.4

        # Level exit portal
        if self.player.rect.colliderect(self.level.exit_rect):
            self.sfx.play_level_clear()
            self.state.record_level_clear()
            if self.state.current_level_index + 1 < len(config.LEVEL_FILES):
                self.state.mode_state = "LEVEL_CLEAR"
            else:
                self.state.mode_state = "VICTORY"

        self.camera.update(dt, self.player.rect)

    def render(self) -> None:
        cam_off = self.camera.offset
        self.level.draw(self.canvas, cam_off, self.art, self.elapsed_time)
        self.checkpoints.draw(self.canvas, cam_off, self.art)
        self.traps.draw(self.canvas, cam_off, self.art, hint_visibility=self.hint_visibility)
        self.player.draw(self.canvas, cam_off, self.art)

        # Apply Constraint A (Tunnel Vision) BEFORE HUD so HUD remains crisp & readable
        self.vfx.apply_tunnel_vision(self.canvas, self.bio_snapshot.tunnel_vision)

        # Phase 3 HUD bar (Gameplay + Biofeedback Stress Meter + Simulation Mode Badge)
        hud_bar = pygame.Surface((config.INTERNAL_WIDTH, 28), pygame.SRCALPHA)
        hud_bar.fill((12, 13, 22, 215))
        self.canvas.blit(hud_bar, (0, 0))

        # Pixel hearts for lives
        for i in range(config.INITIAL_LIVES):
            hx = 6 + i * 11
            if i < self.state.lives:
                self.canvas.blit(self.art.heart_icon, (hx, 5))
            else:
                pygame.draw.rect(self.canvas, config.COLOR_STONE_DARK, (hx + 1, 6, 7, 6), 1)

        info_text = self.font_sm.render(
            f"{self.level.name}  |  SCORE:{self.state.score}  |  DEATHS:{self.state.deaths}",
            False,
            config.COLOR_TEXT_WHITE,
        )
        self.canvas.blit(info_text, (64, 4))

        # Color-coded Stress Meter + Constraint Readout (Row 2 of HUD)
        snap = self.bio_snapshot
        tier_color = (
            config.COLOR_CRITICAL
            if snap.tier == "CRITICAL"
            else (config.COLOR_ELEVATED if snap.tier == "ELEVATED" else config.COLOR_CALM)
        )
        meter_x, meter_y, meter_w, meter_h = 6, 17, 92, 7
        pygame.draw.rect(self.canvas, config.COLOR_STONE_DARK, (meter_x, meter_y, meter_w, meter_h))
        pygame.draw.rect(
            self.canvas,
            tier_color,
            (meter_x, meter_y, int(meter_w * snap.stress_intensity), meter_h),
        )
        pygame.draw.rect(self.canvas, config.COLOR_TEXT_MUTED, (meter_x, meter_y, meter_w, meter_h), 1)

        bio_text = self.font_sm.render(
            f"STRESS:{snap.stress_intensity:.2f} [{snap.tier}]  "
            f"TUNNEL:{int(snap.tunnel_vision * 100)}%  HAZARD:{snap.hazard_speed:.1f}x  [{snap.source_mode}]",
            False,
            tier_color,
        )
        self.canvas.blit(bio_text, (104, 16))

        fps_text = self.font_sm.render(f"{self.fps:3.0f} FPS", False, config.COLOR_TEXT_MUTED)
        self.canvas.blit(fps_text, (config.INTERNAL_WIDTH - fps_text.get_width() - 6, 4))

        # Critical warning border & escalation notice
        self.vfx.draw_warning_overlay(
            self.canvas, snap.tier, snap.flash_timer, snap.notice_text, self.font_sm, self.elapsed_time
        )

        # Optional live webcam preview inset when in WEBCAM mode
        if self.inference.active_mode == "WEBCAM":
            preview_bgr = self.inference.get_preview_frame()
            if preview_bgr is not None:
                preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                cam_surf = pygame.image.frombuffer(
                    preview_rgb.tobytes(), (preview_rgb.shape[1], preview_rgb.shape[0]), "RGB"
                )
                px = config.INTERNAL_WIDTH - preview_rgb.shape[1] - 6
                py = 32
                self.canvas.blit(cam_surf, (px, py))
                pygame.draw.rect(
                    self.canvas, tier_color, (px - 1, py - 1, preview_rgb.shape[1] + 2, preview_rgb.shape[0] + 2), 1
                )

        if self._checkpoint_notice_timer > 0.0:
            cp_surf = self.font_sm.render("CHECKPOINT ACTIVATED! +150", False, config.COLOR_PORTAL_OUTER)
            self.canvas.blit(cp_surf, (config.INTERNAL_WIDTH // 2 - cp_surf.get_width() // 2, 34))

        if self.state.mode_state == "PAUSED":
            self._draw_center_banner("PAUSED", "ESC: Resume   |   R: Restart Level   |   Q: Quit")
        elif self.state.mode_state == "LEVEL_CLEAR":
            self._draw_center_banner(
                f"{self.level.name} CLEARED!",
                f"Score: {self.state.score}   |   Press SPACE or ENTER for Next Level",
            )
        elif self.state.mode_state == "GAME_OVER":
            self._draw_center_banner(
                "GAME OVER",
                f"Final Score: {self.state.score}   |   Deaths: {self.state.deaths}   |   R: Retry   Q: Quit",
                color=config.COLOR_HAZARD_RED,
            )
        elif self.state.mode_state == "VICTORY":
            self._draw_center_banner(
                "VICTORY! ALL LEVELS CLEARED",
                f"Score: {self.state.score}  |  Deaths: {self.state.deaths}  |  Time: {self.state.session_time:.1f}s  |  R: Replay",
            )
        elif not self.player.alive:
            self._draw_center_banner("TRAPPED!", "Respawning at checkpoint...", color=config.COLOR_HAZARD_RED)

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
        overlay.fill((10, 11, 18, 175))
        self.canvas.blit(overlay, (0, 0))

        t_surf = self.font_md.render(title, False, color)
        s_surf = self.font_sm.render(subtitle, False, config.COLOR_TEXT_WHITE)
        cx, cy = config.INTERNAL_WIDTH // 2, config.INTERNAL_HEIGHT // 2
        self.canvas.blit(t_surf, (cx - t_surf.get_width() // 2, cy - 16))
        self.canvas.blit(s_surf, (cx - s_surf.get_width() // 2, cy + 6))

    def run(self) -> None:
        try:
            while self.running:
                dt = self.clock.tick(config.TARGET_FPS) / 1000.0
                if dt > 0:
                    self.fps = self.clock.get_fps() or config.TARGET_FPS
                self.handle_events()
                self.step(dt)
                self.render()
        finally:
            self.inference.stop()
            pygame.quit()


if __name__ == "__main__":
    CalmTrapGame().run()
