"""Entry point and complete Phase 5 game loop for CALM TRAP: PIXEL EDITION."""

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
from ai.inference_adapter import InferenceAdapter
from analytics.csv_logger import SessionCSVLogger
from analytics.session_summary import SessionSummary, compute_session_summary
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
from ui.hud import PixelHUD
from ui.menus import MenuRenderer
from ui.webcam_preview import WebcamPreviewWidget


class CalmTrapGame:
    """Complete 2D pixel-art biofeedback platformer with Menus, HUD, CNN, and CSV Analytics."""

    MODES = ["DEMO", "WEBCAM", "SIMULATION"]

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
        self.font_hd = pygame.font.SysFont("consolas", 12, bold=True)

        self.art = PixelArtBank()
        self.sfx = RetroSFX(enabled=not headless)
        self.state = GameState(mode_state="PLAYING" if headless else "MAIN_MENU")
        self.biofeedback = BiofeedbackController(audio_enabled=not headless)
        self.bio_snapshot = BiofeedbackSnapshot()
        self.vfx = BiofeedbackVisualEffects()
        self.hud = PixelHUD(self.font_sm)
        self.menus = MenuRenderer(self.font_sm, self.font_md)

        self.headless = headless
        self.selected_mode = mode or ("SIMULATION" if headless else "DEMO")
        self.inference = InferenceAdapter(mode=self.selected_mode)
        if headless or self.selected_mode != "SIMULATION":
            self.inference.start()

        self.csv_logger = SessionCSVLogger(enabled=not headless)
        self.session_summary: Optional[SessionSummary] = None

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

    def _start_new_run(self) -> None:
        self.csv_logger.close()
        self.csv_logger = SessionCSVLogger(enabled=not self.headless)
        self.session_summary = None
        self.state.reset_run()
        self.biofeedback.reset()
        self.inference.set_mode("SIMULATION" if self.selected_mode == "SIMULATION" else "WEBCAM")
        self._load_level(0)

    def restart_level(self) -> None:
        self.player.set_spawn(self.level.spawn_pos)
        self.player.respawn()
        self.checkpoints.reset()
        self.traps.reset()
        self.camera.reset(self.player.rect)
        self.state.mode_state = "PLAYING"
        self.state.level_time = 0.0
        self.respawn_timer = 0.0

    def _finalize_summary(self) -> None:
        self.session_summary = compute_session_summary(
            records=self.csv_logger.records,
            deaths=self.state.deaths,
            final_score=self.state.score,
            duration_sec=self.state.session_time,
            session_id=self.csv_logger.session_id,
            csv_path=str(self.csv_logger.csv_path),
        )

    def _handle_menu_key(self, key: int) -> None:
        if self.state.mode_state == "MAIN_MENU":
            if key in (pygame.K_UP, pygame.K_w):
                self.menus.main_index = (self.menus.main_index - 1) % len(MenuRenderer.MAIN_OPTIONS)
            elif key in (pygame.K_DOWN, pygame.K_s):
                self.menus.main_index = (self.menus.main_index + 1) % len(MenuRenderer.MAIN_OPTIONS)
            elif key in (pygame.K_RETURN, pygame.K_SPACE):
                choice = MenuRenderer.MAIN_OPTIONS[self.menus.main_index]
                if choice == "START GAME":
                    self._start_new_run()
                elif choice == "GAME MODE":
                    idx = (self.MODES.index(self.selected_mode) + 1) % len(self.MODES)
                    self.selected_mode = self.MODES[idx]
                elif choice == "SETTINGS":
                    self.state.mode_state = "SETTINGS"
                elif choice == "INSTRUCTIONS":
                    self.state.mode_state = "INSTRUCTIONS"
                elif choice == "EXIT":
                    self.running = False
        elif self.state.mode_state == "SETTINGS":
            if key in (pygame.K_UP, pygame.K_w):
                self.menus.settings_index = (self.menus.settings_index - 1) % len(MenuRenderer.SETTINGS_OPTIONS)
            elif key in (pygame.K_DOWN, pygame.K_s):
                self.menus.settings_index = (self.menus.settings_index + 1) % len(MenuRenderer.SETTINGS_OPTIONS)
            elif key == pygame.K_ESCAPE:
                self.state.mode_state = "MAIN_MENU"
            elif key in (pygame.K_RETURN, pygame.K_SPACE):
                choice = MenuRenderer.SETTINGS_OPTIONS[self.menus.settings_index]
                if choice == "AUDIO ALERTS":
                    self.biofeedback.toggle_mute()
                elif choice == "CNN FLIP TTA":
                    self.inference.toggle_tta()
                elif choice == "BACK":
                    self.state.mode_state = "MAIN_MENU"
        elif self.state.mode_state == "INSTRUCTIONS":
            if key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE):
                self.state.mode_state = "MAIN_MENU"

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if self.state.mode_state in ("MAIN_MENU", "SETTINGS", "INSTRUCTIONS"):
                    self._handle_menu_key(event.key)
                    continue

                if event.key == pygame.K_ESCAPE:
                    if self.state.mode_state == "PLAYING":
                        self.state.mode_state = "PAUSED"
                    elif self.state.mode_state == "PAUSED":
                        self.state.mode_state = "PLAYING"
                elif event.key == pygame.K_TAB:
                    self.inference.toggle_mode()
                elif event.key == pygame.K_t:
                    self.inference.toggle_tta()
                elif event.key == pygame.K_m:
                    self.biofeedback.toggle_mute()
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
                elif event.key == pygame.K_r:
                    if self.state.mode_state in ("GAME_OVER", "VICTORY"):
                        self._start_new_run()
                    else:
                        self.restart_level()
                elif event.key == pygame.K_q and self.state.mode_state in ("PAUSED", "GAME_OVER", "VICTORY"):
                    self.state.mode_state = "MAIN_MENU"
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and self.state.mode_state == "LEVEL_CLEAR":
                    if self.state.advance_level(len(config.LEVEL_FILES)):
                        self._load_level(self.state.current_level_index)
                    else:
                        self._finalize_summary()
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

    def _log_current_sample(self, status: str, force: bool = False) -> None:
        snap = self.bio_snapshot
        self.csv_logger.log_sample(
            elapsed_sec=self.state.session_time,
            stress_intensity=snap.stress_intensity,
            predicted_class=snap.predicted_label,
            cnn_confidence=snap.confidence,
            stress_tier=snap.tier,
            tunnel_vision=snap.tunnel_vision,
            hazard_speed=snap.hazard_speed,
            current_level=self.level.level_id,
            player_score=self.state.score,
            player_lives=self.state.lives,
            player_status=status,
            force=force,
        )

    def _handle_player_death(self) -> None:
        self.player.kill()
        self.sfx.play_death()
        self.state.record_death()
        self._log_current_sample("TRAPPED", force=True)
        if self.state.mode_state == "GAME_OVER":
            self._finalize_summary()
        else:
            self.respawn_timer = 0.45

    def step(self, dt: float, move_dir: Optional[int] = None) -> None:
        if self.state.mode_state != "PLAYING":
            self.elapsed_time += dt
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

        combined_solids = self.level.solid_rects + self.traps.solid_rects
        direction = self._read_move_dir() if move_dir is None else move_dir

        self.player.update(
            dt=dt,
            move_dir=direction,
            solids=combined_solids,
            level_width=self.level.width_px,
            level_height=self.level.height_px,
        )

        if not self.player.alive:
            self.sfx.play_death()
            self.state.record_death()
            self._log_current_sample("FELL", force=True)
            if self.state.mode_state == "GAME_OVER":
                self._finalize_summary()
            else:
                self.respawn_timer = 0.45
            return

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

        if self.checkpoints.update(self.player):
            self.sfx.play_checkpoint()
            self.state.record_checkpoint()
            self._checkpoint_notice_timer = 1.4
            self._log_current_sample("CHECKPOINT", force=True)

        if self.player.rect.colliderect(self.level.exit_rect):
            self.sfx.play_level_clear()
            self.state.record_level_clear()
            self._log_current_sample("LEVEL_CLEAR", force=True)
            if self.state.current_level_index + 1 < len(config.LEVEL_FILES):
                self.state.mode_state = "LEVEL_CLEAR"
            else:
                self.state.mode_state = "VICTORY"
                self._finalize_summary()
            return

        self._log_current_sample("ALIVE", force=False)
        self.camera.update(dt, self.player.rect)

    def render(self) -> None:
        if self.state.mode_state == "MAIN_MENU":
            self.menus.draw_main_menu(self.canvas, self.art, self.selected_mode, self.elapsed_time)
        elif self.state.mode_state == "SETTINGS":
            self.menus.draw_settings(self.canvas, self.biofeedback.alerts.muted, self.inference.engine.use_tta)
        elif self.state.mode_state == "INSTRUCTIONS":
            self.menus.draw_instructions(self.canvas)
        else:
            cam_off = self.camera.offset
            self.level.draw(self.canvas, cam_off, self.art, self.elapsed_time)
            self.checkpoints.draw(self.canvas, cam_off, self.art)
            self.traps.draw(self.canvas, cam_off, self.art, hint_visibility=self.hint_visibility)
            self.player.draw(self.canvas, cam_off, self.art)

            # Apply Constraint A (Tunnel Vision) BEFORE HUD so HUD stays crisp
            self.vfx.apply_tunnel_vision(self.canvas, self.bio_snapshot.tunnel_vision)

            preview_bgr = self.inference.get_preview_frame() if self.inference.active_mode == "WEBCAM" else None
            self.hud.draw(
                surface=self.canvas,
                state=self.state,
                level=self.level,
                snap=self.bio_snapshot,
                art=self.art,
                fps=self.fps,
                preview_bgr=preview_bgr,
                active_mode=self.inference.active_mode,
                checkpoint_notice_timer=self._checkpoint_notice_timer,
            )

            self.vfx.draw_warning_overlay(
                self.canvas,
                self.bio_snapshot.tier,
                self.bio_snapshot.flash_timer,
                self.bio_snapshot.notice_text,
                self.font_sm,
                self.elapsed_time,
            )

            if self.state.mode_state == "PAUSED":
                self.menus.draw_overlay_banner(
                    self.canvas, "PAUSED", "ESC: Resume   |   R: Restart Level   |   Q: Main Menu"
                )
            elif self.state.mode_state == "LEVEL_CLEAR":
                self.menus.draw_overlay_banner(
                    self.canvas,
                    f"{self.level.name} CLEARED!",
                    f"Score: {self.state.score}   |   Press SPACE or ENTER for Next Level",
                )
            elif self.state.mode_state == "GAME_OVER":
                self.menus.draw_overlay_banner(
                    self.canvas,
                    "GAME OVER",
                    "R: Retry Full Run   |   Q: Main Menu",
                    color=config.COLOR_HAZARD_RED,
                    summary=self.session_summary,
                )
            elif self.state.mode_state == "VICTORY":
                self.menus.draw_overlay_banner(
                    self.canvas,
                    "VICTORY! ALL LEVELS CLEARED",
                    "R: Play Again   |   Q: Main Menu",
                    summary=self.session_summary,
                )
            elif not self.player.alive:
                self.menus.draw_overlay_banner(
                    self.canvas, "TRAPPED!", "Respawning at checkpoint...", color=config.COLOR_HAZARD_RED
                )

        win_w, win_h = self.screen.get_size()
        scaled = pygame.transform.scale(self.canvas, (win_w, win_h))
        self.screen.blit(scaled, (0, 0))

        # Draw crisp HD webcam preview on native display surface (does not blur pixel-art world)
        if self.state.mode_state not in ("MAIN_MENU", "SETTINGS", "INSTRUCTIONS") and self.inference.active_mode == "WEBCAM":
            preview_bgr = self.inference.get_preview_frame()
            WebcamPreviewWidget.draw_hd(
                screen=self.screen,
                preview_bgr=preview_bgr,
                tier=self.bio_snapshot.tier,
                source_mode=self.bio_snapshot.source_mode,
                predicted_label=self.bio_snapshot.predicted_label,
                confidence=self.bio_snapshot.confidence,
                font_hd=self.font_hd,
            )

        pygame.display.flip()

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
            self.csv_logger.close()
            self.inference.stop()
            pygame.quit()


if __name__ == "__main__":
    CalmTrapGame().run()
