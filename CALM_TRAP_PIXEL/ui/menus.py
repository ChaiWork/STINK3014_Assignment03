"""Main Menu, Settings, Instructions, Pause, Game Over, and Victory screens."""

from __future__ import annotations

from typing import Optional
import pygame

import config
from analytics.session_summary import SessionSummary


class MenuRenderer:
    """Renders retro pixel-art menus and post-session summary overlays."""

    MAIN_OPTIONS = ["START GAME", "GAME MODE", "SETTINGS", "INSTRUCTIONS", "EXIT"]
    SETTINGS_OPTIONS = ["AUDIO ALERTS", "CNN FLIP TTA", "BACK"]

    def __init__(self, font_sm: pygame.font.Font, font_md: pygame.font.Font) -> None:
        self.font_sm = font_sm
        self.font_md = font_md
        self.main_index = 0
        self.settings_index = 0

    def draw_main_menu(self, surface: pygame.Surface, art, selected_mode: str, elapsed_time: float) -> None:
        surface.fill(config.COLOR_BG_DARK)
        # Subtle brick backdrop
        bg_w, bg_h = art.bg_tile.get_size()
        for bx in range(0, config.INTERNAL_WIDTH, bg_w):
            for by in range(0, config.INTERNAL_HEIGHT, bg_h):
                surface.blit(art.bg_tile, (bx, by))

        cx = config.INTERNAL_WIDTH // 2
        title = self.font_md.render("CALM TRAP: PIXEL EDITION", False, config.COLOR_PORTAL_OUTER)
        sub = self.font_sm.render("STAY CALM TO SURVIVE  |  STINK3014 BIOFEEDBACK PLATFORMER", False, config.COLOR_TEXT_MUTED)
        surface.blit(title, (cx - title.get_width() // 2, 34))
        surface.blit(sub, (cx - sub.get_width() // 2, 54))

        # Menu box
        pygame.draw.rect(surface, (20, 22, 36), (cx - 115, 76, 230, 128))
        pygame.draw.rect(surface, config.COLOR_STONE_HIGHLIGHT, (cx - 115, 76, 230, 128), 1)

        for idx, opt in enumerate(self.MAIN_OPTIONS):
            label = f"GAME MODE: {selected_mode}" if opt == "GAME MODE" else opt
            active = idx == self.main_index
            color = config.COLOR_ELEVATED if active else config.COLOR_TEXT_WHITE
            prefix = "> " if active else "  "
            txt = self.font_sm.render(prefix + label, False, color)
            surface.blit(txt, (cx - 95, 90 + idx * 22))

        hint = self.font_sm.render("UP/DOWN: Select   |   ENTER/SPACE: Confirm", False, config.COLOR_TEXT_MUTED)
        surface.blit(hint, (cx - hint.get_width() // 2, 234))

    def draw_settings(self, surface: pygame.Surface, muted: bool, use_tta: bool) -> None:
        surface.fill(config.COLOR_BG_DARK)
        cx = config.INTERNAL_WIDTH // 2
        title = self.font_md.render("SETTINGS", False, config.COLOR_PORTAL_OUTER)
        surface.blit(title, (cx - title.get_width() // 2, 42))

        labels = [
            f"AUDIO ALERTS: {'OFF (MUTED)' if muted else 'ON'}",
            f"CNN FLIP TTA: {'ON' if use_tta else 'OFF'}",
            "BACK TO MENU",
        ]
        for idx, lbl in enumerate(labels):
            active = idx == self.settings_index
            color = config.COLOR_ELEVATED if active else config.COLOR_TEXT_WHITE
            txt = self.font_sm.render(("> " if active else "  ") + lbl, False, color)
            surface.blit(txt, (cx - 90, 96 + idx * 26))

        hint = self.font_sm.render("ENTER/SPACE: Toggle   |   ESC: Back", False, config.COLOR_TEXT_MUTED)
        surface.blit(hint, (cx - hint.get_width() // 2, 224))

    def draw_instructions(self, surface: pygame.Surface) -> None:
        surface.fill(config.COLOR_BG_DARK)
        cx = config.INTERNAL_WIDTH // 2
        title = self.font_md.render("INSTRUCTIONS & BIOFEEDBACK", False, config.COLOR_PORTAL_OUTER)
        surface.blit(title, (cx - title.get_width() // 2, 22))

        lines = [
            "MOVEMENT: A / D or Left / Right   |   JUMP: Space   |   R: Restart",
            "MODES   : TAB toggles Webcam CNN <-> Simulation Mode",
            "SIM KEYS: 1=Calm(0.15)  2=Elevated(0.50)  3=Critical(0.85)  4=Max  0=Reset",
            "-----------------------------------------------------------------------",
            "CALM (<0.30)     : Normal trap speed (1.0x), clear vision",
            "ELEVATED (0.3-0.7): Tunnel vision + shake + faster traps (1.0x-2.0x)",
            "CRITICAL (>0.70) : Strong tunnel vision, red alert, traps up to 3.0x",
            "-----------------------------------------------------------------------",
            "Press ESC or ENTER to return to Main Menu",
        ]
        for idx, line in enumerate(lines):
            col = config.COLOR_CALM if idx == 4 else (config.COLOR_ELEVATED if idx == 5 else (config.COLOR_CRITICAL if idx == 6 else config.COLOR_TEXT_WHITE))
            txt = self.font_sm.render(line, False, col)
            surface.blit(txt, (24, 58 + idx * 20))

    def draw_overlay_banner(
        self,
        surface: pygame.Surface,
        title: str,
        subtitle: str,
        color: tuple[int, int, int] = config.COLOR_PORTAL_OUTER,
        summary: Optional[SessionSummary] = None,
    ) -> None:
        overlay = pygame.Surface((config.INTERNAL_WIDTH, config.INTERNAL_HEIGHT), pygame.SRCALPHA)
        overlay.fill((10, 11, 18, 190))
        surface.blit(overlay, (0, 0))

        cx, cy = config.INTERNAL_WIDTH // 2, config.INTERNAL_HEIGHT // 2
        t_surf = self.font_md.render(title, False, color)
        surface.blit(t_surf, (cx - t_surf.get_width() // 2, cy - 58 if summary else cy - 16))

        if summary is not None:
            stats = [
                f"Final Score: {summary.final_score}   |   Deaths: {summary.deaths}   |   Duration: {summary.duration_sec:.1f}s",
                f"Avg Stress: {summary.avg_stress:.2f}   |   Max Stress: {summary.max_stress:.2f}",
                f"Tier Time -> Calm: {summary.time_calm:.1f}s  |  Elevated: {summary.time_elevated:.1f}s  |  Critical: {summary.time_critical:.1f}s",
            ]
            for i, line in enumerate(stats):
                s = self.font_sm.render(line, False, config.COLOR_TEXT_WHITE)
                surface.blit(s, (cx - s.get_width() // 2, cy - 26 + i * 16))

        sub_surf = self.font_sm.render(subtitle, False, config.COLOR_ELEVATED)
        surface.blit(sub_surf, (cx - sub_surf.get_width() // 2, cy + 36 if summary else cy + 8))
