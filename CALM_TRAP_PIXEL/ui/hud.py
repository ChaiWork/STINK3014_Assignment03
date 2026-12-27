"""Real-time pixel-art HUD displaying all 11 required gameplay and biofeedback metrics."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pygame

import config
from ui.stress_meter import StressMeterWidget
from ui.webcam_preview import WebcamPreviewWidget


class PixelHUD:
    """Renders crisp, readable gameplay + biofeedback HUD at 480x270 logical resolution."""

    def __init__(self, font_sm: pygame.font.Font) -> None:
        self.font_sm = font_sm

    def draw(
        self,
        surface: pygame.Surface,
        state,
        level,
        snap,
        art,
        fps: float,
        preview_bgr: Optional[np.ndarray],
        active_mode: str,
        checkpoint_notice_timer: float = 0.0,
    ) -> None:
        # Top HUD backdrop (compact 31px bar)
        hud_bar = pygame.Surface((config.INTERNAL_WIDTH, 32), pygame.SRCALPHA)
        hud_bar.fill((12, 13, 22, 220))
        surface.blit(hud_bar, (0, 0))

        # Row 1: Lives (hearts), Level, Score, Deaths, FPS
        for i in range(config.INITIAL_LIVES):
            hx = 6 + i * 11
            if i < state.lives:
                surface.blit(art.heart_icon, (hx, 4))
            else:
                pygame.draw.rect(surface, config.COLOR_STONE_DARK, (hx + 1, 5, 7, 6), 1)

        top_info = self.font_sm.render(
            f"{level.name}  |  SCORE:{state.score}  |  DEATHS:{state.deaths}",
            False,
            config.COLOR_TEXT_WHITE,
        )
        surface.blit(top_info, (64, 3))

        fps_surf = self.font_sm.render(f"{fps:3.0f} FPS", False, config.COLOR_TEXT_MUTED)
        surface.blit(fps_surf, (config.INTERNAL_WIDTH - fps_surf.get_width() - 6, 3))

        # Row 2: Color-coded Stress Meter + Biofeedback Readout
        tier_col = StressMeterWidget.tier_color(snap.tier)
        StressMeterWidget.draw(surface, 6, 18, 84, 8, snap.stress_intensity, snap.tier)

        conf_pct = int(round(snap.confidence * 100))
        tunnel_pct = int(round(snap.tunnel_vision * 100))
        bio_readout = (
            f"STRESS:{snap.stress_intensity:.2f} [{snap.tier}]  "
            f"{snap.predicted_label.upper()}({conf_pct}%)  "
            f"TUNNEL:{tunnel_pct}%  SPD:{snap.hazard_speed:.1f}x  [{snap.source_mode}]"
        )
        bio_surf = self.font_sm.render(bio_readout, False, tier_col)
        surface.blit(bio_surf, (96, 17))

        if checkpoint_notice_timer > 0.0:
            cp_surf = self.font_sm.render("CHECKPOINT ACTIVATED! +150", False, config.COLOR_PORTAL_OUTER)
            surface.blit(cp_surf, (config.INTERNAL_WIDTH // 2 - cp_surf.get_width() // 2, 38))

        if active_mode == "WEBCAM":
            WebcamPreviewWidget.draw(surface, preview_bgr, snap.tier, snap.source_mode, self.font_sm)
