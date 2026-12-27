"""Live webcam preview inset widget with tier-colored border and mode badge."""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
import pygame

import config
from ui.stress_meter import StressMeterWidget


class WebcamPreviewWidget:
    """Draws the live webcam thumbnail + prediction source badge when active."""

    @staticmethod
    def draw(
        surface: pygame.Surface,
        preview_bgr: Optional[np.ndarray],
        tier: str,
        source_mode: str,
        font_sm: pygame.font.Font,
    ) -> None:
        if preview_bgr is None:
            return
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        h, w = preview_rgb.shape[:2]
        cam_surf = pygame.image.frombuffer(preview_rgb.tobytes(), (w, h), "RGB")

        px = config.INTERNAL_WIDTH - w - 6
        py = 36
        border_col = StressMeterWidget.tier_color(tier)
        surface.blit(cam_surf, (px, py))
        pygame.draw.rect(surface, border_col, (px - 1, py - 1, w + 2, h + 2), 1)

        badge = font_sm.render(source_mode, False, config.COLOR_TEXT_WHITE)
        bg = pygame.Surface((w, 11), pygame.SRCALPHA)
        bg.fill((12, 13, 22, 190))
        surface.blit(bg, (px, py + h - 11))
        surface.blit(badge, (px + 3, py + h - 10))
