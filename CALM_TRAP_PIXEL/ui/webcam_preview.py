"""Live webcam preview inset widget with tier-colored border and crisp HD overlay."""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
import pygame

import config
from ui.stress_meter import StressMeterWidget


class WebcamPreviewWidget:
    """Draws the live webcam thumbnail + prediction source badge."""

    @staticmethod
    def draw_hd(
        screen: pygame.Surface,
        preview_bgr: Optional[np.ndarray],
        tier: str,
        source_mode: str,
        predicted_label: str,
        confidence: float,
        font_hd: pygame.font.Font,
    ) -> None:
        """Render crisp high-resolution webcam preview directly onto the display screen."""
        if preview_bgr is None:
            return
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        h, w = preview_rgb.shape[:2]
        cam_surf = pygame.image.frombuffer(preview_rgb.tobytes(), (w, h), "RGB")

        win_w, win_h = screen.get_size()
        scale_y = win_h / float(config.INTERNAL_HEIGHT)
        px = win_w - w - 12
        py = int(34 * scale_y) + 6

        border_col = StressMeterWidget.tier_color(tier)
        screen.blit(cam_surf, (px, py))
        pygame.draw.rect(screen, border_col, (px - 2, py - 2, w + 4, h + 4), 2)

        # Crisp anti-aliased bottom status strip
        strip_h = 22
        bg = pygame.Surface((w, strip_h), pygame.SRCALPHA)
        bg.fill((12, 13, 22, 205))
        screen.blit(bg, (px, py + h - strip_h))

        conf_pct = int(round(confidence * 100))
        if predicted_label == "NoFace":
            status_txt = f"{source_mode} | NO FACE"
        else:
            status_txt = f"{source_mode} | {predicted_label.upper()} {conf_pct}%"

        badge = font_hd.render(status_txt, True, config.COLOR_TEXT_WHITE)
        screen.blit(badge, (px + 6, py + h - strip_h + 4))
