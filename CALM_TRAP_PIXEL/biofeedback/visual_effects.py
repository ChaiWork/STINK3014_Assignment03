"""Visual biofeedback effects: radial Tunnel Vision vignette, camera shake, and critical borders."""

from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np
import pygame

import config


class BiofeedbackVisualEffects:
    """Fast precomputed radial vignette and warning overlays at logical pixel-art resolution."""

    def __init__(
        self,
        width: int = config.INTERNAL_WIDTH,
        height: int = config.INTERNAL_HEIGHT,
    ) -> None:
        self.width = width
        self.height = height

        # Precompute normalized radial distance field [0 at center .. 1 at corners]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - width * 0.5) / (width * 0.5)
        ny = (yy - height * 0.5) / (height * 0.5)
        dist = np.sqrt(nx * nx + ny * ny)
        # Smooth outer-edge falloff leaving center clear for gameplay visibility
        self._radial_mask = np.clip((dist - 0.35) / 0.78, 0.0, 1.0) ** 1.65

        self._last_quantized_intensity = -1.0
        self._cached_vignette: Optional[pygame.Surface] = None

    def apply_tunnel_vision(self, surface: pygame.Surface, intensity: float) -> None:
        """Darken outer screen edges smoothly while preserving central playability."""
        if intensity <= 0.01:
            return
        q = round(min(0.92, intensity), 2)
        if self._cached_vignette is None or q != self._last_quantized_intensity:
            self._last_quantized_intensity = q
            alpha = (self._radial_mask * (235.0 * q)).astype(np.uint8)
            rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            rgba[:, :, 3] = alpha
            self._cached_vignette = pygame.image.frombuffer(
                rgba.tobytes(), (self.width, self.height), "RGBA"
            ).convert_alpha()
        surface.blit(self._cached_vignette, (0, 0))

    @staticmethod
    def compute_shake_offset(magnitude: float, elapsed_time: float) -> Tuple[int, int]:
        if magnitude <= 0.05:
            return 0, 0
        dx = int(round(math.sin(elapsed_time * 47.0) * magnitude))
        dy = int(round(math.cos(elapsed_time * 59.0) * magnitude))
        return dx, dy

    @staticmethod
    def draw_warning_overlay(
        surface: pygame.Surface,
        tier: str,
        flash_timer: float,
        notice_text: str,
        font: pygame.font.Font,
        elapsed_time: float,
    ) -> None:
        w, h = surface.get_size()
        if tier == "CRITICAL":
            pulse = int(140 + 115 * math.sin(elapsed_time * 10.0))
            border_color = (240, max(30, min(90, pulse // 3)), 65)
            pygame.draw.rect(surface, border_color, (0, 0, w, h), 3)
        elif flash_timer > 0.0:
            pygame.draw.rect(surface, config.COLOR_ELEVATED, (0, 0, w, h), 2)

        if notice_text:
            color = config.COLOR_CRITICAL if tier == "CRITICAL" else config.COLOR_ELEVATED
            txt = font.render(notice_text, False, color)
            surface.blit(txt, (w // 2 - txt.get_width() // 2, h - 16))
