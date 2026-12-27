"""Color-coded pixel-art stress intensity meter widget."""

from __future__ import annotations

import pygame
import config


class StressMeterWidget:
    """Renders Green/Amber/Red stress bar with 30% and 70% tier threshold markers."""

    @staticmethod
    def tier_color(tier: str) -> tuple[int, int, int]:
        if tier == "CRITICAL":
            return config.COLOR_CRITICAL
        if tier == "ELEVATED":
            return config.COLOR_ELEVATED
        return config.COLOR_CALM

    @classmethod
    def draw(
        cls,
        surface: pygame.Surface,
        x: int,
        y: int,
        width: int,
        height: int,
        stress_intensity: float,
        tier: str,
    ) -> None:
        color = cls.tier_color(tier)
        clamped = max(0.0, min(1.0, float(stress_intensity)))

        pygame.draw.rect(surface, config.COLOR_STONE_DARK, (x, y, width, height))
        fill_w = int(width * clamped)
        if fill_w > 0:
            pygame.draw.rect(surface, color, (x, y, fill_w, height))
        pygame.draw.rect(surface, config.COLOR_TEXT_MUTED, (x, y, width, height), 1)

        # Threshold ticks at 0.30 (Elevated) and 0.70 (Critical)
        for thresh in (config.STRESS_CALM_MAX, config.STRESS_CRITICAL_MIN):
            tx = x + int(width * thresh)
            pygame.draw.line(surface, config.COLOR_TEXT_WHITE, (tx, y - 1), (tx, y + height), 1)
