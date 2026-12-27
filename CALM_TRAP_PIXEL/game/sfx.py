"""Procedural 8-bit retro sound effects using NumPy + pygame.mixer."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pygame


class RetroSFX:
    """Generates lightweight 8-bit sound effects safely (no-op if audio unavailable)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._ready = False
        self._jump: Optional[pygame.mixer.Sound] = None
        self._death: Optional[pygame.mixer.Sound] = None
        self._checkpoint: Optional[pygame.mixer.Sound] = None
        self._trap: Optional[pygame.mixer.Sound] = None
        self._clear: Optional[pygame.mixer.Sound] = None

        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self._jump = self._make_sweep(260.0, 540.0, 0.09, volume=0.18)
            self._death = self._make_sweep(340.0, 95.0, 0.22, volume=0.25)
            self._checkpoint = self._make_sweep(440.0, 880.0, 0.16, volume=0.20)
            self._trap = self._make_sweep(580.0, 420.0, 0.07, volume=0.15)
            self._clear = self._make_sweep(523.25, 1046.5, 0.30, volume=0.22)
            self._ready = True
        except pygame.error:
            self._ready = False

    @staticmethod
    def _make_sweep(f_start: float, f_end: float, duration: float, volume: float = 0.2) -> pygame.mixer.Sound:
        sr = 22050
        n = int(sr * duration)
        t = np.linspace(0.0, duration, n, endpoint=False)
        freqs = np.linspace(f_start, f_end, n)
        phase = 2.0 * np.pi * np.cumsum(freqs) / sr
        wave = np.sign(np.sin(phase)) * np.linspace(1.0, 0.05, n) * volume
        pcm = (np.clip(wave, -1.0, 1.0) * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo)

    def _play(self, snd: Optional[pygame.mixer.Sound]) -> None:
        if self.enabled and self._ready and snd is not None:
            try:
                snd.play()
            except pygame.error:
                pass

    def play_jump(self) -> None:
        self._play(self._jump)

    def play_death(self) -> None:
        self._play(self._death)

    def play_checkpoint(self) -> None:
        self._play(self._checkpoint)

    def play_trap_trigger(self) -> None:
        self._play(self._trap)

    def play_level_clear(self) -> None:
        self._play(self._clear)
