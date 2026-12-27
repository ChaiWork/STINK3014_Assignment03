"""Non-blocking cooldown-guarded audio warning alerts for stress tier escalations."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pygame


class BiofeedbackAudioAlerts:
    """Generates and plays tier-escalation warning tones with cooldown protection."""

    def __init__(self, enabled: bool = True, cooldown_sec: float = 2.5) -> None:
        self.enabled = enabled
        self.muted = False
        self.cooldown_sec = float(cooldown_sec)
        self._last_alert_time = -999.0
        self._ready = False
        self._elevated_snd: Optional[pygame.mixer.Sound] = None
        self._critical_snd: Optional[pygame.mixer.Sound] = None

        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self._elevated_snd = self._make_tone(660.0, 0.11, volume=0.14)
            self._critical_snd = self._make_double_beep(980.0, 0.10, volume=0.22)
            self._ready = True
        except pygame.error:
            self._ready = False

    @staticmethod
    def _make_tone(freq: float, duration: float, volume: float) -> pygame.mixer.Sound:
        sr = 22050
        n = int(sr * duration)
        t = np.linspace(0.0, duration, n, endpoint=False)
        env = np.linspace(1.0, 0.1, n)
        wave = np.sin(2.0 * np.pi * freq * t) * env * volume
        pcm = (np.clip(wave, -1.0, 1.0) * 32767.0).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((pcm, pcm)))

    @staticmethod
    def _make_double_beep(freq: float, beep_dur: float, volume: float) -> pygame.mixer.Sound:
        sr = 22050
        n_beep = int(sr * beep_dur)
        n_gap = int(sr * 0.05)
        t = np.linspace(0.0, beep_dur, n_beep, endpoint=False)
        beep = np.sign(np.sin(2.0 * np.pi * freq * t)) * np.linspace(1.0, 0.2, n_beep) * volume
        gap = np.zeros(n_gap, dtype=np.float64)
        full = np.concatenate([beep, gap, beep])
        pcm = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((pcm, pcm)))

    def trigger(self, tier: str, now_sec: float) -> bool:
        """Play alert if cooldown elapsed and not muted. Returns True if triggered."""
        if not self.enabled or self.muted or not self._ready:
            return False
        if tier not in ("ELEVATED", "CRITICAL"):
            return False
        if now_sec - self._last_alert_time < self.cooldown_sec:
            return False

        self._last_alert_time = now_sec
        snd = self._critical_snd if tier == "CRITICAL" else self._elevated_snd
        if snd is not None:
            try:
                snd.play()
                return True
            except pygame.error:
                pass
        return False
