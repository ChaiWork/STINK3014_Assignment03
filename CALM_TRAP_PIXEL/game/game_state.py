"""Game state, lives, score, and 3-level progression tracking."""

from __future__ import annotations

from dataclasses import dataclass
import config


@dataclass
class GameState:
    """Tracks run-level gameplay progression and statistics."""

    mode_state: str = "PLAYING"  # PLAYING, PAUSED, LEVEL_CLEAR, GAME_OVER, VICTORY
    current_level_index: int = 0
    lives: int = config.INITIAL_LIVES
    score: int = 0
    deaths: int = 0
    session_time: float = 0.0
    level_time: float = 0.0

    def record_death(self) -> None:
        self.deaths += 1
        self.lives = max(0, self.lives - 1)
        self.score = max(0, self.score - config.SCORE_DEATH_PENALTY)
        if self.lives <= 0:
            self.mode_state = "GAME_OVER"

    def record_checkpoint(self) -> None:
        self.score += config.SCORE_CHECKPOINT

    def record_level_clear(self) -> None:
        self.score += config.SCORE_LEVEL_CLEAR

    def advance_level(self, total_levels: int) -> bool:
        """Advance to next level. Returns True if another level exists, False if Victory."""
        if self.current_level_index + 1 < total_levels:
            self.current_level_index += 1
            self.level_time = 0.0
            self.mode_state = "PLAYING"
            return True
        self.mode_state = "VICTORY"
        return False

    def reset_run(self) -> None:
        self.mode_state = "PLAYING"
        self.current_level_index = 0
        self.lives = config.INITIAL_LIVES
        self.score = 0
        self.deaths = 0
        self.session_time = 0.0
        self.level_time = 0.0
