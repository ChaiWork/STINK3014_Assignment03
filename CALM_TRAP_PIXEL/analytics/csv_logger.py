"""Non-blocking, throttled CSV session logger for biofeedback gameplay analytics."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config

CSV_HEADERS = [
    "timestamp",
    "session_id",
    "elapsed_sec",
    "stress_intensity",
    "predicted_class",
    "cnn_confidence",
    "stress_tier",
    "tunnel_vision_pct",
    "hazard_speed_x",
    "current_level",
    "player_score",
    "player_lives",
    "player_status",
]


class SessionCSVLogger:
    """Creates one timestamped CSV per session inside data/sessions/."""

    def __init__(
        self,
        sessions_dir: Path = config.SESSIONS_DIR,
        log_interval_sec: float = 0.5,
        enabled: bool = True,
    ) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.log_interval_sec = float(log_interval_sec)
        self.enabled = enabled
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.sessions_dir / f"session_{self.session_id}.csv"
        self.records: List[Dict] = []
        self._last_log_elapsed = -999.0
        self._file = None
        self._writer = None
        self.write_error = ""

        if self.enabled:
            self._open_file()

    def _open_file(self) -> None:
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            self._file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(CSV_HEADERS)
            self._file.flush()
        except OSError as exc:
            self.write_error = str(exc)
            self._file = None
            self._writer = None

    def log_sample(
        self,
        elapsed_sec: float,
        stress_intensity: float,
        predicted_class: str,
        cnn_confidence: float,
        stress_tier: str,
        tunnel_vision: float,
        hazard_speed: float,
        current_level: int,
        player_score: int,
        player_lives: int,
        player_status: str,
        force: bool = False,
    ) -> bool:
        """Record a sample if interval elapsed or force=True. Returns True if logged."""
        if not force and (elapsed_sec - self._last_log_elapsed) < self.log_interval_sec:
            return False

        self._last_log_elapsed = elapsed_sec
        row_dict = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": self.session_id,
            "elapsed_sec": round(float(elapsed_sec), 2),
            "stress_intensity": round(float(stress_intensity), 4),
            "predicted_class": str(predicted_class),
            "cnn_confidence": round(float(cnn_confidence), 4),
            "stress_tier": str(stress_tier),
            "tunnel_vision_pct": round(float(tunnel_vision) * 100.0, 1),
            "hazard_speed_x": round(float(hazard_speed), 2),
            "current_level": int(current_level),
            "player_score": int(player_score),
            "player_lives": int(player_lives),
            "player_status": str(player_status),
        }
        self.records.append(row_dict)

        if self.enabled and self._writer is not None and self._file is not None:
            try:
                self._writer.writerow([row_dict[h] for h in CSV_HEADERS])
                self._file.flush()
            except OSError as exc:
                self.write_error = str(exc)
        return True

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except OSError:
                pass
            self._file = None
            self._writer = None
