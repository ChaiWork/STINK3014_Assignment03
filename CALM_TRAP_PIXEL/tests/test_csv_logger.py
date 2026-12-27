"""Phase 5 automated tests for CSV session logging and post-session summary analytics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
import pytest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from analytics.csv_logger import CSV_HEADERS, SessionCSVLogger
from analytics.session_summary import compute_session_summary, compute_summary_from_csv


def test_csv_logger_creates_file_with_required_headers_and_throttling(tmp_path: Path):
    logger = SessionCSVLogger(sessions_dir=tmp_path, log_interval_sec=0.5, enabled=True)
    try:
        assert logger.csv_path.exists()

        # First sample logs immediately
        assert logger.log_sample(0.0, 0.15, "Calm", 0.90, "CALM", 0.0, 1.0, 1, 0, 5, "ALIVE") is True
        # Within 0.5s interval -> throttled unless forced
        assert logger.log_sample(0.2, 0.45, "Calm", 0.60, "ELEVATED", 0.2, 1.4, 1, 0, 5, "ALIVE") is False
        # After 0.5s -> logs
        assert logger.log_sample(0.6, 0.55, "Stressed", 0.72, "ELEVATED", 0.35, 1.6, 1, 150, 5, "ALIVE") is True
        # Forced event -> logs immediately
        assert logger.log_sample(0.7, 0.85, "Stressed", 0.88, "CRITICAL", 0.75, 2.5, 1, 100, 4, "TRAPPED", force=True) is True
    finally:
        logger.close()

    with open(logger.csv_path, mode="r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert rows[0] == CSV_HEADERS
    assert len(rows) == 4  # header + 3 logged records


def test_session_summary_computes_accurate_statistics(tmp_path: Path):
    logger = SessionCSVLogger(sessions_dir=tmp_path, log_interval_sec=0.0, enabled=True)
    try:
        logger.log_sample(0.0, 0.20, "Calm", 0.80, "CALM", 0.0, 1.0, 1, 0, 5, "ALIVE", force=True)
        logger.log_sample(2.0, 0.50, "Stressed", 0.70, "ELEVATED", 0.3, 1.5, 1, 150, 5, "ALIVE", force=True)
        logger.log_sample(5.0, 0.80, "Stressed", 0.90, "CRITICAL", 0.7, 2.3, 2, 650, 4, "ALIVE", force=True)
    finally:
        logger.close()

    summary = compute_session_summary(
        records=logger.records,
        deaths=1,
        final_score=650,
        duration_sec=8.0,
        session_id=logger.session_id,
        csv_path=str(logger.csv_path),
    )
    assert summary.avg_stress == pytest.approx(0.50, abs=1e-4)
    assert summary.max_stress == pytest.approx(0.80, abs=1e-4)
    assert summary.time_calm == pytest.approx(2.0, abs=1e-2)
    assert summary.time_elevated == pytest.approx(3.0, abs=1e-2)
    assert summary.time_critical == pytest.approx(3.0, abs=1e-2)
    assert summary.deaths == 1
    assert summary.final_score == 650

    from_disk = compute_summary_from_csv(logger.csv_path)
    assert from_disk.avg_stress == summary.avg_stress
    assert from_disk.max_stress == summary.max_stress
    assert from_disk.final_score == 650


def test_csv_logger_handles_unwritable_path_gracefully(tmp_path: Path):
    # Pass a file path as sessions_dir so mkdir fails with OSError
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("x", encoding="utf-8")
    logger = SessionCSVLogger(sessions_dir=blocker_file, enabled=True)
    assert logger.write_error != ""
    assert logger.log_sample(0.0, 0.10, "Calm", 1.0, "CALM", 0.0, 1.0, 1, 0, 5, "ALIVE", force=True) is True
    logger.close()
