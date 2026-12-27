"""Post-session biofeedback and gameplay summary statistics."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class SessionSummary:
    session_id: str
    duration_sec: float
    avg_stress: float
    max_stress: float
    time_calm: float
    time_elevated: float
    time_critical: float
    deaths: int
    final_score: int
    csv_path: str


def compute_session_summary(
    records: List[Dict],
    deaths: int,
    final_score: int,
    duration_sec: float,
    session_id: str,
    csv_path: str = "",
) -> SessionSummary:
    if not records:
        return SessionSummary(
            session_id=session_id,
            duration_sec=round(float(duration_sec), 2),
            avg_stress=0.0,
            max_stress=0.0,
            time_calm=round(float(duration_sec), 2),
            time_elevated=0.0,
            time_critical=0.0,
            deaths=int(deaths),
            final_score=int(final_score),
            csv_path=csv_path,
        )

    stresses = [float(r["stress_intensity"]) for r in records]
    avg_stress = sum(stresses) / len(stresses)
    max_stress = max(stresses)

    time_calm = 0.0
    time_elevated = 0.0
    time_critical = 0.0

    for i, rec in enumerate(records):
        if i + 1 < len(records):
            dt = max(0.0, float(records[i + 1]["elapsed_sec"]) - float(rec["elapsed_sec"]))
        else:
            dt = max(0.0, float(duration_sec) - float(rec["elapsed_sec"]))
        tier = rec.get("stress_tier", "CALM")
        if tier == "CRITICAL":
            time_critical += dt
        elif tier == "ELEVATED":
            time_elevated += dt
        else:
            time_calm += dt

    return SessionSummary(
        session_id=session_id,
        duration_sec=round(float(duration_sec), 2),
        avg_stress=round(avg_stress, 4),
        max_stress=round(max_stress, 4),
        time_calm=round(time_calm, 2),
        time_elevated=round(time_elevated, 2),
        time_critical=round(time_critical, 2),
        deaths=int(deaths),
        final_score=int(final_score),
        csv_path=csv_path,
    )


def compute_summary_from_csv(csv_path: Path) -> SessionSummary:
    records: List[Dict] = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)

    if not records:
        return SessionSummary("unknown", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, str(csv_path))

    last = records[-1]
    return compute_session_summary(
        records=records,
        deaths=0,
        final_score=int(float(last["player_score"])),
        duration_sec=float(last["elapsed_sec"]),
        session_id=str(last["session_id"]),
        csv_path=str(csv_path),
    )
