"""Headless schedule logging for the core API."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from ..instruments.settings import ALICAT_PORTS, SCHEDULE_LOG_HEADER


@dataclass
class ScheduleRunResult:
    log_path: Optional[Path]
    started_at: str
    finished_at: str


def default_log_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "headless_logs"


class ScheduleCsvLogger:
    """Synchronous CSV logger for headless schedule runs."""

    def __init__(self, path: Path, header=None):
        self.path = Path(path)
        self.header = list(header or SCHEDULE_LOG_HEADER)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.header)
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def write_row(self, row):
        self._writer.writerow(list(row))
        self._file.flush()

    @staticmethod
    def _position_values(positions=None):
        positions = positions or {}
        return [
            positions.get("stage_x", ""),
            positions.get("stage_y", ""),
            positions.get("objective_z", ""),
        ]

    def log_system_event(
        self,
        event: str,
        *,
        t_perf_s=None,
        t_iso=None,
        positions=None,
    ):
        self.write_row([
            event,
            "" if t_perf_s is None else t_perf_s,
            t_iso or "",
            *self._position_values(positions),
            "", "", "", "", "", "",
            "", "", "", "",
            "", "",
            "", "", "", "", "", "",
            "", "",
        ])

    def log_yudian(self, data: Dict, *, positions=None):
        self.write_row([
            "yudian",
            data.get("t_perf_s", ""),
            data.get("t_iso", ""),
            *self._position_values(positions),
            data.get("PV_1", ""),
            data.get("SV_1", ""),
            data.get("SPR_1", ""),
            data.get("PV_2", ""),
            data.get("SV_2", ""),
            data.get("SPR_2", ""),
            data.get("step1", ""),
            data.get("srun1", ""),
            data.get("step2", ""),
            data.get("srun2", ""),
            data.get("Z1_status", ""),
            data.get("Z2_status", ""),
            "", "", "", "", "", "",
            "", "",
        ])

    def log_alicat(self, data: Dict, *, port_map=None, positions=None):
        port_map = port_map or ALICAT_PORTS
        al = data.get("alicat", {})
        a1 = al.get(port_map["mfc1"], {})
        a2 = al.get(port_map["mfc2"], {})
        a3 = al.get(port_map["mfc3"], {})
        self.write_row([
            "alicat",
            data.get("t_perf_s", ""),
            data.get("t_iso", ""),
            *self._position_values(positions),
            "", "", "", "", "", "",
            "", "", "", "",
            "", "",
            a2.get("Standard (Mass) Flow", ""),
            a2.get("Setpoint", ""),
            a3.get("Standard (Mass) Flow", ""),
            a3.get("Setpoint", ""),
            a1.get("Standard (Mass) Flow", ""),
            a1.get("Setpoint", ""),
            "", "",
        ])

    def log_frame(
        self,
        frame_index: int,
        t_perf_s: float,
        recording_base: str = "",
        *,
        positions=None,
    ):
        self.write_row([
            "frame",
            t_perf_s,
            "",
            *self._position_values(positions),
            "", "", "", "", "", "",
            "", "", "", "",
            "", "",
            "", "", "", "", "", "",
            frame_index,
            recording_base or "",
        ])


def make_timestamped_log_path(log_dir=None) -> Path:
    base_dir = Path(log_dir) if log_dir is not None else default_log_dir()
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"schedule_log_{ts_str}.csv"
