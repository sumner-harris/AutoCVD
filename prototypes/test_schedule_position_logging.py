import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from autocvd.core.schedule_logging import ScheduleCsvLogger
from autocvd.gui.app import App
from autocvd.instruments.settings import SCHEDULE_LOG_HEADER


class SchedulePositionLoggingTests(unittest.TestCase):
    def test_header_contains_position_columns(self):
        self.assertEqual(
            SCHEDULE_LOG_HEADER[3:6],
            ["stage_x", "stage_y", "objective_z"],
        )

    def test_headless_rows_include_positions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "schedule.csv"
            logger = ScheduleCsvLogger(path)
            logger.log_system_event(
                "test",
                positions={
                    "stage_x": 101,
                    "stage_y": -202,
                    "objective_z": 303000,
                },
            )
            logger.close()

            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))

        self.assertEqual(len(rows[0]), len(SCHEDULE_LOG_HEADER))
        self.assertEqual(len(rows[1]), len(SCHEDULE_LOG_HEADER))
        self.assertEqual(rows[1][3:6], ["101", "-202", "303000"])

    def test_gui_rows_append_cached_positions(self):
        schedule_log_worker = Mock()
        app = SimpleNamespace(
            _sched_logging=True,
            schedule_log_worker=schedule_log_worker,
            _schedule_positions={
                "stage_x": 11,
                "stage_y": 22,
                "objective_z": 333000,
            },
        )

        App._enqueue_schedule_row(app, [""] * 23)

        row = schedule_log_worker.write_row.call_args.args[0]
        self.assertEqual(len(row), len(SCHEDULE_LOG_HEADER))
        self.assertEqual(row[3:6], [11, 22, 333000])


if __name__ == "__main__":
    unittest.main()
