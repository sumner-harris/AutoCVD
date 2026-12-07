import threading
import time

from PyQt5 import QtCore

from autocvd.instruments import olympus_microscope, priorII


class InstrumentPositionWorker(QtCore.QThread):
    """Poll stage X/Y and microscope Z without blocking the GUI thread."""

    positions_ready = QtCore.pyqtSignal(dict)
    status_message = QtCore.pyqtSignal(str)

    def __init__(self, parent=None, poll_interval_s=1.0, timeout_s=0.5):
        super().__init__(parent)
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self.timeout_s = max(0.1, float(timeout_s))
        self._condition = threading.Condition()
        self._running = True
        self._active = False
        self._suspended = False
        self._read_objective_z = False
        self._last_error_time = 0.0

    def start_polling(self, *, read_objective_z):
        with self._condition:
            self._active = True
            self._suspended = False
            self._read_objective_z = bool(read_objective_z)
            self._condition.notify_all()

    def stop_polling(self):
        with self._condition:
            self._active = False
            self._condition.notify_all()

    def set_suspended(self, suspended):
        with self._condition:
            self._suspended = bool(suspended)
            self._condition.notify_all()

    def stop(self):
        with self._condition:
            self._running = False
            self._active = False
            self._condition.notify_all()

    def run(self):
        while True:
            with self._condition:
                while self._running and (
                    not self._active or self._suspended
                ):
                    self._condition.wait()
                if not self._running:
                    return
                read_objective_z = self._read_objective_z

            positions = {}
            errors = []
            try:
                stage_x, stage_y = priorII.get_xy_position(
                    timeout_s=self.timeout_s
                )
                positions["stage_x"] = int(stage_x)
                positions["stage_y"] = int(stage_y)
            except Exception as exc:
                errors.append(f"stage X/Y: {exc}")

            if read_objective_z:
                try:
                    positions["objective_z"] = int(
                        olympus_microscope.get_z_position(
                            timeout_s=self.timeout_s
                        )
                    )
                except Exception as exc:
                    errors.append(f"objective Z: {exc}")

            if positions:
                self.positions_ready.emit(positions)
            if errors:
                self._emit_error_throttled(
                    "[POSITION LOG] Position polling failed for "
                    + "; ".join(errors)
                )

            with self._condition:
                if not self._running:
                    return
                self._condition.wait(self.poll_interval_s)

    def _emit_error_throttled(self, message):
        now = time.monotonic()
        if now - self._last_error_time < 10.0:
            return
        self._last_error_time = now
        self.status_message.emit(str(message))
