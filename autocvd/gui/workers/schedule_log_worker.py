from collections import deque
import csv
import threading
import time

from PyQt5 import QtCore


class ScheduleLogWorker(QtCore.QThread):
    """
    Owns the schedule CSV file so GUI updates never block on disk I/O.
    """

    log_started = QtCore.pyqtSignal(str)
    log_stopped = QtCore.pyqtSignal(str)
    log_error = QtCore.pyqtSignal(str)

    def __init__(self, parent=None, flush_interval: float = 1.0, flush_rows: int = 100):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._commands = deque()
        self._running = True
        self._file = None
        self._writer = None
        self._path = None
        self._flush_interval = max(0.1, float(flush_interval))
        self._flush_rows = max(1, int(flush_rows))
        self._rows_since_flush = 0
        self._last_flush = time.perf_counter()

    def start_log(self, path: str, header):
        self._enqueue(("start", path, list(header)))

    def write_row(self, row):
        self._enqueue(("row", list(row)))

    def flush_log(self):
        self._enqueue(("flush",))

    def stop_log(self):
        self._enqueue(("stop",))

    def stop(self):
        self._enqueue(("shutdown",))

    def run(self):
        while True:
            command = None
            with self._cond:
                if not self._commands and self._running:
                    self._cond.wait(0.2)
                if self._commands:
                    command = self._commands.popleft()
                elif not self._running:
                    break

            if command is not None:
                if not self._handle_command(command):
                    break
            else:
                self._flush_if_due()

        self._close_file(emit_stopped=False)

    def _enqueue(self, command):
        with self._cond:
            self._commands.append(command)
            self._cond.notify()

    def _handle_command(self, command) -> bool:
        kind = command[0]

        if kind == "start":
            _, path, header = command
            self._open_file(path, header)
        elif kind == "row":
            _, row = command
            self._write_row(row)
        elif kind == "flush":
            self._flush_file()
        elif kind == "stop":
            self._close_file(emit_stopped=True)
        elif kind == "shutdown":
            self._running = False
            self._close_file(emit_stopped=False)
            return False

        return True

    def _open_file(self, path: str, header):
        self._close_file(emit_stopped=False)
        try:
            self._file = open(path, "w", newline="")
            self._writer = csv.writer(self._file)
            self._writer.writerow(header)
            self._path = path
            self._rows_since_flush = 1
            self._flush_file()
            self.log_started.emit(path)
        except Exception as e:
            self.log_error.emit(f"[LOG] Failed to open schedule log {path}: {e}")
            self._close_file(emit_stopped=False)

    def _write_row(self, row):
        if self._writer is None:
            return

        try:
            self._writer.writerow(row)
            self._rows_since_flush += 1
            if self._rows_since_flush >= self._flush_rows:
                self._flush_file()
            else:
                self._flush_if_due()
        except Exception as e:
            self.log_error.emit(f"[LOG] Failed to write schedule log row: {e}")

    def _flush_if_due(self):
        if self._file is None or self._rows_since_flush <= 0:
            return

        if time.perf_counter() - self._last_flush >= self._flush_interval:
            self._flush_file()

    def _flush_file(self):
        if self._file is None:
            return

        try:
            self._file.flush()
            self._rows_since_flush = 0
            self._last_flush = time.perf_counter()
        except Exception as e:
            self.log_error.emit(f"[LOG] Failed to flush schedule log: {e}")

    def _close_file(self, emit_stopped: bool):
        old_path = self._path
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception as e:
                self.log_error.emit(f"[LOG] Failed to close schedule log: {e}")

        self._file = None
        self._writer = None
        self._path = None
        self._rows_since_flush = 0

        if emit_stopped and old_path:
            self.log_stopped.emit(old_path)
