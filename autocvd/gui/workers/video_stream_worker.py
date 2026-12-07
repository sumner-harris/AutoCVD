from collections import deque
import csv
import os
import threading
import time

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui


class VideoStreamWorker(QtCore.QThread):
    """
    Background camera pipeline.

    Preview scaling and video recording intentionally use independent loops:
    encoder or disk hiccups should not delay the live preview path.
    """

    preview_ready = QtCore.pyqtSignal(QtGui.QImage)
    frame_recorded = QtCore.pyqtSignal(int, float, str)
    recording_started = QtCore.pyqtSignal(str, str, float, int, int)
    recording_stopped = QtCore.pyqtSignal()
    recording_failed = QtCore.pyqtSignal(str)
    recording_warning = QtCore.pyqtSignal(str)

    def __init__(self, parent=None, preview_fps: float = 30.0, max_record_queue: int = 180):
        super().__init__(parent)
        self._preview_interval = 1.0 / max(1.0, float(preview_fps))
        self._next_preview_time = 0.0
        self._max_record_queue = max(1, int(max_record_queue))

        self._preview_cond = threading.Condition()
        self._preview_running = True
        self._latest_preview = None

        self._record_cond = threading.Condition()
        self._record_running = True
        self._record_items = deque()
        self._record_frame_count = 0
        self._accept_record_frames = False

        self._recording = False
        self._recording_base = None
        self._out_dir = None
        self._video_fps = 60.0
        self._video_writer = None
        self._video_path = None
        self._video_log_file = None
        self._video_log_writer = None
        self._video_log_path = None
        self._frame_index = 0
        self._dropped_record_frames = 0

        self._record_thread = threading.Thread(
            target=self._record_loop,
            name="VideoRecorderWorker",
            daemon=True,
        )
        self._record_thread.start()

    def enqueue_frame(self, qimg: QtGui.QImage, ts: float, preview_size: QtCore.QSize):
        if qimg is None or qimg.isNull():
            return

        preview_size = QtCore.QSize(preview_size)
        with self._preview_cond:
            if self._preview_running:
                self._latest_preview = (qimg, preview_size)
                self._preview_cond.notify()

        warning = None
        with self._record_cond:
            if self._record_running and self._accept_record_frames:
                if self._record_frame_count >= self._max_record_queue:
                    if self._drop_oldest_record_frame_locked():
                        self._dropped_record_frames += 1
                        if self._dropped_record_frames in (1, 10, 100) or self._dropped_record_frames % 500 == 0:
                            warning = (
                                f"[CAM] Video writer is behind; dropped "
                                f"{self._dropped_record_frames} queued frame(s)."
                            )

                self._record_items.append(("frame", qimg, float(ts)))
                self._record_frame_count += 1
                self._record_cond.notify()

        if warning:
            self.recording_warning.emit(warning)

    def start_recording(self, out_dir: str, recording_base: str, fps: float):
        with self._record_cond:
            if not self._record_running:
                return
            self._accept_record_frames = True
            self._record_items.append(("start", out_dir, recording_base, float(fps)))
            self._record_cond.notify()

    def stop_recording(self):
        with self._record_cond:
            if not self._record_running:
                return
            self._accept_record_frames = False
            self._record_items = deque(item for item in self._record_items if item[0] != "frame")
            self._record_frame_count = 0
            self._record_items.append(("stop",))
            self._record_cond.notify()

    def stop(self):
        with self._preview_cond:
            self._preview_running = False
            self._latest_preview = None
            self._preview_cond.notify_all()

        with self._record_cond:
            self._record_running = False
            self._accept_record_frames = False
            self._record_items.clear()
            self._record_frame_count = 0
            self._record_cond.notify_all()

        if (
            self._record_thread.is_alive()
            and threading.current_thread() is not self._record_thread
        ):
            self._record_thread.join(timeout=2.0)

    def run(self):
        while True:
            preview_item = None

            with self._preview_cond:
                while self._preview_running:
                    now = time.perf_counter()
                    preview_due = self._latest_preview is not None and now >= self._next_preview_time
                    if preview_due:
                        preview_item = self._latest_preview
                        self._latest_preview = None
                        self._next_preview_time = now + self._preview_interval
                        break

                    if self._latest_preview is not None:
                        wait_s = max(0.001, min(0.05, self._next_preview_time - now))
                        self._preview_cond.wait(wait_s)
                    else:
                        self._preview_cond.wait()

                if not self._preview_running and preview_item is None:
                    break

            if preview_item is not None:
                self._process_preview(preview_item)

    def _process_preview(self, item):
        qimg, preview_size = item
        if preview_size.width() <= 0 or preview_size.height() <= 0:
            return

        try:
            scaled = qimg.scaled(
                preview_size,
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.preview_ready.emit(scaled)
        except Exception as e:
            self.recording_warning.emit(f"[CAM] Preview scaling failed: {e}")

    def _record_loop(self):
        while True:
            record_item = None

            with self._record_cond:
                while self._record_running and not self._record_items:
                    self._record_cond.wait()

                if self._record_items:
                    record_item = self._record_items.popleft()
                    if record_item[0] == "frame":
                        self._record_frame_count = max(0, self._record_frame_count - 1)
                elif not self._record_running:
                    break

            if record_item is not None:
                self._process_record_item(record_item)

        self._close_recording_files(emit_stopped=False)

    def _process_record_item(self, item):
        kind = item[0]
        if kind == "start":
            _, out_dir, recording_base, fps = item
            self._start_recording_on_worker(out_dir, recording_base, fps)
        elif kind == "stop":
            self._close_recording_files(emit_stopped=True)
        elif kind == "frame" and self._recording:
            _, qimg, ts = item
            self._write_record_frame(qimg, ts)

    def _start_recording_on_worker(self, out_dir: str, recording_base: str, fps: float):
        self._close_recording_files(emit_stopped=False)

        self._out_dir = out_dir
        self._recording_base = recording_base
        self._video_fps = fps
        self._frame_index = 0
        self._dropped_record_frames = 0
        self._video_path = None
        self._video_log_path = os.path.join(out_dir, f"{recording_base}_frames.csv")

        try:
            os.makedirs(out_dir, exist_ok=True)
            self._video_log_file = open(self._video_log_path, "w", newline="")
            self._video_log_writer = csv.writer(self._video_log_file)
            self._video_log_writer.writerow(["frame_index", "t_capture_s"])
        except Exception as e:
            self.recording_warning.emit(f"[CAM] Failed to open frame logfile {self._video_log_path}: {e}")
            self._video_log_file = None
            self._video_log_writer = None

        self._recording = True

    def _write_record_frame(self, qimg: QtGui.QImage, ts: float):
        if not self._ensure_video_writer(qimg):
            return

        frame_bgr = self._qimage_to_bgr(qimg)
        if frame_bgr is None:
            return

        try:
            self._video_writer.write(frame_bgr)
            self._frame_index += 1

            if self._video_log_writer is not None:
                self._video_log_writer.writerow([self._frame_index, ts])

            self.frame_recorded.emit(self._frame_index, ts, self._recording_base or "")
        except Exception as e:
            self.recording_failed.emit(f"[CAM] Failed while writing video frame: {e}")
            self._recording = False
            self._stop_accepting_record_frames()
            self._close_recording_files(emit_stopped=True)

    def _ensure_video_writer(self, qimg: QtGui.QImage) -> bool:
        if self._video_writer is not None:
            return True

        if self._out_dir is None or self._recording_base is None:
            self.recording_failed.emit("[CAM] Recording was not initialized.")
            self._recording = False
            self._stop_accepting_record_frames()
            self._close_recording_files(emit_stopped=True)
            return False

        width = qimg.width()
        height = qimg.height()
        self._video_path = os.path.join(self._out_dir, f"{self._recording_base}.avi")

        try:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self._video_writer = cv2.VideoWriter(
                self._video_path,
                fourcc,
                self._video_fps,
                (width, height),
            )
        except Exception as e:
            self.recording_failed.emit(f"[CAM] Failed to create VideoWriter for {self._video_path}: {e}")
            self._video_writer = None
            self._recording = False
            self._stop_accepting_record_frames()
            self._close_recording_files(emit_stopped=True)
            return False

        if not self._video_writer.isOpened():
            self.recording_failed.emit(f"[CAM] Failed to open VideoWriter for {self._video_path}")
            self._video_writer = None
            self._recording = False
            self._stop_accepting_record_frames()
            self._close_recording_files(emit_stopped=True)
            return False

        self.recording_started.emit(
            self._video_path,
            self._video_log_path or "",
            self._video_fps,
            width,
            height,
        )
        return True

    def _close_recording_files(self, emit_stopped: bool):
        was_recording = self._recording or self._video_writer is not None or self._video_log_file is not None
        self._recording = False

        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None

        if self._video_log_file is not None:
            try:
                self._video_log_file.flush()
                self._video_log_file.close()
            except Exception:
                pass
            self._video_log_file = None
            self._video_log_writer = None

        self._recording_base = None
        self._out_dir = None
        self._video_path = None
        self._video_log_path = None
        self._frame_index = 0

        if emit_stopped and was_recording:
            self.recording_stopped.emit()

    def _qimage_to_bgr(self, qimg: QtGui.QImage):
        if qimg.isNull():
            return None

        img = qimg.convertToFormat(QtGui.QImage.Format_RGB888)
        width = img.width()
        height = img.height()
        bytes_per_line = img.bytesPerLine()

        ptr = img.bits()
        ptr.setsize(img.byteCount())
        arr = np.frombuffer(ptr, np.uint8).reshape((height, bytes_per_line))
        arr = arr[:, : width * 3].reshape((height, width, 3))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def _drop_oldest_record_frame_locked(self) -> bool:
        for i, item in enumerate(self._record_items):
            if item[0] == "frame":
                del self._record_items[i]
                self._record_frame_count = max(0, self._record_frame_count - 1)
                return True
        return False

    def _stop_accepting_record_frames(self):
        with self._record_cond:
            self._accept_record_frames = False
