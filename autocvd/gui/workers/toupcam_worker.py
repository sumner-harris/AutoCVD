from PyQt5 import QtCore, QtGui
from autocvd.instruments import camera_vendor as toupcam
import numpy as np
import time


class ToupcamWorker(QtCore.QThread):
    """
    QThread wrapper around Toupcam.
    - Opens the first camera (device_index)
    - Starts pull mode with callback
    - On each image event, pulls frame and emits QImage via frame_ready
    - Emits list of available resolutions via resolutions_ready as [(w, h), ...]
    """

    frame_ready = QtCore.pyqtSignal(QtGui.QImage, float)
    resolutions_ready = QtCore.pyqtSignal(list)  # list of (w, h) tuples
    camera_settings_ready = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, device_index: int = 0):
        super().__init__(parent)
        self.device_index = device_index
        self.hcam = None
        self._buf = None
        self._width = 0
        self._height = 0
        self._rowlen = 0
        self._running = False
        self._resolutions = []  # list of (w, h)

        # Optional exposure / gain range info (may or may not be filled)
        self._expo_min = None
        self._expo_max = None
        self._expo_def = None

        self._gain_min = None
        self._gain_max = None
        self._gain_def = None

    # ---------- Toupcam callback plumbing ----------

    @staticmethod
    def _static_callback(nEvent, ctx):
        """
        Static function passed to Toupcam; just forwards to instance method.
        """
        ctx._camera_callback(nEvent)

    def _camera_callback(self, nEvent: int):
        """
        Called from Toupcam's internal thread(s).
        We must:
          - Pull the image data when nEvent == TOUPCAM_EVENT_IMAGE
          - Convert to QImage
          - Emit frame_ready(QImage, float)
        """
        if (not self._running) or (self.hcam is None):
            return

        if nEvent == toupcam.TOUPCAM_EVENT_IMAGE:
            try:
                # Pull 24-bit data (BGR)
                self.hcam.PullImageV2(self._buf, 24, None)
            except toupcam.HRESULTException as ex:
                print(f"[TOUPCAM] PullImageV2 failed, hr=0x{ex.hr & 0xffffffff:08x}")
                return

            try:
                # Convert buffer -> numpy -> RGB -> QImage
                frame = np.frombuffer(self._buf, dtype=np.uint8).reshape(self._height, self._rowlen)

                # First width*3 bytes of each row are the actual image data (BGR)
                frame = frame[:, : self._width * 3]
                frame = frame.reshape(self._height, self._width, 3)

                # Convert BGR -> RGB
                frame = frame[..., ::-1]

                # Convert to raw bytes for QImage
                data_bytes = frame.tobytes()

                qimg = QtGui.QImage(
                    data_bytes,
                    self._width,
                    self._height,
                    self._width * 3,
                    QtGui.QImage.Format_RGB888,
                ).copy()  # copy() so QImage owns its data

                ts = time.perf_counter()  # high-resolution monotonic time
                self.frame_ready.emit(qimg, ts)

            except Exception as e:
                print(f"[TOUPCAM] Error converting frame: {e}")

        else:
            # Other events: ignore or log if you like
            # print(f"[TOUPCAM] Event: {nEvent}")
            pass

    # ---------- QThread main ----------

    def run(self):
        # Enumerate cameras
        devs = toupcam.Toupcam.EnumV2()
        if not devs or len(devs) <= self.device_index:
            print("[TOUPCAM] No camera found")
            return

        dev = devs[self.device_index]
        print(
            f"[TOUPCAM] Opening: {dev.displayname}, "
            f"flag=0x{dev.model.flag:x}, preview={dev.model.preview}, still={dev.model.still}"
        )

        # Open
        self.hcam = toupcam.Toupcam.Open(dev.id)
        if not self.hcam:
            print("[TOUPCAM] Failed to open camera")
            return

        auto_exposure = False
        try:
            auto_exposure = bool(self.hcam.get_AutoExpoEnable())
        except Exception:
            pass

        try:
            # Start with manual exposure
            self.hcam.put_AutoExpoEnable(0)
            auto_exposure = False
        except Exception:
            pass

        # Try to query exposure time range (if the API has it)
        try:
            r = self.hcam.get_ExpTimeRange()
            # many bindings return (min_us, max_us, def_us)
            if isinstance(r, (tuple, list)) and len(r) >= 3:
                self._expo_min = int(r[0])
                self._expo_max = int(r[1])
                self._expo_def = int(r[2])
                print(f"[TOUPCAM] Expo range (us): {self._expo_min}..{self._expo_max}, def={self._expo_def}")
        except AttributeError:
            print("[TOUPCAM] get_ExpTimeRange not available; no clamping will be done.")
        except Exception as e:
            print(f"[TOUPCAM] get_ExpTimeRange error: {e}")

        # (Optionally do the same for gain, if you want)
        try:
            g = self.hcam.get_ExpoAGainRange()
            if isinstance(g, (tuple, list)) and len(g) >= 3:
                self._gain_min = int(g[0])
                self._gain_max = int(g[1])
                self._gain_def = int(g[2])
                print(f"[TOUPCAM] Gain range: {self._gain_min}..{self._gain_max}, def={self._gain_def}")
        except AttributeError:
            print("[TOUPCAM] get_ExpoAGainRange not available; no clamping will be done.")
        except Exception as e:
            print(f"[TOUPCAM] get_ExpoAGainRange error: {e}")

        self._emit_camera_settings(auto_exposure=auto_exposure)

        # Build resolution list from dev.model.res
        self._resolutions = []
        for i in range(dev.model.preview):
            r = dev.model.res[i]
            self._resolutions.append((r.width, r.height))

        # Emit to GUI: list of tuples
        self.resolutions_ready.emit(self._resolutions)

        # Default to first resolution
        if self._resolutions:
            self._width, self._height = self._resolutions[0]
            try:
                self.hcam.put_Size(self._width, self._height)
            except toupcam.HRESULTException as ex:
                print(f"[TOUPCAM] put_Size failed hr=0x{ex.hr & 0xffffffff:08x}")

        # Allocate buffer (24 bits -> 3 bytes per pixel)
        self._rowlen = toupcam.TDIBWIDTHBYTES(self._width * 24)
        bufsize = self._rowlen * self._height
        self._buf = bytes(bufsize)
        print(f"[TOUPCAM] Image size: {self._width} x {self._height}, rowlen={self._rowlen}, bufsize={bufsize}")
        print("[TOUPCAM] Streaming... (worker thread running)")

        self._running = True

        try:
            self.hcam.StartPullModeWithCallback(ToupcamWorker._static_callback, self)
            # Keep the thread alive; Toupcam runs callbacks on its own internal threads.
            self.exec_()
        except toupcam.HRESULTException as ex:
            print(f"[TOUPCAM] StartPullModeWithCallback failed, hr=0x{ex.hr & 0xffffffff:08x}")
        finally:
            self._running = False
            if self.hcam:
                try:
                    self.hcam.Stop()
                except Exception:
                    pass
                try:
                    self.hcam.Close()
                except Exception:
                    pass
                self.hcam = None
            print("[TOUPCAM] Worker finished")

    def stop(self):
        """
        Called from GUI thread to stop the worker.
        """
        self._running = False
        self.quit()

    def _emit_camera_settings(self, auto_exposure: bool = False):
        if self.hcam is None:
            return

        exposure_us = None
        gain = None

        try:
            exposure_us = self.hcam.get_ExpoTime()
            if isinstance(exposure_us, (tuple, list)):
                exposure_us = exposure_us[0]
            exposure_us = int(exposure_us)
        except Exception as e:
            print(f"[TOUPCAM] get_ExpoTime error: {e}")

        try:
            gain = self.hcam.get_ExpoAGain()
            if isinstance(gain, (tuple, list)):
                gain = gain[0]
            gain = int(gain)
        except Exception as e:
            print(f"[TOUPCAM] get_ExpoAGain error: {e}")

        settings = {
            "auto_exposure": bool(auto_exposure),
            "exposure_us": exposure_us,
            "exposure_min_us": self._expo_min,
            "exposure_max_us": self._expo_max,
            "exposure_default_us": self._expo_def,
            "gain": gain,
            "gain_min": self._gain_min,
            "gain_max": self._gain_max,
            "gain_default": self._gain_def,
        }
        self.camera_settings_ready.emit(settings)

    # ---------- Control methods called from GUI thread ----------

    def set_exposure_ms(self, ms: int):
        """Set manual exposure in milliseconds."""
        if self.hcam is None:
            print("[TOUPCAM] set_exposure_ms: camera handle is None")
            return

        try:
            us = int(ms * 1000)

            # Clamp only if the range is known (avoid comparing against None)
            if self._expo_min is not None and us < self._expo_min:
                us = self._expo_min
            if self._expo_max is not None and us > self._expo_max:
                us = self._expo_max

            err = self.hcam.put_ExpoTime(us)
            if err is not None and err < 0:
                print(f"[TOUPCAM] put_ExpoTime({us}) failed: {err}")
                return

            # Optional: read back from driver if API is available
            try:
                cur_us = self.hcam.get_ExpoTime()
                # some bindings return (us,) tuple, some just int
                if isinstance(cur_us, (tuple, list)):
                    cur_us = cur_us[0]
                print(
                    f"[TOUPCAM] Exposure request {ms} ms -> driver reports ~{cur_us/1000.0:.2f} ms "
                    f"(clamped range: {self._expo_min}, {self._expo_max})"
                )
            except AttributeError:
                # binding may not expose get_ExpoTime; ignore
                print(f"[TOUPCAM] Exposure set to {ms} ms (no readback)")
        except Exception as e:
            print(f"[TOUPCAM] set_exposure_ms exception: {e}")

    def set_gain(self, value: int):
        if self.hcam is None:
            return
        try:
            g = int(value)

            if self._gain_min is not None and g < self._gain_min:
                g = self._gain_min
            if self._gain_max is not None and g > self._gain_max:
                g = self._gain_max

            self.hcam.put_ExpoAGain(g)
            print(f"[TOUPCAM] Gain set to {g}")
        except toupcam.HRESULTException as ex:
            print(f"[TOUPCAM] put_ExpoAGain failed hr=0x{ex.hr & 0xffffffff:08x}")
        except Exception as e:
            print(f"[TOUPCAM] set_gain exception: {e}")

    def set_auto_exposure(self, enabled: bool):
        if self.hcam is None:
            return
        try:
            self.hcam.put_AutoExpoEnable(1 if enabled else 0)
            print(f"[TOUPCAM] Auto exposure = {enabled}")
        except Exception as e:
            print(f"[TOUPCAM] set_auto_exposure exception: {e}")

    def awb_once(self):
        if self.hcam is None:
            return
        try:
            self.hcam.AwbOnce()
        except toupcam.HRESULTException as ex:
            print(f"[TOUPCAM] AwbOnce failed hr=0x{ex.hr & 0xffffffff:08x}")

    def set_resolution_index(self, idx: int):
        """
        Called when user changes resolution combobox.
        Restarts streaming at the new preview size.
        """
        if self.hcam is None:
            return
        if not self._resolutions:
            return
        if idx < 0 or idx >= len(self._resolutions):
            return

        w, h = self._resolutions[idx]
        if w == self._width and h == self._height:
            return

        print(f"[TOUPCAM] Changing resolution to {w} x {h}")
        try:
            self.hcam.Stop()

            self._width, self._height = w, h
            self.hcam.put_Size(self._width, self._height)

            self._rowlen = toupcam.TDIBWIDTHBYTES(self._width * 24)
            bufsize = self._rowlen * self._height
            self._buf = bytes(bufsize)
            print(f"[TOUPCAM] New image size: {self._width} x {self._height}, rowlen={self._rowlen}, bufsize={bufsize}")

            self.hcam.StartPullModeWithCallback(ToupcamWorker._static_callback, self)
        except toupcam.HRESULTException as ex:
            print(f"[TOUPCAM] set_resolution_index failed hr=0x{ex.hr & 0xffffffff:08x}")
        except Exception as e:
            print(f"[TOUPCAM] set_resolution_index exception: {e}")
