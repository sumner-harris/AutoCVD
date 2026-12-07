from PyQt5 import QtCore
import queue
import threading
import time
import traceback
from datetime import datetime

from autocvd.instruments import alicat_comm as Alicat_comm
from autocvd.instruments import yudian_comm

class YudianCommand:
    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs


class YudianWorker(QtCore.QThread):
    """
    Worker that owns the Yudian serial port.
    - Periodically polls PV/SV/etc.
    - Executes commands sent from the GUI via queue.
    """
    data_ready = QtCore.pyqtSignal(dict)
    schedule_video_state = QtCore.pyqtSignal(bool, int)  # enabled, step
    schedule_autofocus_requested = QtCore.pyqtSignal(int, str)  # step, reason
    schedule_running = QtCore.pyqtSignal(bool)  # True when schedule starts, False when it ends
    schedule_finished = QtCore.pyqtSignal(bool, str)  # success, summary

    @QtCore.pyqtSlot(int, float, float)
    def request_set_sv_ramp(self, addr, sv, ramp):
        """Called from GUI thread to queue an SV/ramp command."""
        self._queue.put(YudianCommand("set_sv_ramp", addr=addr, sv=sv, ramp=ramp))

    @QtCore.pyqtSlot(dict)
    def request_run_schedule(self, schedule):
        """Called from GUI thread to queue a 'run schedule' command."""
        if self._schedule_active.is_set() or self._schedule_pending.is_set():
            raise RuntimeError("A schedule is already active or waiting to start.")
        self._schedule_abort.clear()
        self._schedule_pending.set()
        self._queue.put(YudianCommand("run_schedule", schedule=schedule))

    @QtCore.pyqtSlot(str, float)
    def request_set_mfc_flow(self, mfc_id, flow_sccm):
        """Queue an MFC command on the GUI's hardware-owning worker."""
        self._queue.put(
            YudianCommand("set_mfc_flow", mfc_id=str(mfc_id), flow_sccm=float(flow_sccm))
        )

    def __init__(self, comport, poll_interval=1.0, parent=None, *, alicat_address=None, mfc_ports=None):
        super().__init__(parent)
        self.comport = comport
        self.poll_interval = poll_interval
        self._running = True
        self._queue = queue.Queue()
        self._schedule_abort = threading.Event()
        self._schedule_active = threading.Event()
        self._schedule_pending = threading.Event()
        self._abort_lock = threading.Lock()
        self._abort_safe_sv = 20.0
        self._abort_safe_ramp = 50.0
        self._abort_safe_mfc_flow = 0.0

        # --- NEW: Alicat config for schedule-driven MFC control ---
        self.alicat_address = alicat_address         # e.g. ("192.0.2.50", 10000) or whatever your Alicat_comm expects
        self.mfc_ports = mfc_ports or {}             # e.g. {"mfc1": 10001, "mfc2": 10002, "mfc3": 10003}

    def stop(self):
        self._running = False

    def request_abort_schedule(self, safe_sv: float = 20.0, safe_ramp: float = 50.0, safe_mfc_flow: float = 0.0):
        """
        Thread-safe abort request from the GUI.
        If a schedule is running, signal the blocking schedule loop to exit.
        Otherwise, directly queue both zones to the requested safe state.
        """
        with self._abort_lock:
            self._abort_safe_sv = float(safe_sv)
            self._abort_safe_ramp = float(safe_ramp)
            self._abort_safe_mfc_flow = float(safe_mfc_flow)

        if self._schedule_active.is_set() or self._schedule_pending.is_set():
            self._schedule_abort.set()
        else:
            self._queue.put(
                YudianCommand(
                    "abort_to_safe_state",
                    safe_sv=safe_sv,
                    safe_ramp=safe_ramp,
                    safe_mfc_flow=safe_mfc_flow,
                )
            )

    def _get_abort_safe_state(self):
        with self._abort_lock:
            return self._abort_safe_sv, self._abort_safe_ramp, self._abort_safe_mfc_flow

    def _set_all_mfcs(self, flow_sccm: float):
        failures = []
        for mfc_id in sorted(self.mfc_ports):
            try:
                self._set_mfc_flow(mfc_id, flow_sccm)
            except Exception as exc:
                failures.append(f"{mfc_id}: {exc}")
        if failures:
            raise RuntimeError("Failed to verify MFC safe state: " + "; ".join(failures))

    def _set_mfc_flow(self, mfc_id: str, flow_sccm: float):
        """
        Set an Alicat MFC flow during a schedule step.
        mfc_id is like "mfc1", "mfc2", "mfc3".
        """
        if not self.alicat_address:
            print(f"[MFC] No alicat_address configured; skipping {mfc_id} -> {flow_sccm}")
            return

        port = self.mfc_ports.get(mfc_id)
        if port is None:
            print(f"[MFC] No port mapping for {mfc_id}; skipping {mfc_id} -> {flow_sccm}")
            return

        msg = "as" + str(round(float(flow_sccm), 2))

        requested = float(flow_sccm)
        last_error = None
        for attempt in range(5):
            try:
                Alicat_comm.command(msg, self.alicat_address, port)
                response = Alicat_comm.command("a", self.alicat_address, port)
                reading = Alicat_comm.read_flow_data(response)
                if not isinstance(reading, dict) or "Setpoint" not in reading:
                    raise ValueError("Alicat returned no readable setpoint")
                actual = float(reading["Setpoint"])
                if abs(actual - requested) <= 0.25:
                    return
                raise RuntimeError(
                    f"Alicat setpoint is {actual} sccm after requesting {requested} sccm"
                )
            except Exception as e:
                last_error = e
                print(f"[MFC ERROR] {mfc_id} port {port}, attempt {attempt + 1}/5: {e}")
                if attempt < 4:
                    time.sleep(0.05)
        raise RuntimeError(
            f"Failed to verify {mfc_id} at {requested} sccm on port {port}"
        ) from last_error

    def _poll_yudian_once(self, ser):
            """
            Single poll of both zones + emit data_ready.
            Used both in normal loop and as poll_callback during schedule.
            """
            try:
                # PV/SV/SPr for both zones
                zone1 = yudian_comm.read_and_print_pv_sv_spr(ser, 1)
                time.sleep(0.01)
                zone2 = yudian_comm.read_and_print_pv_sv_spr(ser, 2)

                if not zone1 or not zone2:
                    return

                # STEP / Srun (run status) for both controllers
                step1, srun1 = yudian_comm.read_step_and_state(ser, 1)
                step2, srun2 = yudian_comm.read_step_and_state(ser, 2)

                def status_text(step, srun):
                    status_map = {0: "RUN", 1: "StoP", 2: "HoLd"}
                    if srun is None:
                        base = "UNKNOWN"
                    else:
                        base = status_map.get(srun, f"UNKNOWN({srun})")
                    # Show step only if it's positive (likely in a program)
                    if step is not None and step > 0:
                        return f"{base} (STEP {step})"
                    else:
                        return base

                z1_status = status_text(step1, srun1)
                z2_status = status_text(step2, srun2)
                t_perf = time.perf_counter()
                t_iso = datetime.now().isoformat(timespec="milliseconds")

                data = {
                    "t_perf_s": t_perf,
                    "t_iso": t_iso,
                    "PV_1": zone1["pv"],
                    "SV_1": zone1["sv"],
                    "SPR_1": zone1.get("spr"),
                    "PV_2": zone2["pv"],
                    "SV_2": zone2["sv"],
                    "SPR_2": zone2.get("spr"),
                    "step1": step1,
                    "srun1": srun1,
                    "step2": step2,
                    "srun2": srun2,
                    "Z1_status": z1_status,
                    "Z2_status": z2_status,
                }
                self.data_ready.emit(data)

            except Exception as e:
                print("[YUDIAN ERROR]", e)

    def _close_serial_quietly(self, ser):
        if ser is None:
            return
        try:
            ser.close()
        except Exception:
            pass

    def _open_serial_with_retry(self):
        while self._running:
            try:
                ser = yudian_comm.open_yudian_serial(self.comport)
                print(f"[YUDIAN] Connected to {self.comport}.")
                return ser
            except Exception as e:
                print(f"[YUDIAN ERROR] Failed to open {self.comport}: {e}")
                self.msleep(1000)
        return None

    def run(self):
        ser = None
        try:
            while self._running:
                if ser is None:
                    ser = self._open_serial_with_retry()
                    if ser is None:
                        break

                # ---- 1) Handle queued commands ----
                try:
                    try:
                        cmd = self._queue.get_nowait()
                    except queue.Empty:
                        cmd = None

                    if cmd:
                        if cmd.cmd == "set_sv_ramp":
                            yudian_comm.set_sv_and_ramp(
                                ser,
                                cmd.kwargs["addr"],
                                cmd.kwargs["sv"],
                                cmd.kwargs["ramp"],
                            )

                        elif cmd.cmd == "set_mfc_flow":
                            self._set_mfc_flow(
                                cmd.kwargs["mfc_id"],
                                cmd.kwargs["flow_sccm"],
                            )

                        elif cmd.cmd == "abort_to_safe_state":
                            safe_sv = float(cmd.kwargs["safe_sv"])
                            safe_ramp = float(cmd.kwargs["safe_ramp"])
                            safe_mfc_flow = float(cmd.kwargs.get("safe_mfc_flow", 0.0))
                            print(
                                f"[SCHED] Safe state requested: setting both zones to "
                                f"{safe_sv} C at {safe_ramp} C/min and all MFCs to {safe_mfc_flow} sccm."
                            )
                            yudian_comm.set_sv_and_ramp(ser, 1, safe_sv, safe_ramp)
                            yudian_comm.set_sv_and_ramp(ser, 2, safe_sv, safe_ramp)
                            self._set_all_mfcs(safe_mfc_flow)

                        elif cmd.cmd == "run_schedule":
                            # While the schedule is running, use poll_callback
                            # so we still poll PV/SV/SPr and emit data_ready.
                            def poll_cb():
                                self._poll_yudian_once(ser)
                                
                            def video_cb(enabled: bool, step: int):
                                self.schedule_video_state.emit(bool(enabled), int(step))

                            def autofocus_cb(step: int, reason: str):
                                self.schedule_autofocus_requested.emit(int(step), str(reason))
                            """
                            yudian_comm.run_schedule_temperature_and_mfcs(
                                ser,
                                addr=1,
                                addr2=2,
                                schedule=cmd.kwargs["schedule"],
                                time_unit="min",
                                mode="soak",
                                poll_interval=self.poll_interval,
                                poll_callback=poll_cb,
                                set_mfc_flow=self._set_mfc_flow,
                            )
                            """
                            self._schedule_pending.clear()
                            self._schedule_active.set()
                            self.schedule_running.emit(True)
                            schedule_succeeded = False
                            finish_message = "Schedule completed."
                            schedule_error = None
                            try:
                                yudian_comm.run_schedule_manual_sv_ramp_and_mfcs(
                                    ser,
                                    addr=1,
                                    addr2=2,
                                    schedule=cmd.kwargs["schedule"],
                                    time_unit="min",
                                    poll_interval=self.poll_interval,
                                    poll_callback=poll_cb,
                                    set_mfc_flow=self._set_mfc_flow,
                                    video_callback=video_cb,
                                    autofocus_callback=autofocus_cb,
                                    abort_callback=self._schedule_abort.is_set,
                                )
                                if self._schedule_abort.is_set():
                                    finish_message = "Schedule aborted before completion."
                                else:
                                    schedule_succeeded = True
                            except Exception as e:
                                schedule_error = e
                                finish_message = f"Schedule failed: {e}"
                                print(f"[SCHED ERROR] {finish_message}")
                                traceback.print_exc()
                            finally:
                                if self._schedule_abort.is_set() or schedule_error is not None:
                                    safe_sv, safe_ramp, safe_mfc_flow = self._get_abort_safe_state()
                                    print(
                                        f"[SCHED] Safe state: setting both zones to "
                                        f"{safe_sv} C at {safe_ramp} C/min and all MFCs to "
                                        f"{safe_mfc_flow} sccm."
                                    )
                                    try:
                                        yudian_comm.set_sv_and_ramp(ser, 1, safe_sv, safe_ramp)
                                    except Exception as e:
                                        print(f"[YUDIAN ERROR] Failed to set safe state for zone 1: {e}")
                                    try:
                                        yudian_comm.set_sv_and_ramp(ser, 2, safe_sv, safe_ramp)
                                    except Exception as e:
                                        print(f"[YUDIAN ERROR] Failed to set safe state for zone 2: {e}")
                                    try:
                                        self._set_all_mfcs(safe_mfc_flow)
                                    except Exception as e:
                                        print(f"[MFC ERROR] Failed to set safe-state MFC flows: {e}")
                                    self._schedule_abort.clear()
                                self._schedule_active.clear()
                                self._schedule_pending.clear()
                                self.schedule_running.emit(False)
                                self.schedule_finished.emit(schedule_succeeded, finish_message)
                            if schedule_error is not None:
                                self._close_serial_quietly(ser)
                                ser = None

                            # When the schedule finishes, go back to normal loop.
                            continue

                    # ---- 2) Normal periodic polling when no blocking schedule ----
                    self._poll_yudian_once(ser)
                    self.msleep(int(self.poll_interval * 1000))
                except Exception as e:
                    print(f"[YUDIAN ERROR] Worker loop error on {self.comport}: {e}")
                    traceback.print_exc()
                    self._close_serial_quietly(ser)
                    ser = None
                    self._schedule_active.clear()
                    self._schedule_pending.clear()
                    self.schedule_running.emit(False)
                    self.msleep(500)

        finally:
            self._close_serial_quietly(ser)
