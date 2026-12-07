"""Qt dispatcher and GUI-backed control implementation."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

from PyQt5 import QtCore

from autocvd.bridge import GuiBridgeServer
from autocvd.core.api import AutoCVDSystem
from autocvd.core.stage_positions import require_verified_z2_center
from autocvd.core.hdf5_export import load_metadata_rows_from_h5, load_recipe_payload_from_h5
from autocvd.core.recipes import load_recipe_json, recipe_to_schedule
from autocvd.instruments.settings import ALICAT_PORTS, DATA_ROOT, Z1_xy_center, Z2_xy_center


GUI_CALL_TIMEOUT_S = 30.0


class GuiControlAdapter:
    """Implement the control API through one running GUI instance."""

    def __init__(self, app):
        self.app = app
        self.non_yudian = AutoCVDSystem()

    def invoke(self, method: str, args: list[Any], kwargs: dict[str, Any]):
        robot = getattr(self.app, "robot_control", None)
        if robot is not None and robot.motion_blocked and method not in {
            "ping", "read_system_state", "read_temperatures", "read_zone_status", "read_mfc",
            "get_run_status", "get_robot_status", "preview_sample_transfer", "stop_robot",
            "get_position_move_status", "get_objective", "get_stage_xy", "get_microscope_z",
            "abort_schedule", "crucible_off", "connect_robot",
        }:
            raise RuntimeError("A robot operation is active or waiting to start.")
        handler = getattr(self, f"_call_{method}", None)
        if handler is None:
            raise ValueError(f"Unsupported GUI control method: {method}")
        return handler(*args, **kwargs)

    def _call_ping(self):
        return {"status": "ok", "mode": "gui", "pid": os.getpid()}

    def _cached_temperatures(self):
        data = getattr(self.app, "_latest_yudian_data", None)
        if not data:
            raise RuntimeError("The GUI has not received a Yudian reading yet.")
        return {
            "z1": {
                "pv": data.get("PV_1"),
                "sv": data.get("SV_1"),
                "spr": data.get("SPR_1"),
                "step": data.get("step1"),
                "srun": data.get("srun1"),
                "status": data.get("Z1_status"),
                "t_iso": data.get("t_iso"),
            },
            "z2": {
                "pv": data.get("PV_2"),
                "sv": data.get("SV_2"),
                "spr": data.get("SPR_2"),
                "step": data.get("step2"),
                "srun": data.get("srun2"),
                "status": data.get("Z2_status"),
                "t_iso": data.get("t_iso"),
            },
        }

    def _call_read_temperatures(self):
        return self._cached_temperatures()

    def _call_read_zone_status(self, addr: int):
        key = {1: "z1", 2: "z2"}.get(int(addr))
        if key is None:
            raise ValueError("addr must be 1 or 2")
        return self._cached_temperatures()[key]

    def _call_read_mfc(self, mfc_key: str):
        if mfc_key not in ALICAT_PORTS:
            raise ValueError(f"Unknown MFC key: {mfc_key}")
        data = getattr(self.app, "_latest_alicat_data", None)
        if not data:
            raise RuntimeError("The GUI has not received an Alicat reading yet.")
        reading = (data.get("alicat") or {}).get(ALICAT_PORTS[mfc_key])
        if not reading:
            raise RuntimeError(f"The GUI has no cached reading for MFC {mfc_key}.")
        return dict(reading)

    def _call_read_system_state(self):
        state = {
            "control_mode": "gui_bridge",
            "temperatures": self._call_read_temperatures(),
            "mfcs": {key: self._call_read_mfc(key) for key in sorted(ALICAT_PORTS)},
            "microscope": {
                "objective": int(getattr(self.app, "_current_objective", 0)),
                "z": self.app._schedule_positions.get("objective_z"),
            },
            "stage": {
                "x": self.app._schedule_positions.get("stage_x"),
                "y": self.app._schedule_positions.get("stage_y"),
            },
            "run": self._call_get_run_status(),
        }
        return state

    def _configure_output(self, output_dir=None, base_name=None):
        if output_dir is not None:
            requested = Path(output_dir).resolve()
            root = DATA_ROOT.resolve()
            try:
                requested.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Agent output directory must be beneath {root}") from exc
            requested.mkdir(parents=True, exist_ok=True)
            self.app._capture_dir = str(requested)
            self.app.settings.setValue("capture_dir", str(requested))
            self.app.ui.captureDirLineEdit.setText(str(requested))
        elif not getattr(self.app, "_capture_dir", ""):
            raise ValueError("Select a GUI output directory or provide output_dir before starting a recipe.")

        if base_name is not None:
            sanitized = self.app._sanitize_filename_component(str(base_name), default="experiment_archive")
            self.app._h5_base_name = sanitized
            self.app.settings.setValue("h5_base_name", sanitized)
            edit = getattr(self.app.ui, "h5BaseNameLineEdit", None)
            if edit is not None:
                edit.setText(sanitized)

    def _load_recipe(self, recipe_path: str):
        path = Path(recipe_path).resolve()
        if path.suffix.lower() in {".h5", ".hdf5"}:
            payload = load_recipe_payload_from_h5(path)
            metadata_rows = payload.get("metadata_rows")
            if not isinstance(metadata_rows, list):
                metadata_rows = load_metadata_rows_from_h5(path)
        else:
            payload = load_recipe_json(path)
            metadata_rows = payload.get("metadata_rows")
        rows = payload.get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
            raise ValueError("Recipe file does not contain a valid rows list.")
        self.app._apply_schedule_table_rows(rows)
        if isinstance(metadata_rows, list):
            self.app._apply_metadata_table_rows(metadata_rows)
        return payload

    def _ensure_schedule_idle(self):
        robot = getattr(self.app, "robot_control", None)
        if robot is not None and robot.motion_blocked:
            raise RuntimeError("Wait for the robot operation before starting a recipe.")
        if self.app._schedule_running_active or getattr(self.app, "_schedule_start_pending", False):
            raise RuntimeError("A recipe is already active or waiting to start.")

    def _start_loaded_schedule(self):
        self._ensure_schedule_idle()
        schedule = self.app.build_schedule_dict(self.app.yudian_worker.comport)
        if not getattr(self.app, "_active_run_dir", None):
            raise RuntimeError("The GUI did not allocate run outputs; the schedule was not started.")
        return {
            "accepted": True,
            "state": "queued",
            "schedule": schedule,
            "run_dir": str(self.app._active_run_dir),
            "h5_path": str(self.app._active_run_hdf5_path),
            "run_stem": str(self.app._active_run_stem),
        }

    def _call_run_recipe_file(self, recipe_path, output_dir=None, base_name=None, **_ignored):
        self._ensure_schedule_idle()
        self._configure_output(output_dir=output_dir, base_name=base_name)
        payload = self._load_recipe(str(recipe_path))
        result = self._start_loaded_schedule()
        result["recipe_path"] = str(Path(recipe_path).resolve())
        result["recipe_format"] = payload.get("format")
        return result

    def _schedule_rows(self, schedule: dict[str, Any]):
        rows = []
        step = 1
        while f"SP{step}" in schedule or f"t{step}" in schedule:
            if f"SP{step}" not in schedule or f"t{step}" not in schedule:
                raise ValueError(f"Schedule step {step} must include SP{step} and t{step}.")
            rows.append(
                [
                    schedule[f"SP{step}"],
                    schedule.get(f"Z2_{step}", ""),
                    schedule[f"t{step}"],
                    schedule.get(f"mfc2_{step}", 0),
                    schedule.get(f"mfc3_{step}", 0),
                    schedule.get(f"mfc1_{step}", 0),
                    schedule.get(f"video_{step}", schedule.get(f"video{step}", 0)),
                ]
            )
            step += 1
        if not rows:
            raise ValueError("Schedule contains no contiguous steps starting at 1.")
        return rows

    def _call_run_schedule(self, schedule, output_dir=None, base_name=None, **_ignored):
        if not isinstance(schedule, dict):
            raise TypeError("schedule must be a dictionary")
        self._ensure_schedule_idle()
        self._configure_output(output_dir=output_dir, base_name=base_name)
        self.app._apply_schedule_table_rows(self._schedule_rows(schedule))
        return self._start_loaded_schedule()

    def _call_set_zone_target(self, zone: int, sv: float, ramp: float):
        self.app.yudian_worker.request_set_sv_ramp(int(zone), float(sv), float(ramp))
        return {"queued": True, "zone": int(zone), "sv": float(sv), "ramp": float(ramp)}

    def _call_set_flows(self, ar=None, h2=None, o2=None):
        requested = {"mfc1": h2, "mfc2": ar, "mfc3": o2}
        queued = {}
        for key, value in requested.items():
            if value is not None:
                self.app.yudian_worker.request_set_mfc_flow(key, float(value))
                queued[key] = float(value)
        return {"queued": True, "setpoints": queued}

    def _call_get_run_status(self):
        return {
            "active": bool(self.app._schedule_running_active),
            "start_pending": bool(getattr(self.app, "_schedule_start_pending", False)),
            "recording": bool(self.app._is_recording),
            "run_dir": self.app._active_run_dir,
            "h5_path": self.app._active_run_hdf5_path,
            "last_h5_path": self.app._last_hdf5_path,
            "schedule_log_path": self.app._sched_log_path,
        }

    def _call_abort_schedule(self):
        self.app.on_table_program_stop_clicked()
        return {"accepted": True, "state": "abort_requested"}

    def _call_get_stage_xy(self):
        x, y = self.non_yudian.get_stage_xy()
        self.app._schedule_positions["stage_x"] = int(x)
        self.app._schedule_positions["stage_y"] = int(y)
        return [int(x), int(y)]

    def _call_move_stage_xy(self, x: int, y: int):
        if self.app._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        actual_x, actual_y = self.non_yudian.move_stage_xy(x, y)
        self.app._position_move_status = {"position": None, "ready": False, "state": "unknown"}
        self.app._schedule_positions["stage_x"] = int(actual_x)
        self.app._schedule_positions["stage_y"] = int(actual_y)
        return [int(actual_x), int(actual_y)]

    def _call_move_stage_to_center(self, zone: str):
        target = Z1_xy_center if str(zone).upper() == "Z1" else Z2_xy_center if str(zone).upper() == "Z2" else None
        if target is None:
            raise ValueError("zone must be Z1 or Z2")
        if str(zone).upper() == "Z2":
            require_verified_z2_center()
        return self._call_move_stage_xy(*target)

    def _call_load_position(self):
        return self.app.start_position_move("load")

    def _call_growth_position(self):
        return self.app.start_position_move("growth")

    def _call_stage_out(self):
        return self.app.start_stage_out()

    def _call_get_position_move_status(self):
        return dict(self.app._position_move_status)

    def _call_get_objective(self):
        return int(self.app._current_objective)

    def _call_set_objective(self, objective: int):
        if self.app._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        self.app.on_objective_button_clicked(int(objective))
        return int(self.app._current_objective)

    def _call_get_microscope_z(self):
        position = self.non_yudian.get_microscope_z()
        self.app._schedule_positions["objective_z"] = int(position)
        return int(position)

    def _call_move_microscope_z(self, position: int):
        actual = self.non_yudian.move_microscope_z(position)
        self.app._schedule_positions["objective_z"] = int(actual)
        return int(actual)

    def _call_autofocus(self, z_step_size: int):
        if self.app._autofocus_running:
            raise RuntimeError("Autofocus is already running.")
        if not self.app._microscope_control_enabled:
            raise RuntimeError("Enable microscope control in the GUI before autofocus.")
        if self.app._last_frame is None:
            raise RuntimeError("No live camera frame is available for autofocus.")
        request = {
            "source": "agent",
            "z_step_size": int(z_step_size),
            "message": f"[AGENT][MICROSCOPE] Starting autofocus with Z step size {int(z_step_size)}.",
        }
        self.app._start_autofocus_request(request)
        return {"accepted": True, "state": "running", "z_step_size": int(z_step_size)}

    def _call_crucible_in(self):
        if self.app._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        self.app._position_move_status = {"position": None, "ready": False, "state": "unknown"}
        return self.non_yudian.crucible_in()

    def _call_crucible_out(self):
        if self.app._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        self.app._position_move_status = {"position": None, "ready": False, "state": "unknown"}
        return self.non_yudian.crucible_out()

    def _call_crucible_off(self):
        return self.app.on_crucible_off_clicked()

    def _call_get_robot_status(self):
        return self.app.robot_control.status()

    def _call_preview_sample_transfer(self, operation, sample_position=1, wait_seconds=5.0):
        return self.app.robot_control.preview(operation, sample_position, wait_seconds)

    def _call_connect_robot(self):
        return self.app.robot_control.start("connect")

    def _call_prepare_robot(self):
        return self.app.robot_control.start("prepare")

    def _call_load_sample(self, sample_position):
        return self.app.robot_control.start("load", sample_position)

    def _call_remove_sample(self, sample_position):
        return self.app.robot_control.start("remove", sample_position)

    def _call_run_transfer_demo(self, sample_position, wait_seconds=5.0):
        return self.app.robot_control.start("demo", sample_position, wait_seconds)

    def _call_run_robot_function(self, function, sample_position=1):
        from autocvd.core.sample_transfer import ROBOT_FUNCTIONS
        if function not in ROBOT_FUNCTIONS:
            raise ValueError(f"Unknown robot function: {function}")
        return self.app.robot_control.start(function, sample_position)

    def _call_stop_robot(self):
        return self.app.robot_control.stop()


class GuiControlDispatcher(QtCore.QObject):
    execute_requested = QtCore.pyqtSignal(object)

    def __init__(self, app, parent=None):
        super().__init__(parent or app)
        self.adapter = GuiControlAdapter(app)
        self.execute_requested.connect(self._execute, QtCore.Qt.QueuedConnection)

    def call(self, method: str, args=None, kwargs=None, *, timeout_s: float = GUI_CALL_TIMEOUT_S):
        args = list(args or [])
        kwargs = dict(kwargs or {})
        if QtCore.QThread.currentThread() is self.thread():
            return self.adapter.invoke(method, args, kwargs)
        request = {
            "method": str(method),
            "args": args,
            "kwargs": kwargs,
            "event": threading.Event(),
        }
        self.execute_requested.emit(request)
        if not request["event"].wait(float(timeout_s)):
            raise TimeoutError(f"Timed out waiting for GUI method {method!r}.")
        if "error" in request:
            raise request["error"]
        return request.get("result")

    @QtCore.pyqtSlot(object)
    def _execute(self, request):
        try:
            request["result"] = self.adapter.invoke(
                request["method"], request["args"], request["kwargs"]
            )
        except BaseException as exc:
            request["error"] = exc
        finally:
            request["event"].set()


def start_gui_bridge(app):
    dispatcher = GuiControlDispatcher(app)
    server = GuiBridgeServer(dispatcher.call)
    metadata_path = server.start()
    print(f"[AGENT] GUI control bridge ready: {metadata_path}")
    return dispatcher, server
