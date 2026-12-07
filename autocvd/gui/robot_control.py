"""GUI-owned robot session, asynchronous transfers, and operator controls."""

from __future__ import annotations

from datetime import datetime
import threading
import time
import traceback

from PyQt5 import QtCore, QtWidgets

from autocvd.core.sample_transfer import ROBOT_FUNCTIONS, transfer_plan, execute_transfer
from autocvd.core.stage_positions import move_to_position, stop_position_motion, require_verified_z2_center
from autocvd.instruments.meca500 import Meca500
from autocvd.instruments import priorII, smart_motor, settings


class RobotTaskThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(dict)

    def __init__(self, owner, operation, plan):
        super().__init__(owner)
        self.owner = owner
        self.operation = operation
        self.plan = plan
        self.cancel_event = threading.Event()
        self.command_lock = threading.Lock()
        self.result = None
        self.phase = None
        self.position_touched = bool(owner._state.get("stage_stop_required"))

    def _move_position(self, position):
        self.owner.robot.require_ready()
        self.position_touched = True
        return move_to_position(position, cancel_event=self.cancel_event, command_lock=self.command_lock)

    def _progress(self, value):
        self.phase = value.get("phase", self.phase)
        self.progress.emit(value)

    def _verify_load_position(self):
        # Individual programs require the GUI's completed load command AND a
        # fresh stage/trajectory check. Idle alone does not prove crucible OUT.
        state = self.owner.app._position_move_status
        if not state.get("ready") or state.get("position") != "load":
            raise RuntimeError("Move to Load Position and wait for ready before running an individual robot function.")
        x, y = priorII.get_xy_position()
        target_x, target_y = settings.LOAD_xy_position
        if (abs(x - target_x) > priorII.DEFAULT_POSITION_TOLERANCE
                or abs(y - target_y) > priorII.DEFAULT_POSITION_TOLERANCE
                or priorII.get_stage_motion_status() != 0 or smart_motor.trajectory_in_progress()):
            raise RuntimeError("Load position readback is not ready.")

    def _stop_positions(self):
        result = stop_position_motion(command_lock=self.command_lock)
        if result["errors"]:
            raise RuntimeError("; ".join(result["errors"]))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if priorII.get_stage_motion_status() == 0 and not smart_motor.trajectory_in_progress():
                x, y = priorII.get_xy_position()
                return {"idle": True, "x": x, "y": y, "crucible_trajectory_active": False}
            time.sleep(0.2)
        raise TimeoutError("Prior/crucible stopped readback was not confirmed.")

    def run(self):
        robot_stop = None
        position_stop = None
        try:
            if self.operation == "connect":
                self.owner.robot.connect()
            elif self.operation == "prepare":
                self.owner.robot.prepare(self.cancel_event)
            elif self.operation == "stop":
                self.owner.robot.request_stop()
                robot_stop = self.owner.robot.verify_stopped()
                if self.owner._state.get("stage_stop_required"):
                    self.position_touched = True
                    position_stop = self._stop_positions()
            else:
                if self.operation in ROBOT_FUNCTIONS:
                    self._verify_load_position()
                execute_transfer(self.plan, robot=self.owner.robot,
                                 move_position=self._move_position,
                                 cancel_event=self.cancel_event, progress=self._progress)
            if self.cancel_event.is_set():
                raise RuntimeError("Robot operation cancelled; inspect sample location before retrying.")
            self.result = {"state": "completed", "error": None, "motion_uncertain": False,
                           "stage_stop_required": False, "robot": self.owner.robot.status()}
            if robot_stop is not None:
                self.result["robot_stop"] = robot_stop
            if position_stop is not None:
                self.result["position_stop"] = position_stop
            if self.operation == "connect":
                # Reconnecting alone cannot prove a previous stop completed.
                self.result.update(motion_uncertain=self.owner._state.get("motion_uncertain", False),
                                   stage_stop_required=self.owner._state.get("stage_stop_required", False))
        except Exception as exc:
            traceback.print_exc()
            stop_errors = []
            # Connect/preflight failures do not authorize unrelated stage stops.
            if self.operation != "connect":
                try:
                    self.owner.robot.request_stop()
                    robot_stop = self.owner.robot.verify_stopped()
                except Exception as stop_exc:
                    stop_errors.append(f"robot stop: {stop_exc}")
            if self.position_touched:
                try:
                    position_stop = self._stop_positions()
                except Exception as stop_exc:
                    stop_errors.append(f"position stop: {stop_exc}")
            try:
                robot_state = self.owner.robot.status()
            except Exception as read_exc:
                robot_state = {"ready": False, "read_error": str(read_exc)}
            self.result = {"state": "error", "error": str(exc), "stop_errors": stop_errors,
                           "failure_phase": self.phase,
                           "motion_uncertain": bool(stop_errors),
                           "stage_stop_required": self.position_touched and bool(stop_errors),
                           "robot": robot_state}
            if robot_stop is not None:
                self.result["robot_stop"] = robot_stop
            if self.position_touched and not any("position stop:" in error for error in stop_errors):
                self.result["position_stop"] = position_stop


class RobotControl(QtCore.QObject):
    """All admissions happen on the GUI thread; MCP uses this same object."""

    def __init__(self, app, robot=None):
        super().__init__(app)
        self.app = app
        self.robot = robot or Meca500()
        self.thread = None
        self._state = {"active": False, "state": "idle", "operation": None,
                       "error": None, "robot": {"connected": False, "ready": False}}
        self._disabled_widgets = []
        self.status_timer = QtCore.QTimer(self)
        self.status_timer.timeout.connect(self._show_status)
        self.status_timer.start(1000)

    @property
    def busy(self):
        return self.thread is not None

    @property
    def motion_blocked(self):
        return self.busy or bool(self._state.get("motion_uncertain"))

    def status(self):
        result = dict(self._state)
        try:
            result["robot"] = self.robot.status(cached=True)
        except Exception as exc:
            result["robot"] = {"ready": False, "read_error": str(exc)}
        result["active"] = self.busy
        result["configured_positions"] = sorted(settings.MECA500_HOLDER_PROGRAMS)
        result["address"] = self.robot.address
        return result

    def preview(self, operation, sample_position=1, wait_seconds=5.0):
        return {"operation": operation, "sample_position": sample_position,
                "steps": transfer_plan(operation, sample_position, wait_seconds), "hardware_changed": False}

    def start(self, operation, sample_position=1, wait_seconds=5.0):
        if self.busy:
            raise RuntimeError("A robot operation is active or waiting to start.")
        if self._state.get("motion_uncertain") and operation not in {"connect", "stop"}:
            raise RuntimeError("A prior stop was not verified. Reconnect if needed, then Stop Robot and verify status before another operation.")
        if (self.app._schedule_running_active or self.app._schedule_start_pending
                or self.app._is_recording
                or (self.app._stage_move_running and not self._state.get("motion_uncertain"))
                or self.app._autofocus_running or self.app._lateral_drift_active
                or self.app._focus_maintenance_active):
            raise RuntimeError("Wait for recipe, recording, stage motion, autofocus, and drift/focus maintenance to stop.")
        plan = [] if operation in {"connect", "prepare", "stop"} else transfer_plan(operation, sample_position, wait_seconds)
        if operation in {"load", "demo"}:
            require_verified_z2_center()
        # Reserve shared stage controls before starting a thread or returning queued.
        self.thread = RobotTaskThread(self, operation, plan)
        self.thread.progress.connect(self._progress)
        self.thread.finished.connect(self._finished)
        self._state = {"active": True, "state": "queued", "operation": operation,
                       "sample_position": sample_position, "plan": plan,
                       "error": None, "robot": self._state["robot"],
                       "motion_uncertain": self._state.get("motion_uncertain", False),
                       "stage_stop_required": self._state.get("stage_stop_required", False)}
        self.app._set_stage_move_running(True, label="robot")
        self._disable_conflicting_controls()
        self.thread.start()
        self._show_status()
        return {"accepted": True, **self.status()}

    def stop(self):
        if not self.busy:
            return self.start("stop")
        self.thread.cancel_event.set()
        errors = []
        try:
            self.robot.request_stop()
        except Exception as exc:
            errors.append(str(exc))
        if self.thread.position_touched:
            result = stop_position_motion(cancel_event=self.thread.cancel_event,
                                          command_lock=self.thread.command_lock)
            errors.extend(result["errors"])
        self._state.update(state="stopping", stop_request_errors=errors)
        self._show_status()
        return {"accepted": not errors, **self.status()}

    def _disable_conflicting_controls(self):
        if self._disabled_widgets:
            return  # Preserve original enabled states across a failed-stop recovery.
        widgets = [self.app.ui.Table_program_run_button, self.app.ui.Microscope_control_button,
                   *getattr(self.app, "_microscope_widgets", [])]
        self._disabled_widgets = [(widget, widget.isEnabled()) for widget in widgets]
        for widget, _ in self._disabled_widgets:
            widget.setEnabled(False)

    @QtCore.pyqtSlot(dict)
    def _progress(self, value):
        self._state.update(value)
        if self._state["state"] != "stopping":
            self._state["state"] = "running"
        position = value.get("position_result")
        if position:
            self.app._schedule_positions.update(stage_x=position["x"], stage_y=position["y"])
            self.app._position_move_status = {**position, "state": "ready", "error": None}
        elif value.get("current", {}).get("kind") == "position":
            self.app._position_move_status = {"position": value["current"]["value"],
                                              "state": "moving", "ready": False, "error": None}
        self._show_status()

    @QtCore.pyqtSlot()
    def _finished(self):
        thread = self.thread
        self._state.update(thread.result or {"state": "error", "error": "Robot worker exited without a result."})
        self._state.update(active=False, observed_at=datetime.now().isoformat(timespec="seconds"))
        if self._state["state"] == "error":
            self.app._position_move_status = {"position": None, "state": "error", "ready": False,
                                              "error": self._state["error"]}
        self.thread = None
        thread.deleteLater()
        uncertain = bool(self._state.get("motion_uncertain"))
        self.app._set_stage_move_running(uncertain)
        if not uncertain:
            for widget, enabled in self._disabled_widgets:
                widget.setEnabled(enabled)
            self._disabled_widgets = []
        print(f"[ROBOT] {self._state['operation']}: {self._state['state']} {self._state.get('error') or ''}")
        self._show_status()

    def _show_status(self):
        dock = getattr(self, "dock", None)
        if dock is not None:
            dock.update_status(self.status())

    def shutdown(self):
        if self.busy:
            raise RuntimeError("Stop Robot and wait for the operation to end before closing.")
        self.status_timer.stop()
        self.robot.disconnect()


class RobotDock(QtWidgets.QDockWidget):
    def __init__(self, controller, parent):
        super().__init__("Meca500 Sample Transfer", parent)
        self.setObjectName("meca500SampleTransferDock")
        self.controller = controller
        controller.dock = self
        content = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(content)
        layout.addWidget(QtWidgets.QLabel(f"Robot: {controller.robot.address}"))
        layout.addWidget(QtWidgets.QLabel("Holder position (1–10)"))
        self.position = QtWidgets.QSpinBox()
        self.position.setRange(1, 10)
        self.position.valueChanged.connect(lambda _: self.update_status(controller.status()))
        layout.addWidget(self.position)
        self.wait = QtWidgets.QDoubleSpinBox()
        self.wait.setRange(0, 3600)
        self.wait.setValue(5)
        self.wait.setSuffix(" s demo wait")
        layout.addWidget(self.wait)
        self.buttons = {}
        for label, operation in (("Connect Robot", "connect"), ("Prepare (Activate / Home / Resume)", "prepare"),
                                 ("Load Sample", "load"), ("Remove Sample", "remove"),
                                 ("Transfer Demo", "demo")):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _, op=operation: self._run(op))
            layout.addWidget(button)
            self.buttons[operation] = button
        self.function = QtWidgets.QComboBox()
        for name in ROBOT_FUNCTIONS:
            self.function.addItem(name.replace("_", " ").title(), name)
        layout.addWidget(self.function)
        self.run_function = QtWidgets.QPushButton("Run Individual Function")
        self.run_function.clicked.connect(lambda: self._run(self.function.currentData()))
        layout.addWidget(self.run_function)
        self.preview_button = QtWidgets.QPushButton("Preview Demo Plan (no motion)")
        self.preview_button.clicked.connect(self._preview)
        layout.addWidget(self.preview_button)
        self.stop_button = QtWidgets.QPushButton("Stop Robot / Transfer")
        self.stop_button.clicked.connect(self._stop)
        layout.addWidget(self.stop_button)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.sample_note = QtWidgets.QLabel(
            "Note: AutoCVD does not measure sample location. "
            "Inspect the sample after a failed or stopped transfer.")
        self.sample_note.setWordWrap(True)
        layout.addWidget(self.sample_note)
        layout.addStretch()
        self.setWidget(content)
        self.update_status(controller.status())

    def _description(self, operation):
        if operation == "connect":
            return "Connect AutoCVD to the robot control port. MecaPortal may remain open in monitoring mode."
        if operation == "prepare":
            return "Activate and home the robot, then resume its empty motion queue. The arm may move during homing."
        preview = self.controller.preview(operation, self.position.value(), self.wait.value())
        description = "\n".join(f"{i}. {step['kind']}: {step['value']}" for i, step in enumerate(preview["steps"], 1))
        if self.controller.status().get("robot", {}).get("program_verification_mode") == "operator_confirmed":
            description += ("\n\nFirmware 10.2 uses the programs confirmed in MecaPortal. "
                            "Program availability is operator-confirmed; each start and completion is checked.")
        return description

    def _run(self, operation):
        try:
            description = self._description(operation)
            if QtWidgets.QMessageBox.question(self, "Confirm robot action",
                    f"Holder position {self.position.value()}\n\n{description}\n\nProceed with this motion plan?") != QtWidgets.QMessageBox.Yes:
                return
            self.controller.start(operation, self.position.value(), self.wait.value())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Robot action rejected", str(exc))

    def _preview(self):
        try:
            QtWidgets.QMessageBox.information(self, "Demo plan — no motion", self._description("demo"))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Plan unavailable", str(exc))

    def _stop(self):
        try:
            self.controller.stop()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Robot stop failed", str(exc))

    def update_status(self, state):
        configured = self.position.value() in state["configured_positions"]
        busy = state["active"]
        for operation, button in self.buttons.items():
            button.setEnabled(not busy and (configured or operation in {"connect", "prepare"}))
        self.run_function.setEnabled(not busy and configured)
        self.position.setEnabled(not busy)
        self.wait.setEnabled(not busy)
        text = f"{state['state']} — {state.get('operation') or 'no operation'}"
        robot = state.get("robot", {})
        text += f"\nConnected: {robot.get('connected', False)} · Ready: {robot.get('ready', False)}"
        if robot.get("firmware"):
            text += f" · Firmware: {robot['firmware']}"
        if robot.get("program_verification_mode") == "operator_confirmed":
            text += "\nProgram availability: operator-confirmed in MecaPortal."
        if state.get("current"):
            text += f"\nStep {state.get('step')}/{state.get('total_steps')}: {state['current']['value']}"
        elif state.get("failure_phase") or state.get("phase"):
            text += f"\n{state.get('failure_phase') or state['phase']} (before transfer motion)"
        if not configured:
            text += "\nThis holder position has no configured pick/place programs."
        if state.get("error"):
            text += f"\n{state['error']}"
        if state.get("stop_errors"):
            text += "\nStop unverified: " + "; ".join(state["stop_errors"])
        self.status_label.setText(text)
