"""Lazy Mecademic SDK adapter. Only the GUI creates the controlling session."""

from __future__ import annotations

import threading
import time
import re

from autocvd.instruments import settings
from autocvd.instruments.settings import MECA500_ADDRESS


class Meca500:
    def __init__(self, address=MECA500_ADDRESS, robot_factory=None):
        self.address = address
        self.robot_factory = robot_factory
        self.robot = None
        self.command_lock = threading.Lock()

    def connect(self):
        if self.robot is not None and self.robot.IsConnected():
            return self.status()
        if self.robot_factory is None:
            from mecademicpy.robot import Robot
            self.robot_factory = Robot
        self.robot = self.robot_factory()
        # Keep the connection on wait timeouts so stop commands remain available.
        self.robot.Connect(address=self.address, enable_synchronous_mode=False,
                           disconnect_on_exception=False, timeout=5.0)
        info = self.robot.GetRobotInfo()
        if info.model != "Meca500":
            self.disconnect()
            raise RuntimeError(f"Expected Meca500, received {info.model!r}.")
        return self.status()

    def status(self, *, cached=False):
        if self.robot is None or not self.robot.IsConnected():
            return {"connected": False, "address": self.address, "ready": False}
        from mecademicpy.robot_classes import TimeoutException
        try:
            state = self.robot.GetStatusRobot(synchronous_update=not cached, timeout=2.0)
            safety = self.robot.GetSafetyStatus(synchronous_update=not cached, timeout=2.0)
        except TimeoutException as exc:
            raise TimeoutError("Robot status query (GetStatusRobot) timed out.") from exc
        result = {
            "connected": True, "address": self.address,
            "activated": bool(state.activation_state), "homed": bool(state.homing_state),
            "paused": bool(state.pause_motion_status), "error": bool(state.error_status),
            "error_code": state.error_code, "idle": bool(state.end_of_block_status),
            "brakes_engaged": bool(state.brakes_engaged),
            "simulation": int(state.simulation_mode), "recovery": bool(state.recovery_mode),
            "safety_stop_mask": int(safety.stop_mask),
            "safety_signals": {key: int(getattr(safety, key)) for key in
                               ("estop_state", "pstop1_state", "pstop2_state")},
            "firmware": str(self.robot.GetRobotInfo().version),
        }
        result["program_verification_mode"] = (
            "operator_confirmed" if self._uses_confirmed_programs(result["firmware"]) else "robot_listing")
        result["ready"] = (result["activated"] and result["homed"] and result["idle"]
                           and not any(result[k] for k in ("paused", "error", "simulation", "recovery", "safety_stop_mask"))
                           and not any(result["safety_signals"].values()))
        return result

    def require_ready(self):
        state = self.status()
        if not state["ready"]:
            raise RuntimeError(f"Robot is not ready for sample transfer: {state}")
        return state

    def prepare(self, cancel_event):
        """Explicit operator action: activate, home, then resume an empty queue."""
        state = self.status()
        if not state["connected"]:
            raise RuntimeError("Connect Robot before preparing it.")
        if state["error"] or state["simulation"] or state["recovery"]:
            raise RuntimeError("Resolve robot error/simulation/recovery mode in MecaPortal first.")
        # Never resume commands left over from an interrupted transfer.
        if (state["activated"] and not state["idle"]) or self._pending_commands() != 0:
            raise RuntimeError("Robot motion queue is not empty. Stop Robot before preparing it.")
        for command, wait in (("ActivateRobot", "WaitActivated"), ("Home", "WaitHomed"),
                              ("ResumeMotion", "WaitMotionResumed")):
            with self.command_lock:
                if cancel_event.is_set():
                    raise RuntimeError("Robot preparation cancelled.")
                getattr(self.robot, command)()
            getattr(self.robot, wait)(timeout=30.0)
        return self.require_ready()

    def _pending_commands(self):
        response = self.robot.SendCustomCommand("GetCmdPendingCount", expected_responses=[2080], timeout=2.0)
        count = int(response.data.strip())
        if count < 0:
            raise RuntimeError("Invalid robot pending-command count.")
        return count

    @staticmethod
    def _uses_confirmed_programs(firmware):
        return bool(re.match(r"^10\.2\.", str(firmware)))

    @staticmethod
    def _validate_program_name(name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,63}", name):
            raise ValueError(f"Invalid saved robot program name: {name!r}")

    def verify_programs(self, names):
        names = sorted(set(names))
        for name in names:
            self._validate_program_name(name)
        firmware = str(self.robot.GetRobotInfo().version)
        # The 10.2 control API documents StartProgram, but not the newer SDK
        # file-list operation. Use ONLY explicitly commissioned names, expose
        # this limitation, and still verify every start acknowledgement.
        # Never fall back here after a listing timeout on another firmware.
        if self._uses_confirmed_programs(firmware):
            unconfirmed = set(names) - settings.MECA500_PORTAL_CONFIRMED_PROGRAMS
            if unconfirmed:
                raise RuntimeError(
                    "Firmware 10.2 requires programs confirmed in MecaPortal: "
                    + ", ".join(sorted(unconfirmed)))
            return {"method": "operator_confirmed", "firmware": firmware,
                    "programs": names, "robot_listing_verified": False}
        from mecademicpy.robot_classes import TimeoutException
        try:
            files = self.robot.ListFiles(timeout=5.0)
        except TimeoutException as exc:
            raise TimeoutError(
                f"Saved-program listing (SDK ListFiles) "
                f"timed out on firmware {firmware}. Transfer motion has not started. "
                "Check the MecaPortal log for the robot's response."
            ) from exc
        # SDK 2.3 returns a dictionary. Newer releases may return RobotFileList.
        files = getattr(files, "files", files)
        for name in names:
            if name not in files:
                raise RuntimeError(f"Saved robot program is missing: {name}")
            entry = files[name]
            valid = (entry.get("status", {}).get("valid") if isinstance(entry, dict)
                     else entry.program_status.valid)
            if valid is not True:
                raise RuntimeError(f"Saved robot program is not valid: {name}")
        return {"method": "robot_listing", "firmware": firmware,
                "programs": names, "robot_listing_verified": True}

    def _wait_event(self, event, cancel_event, timeout_s):
        from mecademicpy.robot_classes import TimeoutException
        deadline = time.monotonic() + timeout_s
        while True:
            if cancel_event.is_set():
                raise RuntimeError("Robot operation cancelled.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Robot operation timed out; inspect sample location.")
            try:
                return event.wait(timeout=min(0.2, remaining))
            except TimeoutException:
                pass

    def run_program(self, name, cancel_event):
        self._validate_program_name(name)
        self.require_ready()
        with self.command_lock:
            if cancel_event.is_set():
                raise RuntimeError("Robot operation cancelled.")
            started = self.robot.GetInterruptableEvent([2063, 3017], abort_on_error=True,
                                                       abort_on_clear_motion=True)
            # SDK 2.3 passes string arguments through without quoting them.
            # Match the exact StartProgram("name") syntax verified in MecaPortal.
            self.robot.StartProgram(f'"{name}"')
        response = self._wait_event(started, cancel_event, 5.0)
        if response.id != 2063:
            raise RuntimeError(f"Saved robot program did not start: {name} "
                               f"(robot response {response.id}: {response.data})")
        # 2063 acknowledges start, not completion. A checkpoint follows the
        # complete saved motion queue on firmware 10.2, then WaitIdle checks EOB.
        with self.command_lock:
            if cancel_event.is_set():
                raise RuntimeError("Robot operation cancelled.")
            checkpoint = self.robot.SetCheckpoint(7999)
        self._wait_event(checkpoint, cancel_event, 180.0)
        self.robot.WaitIdle(timeout=5.0)
        self.require_ready()

    def request_stop(self):
        """Non-blocking SDK sends, serialized against new program submissions."""
        if self.robot is None or not self.robot.IsConnected():
            return
        with self.command_lock:
            self.robot.PauseMotion()
            self.robot.ClearMotion()

    def verify_stopped(self):
        if self.robot is None or not self.robot.IsConnected():
            raise RuntimeError("Robot disconnected; stopped state cannot be verified.")
        state = self.status()
        if not state["activated"] and state["brakes_engaged"] and self._pending_commands() == 0:
            return {**state, "stopped": True, "stopped_by": "deactivated_with_brakes"}
        self.robot.WaitMotionPaused(timeout=5.0)
        self.robot.WaitMotionCleared(timeout=5.0)
        state = self.status()
        if not state["paused"] or not state["idle"]:
            raise RuntimeError(f"Robot stop has not been confirmed: {state}")
        return {**state, "stopped": True, "stopped_by": "paused_and_cleared"}

    def disconnect(self):
        if self.robot is not None:
            self.robot.Disconnect()
