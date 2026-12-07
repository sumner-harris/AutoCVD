from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from PyQt5 import QtWidgets

from autocvd.core.sample_transfer import transfer_plan, program_for, execute_transfer
from autocvd.instruments.meca500 import Meca500
from autocvd.instruments import priorII
from autocvd.gui.robot_control import RobotControl, RobotDock, RobotTaskThread
from autocvd.gui.control_bridge import GuiControlAdapter
from autocvd.bridge import GuiControlClient
from autocvd.agent.tooling import build_tool_definitions
from autocvd.mcp.tools import register_tools


class TransferPlanTests(unittest.TestCase):
    def setUp(self):
        from autocvd.instruments import settings

        patches = [
            mock.patch.object(
                settings,
                "MECA500_HOLDER_PROGRAMS",
                {1: {"pick": "example-pick-holder-1", "place": "example-place-holder-1"}},
            ),
            mock.patch.object(
                settings,
                "MECA500_CRUCIBLE_PROGRAMS",
                {"place": "example-place-crucible", "pick": "example-pick-crucible"},
            ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_exact_eight_step_demo(self):
        self.assertEqual(transfer_plan("demo", 1, 3), [
            {"kind": "position", "value": "load"},
            {"kind": "program", "value": "example-pick-holder-1"},
            {"kind": "program", "value": "example-place-crucible"},
            {"kind": "position", "value": "growth"},
            {"kind": "wait", "value": 3.0},
            {"kind": "position", "value": "load"},
            {"kind": "program", "value": "example-pick-crucible"},
            {"kind": "program", "value": "example-place-holder-1"},
        ])

    def test_unconfigured_slots_invalid_indices_and_times_fail_before_hardware(self):
        for slot in (True, 0, 11, 1.5, "1", 2, 10):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                transfer_plan("load", slot)
        for wait in (-1, 3601, float("inf"), float("nan")):
            with self.subTest(wait=wait), self.assertRaises(ValueError):
                transfer_plan("demo", 1, wait)

    def test_all_ten_slots_can_use_explicit_pairs_with_shared_crucible_programs(self):
        from autocvd.instruments import settings
        pairs = {i: {"pick": f"holder-pick-{i}", "place": f"holder-place-{i}"} for i in range(1, 11)}
        with mock.patch.object(settings, "MECA500_HOLDER_PROGRAMS", pairs):
            for i in pairs:
                self.assertEqual(transfer_plan("load", i)[1]["value"], f"holder-pick-{i}")
                self.assertEqual(transfer_plan("remove", i)[2]["value"], f"holder-place-{i}")
                self.assertEqual(program_for("pick_crucible", i), "example-pick-crucible")

    def test_execute_checks_programs_before_stage_and_preserves_order(self):
        events = []
        robot = mock.Mock()
        robot.verify_programs.side_effect = lambda _: events.append("verify")
        robot.run_program.side_effect = lambda name, _: events.append(name)
        def move(position):
            events.append(position)
            return {"ready": True, "position": position}
        execute_transfer(transfer_plan("demo", 1, 0), robot=robot, move_position=move,
                         cancel_event=threading.Event(), progress=lambda _: None)
        self.assertEqual(events, ["verify", "load", "example-pick-holder-1", "example-place-crucible",
                                  "growth", "load", "example-pick-crucible", "example-place-holder-1"])

    def test_failed_load_move_never_starts_robot(self):
        robot = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "did not confirm"):
            execute_transfer(transfer_plan("load", 1), robot=robot,
                             move_position=lambda _: {"ready": False},
                             cancel_event=threading.Event(), progress=lambda _: None)
        robot.run_program.assert_not_called()

    def test_program_listing_failure_reports_preflight_before_any_motion(self):
        robot = mock.Mock()
        robot.verify_programs.side_effect = TimeoutError("listing timed out")
        move = mock.Mock()
        progress = []
        with self.assertRaises(TimeoutError):
            execute_transfer(transfer_plan("load", 1), robot=robot,
                             move_position=move, cancel_event=threading.Event(),
                             progress=progress.append)
        self.assertEqual(progress[-1]["phase"], "Checking saved robot programs")
        self.assertNotIn("step", progress[-1])
        move.assert_not_called()
        robot.run_program.assert_not_called()

    def test_failure_and_cancellation_never_advance_to_next_program(self):
        for cancel in (False, True):
            event = threading.Event()
            robot = mock.Mock()
            def first_program(*_):
                if cancel:
                    event.set()
                else:
                    raise TimeoutError("motion timeout")
            robot.run_program.side_effect = first_program
            with self.assertRaises((RuntimeError, TimeoutError)):
                execute_transfer(transfer_plan("load", 1), robot=robot,
                    move_position=lambda p: {"ready": True, "position": p},
                    cancel_event=event, progress=lambda _: None)
            self.assertEqual(robot.run_program.call_count, 1)


class MecaAdapterTests(unittest.TestCase):
    def setUp(self):
        self.sdk = mock.Mock()
        self.sdk.IsConnected.return_value = True
        self.sdk.GetRobotInfo.return_value = SimpleNamespace(model="Meca500", version="10.2.1")
        self.sdk.GetStatusRobot.return_value = SimpleNamespace(
            activation_state=True, homing_state=True, pause_motion_status=False,
            error_status=False, error_code=0, end_of_block_status=True, simulation_mode=0, recovery_mode=False,
            brakes_engaged=False)
        self.sdk.GetSafetyStatus.return_value = SimpleNamespace(stop_mask=0, estop_state=0, pstop1_state=0, pstop2_state=0)
        self.robot = Meca500(robot_factory=lambda: self.sdk)
        self.robot.robot = self.sdk
        self.sdk.SendCustomCommand.return_value = SimpleNamespace(data="0")

    def test_construction_and_disconnected_status_do_not_create_connection(self):
        factory = mock.Mock()
        robot = Meca500(robot_factory=factory)
        self.assertFalse(robot.status()["connected"])
        factory.assert_not_called()

    def test_run_requires_start_ack_checkpoint_and_idle_in_order(self):
        events = []
        def acknowledge(**_):
            events.append("ack")
            return SimpleNamespace(id=2063, data="Offline program started")
        self.sdk.GetInterruptableEvent.return_value.wait.side_effect = acknowledge
        self.sdk.StartProgram.side_effect = lambda _: events.append("start")
        self.sdk.SetCheckpoint.return_value.wait.side_effect = lambda **_: events.append("checkpoint")
        self.sdk.WaitIdle.side_effect = lambda **_: events.append("idle")
        self.robot.run_program("example-pick-holder-1", threading.Event())
        self.assertEqual(events, ["start", "ack", "checkpoint", "idle"])
        self.sdk.StartProgram.assert_called_once_with('"example-pick-holder-1"')
        self.sdk.ActivateRobot.assert_not_called()
        self.sdk.Home.assert_not_called()
        self.sdk.ResumeMotion.assert_not_called()

    def test_missing_or_invalid_program_is_rejected(self):
        self.sdk.GetRobotInfo.return_value.version = "11.3.0"
        for files in ({}, {"program": {"status": {"valid": False}}}):
            self.sdk.ListFiles.return_value = files
            with self.assertRaises(RuntimeError):
                self.robot.verify_programs(["program"])
            self.sdk.StartProgram.assert_not_called()

    def test_sdk_timeouts_identify_status_or_listing_without_starting_program(self):
        from mecademicpy.robot_classes import TimeoutException
        self.sdk.GetRobotInfo.return_value.version = "11.3.0"
        self.sdk.ListFiles.side_effect = TimeoutException("Timeout waiting for interruptable event.")
        with self.assertRaisesRegex(TimeoutError, "Saved-program listing.*timed out.*11.3.0"):
            self.robot.verify_programs(["program"])
        self.sdk.GetStatusRobot.side_effect = TimeoutException("Timeout waiting for interruptable event.")
        with self.assertRaisesRegex(TimeoutError, "GetStatusRobot"):
            self.robot.require_ready()
        self.sdk.StartProgram.assert_not_called()

    def test_firmware_10_2_uses_only_explicitly_confirmed_names_without_listing(self):
        from autocvd.instruments import settings
        self.sdk.ListFiles.side_effect = AssertionError("unsupported listing must not be sent")
        confirmed = frozenset({
            "example-pick-holder-1", "example-place-holder-1",
            "example-pick-crucible", "example-place-crucible",
        })
        with mock.patch.object(settings, "MECA500_PORTAL_CONFIRMED_PROGRAMS", confirmed):
            result = self.robot.verify_programs(settings.MECA500_PORTAL_CONFIRMED_PROGRAMS)
        self.assertEqual(result["method"], "operator_confirmed")
        self.assertFalse(result["robot_listing_verified"])
        self.assertEqual(len(result["programs"]), 4)
        self.assertEqual(self.robot.status()["program_verification_mode"], "operator_confirmed")
        with self.assertRaisesRegex(RuntimeError, "confirmed in MecaPortal"):
            self.robot.verify_programs(["uncommissioned-holder-pick-2"])
        self.sdk.ListFiles.assert_not_called()
        self.sdk.StartProgram.assert_not_called()

    def test_newer_listing_is_verified_and_timeout_never_falls_back(self):
        from mecademicpy.robot_classes import TimeoutException
        self.sdk.GetRobotInfo.return_value.version = "11.3.0"
        self.sdk.ListFiles.return_value = {"example-pick-holder-1": {"status": {"valid": True}}}
        result = self.robot.verify_programs(["example-pick-holder-1"])
        self.assertTrue(result["robot_listing_verified"])
        self.sdk.ListFiles.side_effect = TimeoutException("listing unavailable")
        with self.assertRaises(TimeoutError):
            self.robot.verify_programs(["example-pick-holder-1"])
        self.sdk.StartProgram.assert_not_called()

    def test_actual_sdk_emits_the_four_exact_mecaportal_commands_without_connection(self):
        import queue
        from mecademicpy.robot import Robot
        names = ["example-pick-holder-1", "example-place-crucible",
                 "example-pick-crucible", "example-place-holder-1"]
        with mock.patch("socket.socket") as sockets, mock.patch("serial.Serial") as serial:
            sdk = Robot()
            sdk._check_internal_states = mock.Mock()
            sdk._command_tx_queue = queue.Queue()
            self.sdk.StartProgram.side_effect = sdk.StartProgram
            self.sdk.GetInterruptableEvent.return_value.wait.return_value = SimpleNamespace(id=2063)
            for name in names:
                self.robot.run_program(name, threading.Event())
                self.assertEqual(sdk._command_tx_queue.get_nowait(), f'StartProgram("{name}")')
        sockets.assert_not_called()
        serial.assert_not_called()

    def test_program_not_found_response_never_queues_checkpoint(self):
        self.sdk.GetInterruptableEvent.return_value.wait.return_value = SimpleNamespace(
            id=3017, data="No offline program saved")
        with self.assertRaisesRegex(RuntimeError, "3017.*No offline program saved"):
            self.robot.run_program("example-pick-holder-1", threading.Event())
        self.sdk.SetCheckpoint.assert_not_called()
        self.sdk.WaitIdle.assert_not_called()

    def test_invalid_program_name_is_rejected_without_any_sdk_call(self):
        self.sdk.reset_mock()
        for name in ('bad"name', 'x);MoveJoints(0)', '', 'a'*64):
            with self.assertRaises(ValueError):
                self.robot.run_program(name, threading.Event())
        self.assertEqual(self.sdk.mock_calls, [])

    def test_readiness_rejects_error_paused_unhomed_simulation_and_stop(self):
        state = self.sdk.GetStatusRobot.return_value
        for field, value in (("error_status", True), ("pause_motion_status", True),
                             ("homing_state", False), ("simulation_mode", 1), ("recovery_mode", True)):
            with self.subTest(field=field), mock.patch.object(state, field, value):
                with self.assertRaises(RuntimeError):
                    self.robot.run_program("program", threading.Event())
        self.sdk.GetSafetyStatus.return_value.stop_mask = 1
        with self.assertRaises(RuntimeError):
            self.robot.require_ready()
        self.sdk.StartProgram.assert_not_called()

    def test_ack_timeout_does_not_queue_checkpoint(self):
        self.robot._wait_event = mock.Mock(side_effect=TimeoutError("no ack"))
        with self.assertRaises(TimeoutError):
            self.robot.run_program("program", threading.Event())
        self.sdk.SetCheckpoint.assert_not_called()

    def test_stop_sends_pause_clear_and_verifies_readback(self):
        self.robot.request_stop()
        self.sdk.PauseMotion.assert_called_once()
        self.sdk.ClearMotion.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "not been confirmed"):
            self.robot.verify_stopped()
        self.sdk.GetStatusRobot.return_value.pause_motion_status = True
        self.assertTrue(self.robot.verify_stopped()["idle"])

    def test_prepare_rejects_nonempty_queue_without_resuming(self):
        self.sdk.GetStatusRobot.return_value.end_of_block_status = False
        with self.assertRaisesRegex(RuntimeError, "not empty"):
            self.robot.prepare(threading.Event())
        self.sdk.ResumeMotion.assert_not_called()

    def test_prepare_can_activate_an_unhomed_robot_with_verified_empty_queue(self):
        state = self.sdk.GetStatusRobot.return_value
        state.activation_state = False
        state.homing_state = False
        state.end_of_block_status = False
        state.brakes_engaged = True
        def finish_home(**_):
            state.activation_state = True
            state.homing_state = True
            state.end_of_block_status = True
            state.brakes_engaged = False
        self.sdk.WaitHomed.side_effect = finish_home
        self.assertTrue(self.robot.prepare(threading.Event())["ready"])
        self.sdk.ActivateRobot.assert_called_once()
        self.sdk.Home.assert_called_once()

    def test_deactivated_stop_requires_brakes_and_verified_empty_queue(self):
        state = self.sdk.GetStatusRobot.return_value
        state.activation_state = False
        state.homing_state = False
        state.end_of_block_status = False
        state.brakes_engaged = True
        self.assertEqual(self.robot.verify_stopped()["stopped_by"], "deactivated_with_brakes")
        self.sdk.SendCustomCommand.return_value.data = "1"
        with self.assertRaises(RuntimeError):
            self.robot.verify_stopped()


class GuiRobotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        # Do not instantiate the production MainWindow: its constructor owns hardware.
        self.app = QtWidgets.QMainWindow()
        for name in ("_schedule_running_active", "_schedule_start_pending", "_is_recording", "_stage_move_running",
                     "_autofocus_running", "_lateral_drift_active", "_focus_maintenance_active"):
            setattr(self.app, name, False)
        self.app._position_move_status = {"position": None, "ready": False}
        self.app._schedule_positions = {}
        self.app._set_stage_move_running = mock.Mock(side_effect=lambda value, **_: setattr(self.app, "_stage_move_running", value))
        self.app.ui = SimpleNamespace(Table_program_run_button=QtWidgets.QPushButton(),
                                     Microscope_control_button=QtWidgets.QPushButton())
        self.robot = mock.Mock(address="192.0.2.20")
        self.robot.status.return_value = {"connected": False, "ready": False}
        self.app.robot_control = RobotControl(self.app, self.robot)
        self.control = self.app.robot_control
        verified = mock.patch(
            "autocvd.core.stage_positions.settings.Z2_CENTER_TRAVEL_VERIFIED", True
        )
        verified.start()
        self.addCleanup(verified.stop)

    def tearDown(self):
        if self.control.thread is not None:
            self.control.thread = None
        self.app.deleteLater()
        self.qt.processEvents()

    def test_preview_and_dock_are_hardware_free_and_slot_two_is_unavailable(self):
        dock = RobotDock(self.control, self.app)
        self.assertEqual(len(self.control.preview("demo", 1)["steps"]), 8)
        self.assertTrue(dock.buttons["load"].isEnabled())
        dock.position.setValue(2)
        self.assertFalse(dock.buttons["load"].isEnabled())
        self.robot.connect.assert_not_called()
        self.robot.run_program.assert_not_called()

    def test_gui_admission_reserves_stage_before_worker_starts_and_rejects_duplicate(self):
        with mock.patch.object(RobotTaskThread, "start"):
            result = self.control.start("demo", 1, 0)
            self.assertTrue(result["accepted"])
            self.assertTrue(self.app._stage_move_running)
            self.assertFalse(self.app.ui.Table_program_run_button.isEnabled())
            with self.assertRaisesRegex(RuntimeError, "already|active"):
                self.control.start("load", 1)
            with self.assertRaisesRegex(RuntimeError, "robot operation"):
                GuiControlAdapter(self.app).invoke("run_recipe_file", ["unread.json"], {})

    def test_active_pending_recording_or_focus_rejects_before_worker(self):
        for name in ("_schedule_running_active", "_schedule_start_pending", "_is_recording", "_stage_move_running", "_autofocus_running"):
            with self.subTest(name=name), mock.patch.object(self.app, name, True), mock.patch.object(RobotTaskThread, "start") as start:
                with self.assertRaises(RuntimeError):
                    self.control.start("load", 1)
                start.assert_not_called()

    def test_failure_stops_robot_and_never_starts_later_steps(self):
        self.robot.verify_programs.side_effect = RuntimeError("missing program")
        thread = RobotTaskThread(self.control, "load", transfer_plan("load", 1))
        with mock.patch("autocvd.gui.robot_control.move_to_position") as move:
            thread.run()
        self.assertEqual(thread.result["state"], "error")
        move.assert_not_called()
        self.robot.run_program.assert_not_called()
        self.robot.request_stop.assert_called_once()
        self.assertEqual(thread.result["failure_phase"], "Checking saved robot programs")

    def test_sample_location_note_is_separate_from_the_error(self):
        dock = RobotDock(self.control, self.app)
        self.control._state.update(state="error", operation="demo", error="listing timed out",
                                   failure_phase="Checking saved robot programs")
        dock.update_status(self.control.status())
        self.assertIn("Checking saved robot programs", dock.status_label.text())
        self.assertIn("before transfer motion", dock.status_label.text())
        self.assertNotIn("sample location", dock.status_label.text().lower())
        self.assertIn("sample location", dock.sample_note.text().lower())

    def test_bridge_robot_calls_use_gui_controller(self):
        self.control.start = mock.Mock(return_value={"accepted": True, "state": "queued"})
        adapter = GuiControlAdapter(self.app)
        self.assertTrue(adapter.invoke("load_sample", [1], {})["accepted"])
        self.control.start.assert_called_once_with("load", 1)
        self.assertFalse(adapter.invoke("preview_sample_transfer", ["demo", 1, 0], {})["hardware_changed"])

    def test_completed_worker_releases_reservation_and_restores_controls(self):
        with mock.patch.object(RobotTaskThread, "start"):
            self.control.start("load", 1)
        self.control.thread.result = {"state": "completed", "error": None, "robot": {"ready": True}}
        self.control._finished()
        self.assertFalse(self.control.busy)
        self.assertFalse(self.app._stage_move_running)
        self.assertTrue(self.app.ui.Table_program_run_button.isEnabled())

    def test_stop_is_effective_before_queued_transfer_worker_runs(self):
        with mock.patch.object(RobotTaskThread, "start"):
            self.control.start("load", 1)
        thread = self.control.thread
        self.assertTrue(self.control.stop()["accepted"])
        with mock.patch("autocvd.gui.robot_control.move_to_position") as move:
            thread.run()
        move.assert_not_called()
        self.robot.run_program.assert_not_called()
        self.assertEqual(thread.result["state"], "error")

    def test_unverified_stop_blocks_transfers_and_reconnect_does_not_clear_it(self):
        self.control._state.update(motion_uncertain=True, stage_stop_required=True)
        with self.assertRaisesRegex(RuntimeError, "not verified"):
            self.control.start("load", 1)
        thread = RobotTaskThread(self.control, "connect", [])
        thread.run()
        self.assertTrue(thread.result["motion_uncertain"])
        self.assertTrue(thread.result["stage_stop_required"])

    def test_failed_stop_keeps_shared_controls_interlocked_until_verified_recovery(self):
        with mock.patch.object(RobotTaskThread, "start"):
            self.control.start("load", 1)
        self.control.thread.result = {"state": "error", "error": "stop failed", "motion_uncertain": True,
                                      "stage_stop_required": True}
        self.control._finished()
        self.assertFalse(self.control.busy)
        self.assertTrue(self.control.motion_blocked)
        self.assertTrue(self.app._stage_move_running)
        self.assertFalse(self.app.ui.Table_program_run_button.isEnabled())
        with self.assertRaisesRegex(RuntimeError, "robot operation"):
            GuiControlAdapter(self.app).invoke("crucible_in", [], {})
        with mock.patch.object(RobotTaskThread, "start"):
            self.control.stop()
        self.control.thread.result = {"state": "completed", "error": None, "motion_uncertain": False,
                                      "stage_stop_required": False}
        self.control._finished()
        self.assertFalse(self.control.motion_blocked)
        self.assertFalse(self.app._stage_move_running)
        self.assertTrue(self.app.ui.Table_program_run_button.isEnabled())

    def test_standalone_stop_confirms_robot_and_stage_readbacks(self):
        self.control._state.update(motion_uncertain=True, stage_stop_required=True)
        thread = RobotTaskThread(self.control, "stop", [])
        with mock.patch("autocvd.gui.robot_control.stop_position_motion", return_value={"errors": []}), \
             mock.patch.object(priorII, "get_stage_motion_status", return_value=0), \
             mock.patch.object(priorII, "get_xy_position", return_value=(3000, 1000)), \
             mock.patch("autocvd.gui.robot_control.smart_motor.trajectory_in_progress", return_value=False):
            thread.run()
        self.assertEqual(thread.result["state"], "completed")
        self.assertFalse(thread.result["motion_uncertain"])

    def test_client_routes_robot_calls_through_bridge(self):
        client = GuiControlClient("unused", "AF_PIPE", b"test")
        client.call = mock.Mock(return_value={"accepted": True})
        client.load_sample(1)
        client.remove_sample(1)
        client.run_transfer_demo(1, 3)
        self.assertEqual(client.call.call_args_list, [mock.call("load_sample", 1), mock.call("remove_sample", 1), mock.call("run_transfer_demo", 1, 3)])

    def test_agent_mutations_require_confirmation(self):
        catalog = build_tool_definitions(GuiControlClient("unused", "AF_PIPE", b"test"))
        for name in ("connect_robot", "prepare_robot", "load_sample", "remove_sample", "run_transfer_demo", "run_robot_function", "stop_robot"):
            self.assertTrue(catalog[name].requires_confirmation, name)
        self.assertFalse(catalog["get_robot_status"].requires_confirmation)
        self.assertFalse(catalog["preview_sample_transfer"].requires_confirmation)

    def test_mcp_registration_never_opens_hardware_and_headless_fails_explicitly(self):
        class Catalog:
            def __init__(self):
                self.functions = {}
            def tool(self, **kwargs):
                def add(function):
                    self.functions[function.__name__] = function
                    return function
                return add
        catalog = Catalog()
        with mock.patch("socket.socket") as sockets, mock.patch("serial.Serial") as serial:
            register_tools(catalog, system=SimpleNamespace())
            self.assertIn("load_sample", catalog.functions)
            with self.assertRaisesRegex(RuntimeError, "GUI bridge"):
                catalog.functions["load_sample"](1)
        sockets.assert_not_called()
        serial.assert_not_called()


if __name__ == "__main__":
    unittest.main()
