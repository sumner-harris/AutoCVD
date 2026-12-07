"""Software-only checks for coordinated stage positioning."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock


SOURCE = Path(__file__).resolve().parents[1] / "autocvd" / "core" / "stage_positions.py"
MCP_TOOLS_SOURCE = Path(__file__).resolve().parents[1] / "autocvd" / "mcp" / "tools.py"
MOTOR_SOURCE = Path(__file__).resolve().parents[1] / "autocvd" / "instruments" / "smart_motor.py"
PRIOR_SOURCE = Path(__file__).resolve().parents[1] / "autocvd" / "instruments" / "priorII.py"
BRIDGE_SOURCE = Path(__file__).resolve().parents[1] / "autocvd" / "bridge.py"


class StagePositionTests(unittest.TestCase):
    def setUp(self):
        self.prior = mock.Mock(DEFAULT_POSITION_TOLERANCE=10, DEFAULT_POLL_INTERVAL_S=0.0)
        self.motor = mock.Mock()
        instruments = types.ModuleType("autocvd.instruments")
        instruments.priorII = self.prior
        instruments.smart_motor = self.motor
        settings = types.ModuleType("autocvd.instruments.settings")
        settings.LOAD_xy_position = (3000, 1000)
        settings.Z2_xy_center = (2000, 1000)
        settings.PRIOR_X_MIN_OBSERVED = 500
        settings.Z2_CENTER_TRAVEL_VERIFIED = True
        modules = {
            "autocvd": types.ModuleType("autocvd"),
            "autocvd.instruments": instruments,
            "autocvd.instruments.settings": settings,
        }
        self.module_patch = mock.patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        spec = importlib.util.spec_from_file_location("stage_positions_under_test", SOURCE)
        self.positions = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.positions)
        self.prior.get_stage_motion_status.return_value = 0
        self.prior.get_stage_limit_status.return_value = 0
        self.motor.trajectory_in_progress.side_effect = [True, False]
        self.positions.POSITION_POLL_INTERVAL_S = 0

    def test_load_starts_both_motions_and_only_then_reports_ready(self):
        calls = []
        self.prior.move_xy_absolute.side_effect = lambda *args, **kwargs: calls.append("prior")
        self.motor.crucible_out.side_effect = lambda: calls.append("crucible_out")
        self.motor.trajectory_in_progress.side_effect = lambda: calls.append("poll_motor") or len(calls) == 3
        self.prior.get_xy_position.return_value = (3000, 1000)

        result = self.positions.move_to_position("load")

        self.assertTrue(result["ready"])
        self.assertEqual((result["x"], result["y"]), (3000, 1000))
        self.assertEqual(calls[:2], ["prior", "crucible_out"])
        self.assertEqual(self.motor.trajectory_in_progress.call_count, 2)
        self.assertGreaterEqual(self.prior.get_stage_motion_status.call_count, 2)

    def test_growth_uses_z2_and_crucible_in(self):
        self.prior.get_xy_position.return_value = (2000, 1000)

        result = self.positions.move_to_position("growth")

        self.assertTrue(result["ready"])
        self.prior.move_xy_absolute.assert_called_once_with(2000, 1000, timeout_s=5.0)
        self.motor.crucible_in.assert_called_once()
        self.motor.crucible_out.assert_not_called()

    def test_unverified_z2_center_rejects_growth_before_any_motion(self):
        self.positions.settings.Z2_CENTER_TRAVEL_VERIFIED = False

        with self.assertRaisesRegex(RuntimeError, "Z2 center motion is disabled"):
            self.positions.move_to_position("growth")

        self.prior.move_xy_absolute.assert_not_called()
        self.motor.crucible_in.assert_not_called()
        self.prior.interrupt_stage_motion.assert_not_called()
        self.motor.crucible_off.assert_not_called()

    def test_z2_center_at_reported_limit_is_rejected_even_if_verified(self):
        self.positions.POSITION_TARGETS["growth"] = (500, 1000)
        self.positions.Z2_xy_center = (500, 1000)

        with self.assertRaisesRegex(RuntimeError, "at or beyond the reported -X limit"):
            self.positions.move_to_position("growth")

        self.prior.move_xy_absolute.assert_not_called()
        self.motor.crucible_in.assert_not_called()

    def test_growth_does_not_insert_crucible_if_prior_hits_x_limit(self):
        self.prior.get_xy_position.side_effect = [(3000, 1000), (2500, 1000)]
        self.prior.get_stage_limit_status.side_effect = [0, 0x02]

        with self.assertRaisesRegex(RuntimeError, "hit a limit"):
            self.positions.move_to_position("growth")

        self.motor.crucible_in.assert_not_called()
        self.prior.interrupt_stage_motion.assert_called_once()
        self.motor.crucible_off.assert_called_once()

    def test_growth_rejects_target_past_an_already_active_x_limit(self):
        self.prior.get_xy_position.return_value = (2500, 1000)
        self.prior.get_stage_limit_status.return_value = 0x02

        with self.assertRaisesRegex(RuntimeError, "limit switch blocks"):
            self.positions.move_to_position("growth")

        self.prior.move_xy_absolute.assert_not_called()
        self.motor.crucible_in.assert_not_called()

    def test_missing_motor_motion_never_reports_ready_and_stops_both(self):
        self.prior.get_xy_position.return_value = (3000, 1000)
        self.motor.trajectory_in_progress.side_effect = None
        self.motor.trajectory_in_progress.return_value = False

        with self.assertRaises(TimeoutError):
            self.positions.move_to_position("load", timeout_s=0.001)

        self.prior.interrupt_stage_motion.assert_called_once()
        self.motor.crucible_off.assert_called_once()

    def test_cancel_before_start_sends_no_move_command(self):
        cancelled = threading.Event()
        cancelled.set()

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.positions.move_to_position("load", cancel_event=cancelled)

        self.prior.move_xy_absolute.assert_not_called()
        self.motor.crucible_out.assert_not_called()

    def test_off_sends_both_stop_commands_even_if_one_fails(self):
        self.prior.interrupt_stage_motion.side_effect = OSError("offline")
        cancelled = threading.Event()

        result = self.positions.stop_position_motion(cancel_event=cancelled)

        self.assertTrue(cancelled.is_set())
        self.assertFalse(result["accepted"])
        self.assertIn("Prior: offline", result["errors"])
        self.motor.crucible_off.assert_called_once()

    def test_mcp_registers_position_tools_without_opening_hardware(self):
        api = types.ModuleType("autocvd.core.api")
        api.AutoCVDSystem = type("AutoCVDSystem", (), {})
        hdf5 = types.ModuleType("autocvd.core.hdf5_export")
        hdf5.load_recipe_payload_from_h5 = mock.Mock()
        registered = {}

        class FakeMcp:
            def tool(self, *, description):
                def register(function):
                    registered[function.__name__] = function
                    return function
                return register

        system = mock.Mock()
        system.get_position_move_status.return_value = {"ready": False, "state": "moving"}
        with mock.patch.dict(sys.modules, {"autocvd.core.api": api, "autocvd.core.hdf5_export": hdf5}):
            spec = importlib.util.spec_from_file_location("mcp_tools_under_test", MCP_TOOLS_SOURCE)
            tools = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tools)
            tools.register_tools(FakeMcp(), system=system)

        self.assertTrue({"load_position", "growth_position", "stage_out", "get_position_move_status"} <= registered.keys())
        self.assertEqual(registered["get_position_move_status"](), {"ready": False, "state": "moving"})
        system.get_position_move_status.assert_called_once()
        system.load_position.assert_not_called()


class SmartMotorStatusTests(unittest.TestCase):
    def test_trajectory_status_discards_stray_text_but_requires_a_valid_reply(self):
        spec = importlib.util.spec_from_file_location("smart_motor_under_test", MOTOR_SOURCE)
        motor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(motor)
        with mock.patch.object(motor, "command", side_effect=["ne", "RBt\r1\r", "ne\r0\r", "ne", "noise", ""]), \
             mock.patch.object(motor.time, "sleep"):
            self.assertTrue(motor.trajectory_in_progress())
            self.assertFalse(motor.trajectory_in_progress())
            with self.assertRaisesRegex(ValueError, "after 3 attempts"):
                motor.trajectory_in_progress()


class PriorResponseTests(unittest.TestCase):
    def test_xy_parser_ignores_separate_ack_line(self):
        spec = importlib.util.spec_from_file_location("prior_under_test", PRIOR_SOURCE)
        prior = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prior)
        self.assertEqual(prior._parse_xy("3000,1000\rR"), (3000, 1000))
        self.assertEqual(prior._parse_xy("R\r3000,1000\r"), (3000, 1000))
        with self.assertRaises(ValueError):
            prior._parse_xy("3000,1000ne")

    def test_limit_status_parses_hex_without_confusing_acknowledgement(self):
        spec = importlib.util.spec_from_file_location("prior_under_test", PRIOR_SOURCE)
        prior = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prior)
        with mock.patch.object(prior, "command", return_value="R\r0A\r") as command:
            self.assertEqual(prior.get_stage_limit_status(), 0x0A)
        command.assert_called_once()
        with mock.patch.object(prior, "command", return_value="R\r"):
            with self.assertRaises(ValueError):
                prior.get_stage_limit_status()


class BridgeProtocolTests(unittest.TestCase):
    def test_fake_read_only_round_trip_and_endpoint_cleanup(self):
        spec = importlib.util.spec_from_file_location("gui_bridge_under_test", BRIDGE_SOURCE)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        calls = []

        def handler(method, args, kwargs):
            calls.append(method)
            return {"control_mode": "gui_bridge", "stage": {"x": 3000, "y": 1000}}

        with tempfile.TemporaryDirectory() as directory:
            server = bridge.GuiBridgeServer(handler)
            server.metadata_path = Path(directory) / "gui_bridge.json"
            try:
                server.start()
                client = bridge.GuiControlClient(server.address, server.family, server.authkey)
                self.assertEqual(client.read_system_state()["stage"]["x"], 3000)
                self.assertEqual(calls, ["read_system_state"])
            finally:
                server.stop()
            self.assertFalse(server.metadata_path.exists())


if __name__ == "__main__":
    unittest.main()
