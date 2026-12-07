from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest import mock

from autocvd.bridge import DiscoveringGuiControlClient, GuiBridgeServer, GuiControlClient
from autocvd.gui.control_bridge import GuiControlAdapter
from autocvd.instruments.settings import ALICAT_PORTS


class GuiBridgeServerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        def handler(method, args, kwargs):
            if method == "ping":
                return {"status": "ok", "mode": "test"}
            if method == "echo":
                return {"args": args, "kwargs": kwargs}
            if method == "fail":
                raise ValueError("expected failure")
            raise ValueError(f"unsupported: {method}")

        self.server = GuiBridgeServer(handler)
        self.server.metadata_path = Path(self.temp_dir.name) / "gui_bridge.json"
        self.server.start()
        self.client = GuiControlClient(
            self.server.address,
            self.server.family,
            self.server.authkey,
        )

    def tearDown(self):
        self.server.stop()
        self.temp_dir.cleanup()

    def test_round_trip(self):
        self.assertEqual(
            self.client.ping(),
            {"status": "ok", "mode": "test"},
        )
        self.assertEqual(
            self.client.call("echo", 1, name="sample"),
            {"args": [1], "kwargs": {"name": "sample"}},
        )

    def test_remote_error_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "expected failure"):
            self.client.call("fail")

    def test_shutdown_event_does_not_abandon_the_authenticated_wakeup(self):
        self.server._stop_event.set()
        self.assertEqual(self.client.ping()["status"], "ok")
        self.server.stop()
        self.assertFalse(self.server._thread.is_alive())
        self.assertFalse(self.server.metadata_path.exists())

    def test_discovering_client_refreshes_the_endpoint_for_each_call(self):
        endpoint = mock.Mock()
        endpoint.call.return_value = {"status": "ok"}
        with mock.patch.object(GuiControlClient, "discover", return_value=endpoint) as discover:
            client = DiscoveringGuiControlClient()
            self.assertEqual(client.ping(), {"status": "ok"})
            self.assertEqual(client.ping(), {"status": "ok"})
        self.assertEqual(discover.call_count, 2)


class GuiControlAdapterTests(unittest.TestCase):
    def setUp(self):
        class FakeApp:
            _stage_move_running = False
            _latest_yudian_data = {
                "PV_1": 101.0,
                "SV_1": 110.0,
                "SPR_1": 5.0,
                "PV_2": 202.0,
                "SV_2": 210.0,
                "SPR_2": 6.0,
                "step1": 2,
                "srun1": 0,
                "step2": 2,
                "srun2": 0,
                "Z1_status": "RUN (STEP 2)",
                "Z2_status": "RUN (STEP 2)",
                "t_iso": "2026-09-25T12:00:00.000",
            }
            _latest_alicat_data = {
                "alicat": {
                    ALICAT_PORTS["mfc1"]: {"Gas": "H2", "Setpoint": 1.0},
                    ALICAT_PORTS["mfc2"]: {"Gas": "Ar", "Setpoint": 50.0},
                    ALICAT_PORTS["mfc3"]: {"Gas": "O2", "Setpoint": 0.0},
                }
            }

        self.adapter = GuiControlAdapter(FakeApp())

    def test_cached_controller_reads_do_not_open_a_serial_session(self):
        temperatures = self.adapter.invoke("read_temperatures", [], {})
        self.assertEqual(temperatures["z1"]["pv"], 101.0)
        self.assertEqual(temperatures["z2"]["srun"], 0)
        self.assertEqual(self.adapter.invoke("read_mfc", ["mfc2"], {})["Gas"], "Ar")

    def test_schedule_dictionary_maps_to_gui_table_order(self):
        rows = self.adapter._schedule_rows(
            {
                "SP1": 100,
                "Z2_1": 700,
                "t1": 3,
                "mfc1_1": 1,
                "mfc2_1": 50,
                "mfc3_1": 2,
                "video_1": 1,
            }
        )
        self.assertEqual(rows, [[100, 700, 3, 50, 2, 1, 1]])

    def test_active_run_is_rejected_before_mutating_gui_recipe_state(self):
        self.adapter.app._schedule_running_active = True
        self.adapter.app._schedule_start_pending = False
        self.adapter._configure_output = mock.Mock()
        self.adapter._load_recipe = mock.Mock()

        with self.assertRaisesRegex(RuntimeError, "already active"):
            self.adapter._call_run_recipe_file("recipe.h5", output_dir="ignored")

        self.adapter._configure_output.assert_not_called()
        self.adapter._load_recipe.assert_not_called()

    def test_position_tools_use_the_gui_owned_move(self):
        self.adapter.app.start_position_move = mock.Mock(
            side_effect=lambda position: {"position": position, "state": "moving", "ready": False}
        )
        self.adapter.app.start_stage_out = mock.Mock(
            return_value={"position": "stage_out", "state": "moving", "ready": False}
        )
        self.adapter.app._position_move_status = {"position": "load", "state": "ready", "ready": True}

        self.assertFalse(self.adapter._call_load_position()["ready"])
        self.assertFalse(self.adapter._call_growth_position()["ready"])
        self.assertFalse(self.adapter._call_stage_out()["ready"])
        self.assertTrue(self.adapter._call_get_position_move_status()["ready"])
        self.assertEqual(self.adapter.app.start_position_move.call_args_list,
                         [mock.call("load"), mock.call("growth")])

    def test_queued_recipe_rejects_duplicate_and_abort_reaches_gui_stop(self):
        self.adapter.app._schedule_running_active = False
        self.adapter.app._schedule_start_pending = True
        self.adapter._load_recipe = mock.Mock()
        self.adapter.app.on_table_program_stop_clicked = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "waiting to start"):
            self.adapter._call_run_recipe_file("unread.json")
        self.adapter._load_recipe.assert_not_called()
        self.assertTrue(self.adapter._call_abort_schedule()["accepted"])
        self.adapter.app.on_table_program_stop_clicked.assert_called_once()

    def test_direct_stage_move_is_rejected_while_position_move_runs(self):
        self.adapter.app._stage_move_running = True
        self.adapter.non_yudian.move_stage_xy = mock.Mock()

        with self.assertRaisesRegex(RuntimeError, "already in progress"):
            self.adapter._call_move_stage_xy(3000, 1000)

        self.adapter.non_yudian.move_stage_xy.assert_not_called()

    def test_crucible_off_uses_gui_stop_for_both_stages(self):
        self.adapter.app.on_crucible_off_clicked = mock.Mock(
            return_value={"accepted": True, "errors": []}
        )
        self.adapter.non_yudian.crucible_off = mock.Mock()

        self.assertTrue(self.adapter._call_crucible_off()["accepted"])
        self.adapter.app.on_crucible_off_clicked.assert_called_once()
        self.adapter.non_yudian.crucible_off.assert_not_called()


if __name__ == "__main__":
    unittest.main()
