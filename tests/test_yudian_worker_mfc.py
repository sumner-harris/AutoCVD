from __future__ import annotations

import unittest
from unittest import mock

from autocvd.gui.workers.yudian_worker import YudianWorker


class YudianWorkerMfcTests(unittest.TestCase):
    def setUp(self):
        self.worker = YudianWorker(
            "COM_TEST",
            alicat_address="127.0.0.1",
            mfc_ports={"mfc2": 10002},
        )

    def test_retries_when_command_response_does_not_change_setpoint(self):
        with (
            mock.patch("autocvd.gui.workers.yudian_worker.Alicat_comm.command", return_value="reply") as command,
            mock.patch(
                "autocvd.gui.workers.yudian_worker.Alicat_comm.read_flow_data",
                side_effect=[{"Setpoint": 0.0}, {"Setpoint": 90.0}],
            ),
            mock.patch("autocvd.gui.workers.yudian_worker.time.sleep"),
        ):
            self.worker._set_mfc_flow("mfc2", 90.0)

        self.assertEqual(
            command.call_args_list,
            [
                mock.call("as90.0", "127.0.0.1", 10002),
                mock.call("a", "127.0.0.1", 10002),
                mock.call("as90.0", "127.0.0.1", 10002),
                mock.call("a", "127.0.0.1", 10002),
            ],
        )

    def test_unverified_setpoint_raises_after_bounded_retries(self):
        with (
            mock.patch("autocvd.gui.workers.yudian_worker.Alicat_comm.command", return_value="reply") as command,
            mock.patch(
                "autocvd.gui.workers.yudian_worker.Alicat_comm.read_flow_data",
                return_value={"Setpoint": 0.0},
            ),
            mock.patch("autocvd.gui.workers.yudian_worker.time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to verify mfc2"):
                self.worker._set_mfc_flow("mfc2", 90.0)

        self.assertEqual(command.call_count, 10)

    def test_safe_state_attempts_every_mfc_even_if_one_fails(self):
        self.worker.mfc_ports = {"mfc1": 10001, "mfc2": 10002, "mfc3": 10003}
        with mock.patch.object(
            self.worker,
            "_set_mfc_flow",
            side_effect=[RuntimeError("no response"), None, None],
        ) as set_mfc_flow:
            with self.assertRaisesRegex(RuntimeError, "mfc1: no response"):
                self.worker._set_all_mfcs(0.0)

        self.assertEqual(
            set_mfc_flow.call_args_list,
            [
                mock.call("mfc1", 0.0),
                mock.call("mfc2", 0.0),
                mock.call("mfc3", 0.0),
            ],
        )

    def test_schedule_failure_requests_both_zones_and_mfcs_to_safe_state(self):
        self.worker.request_run_schedule({"SP1": 30.0, "t1": 1.0, "mfc2_1": 90.0})
        serial = mock.Mock()

        def fail_schedule(*_args, **_kwargs):
            self.worker._running = False
            raise RuntimeError("Ar setpoint was not verified")

        with (
            mock.patch.object(self.worker, "_open_serial_with_retry", return_value=serial),
            mock.patch.object(self.worker, "_set_all_mfcs") as set_all_mfcs,
            mock.patch(
                "autocvd.gui.workers.yudian_worker.yudian_comm.run_schedule_manual_sv_ramp_and_mfcs",
                side_effect=fail_schedule,
            ),
            mock.patch(
                "autocvd.gui.workers.yudian_worker.yudian_comm.set_sv_and_ramp"
            ) as set_sv_and_ramp,
        ):
            self.worker.run()

        set_sv_and_ramp.assert_has_calls(
            [mock.call(serial, 1, 20.0, 50.0), mock.call(serial, 2, 20.0, 50.0)]
        )
        set_all_mfcs.assert_called_once_with(0.0)


if __name__ == "__main__":
    unittest.main()
