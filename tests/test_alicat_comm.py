from __future__ import annotations

import socket
import unittest
from unittest import mock

from autocvd.gui.app import GeneralReader
from autocvd.instruments import alicat_comm


class AlicatCommandTests(unittest.TestCase):
    def test_command_uses_bounded_socket_and_closes_it(self):
        connection = mock.MagicMock()
        connection.__enter__.return_value = connection
        connection.recv.return_value = b"A 14.7 25.0 1.0 1.0 1.0 H2\r"

        with mock.patch.object(socket, "create_connection", return_value=connection) as create:
            response = alicat_comm.command("a", "192.0.2.10", 10001, timeout_s=0.5)

        self.assertEqual(response, "A 14.7 25.0 1.0 1.0 1.0 H2\r")
        create.assert_called_once_with(("192.0.2.10", 10001), timeout=0.5)
        connection.settimeout.assert_called_once_with(0.5)
        connection.sendall.assert_called_once_with(b"a \r")
        connection.__exit__.assert_called_once()

    def test_timeout_is_reported_and_socket_is_closed(self):
        connection = mock.MagicMock()
        connection.__enter__.return_value = connection
        connection.recv.side_effect = socket.timeout("test timeout")

        with mock.patch.object(socket, "create_connection", return_value=connection):
            with self.assertRaisesRegex(TimeoutError, "192.0.2.10:10002"):
                alicat_comm.command("a", "192.0.2.10", 10002, timeout_s=0.25)

        connection.__exit__.assert_called_once()

    def test_empty_response_is_an_error(self):
        connection = mock.MagicMock()
        connection.__enter__.return_value = connection
        connection.recv.return_value = b""

        with mock.patch.object(socket, "create_connection", return_value=connection):
            with self.assertRaisesRegex(ConnectionError, "without a response"):
                alicat_comm.command("a", "192.0.2.10", 10003)


class GeneralReaderTests(unittest.TestCase):
    def test_one_failed_port_does_not_block_other_readings(self):
        reader = GeneralReader("192.0.2.10", [10001, 10002, 10003])
        responses = {
            10001: "A 14.7 25.0 1.0 1.0 1.0 H2\r",
            10003: "C 14.7 25.0 0.0 0.0 0.0 O2\r",
        }

        def command(_message, _address, port):
            if port == 10002:
                raise TimeoutError("expected timeout")
            return responses[port]

        with mock.patch.object(alicat_comm, "command", side_effect=command):
            results = reader._poll_once()

        self.assertEqual(results["alicat"][10001]["Gas"], "H2")
        self.assertEqual(results["alicat"][10003]["Gas"], "O2")
        self.assertEqual(results["alicat"][10002]["error"], "expected timeout")
        self.assertNotIn("Standard (Mass) Flow", results["alicat"][10002])


if __name__ == "__main__":
    unittest.main()
