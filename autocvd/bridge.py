"""Authenticated local IPC for controlling a running AutoCVD GUI.

The GUI is the only owner of COM3.  External clients use this bridge instead
of constructing ``AutoCVDSystem`` and opening a second serial connection.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import base64
import json
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
import secrets
import tempfile
import threading
from typing import Any, Callable


BRIDGE_PROTOCOL_VERSION = 1
DEFAULT_CALL_TIMEOUT_S = 30.0


def bridge_metadata_path() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "AutoCVD"
    return root / "gui_bridge.json"


def _default_address() -> tuple[str, str]:
    if os.name == "nt":
        return rf"\\.\pipe\autocvd-gui-{os.getpid()}-{secrets.token_hex(6)}", "AF_PIPE"
    socket_path = Path(tempfile.gettempdir()) / f"autocvd-gui-{os.getpid()}-{secrets.token_hex(6)}.sock"
    return str(socket_path), "AF_UNIX"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class GuiBridgeServer:
    """Serve one request at a time and dispatch it to the GUI thread."""

    def __init__(self, handler: Callable[[str, list[Any], dict[str, Any]], Any]):
        self.handler = handler
        self.address, self.family = _default_address()
        self.authkey = secrets.token_bytes(32)
        self.metadata_path = bridge_metadata_path()
        self._listener: Listener | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> Path:
        if self._thread is not None and self._thread.is_alive():
            return self.metadata_path

        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if self.metadata_path.exists():
            try:
                existing = GuiControlClient.discover(verify=True)
            except RuntimeError:
                existing = None
            if existing is not None:
                raise RuntimeError(
                    "Another running AutoCVD GUI already owns the agent-control bridge."
                )
        self._listener = Listener(self.address, family=self.family, authkey=self.authkey)
        payload = {
            "protocol_version": BRIDGE_PROTOCOL_VERSION,
            "address": self.address,
            "family": self.family,
            "authkey_b64": base64.b64encode(self.authkey).decode("ascii"),
            "pid": os.getpid(),
        }
        temporary = self.metadata_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.metadata_path)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._serve, name="AutoCVDGuiBridge", daemon=True)
        self._thread.start()
        return self.metadata_path

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            try:
                connection = Client(self.address, family=self.family, authkey=self.authkey)
                connection.send({"method": "__shutdown__", "args": [], "kwargs": {}})
                if connection.poll(3.0):
                    connection.recv()
                connection.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._listener is not None:
            try:
                self._listener.close()
            except Exception:
                pass
            self._listener = None
        try:
            current = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if current.get("pid") == os.getpid() and current.get("address") == self.address:
                self.metadata_path.unlink(missing_ok=True)
        except Exception:
            pass
        if self.family == "AF_UNIX":
            try:
                Path(self.address).unlink(missing_ok=True)
            except Exception:
                pass

    def _serve(self) -> None:
        assert self._listener is not None
        # Always accept the authenticated shutdown sentinel. Exiting on the
        # event between requests can leave stop() blocked in Client's auth
        # handshake with a listener that no longer has an accepting thread.
        while True:
            try:
                connection = self._listener.accept()
            except (OSError, EOFError):
                break
            try:
                request = connection.recv()
                method = str(request.get("method", ""))
                if method == "__shutdown__":
                    try:
                        connection.send({"ok": True, "result": None})
                    except (OSError, EOFError):
                        pass
                    break
                args = list(request.get("args") or [])
                kwargs = dict(request.get("kwargs") or {})
                result = self.handler(method, args, kwargs)
                connection.send({"ok": True, "result": _jsonable(result)})
            except BaseException as exc:
                try:
                    connection.send(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        }
                    )
                except Exception:
                    pass
            finally:
                try:
                    connection.close()
                except Exception:
                    pass


class GuiControlClient:
    """AutoCVDSystem-compatible client for a running GUI bridge."""

    def __init__(self, address: str, family: str, authkey: bytes):
        self.address = address
        self.family = family
        self.authkey = authkey

    @classmethod
    def discover(cls, *, verify: bool = True) -> "GuiControlClient":
        metadata_path = bridge_metadata_path()
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RuntimeError(
                "No running AutoCVD GUI bridge was found. Start autocvd-gui, "
                "or use the explicit --headless option with the GUI closed."
            ) from exc
        if payload.get("protocol_version") != BRIDGE_PROTOCOL_VERSION:
            raise RuntimeError("The running AutoCVD GUI uses an incompatible bridge protocol.")
        client = cls(
            str(payload["address"]),
            str(payload["family"]),
            base64.b64decode(payload["authkey_b64"]),
        )
        if verify:
            client.call("ping")
        return client

    def call(self, method: str, *args, **kwargs):
        try:
            connection = Client(self.address, family=self.family, authkey=self.authkey)
        except Exception as exc:
            raise RuntimeError(
                "The AutoCVD GUI bridge is unavailable. Keep the GUI open, or "
                "restart it to refresh the bridge endpoint."
            ) from exc
        try:
            connection.send({"method": method, "args": list(args), "kwargs": kwargs})
            response = connection.recv()
        finally:
            connection.close()
        if not response.get("ok"):
            error_type = response.get("error_type", "RuntimeError")
            raise RuntimeError(f"GUI {error_type}: {response.get('error', 'unknown error')}")
        return response.get("result")

    def ping(self):
        return self.call("ping")

    def read_system_state(self):
        return self.call("read_system_state")

    def read_temperatures(self):
        return self.call("read_temperatures")

    def read_zone_status(self, addr: int):
        return self.call("read_zone_status", addr)

    def read_mfc(self, mfc_key: str):
        return self.call("read_mfc", mfc_key)

    def run_recipe_file(self, recipe_path, **kwargs):
        return self.call("run_recipe_file", str(recipe_path), **kwargs)

    def run_schedule(self, schedule, **kwargs):
        return self.call("run_schedule", schedule, **kwargs)

    def set_zone_target(self, zone: int, sv: float, ramp: float):
        return self.call("set_zone_target", zone, sv, ramp)

    def set_flows(self, *, ar=None, h2=None, o2=None):
        return self.call("set_flows", ar=ar, h2=h2, o2=o2)

    def get_run_status(self):
        return self.call("get_run_status")

    def abort_schedule(self):
        return self.call("abort_schedule")

    def get_stage_xy(self):
        result = self.call("get_stage_xy")
        return int(result[0]), int(result[1])

    def move_stage_xy(self, x: int, y: int):
        result = self.call("move_stage_xy", x, y)
        return int(result[0]), int(result[1])

    def move_stage_to_center(self, zone: str):
        result = self.call("move_stage_to_center", zone)
        return int(result[0]), int(result[1])

    def load_position(self):
        return self.call("load_position")

    def growth_position(self):
        return self.call("growth_position")

    def stage_out(self):
        return self.call("stage_out")

    def get_position_move_status(self):
        return self.call("get_position_move_status")

    def get_objective(self):
        return self.call("get_objective")

    def set_objective(self, objective: int):
        return self.call("set_objective", objective)

    def get_microscope_z(self):
        return self.call("get_microscope_z")

    def move_microscope_z(self, position: int):
        return self.call("move_microscope_z", position)

    def autofocus(self, z_step_size: int):
        return self.call("autofocus", z_step_size)

    def crucible_in(self):
        return self.call("crucible_in")

    def crucible_out(self):
        return self.call("crucible_out")

    def crucible_off(self):
        return self.call("crucible_off")

    def get_robot_status(self):
        return self.call("get_robot_status")

    def preview_sample_transfer(self, operation, sample_position=1, wait_seconds=5.0):
        return self.call("preview_sample_transfer", operation, sample_position, wait_seconds)

    def connect_robot(self):
        return self.call("connect_robot")

    def prepare_robot(self):
        return self.call("prepare_robot")

    def load_sample(self, sample_position):
        return self.call("load_sample", sample_position)

    def remove_sample(self, sample_position):
        return self.call("remove_sample", sample_position)

    def run_transfer_demo(self, sample_position, wait_seconds=5.0):
        return self.call("run_transfer_demo", sample_position, wait_seconds)

    def run_robot_function(self, function, sample_position=1):
        return self.call("run_robot_function", function, sample_position)

    def stop_robot(self):
        return self.call("stop_robot")


class DiscoveringGuiControlClient(GuiControlClient):
    """Resolve the current GUI endpoint for every call.

    This keeps long-lived CLI/MCP processes usable after the GUI is restarted,
    and lets those processes start before the GUI without opening hardware.
    """

    def __init__(self):
        pass

    def call(self, method: str, *args, **kwargs):
        client = GuiControlClient.discover(verify=False)
        return client.call(method, *args, **kwargs)


class InProcessGuiControlClient(GuiControlClient):
    """Use the same method surface without serializing through IPC."""

    def __init__(self, dispatcher):
        self.dispatcher = dispatcher

    def call(self, method: str, *args, **kwargs):
        return self.dispatcher.call(method, list(args), kwargs)
