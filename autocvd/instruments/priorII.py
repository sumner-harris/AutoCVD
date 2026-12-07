import socket
import time
import threading
import re

from autocvd.instruments.settings import PRIORII_ADDRESS, PRIORII_PORT

DEFAULT_TIMEOUT_S = 1.0
DEFAULT_MOVE_TIMEOUT_S = 120.0
DEFAULT_POLL_INTERVAL_S = 0.1
DEFAULT_POSITION_TOLERANCE = 10


def _recv_response(sock):
    chunks = []

    while True:
        try:
            chunk = sock.recv(1024)
        except socket.timeout:
            break

        if not chunk:
            break

        chunks.append(chunk)
        if b"\r" in chunk or b"\n" in chunk:
            break

    response = b"".join(chunks).decode("ascii", errors="replace").strip()
    if not response:
        raise TimeoutError("No response from Prior ProScan II controller.")

    if response.startswith("E,"):
        raise RuntimeError(f"Prior ProScan II error: {response}")

    return response


def command(msg, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Send a raw command to the Prior ProScan II controller and return the
    single-line response.

    Commands are terminated with carriage return.
    """
    if not isinstance(msg, str):
        raise TypeError("Prior ProScan II command must be a string.")

    msg = msg.rstrip("\r\n") + "\r"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(float(timeout_s))
        sock.connect((address, int(port)))
        sock.sendall(msg.encode("ascii"))
        return _recv_response(sock)


def _parse_single_int(response):
    for line in response.replace("\n", "\r").split("\r"):
        line = line.strip()
        if line.startswith("E,"):
            raise RuntimeError(f"Prior ProScan II error: {line}")
        if re.fullmatch(r"[+-]?\d+", line):
            return int(line)
    raise ValueError(f"Unexpected Prior ProScan II integer response: {response!r}")


def _parse_xy(response):
    for line in response.replace("\n", "\r").split("\r"):
        line = line.strip()
        if line.startswith("E,"):
            raise RuntimeError(f"Prior ProScan II error: {line}")
        if re.fullmatch(r"[+-]?\d+\s*,\s*[+-]?\d+", line):
            x, y = line.split(",", 1)
            return int(x), int(y)
    raise ValueError(f"Unexpected Prior ProScan II XY response: {response!r}")


def get_xy_position(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Query the current X,Y stage position using the PS command.
    """
    response = command("PS", address=address, port=port, timeout_s=timeout_s)
    return _parse_xy(response)


def get_x_position(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    response = command("PX", address=address, port=port, timeout_s=timeout_s)
    return _parse_single_int(response)


def get_y_position(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    response = command("PY", address=address, port=port, timeout_s=timeout_s)
    return _parse_single_int(response)


def move_xy_absolute(x, y, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Move the stage to the absolute X,Y position using the G command.
    """
    x = int(x)
    y = int(y)
    return command(f"G {x},{y}", address=address, port=port, timeout_s=timeout_s)


def move_xy_relative(dx, dy, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Move the stage by a relative X,Y amount using the GR command.
    """
    dx = int(dx)
    dy = int(dy)
    return command(f"GR {dx},{dy}", address=address, port=port, timeout_s=timeout_s)


def move_x_absolute(x, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    x = int(x)
    return command(f"GX {x}", address=address, port=port, timeout_s=timeout_s)


def move_y_absolute(y, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    y = int(y)
    return command(f"GY {y}", address=address, port=port, timeout_s=timeout_s)


def set_xy_position(x, y, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Convenience alias for absolute XY motion.
    """
    return move_xy_absolute(x, y, address=address, port=port, timeout_s=timeout_s)


def set_x_position(x, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return move_x_absolute(x, address=address, port=port, timeout_s=timeout_s)


def set_y_position(y, address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return move_y_absolute(y, address=address, port=port, timeout_s=timeout_s)


def set_stage_velocity(
    x_speed,
    y_speed,
    address=PRIORII_ADDRESS,
    port=PRIORII_PORT,
    timeout_s=DEFAULT_TIMEOUT_S,
    units="u",
):
    """
    Drive the stage as a virtual joystick using the VS command.
    Speeds are in microns/second by default. Use VS 0,0 to stop.
    """
    x_speed = int(round(float(x_speed)))
    y_speed = int(round(float(y_speed)))
    units = str(units).strip().lower()
    if units not in ("u", "p", ""):
        raise ValueError("units must be 'u' (microns/s) or 'p' (microsteps/s).")

    if units in ("", "u"):
        return command(f"VS {x_speed},{y_speed}", address=address, port=port, timeout_s=timeout_s)
    return command(f"VS {x_speed},{y_speed},{units}", address=address, port=port, timeout_s=timeout_s)


def stop_stage_motion(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Stop virtual-joystick stage motion.
    """
    return set_stage_velocity(0, 0, address=address, port=port, timeout_s=timeout_s)


def interrupt_stage_motion(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """Stop an absolute or relative move with the controller's controlled stop."""
    return command("I", address=address, port=port, timeout_s=timeout_s)


def set_standard_mode(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Put the controller into standard command mode.
    """
    return command("COMP 0", address=address, port=port, timeout_s=timeout_s)


def get_stage_motion_status(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Read the stage motion status word for the XY stage.
    Returns 0 when the stage is idle, nonzero while busy.
    """
    response = command("$,S", address=address, port=port, timeout_s=timeout_s)
    return _parse_single_int(response)


def get_stage_limit_status(address=PRIORII_ADDRESS, port=PRIORII_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """Read active limit switches; bit 1 is -X and bit 0 is +X."""
    response = command("LMT", address=address, port=port, timeout_s=timeout_s)
    for line in response.replace("\n", "\r").split("\r"):
        line = line.strip()
        if line.startswith("E,"):
            raise RuntimeError(f"Prior ProScan II error: {line}")
        if re.fullmatch(r"[0-9A-Fa-f]{2}", line):
            return int(line, 16)
    raise ValueError(f"Unexpected Prior ProScan II limit response: {response!r}")


def wait_for_stage_idle(
    address=PRIORII_ADDRESS,
    port=PRIORII_PORT,
    command_timeout_s=DEFAULT_TIMEOUT_S,
    timeout_s=5.0,
    poll_interval_s=DEFAULT_POLL_INTERVAL_S,
):
    """
    Wait until the XY stage reports an idle motion state.
    """
    deadline = time.monotonic() + float(timeout_s)
    last_status = None
    last_error = None

    while time.monotonic() < deadline:
        try:
            last_status = get_stage_motion_status(
                address=address,
                port=port,
                timeout_s=command_timeout_s,
            )
            last_error = None
            if int(last_status) == 0:
                return 0
        except Exception as e:
            last_error = e

        time.sleep(float(poll_interval_s))

    if last_error is not None:
        raise TimeoutError(
            f"Timed out waiting for stage idle. Last status: {last_status}; "
            f"last error: {last_error}"
        ) from last_error

    raise TimeoutError(f"Timed out waiting for stage idle. Last status: {last_status}")


def wait_for_xy_position(
    target_x,
    target_y,
    address=PRIORII_ADDRESS,
    port=PRIORII_PORT,
    command_timeout_s=DEFAULT_TIMEOUT_S,
    timeout_s=DEFAULT_MOVE_TIMEOUT_S,
    poll_interval_s=DEFAULT_POLL_INTERVAL_S,
    tolerance=DEFAULT_POSITION_TOLERANCE,
    cancel_event: threading.Event | None = None,
):
    """
    Poll the stage until it reaches the requested X,Y position within tolerance.
    """
    target_x = int(target_x)
    target_y = int(target_y)
    tolerance = int(tolerance)

    deadline = time.monotonic() + float(timeout_s)
    last_position = None
    last_error = None

    while time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Stage move cancelled.")
        try:
            last_position = get_xy_position(
                address=address,
                port=port,
                timeout_s=command_timeout_s,
            )
            last_error = None
            if (
                abs(int(last_position[0]) - target_x) <= tolerance
                and abs(int(last_position[1]) - target_y) <= tolerance
            ):
                return int(last_position[0]), int(last_position[1])
        except Exception as e:
            last_error = e

        time.sleep(float(poll_interval_s))

    if last_error is not None:
        raise TimeoutError(
            f"Timed out waiting for X,Y=({target_x}, {target_y}). "
            f"Last read: {last_position}; last error: {last_error}"
        ) from last_error

    raise TimeoutError(
        f"Timed out waiting for X,Y=({target_x}, {target_y}). Last read: {last_position}"
    )
