import socket
import time

from autocvd.instruments.settings import OLYMPUS_ADDRESS, OLYMPUS_PORT

DEFAULT_TIMEOUT_S = 1.0
DEFAULT_OBJECTIVE_COMMAND_TIMEOUT_S = 5.0
DEFAULT_OBJECTIVE_TIMEOUT_S = 10.0
DEFAULT_Z_TIMEOUT_S = 15.0
DEFAULT_POLL_INTERVAL_S = 0.2
DEFAULT_Z_TOLERANCE = 5
DEFAULT_OBJECTIVE_SETTLE_S = 0.5
MOVE_START = 1
MOVE_SPEED = 300000
MOVE_END = 49
SAFE_OBJECTIVE_CHANGE_Z = 10000
OBJECTIVE_PIXEL_SCALE_BY_RESOLUTION = {
    1: {},
    2: {
        (2592, 1944): 22.648,
        (1296, 972): 11.3329,
        (648, 486): 5.6246,
    },
    3: {},
    4: {
        (2592, 1944): 1.8308,
        (1296, 972): 0.8975,
        (648, 486): 0.475,
    },
    5: {},
    6: {
        (2592, 1944): 9.1631,
        (1296, 972): 4.564,
        (648, 486): 2.3014,
    },
}


def normalize_camera_resolution(resolution):
    if resolution is None:
        return None

    if isinstance(resolution, (tuple, list)) and len(resolution) >= 2:
        try:
            return int(resolution[0]), int(resolution[1])
        except (TypeError, ValueError):
            return None

    text = str(resolution).strip().lower().replace("×", "x").replace(" ", "")
    parts = text.split("x")
    if len(parts) != 2:
        return None

    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def get_objective_pixel_scale(objective, resolution):
    try:
        objective = int(objective)
    except (TypeError, ValueError):
        return None

    normalized_resolution = normalize_camera_resolution(resolution)
    if normalized_resolution is None:
        return None

    return OBJECTIVE_PIXEL_SCALE_BY_RESOLUTION.get(objective, {}).get(normalized_resolution)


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
        if b"\r\n" in chunk:
            break

    response = b"".join(chunks).decode("ascii", errors="replace").strip()
    if not response:
        raise TimeoutError("No response from Olympus microscope.")

    parts = response.split(maxsplit=1)
    if len(parts) > 1 and parts[1].startswith("!"):
        raise RuntimeError(response)

    return response


def command(msg, address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Send a raw Olympus IX-81 command and return the single-line response.
    Commands must already include their trailing CRLF.
    """
    if not isinstance(msg, str):
        raise TypeError("Microscope command must be a string.")
    if not msg.endswith("\r\n"):
        raise ValueError("Microscope commands must end with CRLF.")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(float(timeout_s))
        sock.connect((address, int(port)))
        sock.sendall(msg.encode("ascii"))
        return _recv_response(sock)


def _command_allowing_no_response(msg, address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    """
    Send a state-changing command that may execute even if the chassis does not
    return an immediate acknowledgment line.
    """
    try:
        return command(msg, address=address, port=port, timeout_s=timeout_s)
    except TimeoutError:
        return ""


def _parse_prefixed_int(response, prefix):
    parts = response.strip().split()
    if len(parts) < 2 or parts[0] != prefix:
        raise ValueError(f"Unexpected microscope response: {response!r}")
    return int(parts[1])


def login_group_1(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return command("1LOG IN\r\n", address=address, port=port, timeout_s=timeout_s)


def login_group_2(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return command("2LOG IN\r\n", address=address, port=port, timeout_s=timeout_s)


def logout_group_1(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return command("1LOG OUT\r\n", address=address, port=port, timeout_s=timeout_s)


def logout_group_2(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return command("2LOG OUT\r\n", address=address, port=port, timeout_s=timeout_s)


def login(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return (
        login_group_1(address=address, port=port, timeout_s=timeout_s),
        login_group_2(address=address, port=port, timeout_s=timeout_s),
    )


def logout(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return (
        logout_group_1(address=address, port=port, timeout_s=timeout_s),
        logout_group_2(address=address, port=port, timeout_s=timeout_s),
    )


def get_current_objective(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    response = command("1OB?\r\n", address=address, port=port, timeout_s=timeout_s)
    return _parse_prefixed_int(response, "1OB")


def set_objective(
    position,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    timeout_s=DEFAULT_OBJECTIVE_COMMAND_TIMEOUT_S,
):
    position = int(position)
    if position < 1 or position > 6:
        raise ValueError("Objective position must be an integer from 1 to 6.")
    return command(
        f"1OB {position}\r\n",
        address=address,
        port=port,
        timeout_s=timeout_s,
    )


def get_z_position(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    response = command("2POS?\r\n", address=address, port=port, timeout_s=timeout_s)
    return _parse_prefixed_int(response, "2POS")


def wait_for_objective(
    target_objective,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    command_timeout_s=DEFAULT_TIMEOUT_S,
    timeout_s=DEFAULT_OBJECTIVE_TIMEOUT_S,
    poll_interval_s=DEFAULT_POLL_INTERVAL_S,
):
    deadline = time.monotonic() + float(timeout_s)
    last_objective = None
    last_error = None

    while time.monotonic() < deadline:
        try:
            last_objective = get_current_objective(
                address=address,
                port=port,
                timeout_s=command_timeout_s,
            )
            last_error = None
            if int(last_objective) == int(target_objective):
                return int(last_objective)
        except Exception as e:
            last_error = e
        time.sleep(float(poll_interval_s))

    if last_error is not None:
        raise TimeoutError(
            f"Timed out waiting for objective {target_objective}. "
            f"Last read: {last_objective}; last error: {last_error}"
        ) from last_error

    raise TimeoutError(
        f"Timed out waiting for objective {target_objective}. Last read: {last_objective}"
    )


def wait_for_z_position(
    target_position,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    command_timeout_s=DEFAULT_TIMEOUT_S,
    timeout_s=DEFAULT_Z_TIMEOUT_S,
    poll_interval_s=DEFAULT_POLL_INTERVAL_S,
    tolerance=DEFAULT_Z_TOLERANCE,
):
    deadline = time.monotonic() + float(timeout_s)
    last_position = None
    last_error = None

    while time.monotonic() < deadline:
        try:
            last_position = get_z_position(
                address=address,
                port=port,
                timeout_s=command_timeout_s,
            )
            last_error = None
            if abs(int(last_position) - int(target_position)) <= int(tolerance):
                return int(last_position)
        except Exception as e:
            last_error = e
        time.sleep(float(poll_interval_s))

    if last_error is not None:
        raise TimeoutError(
            f"Timed out waiting for Z={target_position}. "
            f"Last read: {last_position}; last error: {last_error}"
        ) from last_error

    raise TimeoutError(
        f"Timed out waiting for Z={target_position}. Last read: {last_position}"
    )


def move_z_absolute(
    position,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    timeout_s=DEFAULT_TIMEOUT_S,
    start=MOVE_START,
    speed=MOVE_SPEED,
    end=MOVE_END,
):
    position = int(position)
    if position < 0:
        raise ValueError("Absolute Z position must be non-negative.")
    return _command_allowing_no_response(
        f"2MOV d,{position},{int(start)},{int(speed)},{int(end)}\r\n",
        address=address,
        port=port,
        timeout_s=timeout_s,
    )


def move_z_near(
    distance,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    timeout_s=DEFAULT_TIMEOUT_S,
    start=MOVE_START,
    speed=MOVE_SPEED,
    end=MOVE_END,
):
    distance = int(distance)
    if distance < 0:
        raise ValueError("Relative Z distance must be non-negative.")
    return _command_allowing_no_response(
        f"2MOV N,{distance},{int(start)},{int(speed)},{int(end)}\r\n",
        address=address,
        port=port,
        timeout_s=timeout_s,
    )


def move_z_far(
    distance,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    timeout_s=DEFAULT_TIMEOUT_S,
    start=MOVE_START,
    speed=MOVE_SPEED,
    end=MOVE_END,
):
    distance = int(distance)
    if distance < 0:
        raise ValueError("Relative Z distance must be non-negative.")
    return _command_allowing_no_response(
        f"2MOV F,{distance},{int(start)},{int(speed)},{int(end)}\r\n",
        address=address,
        port=port,
        timeout_s=timeout_s,
    )


def stop_motion(address=OLYMPUS_ADDRESS, port=OLYMPUS_PORT, timeout_s=DEFAULT_TIMEOUT_S):
    return command("2STOP\r\n", address=address, port=port, timeout_s=timeout_s)


def change_objective_with_safe_z(
    position,
    address=OLYMPUS_ADDRESS,
    port=OLYMPUS_PORT,
    command_timeout_s=DEFAULT_TIMEOUT_S,
    objective_command_timeout_s=DEFAULT_OBJECTIVE_COMMAND_TIMEOUT_S,
    safe_z=SAFE_OBJECTIVE_CHANGE_Z,
    return_z=None,
    settle_s=DEFAULT_OBJECTIVE_SETTLE_S,
    objective_timeout_s=DEFAULT_OBJECTIVE_TIMEOUT_S,
    z_timeout_s=DEFAULT_Z_TIMEOUT_S,
    poll_interval_s=DEFAULT_POLL_INTERVAL_S,
    tolerance=DEFAULT_Z_TOLERANCE,
):
    position = int(position)
    safe_z = int(safe_z)
    original_z = get_z_position(address=address, port=port, timeout_s=command_timeout_s)
    target_return_z = int(original_z if return_z is None else return_z)

    move_z_absolute(
        safe_z,
        address=address,
        port=port,
        timeout_s=command_timeout_s,
    )
    wait_for_z_position(
        safe_z,
        address=address,
        port=port,
        command_timeout_s=command_timeout_s,
        timeout_s=z_timeout_s,
        poll_interval_s=poll_interval_s,
        tolerance=tolerance,
    )

    try:
        set_objective(
            position,
            address=address,
            port=port,
            timeout_s=objective_command_timeout_s,
        )
    except TimeoutError:
        # The IX-81 can execute 1OB and delay the '+' response until the
        # nosepiece finishes moving. If that acknowledgment arrives late or is
        # dropped, verify success by polling the reported objective instead of
        # failing immediately.
        pass

    time.sleep(float(settle_s))
    wait_for_objective(
        position,
        address=address,
        port=port,
        command_timeout_s=command_timeout_s,
        timeout_s=objective_timeout_s,
        poll_interval_s=poll_interval_s,
    )

    move_z_absolute(
        target_return_z,
        address=address,
        port=port,
        timeout_s=command_timeout_s,
    )
    wait_for_z_position(
        target_return_z,
        address=address,
        port=port,
        command_timeout_s=command_timeout_s,
        timeout_s=z_timeout_s,
        poll_interval_s=poll_interval_s,
        tolerance=tolerance,
    )

    return {
        "objective": position,
        "safe_z": safe_z,
        "original_z": int(original_z),
        "return_z": int(target_return_z),
    }
