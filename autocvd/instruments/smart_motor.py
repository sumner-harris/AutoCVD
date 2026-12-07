import socket
import time

from autocvd.instruments.settings import SMART_MOTOR_ADDRESS, SMART_MOTOR_PORT

def command(msg, address=SMART_MOTOR_ADDRESS, port=SMART_MOTOR_PORT, timeout_s=1.0):
    """
    Send a raw command to the smart motor controller.
    Returns any immediate response text if the controller sends one.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(float(timeout_s))
        sock.connect((address, int(port)))
        sock.sendall(msg.encode("utf-8"))

        try:
            ans = sock.recv(1024)
        except socket.timeout:
            return ""

    return ans.decode("utf-8", errors="replace")


def crucible_in(address=SMART_MOTOR_ADDRESS, port=SMART_MOTOR_PORT):
    return command("GOSUB20\r", address=address, port=port)


def crucible_out(address=SMART_MOTOR_ADDRESS, port=SMART_MOTOR_PORT):
    return command("GOSUB10\r", address=address, port=port)


def crucible_off(address=SMART_MOTOR_ADDRESS, port=SMART_MOTOR_PORT):
    return command("OFF\r", address=address, port=port)


def trajectory_in_progress(address=SMART_MOTOR_ADDRESS, port=SMART_MOTOR_PORT):
    """Read SmartMotor's trajectory bit, tolerating stray controller text."""
    last_response = ""
    for attempt in range(3):
        response = command("RBt\r", address=address, port=port)
        last_response = response.strip()
        lines = [line.strip() for line in response.replace("\n", "\r").split("\r")]
        status_lines = [line for line in lines if line in {"0", "1"}]
        if status_lines:
            return status_lines[-1] == "1"
        if attempt < 2:
            time.sleep(0.2)
    raise ValueError(f"Unexpected SmartMotor RBt response after 3 attempts: {last_response!r}")


def wait_for_trajectory_complete(*, cancel_event=None, timeout_s=120.0, poll_interval_s=0.1):
    """Require an observed active trajectory before reporting its completion."""
    deadline = time.monotonic() + float(timeout_s)
    saw_motion = False
    while time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Crucible move cancelled.")
        active = trajectory_in_progress()
        saw_motion |= active
        if saw_motion and not active:
            return
        time.sleep(float(poll_interval_s))
    raise TimeoutError("SmartMotor trajectory did not complete after an observed move.")
