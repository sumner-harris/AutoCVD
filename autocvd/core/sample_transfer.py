"""Hardware-free planning for GUI-owned Meca500 sample transfers."""

from __future__ import annotations

import math
import re

from autocvd.instruments import settings


ROBOT_FUNCTIONS = ("pick_holder", "place_crucible", "pick_crucible", "place_holder")


def sample_position(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10:
        raise ValueError("sample_position must be an integer from 1 through 10.")
    return value


def program_for(function, position):
    position = sample_position(position)
    if function not in ROBOT_FUNCTIONS:
        raise ValueError(f"Unknown robot function: {function}")
    if function.endswith("holder"):
        pair = settings.MECA500_HOLDER_PROGRAMS.get(position, {})
        name = pair.get("pick" if function == "pick_holder" else "place")
    else:
        name = settings.MECA500_CRUCIBLE_PROGRAMS.get("place" if function == "place_crucible" else "pick")
    if not name:
        raise ValueError(f"No {function} program configured for holder position {position}.")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,63}", name):
        raise ValueError(f"Invalid saved robot program name: {name!r}")
    return name


def transfer_plan(operation, position, wait_seconds=5.0):
    """Return the exact steps, without constructing a robot or opening hardware."""
    position = sample_position(position)
    if operation in ROBOT_FUNCTIONS:
        return [{"kind": "program", "value": program_for(operation, position)}]
    if operation not in {"load", "remove", "demo"}:
        raise ValueError("operation must be load, remove, demo, or a configured robot function.")
    load = [
        {"kind": "position", "value": "load"},
        {"kind": "program", "value": program_for("pick_holder", position)},
        {"kind": "program", "value": program_for("place_crucible", position)},
        {"kind": "position", "value": "growth"},
    ] if operation in {"load", "demo"} else []
    remove = [
        {"kind": "position", "value": "load"},
        {"kind": "program", "value": program_for("pick_crucible", position)},
        {"kind": "program", "value": program_for("place_holder", position)},
    ] if operation in {"remove", "demo"} else []
    if operation == "demo":
        seconds = float(wait_seconds)
        if not math.isfinite(seconds) or not 0 <= seconds <= 3600:
            raise ValueError("Demo wait must be finite and between 0 and 3600 seconds.")
        return load + [{"kind": "wait", "value": seconds}] + remove
    return load + remove


def execute_transfer(plan, *, robot, move_position, cancel_event, progress):
    """Execute only after GUI admission; advance only after confirmed completion."""
    progress({"phase": "Checking robot readiness"})
    robot.require_ready()
    progress({"phase": "Checking saved robot programs"})
    verification = robot.verify_programs([step["value"] for step in plan if step["kind"] == "program"])
    if isinstance(verification, dict):
        progress({"program_verification": verification})
    for index, step in enumerate(plan, 1):
        if cancel_event.is_set():
            raise RuntimeError("Sample transfer cancelled; inspect sample location before retrying.")
        progress({"phase": "Executing transfer", "step": index,
                  "total_steps": len(plan), "current": dict(step)})
        if step["kind"] == "position":
            result = move_position(step["value"])
            if not result.get("ready") or result.get("position") != step["value"]:
                raise RuntimeError("Position move did not confirm the requested position.")
            progress({"position_result": result})
        elif step["kind"] == "program":
            robot.run_program(step["value"], cancel_event)
        elif step["kind"] == "wait":
            if cancel_event.wait(step["value"]):
                raise RuntimeError("Sample transfer cancelled during demo wait.")
            robot.require_ready()
        else:
            raise ValueError(f"Unknown transfer step: {step}")
    if cancel_event.is_set():
        raise RuntimeError("Sample transfer cancelled.")
