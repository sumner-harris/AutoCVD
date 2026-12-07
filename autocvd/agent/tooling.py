"""Tool definitions used by the chat agent."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any

from autocvd.core.api import AutoCVDSystem
from autocvd.core.hdf5_export import load_recipe_payload_from_h5
from .models import ToolDefinition


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _coerce_schedule(schedule_json: str) -> dict[str, Any]:
    if isinstance(schedule_json, dict):
        return schedule_json
    return json.loads(schedule_json)


def _load_recipe_payload(recipe_path: str) -> dict[str, Any]:
    path = Path(recipe_path)
    if path.suffix.lower() in {".h5", ".hdf5"}:
        return load_recipe_payload_from_h5(path)
    return json.loads(path.read_text(encoding="utf-8"))


def build_tool_definitions(system: AutoCVDSystem | None = None) -> dict[str, ToolDefinition]:
    """Create the tool catalog used by the agent."""

    system = system or AutoCVDSystem()

    tools: list[ToolDefinition] = [
        ToolDefinition(
            name="read_system_state",
            description="Read the current AutoCVD hardware state, including temperatures, flows, microscope, and stage position.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: system.read_system_state(),
        ),
        ToolDefinition(
            name="read_temperatures",
            description="Read the current Yudian temperature controller values for both zones.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: system.read_temperatures(),
        ),
        ToolDefinition(
            name="read_mfc",
            description="Read the current state of one Alicat mass flow controller.",
            parameters={
                "type": "object",
                "properties": {
                    "mfc_key": {
                        "type": "string",
                        "enum": ["mfc1", "mfc2", "mfc3"],
                        "description": "Which Alicat controller to query.",
                    }
                },
                "required": ["mfc_key"],
                "additionalProperties": False,
            },
            handler=lambda mfc_key: system.read_mfc(mfc_key),
        ),
        ToolDefinition(
            name="load_recipe_file",
            description="Load a recipe JSON file from disk without running it.",
            parameters={
                "type": "object",
                "properties": {
                    "recipe_path": {
                        "type": "string",
                        "description": "Absolute or relative path to a recipe JSON file.",
                    }
                },
                "required": ["recipe_path"],
                "additionalProperties": False,
            },
            handler=_load_recipe_payload,
        ),
        ToolDefinition(
            name="run_recipe_file",
            description="Start a saved recipe through the running GUI so it retains video, logging, autofocus, abort handling, and HDF5 export.",
            parameters={
                "type": "object",
                "properties": {
                    "recipe_path": {
                        "type": "string",
                        "description": "Absolute path to a JSON, H5, or HDF5 recipe.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional run output directory beneath the configured CVD-data root.",
                    },
                    "base_name": {
                        "type": "string",
                        "description": "Optional HDF5/run filename base.",
                    },
                },
                "required": ["recipe_path"],
                "additionalProperties": False,
            },
            handler=lambda recipe_path, output_dir=None, base_name=None: _to_jsonable(
                system.run_recipe_file(
                    recipe_path,
                    output_dir=output_dir,
                    base_name=base_name,
                )
            ),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="run_schedule_json",
            description="Run a schedule dictionary provided as JSON text through the schedule engine and log the run.",
            parameters={
                "type": "object",
                "properties": {
                    "schedule_json": {
                        "type": "string",
                        "description": "A JSON object representing the schedule dictionary.",
                    }
                },
                "required": ["schedule_json"],
                "additionalProperties": False,
            },
            handler=lambda schedule_json: _to_jsonable(system.run_schedule(_coerce_schedule(schedule_json))),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="set_zone_target",
            description="Set a furnace zone to a new temperature setpoint and ramp rate.",
            parameters={
                "type": "object",
                "properties": {
                    "zone": {"type": "integer", "enum": [1, 2]},
                    "sv": {"type": "number", "description": "Temperature setpoint in C."},
                    "ramp": {"type": "number", "description": "Ramp rate in C per minute."},
                },
                "required": ["zone", "sv", "ramp"],
                "additionalProperties": False,
            },
            handler=lambda zone, sv, ramp: system.set_zone_target(zone, sv, ramp),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="get_run_status",
            description="Read the GUI-owned recipe, logging, video, and output status.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: _to_jsonable(system.get_run_status()),
        ),
        ToolDefinition(
            name="abort_schedule",
            description="Request the GUI's safe-state abort for the active or queued recipe.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: _to_jsonable(system.abort_schedule()),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="set_flows",
            description="Set one or more gas flows in sccm.",
            parameters={
                "type": "object",
                "properties": {
                    "ar": {"type": "number"},
                    "h2": {"type": "number"},
                    "o2": {"type": "number"},
                },
                "additionalProperties": False,
            },
            handler=lambda **kwargs: system.set_flows(**kwargs),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="get_stage_xy",
            description="Read the current Prior stage X and Y position.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: _get_stage_xy(system),
        ),
        ToolDefinition(
            name="move_stage_xy",
            description="Move the microscope stage to an absolute X,Y position.",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
            handler=lambda x, y: _move_stage_xy(system, x, y),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="move_stage_to_center",
            description="Move the stage to the stored center position for zone Z1 or Z2.",
            parameters={
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "enum": ["Z1", "Z2"]},
                },
                "required": ["zone"],
                "additionalProperties": False,
            },
            handler=lambda zone: _move_stage_to_center(system, zone),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="load_position",
            description="Start coordinated Prior load-position and crucible OUT motion; poll get_position_move_status until ready.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: system.load_position(),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="growth_position",
            description="Start coordinated Prior Z2-center and crucible IN motion; poll get_position_move_status until ready.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: system.growth_position(),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="stage_out",
            description="Move only the Prior stage to the load coordinate.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: system.stage_out(),
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="get_position_move_status",
            description="Read current load/growth/stage-out motion state and ready flag.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: system.get_position_move_status(),
        ),
        ToolDefinition(
            name="get_objective",
            description="Read the current Olympus microscope objective number.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: {"objective": system.get_objective()},
        ),
        ToolDefinition(
            name="set_objective",
            description="Switch the Olympus microscope to a specified objective.",
            parameters={
                "type": "object",
                "properties": {
                    "objective": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": ["objective"],
                "additionalProperties": False,
            },
            handler=lambda objective: {"objective": system.set_objective(objective)},
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="get_microscope_z",
            description="Read the current Olympus microscope Z position.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: {"z": system.get_microscope_z()},
        ),
        ToolDefinition(
            name="move_microscope_z",
            description="Move the Olympus microscope to an absolute Z position.",
            parameters={
                "type": "object",
                "properties": {
                    "position": {"type": "integer"},
                },
                "required": ["position"],
                "additionalProperties": False,
            },
            handler=lambda position: {"z": system.move_microscope_z(position)},
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="autofocus",
            description="Run microscope autofocus using the provided Z step size.",
            parameters={
                "type": "object",
                "properties": {
                    "z_step_size": {"type": "integer", "minimum": 1},
                },
                "required": ["z_step_size"],
                "additionalProperties": False,
            },
            handler=lambda z_step_size: {"best_focus_z": system.autofocus(z_step_size)},
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="crucible_in",
            description="Move the crucible motor to the in position.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: {"result": system.crucible_in()},
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="crucible_out",
            description="Move the crucible motor to the out position.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: {"result": system.crucible_out()},
            requires_confirmation=True,
        ),
        ToolDefinition(
            name="crucible_off",
            description="Stop crucible motor motion.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: {"result": system.crucible_off()},
            requires_confirmation=True,
        ),
    ]

    def robot_call(method, **kwargs):
        handler = getattr(system, method, None)
        if handler is None:
            raise RuntimeError("Robot/sample transfer tools require the running GUI bridge.")
        return _to_jsonable(handler(**kwargs))

    position_schema = {"type": "integer", "minimum": 1, "maximum": 10}
    for name, description, properties, required, write in [
        ("get_robot_status", "Read cached GUI robot/transfer status without hardware access.", {}, [], False),
        ("preview_sample_transfer", "Preview a transfer without motion; review exact steps before seeking operator approval.",
         {"operation": {"type": "string", "enum": ["load", "remove", "demo", "pick_holder", "place_crucible", "pick_crucible", "place_holder"]},
          "sample_position": position_schema, "wait_seconds": {"type": "number", "minimum": 0, "maximum": 3600}}, ["operation"], False),
        ("connect_robot", "Connect the GUI-owned robot session; release MecaPortal control first. Does not activate/home.", {}, [], True),
        ("prepare_robot", "Activate, home, and resume an empty queue. The arm may move.", {}, [], True),
        ("load_sample", "Load a holder sample into the crucible, then move to growth position. Poll get_robot_status.",
         {"sample_position": position_schema}, ["sample_position"], True),
        ("remove_sample", "Move to load position and return the crucible sample to the selected holder. Poll get_robot_status.",
         {"sample_position": position_schema}, ["sample_position"], True),
        ("run_transfer_demo", "Run the physical load/wait/remove demo without starting a recipe. Poll get_robot_status.",
         {"sample_position": position_schema, "wait_seconds": {"type": "number", "minimum": 0, "maximum": 3600}}, ["sample_position"], True),
        ("run_robot_function", "Run one configured function; verified Load Position is required. Poll get_robot_status.",
         {"function": {"type": "string", "enum": ["pick_holder", "place_crucible", "pick_crucible", "place_holder"]},
          "sample_position": position_schema}, ["function"], True),
        ("stop_robot", "Cancel transfer; pause/clear robot motion and stop coordinated stages. Verify get_robot_status. Does not abort the furnace recipe.", {}, [], True),
    ]:
        tools.append(ToolDefinition(
            name=name, description=description,
            parameters={"type": "object", "properties": properties, "required": required, "additionalProperties": False},
            handler=lambda _method=name, **kwargs: robot_call(_method, **kwargs),
            requires_confirmation=write,
        ))
    return {tool.name: tool for tool in tools}


def execute_tool(tool: ToolDefinition, arguments: dict[str, Any]) -> Any:
    """Execute one tool and normalize the return value for serialization."""

    result = tool.handler(**arguments)
    return _to_jsonable(result)


def _move_stage_xy(system: AutoCVDSystem, x: int, y: int) -> dict[str, int]:
    actual_x, actual_y = system.move_stage_xy(x, y)
    return {"x": actual_x, "y": actual_y}


def _move_stage_to_center(system: AutoCVDSystem, zone: str) -> dict[str, int]:
    actual_x, actual_y = system.move_stage_to_center(zone)
    return {"x": actual_x, "y": actual_y}


def _get_stage_xy(system: AutoCVDSystem) -> dict[str, int]:
    x, y = system.get_stage_xy()
    return {"x": x, "y": y}
