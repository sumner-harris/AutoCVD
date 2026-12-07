"""FastMCP tools backed by the AutoCVD core API."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from autocvd.core.api import AutoCVDSystem
from autocvd.core.hdf5_export import load_recipe_payload_from_h5


def _jsonable(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def register_tools(mcp, system: AutoCVDSystem | None = None):
    system = system or AutoCVDSystem()

    def robot_call(method, *args):
        handler = getattr(system, method, None)
        if handler is None:
            raise RuntimeError("Robot/sample transfer tools require the running GUI bridge; headless robot control is unsupported.")
        return _jsonable(handler(*args))

    @mcp.tool(description="Read cached GUI robot/transfer status. Does not connect to or move hardware.")
    def get_robot_status() -> dict:
        return robot_call("get_robot_status")

    @mcp.tool(description="Preview exact sample transfer steps without hardware access. operation: load, remove, demo, pick_holder, place_crucible, pick_crucible, place_holder.")
    def preview_sample_transfer(operation: str, sample_position: int = 1, wait_seconds: float = 5.0) -> dict:
        return robot_call("preview_sample_transfer", operation, sample_position, wait_seconds)

    @mcp.tool(description="Connect the GUI-owned Meca500 control session. Requires operator intent; release MecaPortal control first. Does not activate/home.")
    def connect_robot() -> dict:
        return robot_call("connect_robot")

    @mcp.tool(description="Activate, home, and resume an empty robot motion queue. May move the arm. Requires explicit approval.")
    def prepare_robot() -> dict:
        return robot_call("prepare_robot")

    @mcp.tool(description="Load holder sample 1–10: load position, holder pick, crucible place, growth position. Requires approval of the previewed plan; poll get_robot_status.")
    def load_sample(sample_position: int) -> dict:
        return robot_call("load_sample", sample_position)

    @mcp.tool(description="Remove sample to holder 1–10: load position, crucible pick, holder place. Requires approval of the previewed plan; poll get_robot_status.")
    def remove_sample(sample_position: int) -> dict:
        return robot_call("remove_sample", sample_position)

    @mcp.tool(description="Run the full physical load/wait/remove demo without a recipe. Requires approval of the exact plan. wait_seconds: 0–3600. Poll get_robot_status.")
    def run_transfer_demo(sample_position: int, wait_seconds: float = 5.0) -> dict:
        return robot_call("run_transfer_demo", sample_position, wait_seconds)

    @mcp.tool(description="Run one configured saved robot function at a verified load position. function: pick_holder, place_crucible, pick_crucible, place_holder. Requires explicit approval; poll get_robot_status.")
    def run_robot_function(function: str, sample_position: int = 1) -> dict:
        return robot_call("run_robot_function", function, sample_position)

    @mcp.tool(description="Cancel a transfer and request robot PauseMotion/ClearMotion plus coordinated stage stop. Requires operator intent. Poll get_robot_status to verify; does not abort the furnace recipe.")
    def stop_robot() -> dict:
        return robot_call("stop_robot")

    @mcp.tool(description="Read the current AutoCVD hardware state.")
    def read_system_state() -> dict:
        return _jsonable(system.read_system_state())

    @mcp.tool(description="Read the current Z1 and Z2 controller values.")
    def read_temperatures() -> dict:
        return _jsonable(system.read_temperatures())

    @mcp.tool(description="Read one Alicat mass flow controller.")
    def read_mfc(mfc_key: str) -> dict:
        return _jsonable(system.read_mfc(mfc_key))

    @mcp.tool(description="Load a recipe JSON file without running it.")
    def load_recipe_file(recipe_path: str) -> dict:
        path = Path(recipe_path)
        if path.suffix.lower() in {".h5", ".hdf5"}:
            return load_recipe_payload_from_h5(path)
        return json.loads(path.read_text(encoding="utf-8"))

    @mcp.tool(description="Start a JSON/HDF5 recipe through the running AutoCVD GUI.")
    def run_recipe_file(
        recipe_path: str,
        output_dir: str | None = None,
        base_name: str | None = None,
    ) -> dict:
        return _jsonable(
            system.run_recipe_file(
                recipe_path,
                output_dir=output_dir,
                base_name=base_name,
            )
        )

    @mcp.tool(description="Run a schedule dictionary provided as JSON text.")
    def run_schedule_json(schedule_json: str) -> dict:
        return _jsonable(system.run_schedule(json.loads(schedule_json)))

    @mcp.tool(description="Read the GUI-owned active recipe, logging, video, and output status.")
    def get_run_status() -> dict:
        return _jsonable(system.get_run_status())

    @mcp.tool(description="Request the GUI's safe-state abort for an active or queued recipe.")
    def abort_schedule() -> dict:
        return _jsonable(system.abort_schedule())

    @mcp.tool(description="Set a furnace zone setpoint and ramp rate.")
    def set_zone_target(zone: int, sv: float, ramp: float) -> dict:
        return _jsonable(system.set_zone_target(zone, sv, ramp))

    @mcp.tool(description="Set one or more gas flows in sccm.")
    def set_flows(ar: float | None = None, h2: float | None = None, o2: float | None = None) -> dict:
        return _jsonable(system.set_flows(ar=ar, h2=h2, o2=o2))

    @mcp.tool(description="Read the current Prior stage X and Y position.")
    def get_stage_xy() -> dict:
        x, y = system.get_stage_xy()
        return {"x": x, "y": y}

    @mcp.tool(description="Move the stage to an absolute X,Y position.")
    def move_stage_xy(x: int, y: int) -> dict:
        actual_x, actual_y = system.move_stage_xy(x, y)
        return {"x": actual_x, "y": actual_y}

    @mcp.tool(description="Move the stage to the stored zone center for Z1 or Z2.")
    def move_stage_to_center(zone: str) -> dict:
        actual_x, actual_y = system.move_stage_to_center(zone)
        return {"x": actual_x, "y": actual_y}

    @mcp.tool(description="Start coordinated load motion: Prior to the load coordinate and crucible OUT. Poll get_position_move_status for ready.")
    def load_position() -> dict:
        return _jsonable(system.load_position())

    @mcp.tool(description="Start coordinated growth motion: Prior to Z2 center and crucible IN. Poll get_position_move_status for ready.")
    def growth_position() -> dict:
        return _jsonable(system.growth_position())

    @mcp.tool(description="Move only the Prior stage to the load coordinate; leave the crucible unchanged.")
    def stage_out() -> dict:
        return _jsonable(system.stage_out())

    @mcp.tool(description="Read the current load/growth/stage-out motion state and ready flag from the GUI.")
    def get_position_move_status() -> dict:
        return _jsonable(system.get_position_move_status())

    @mcp.tool(description="Read the current Olympus objective number.")
    def get_objective() -> dict:
        return {"objective": system.get_objective()}

    @mcp.tool(description="Switch to a specific Olympus objective.")
    def set_objective(objective: int) -> dict:
        return {"objective": system.set_objective(objective)}

    @mcp.tool(description="Read the current Olympus microscope Z position.")
    def get_microscope_z() -> dict:
        return {"z": system.get_microscope_z()}

    @mcp.tool(description="Move the Olympus microscope to an absolute Z position.")
    def move_microscope_z(position: int) -> dict:
        return {"z": system.move_microscope_z(position)}

    @mcp.tool(description="Run microscope autofocus with the requested Z step size.")
    def autofocus(z_step_size: int) -> dict:
        return {"best_focus_z": system.autofocus(z_step_size)}

    @mcp.tool(description="Move the crucible motor to the in position.")
    def crucible_in() -> dict:
        return {"result": system.crucible_in()}

    @mcp.tool(description="Move the crucible motor to the out position.")
    def crucible_out() -> dict:
        return {"result": system.crucible_out()}

    @mcp.tool(description="Send OFF to the crucible motor; in GUI mode also stop Prior stage motion.")
    def crucible_off() -> dict:
        return {"result": system.crucible_off()}
