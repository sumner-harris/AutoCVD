"""AutoCVD package.

The package namespace exposes a default headless system instance so callers can
use `autocvd.run_schedule(...)`, `autocvd.read_temperatures()`, and similar
helpers directly.
"""

from __future__ import annotations

from .core.api import AutoCVDSystem
from .core.recipes import load_recipe_json, recipe_to_schedule, save_recipe_json
from .core.schedule_logging import ScheduleRunResult

_default_system = AutoCVDSystem()


def system() -> AutoCVDSystem:
    return _default_system


def configure(**kwargs) -> AutoCVDSystem:
    global _default_system
    _default_system = AutoCVDSystem(**kwargs)
    return _default_system


def read_temperatures():
    return system().read_temperatures()


def read_zone_status(addr: int):
    return system().read_zone_status(addr)


def set_zone_target(zone: int, sv: float, ramp: float):
    return system().set_zone_target(zone, sv, ramp)


def read_system_state():
    return system().read_system_state()


def read_mfc(mfc_key: str):
    return system().read_mfc(mfc_key)


def set_mfc_flow(mfc_key: str, flow_sccm: float):
    return system().set_mfc_flow(mfc_key, flow_sccm)


def set_flows(**kwargs):
    return system().set_flows(**kwargs)


def run_schedule(schedule, **kwargs) -> ScheduleRunResult:
    return system().run_schedule(schedule, **kwargs)


def run_recipe_file(recipe_path, **kwargs) -> ScheduleRunResult:
    return system().run_recipe_file(recipe_path, **kwargs)


def microscope_login():
    return system().microscope_login()


def microscope_logout():
    return system().microscope_logout()


def get_objective():
    return system().get_objective()


def set_objective(objective: int):
    return system().set_objective(objective)


def get_microscope_z():
    return system().get_microscope_z()


def move_microscope_z(position: int):
    return system().move_microscope_z(position)


def autofocus(z_step_size: int, frame_getter=None):
    return system().autofocus(z_step_size, frame_getter=frame_getter)


def get_stage_xy():
    return system().get_stage_xy()


def move_stage_xy(x: int, y: int):
    return system().move_stage_xy(x, y)


def move_stage_to_center(zone: str):
    return system().move_stage_to_center(zone)


def load_position():
    return system().load_position()


def growth_position():
    return system().growth_position()


def stage_out():
    return system().stage_out()


def get_position_move_status():
    return system().get_position_move_status()


def crucible_in():
    return system().crucible_in()


def crucible_out():
    return system().crucible_out()


def crucible_off():
    return system().crucible_off()


__all__ = [
    "AutoCVDSystem",
    "ScheduleRunResult",
    "autofocus",
    "configure",
    "crucible_in",
    "crucible_off",
    "crucible_out",
    "get_microscope_z",
    "get_objective",
    "get_stage_xy",
    "get_position_move_status",
    "growth_position",
    "load_position",
    "load_recipe_json",
    "microscope_login",
    "microscope_logout",
    "move_microscope_z",
    "move_stage_to_center",
    "move_stage_xy",
    "stage_out",
    "read_mfc",
    "read_system_state",
    "read_temperatures",
    "read_zone_status",
    "recipe_to_schedule",
    "run_recipe_file",
    "run_schedule",
    "save_recipe_json",
    "set_flows",
    "set_mfc_flow",
    "set_objective",
    "set_zone_target",
    "system",
]
