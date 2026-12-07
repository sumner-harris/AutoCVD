"""Public-safe defaults with optional machine-local AutoCVD configuration."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from typing import Any, Dict, Mapping, Tuple


def _candidate_config_paths() -> list[Path]:
    paths: list[Path] = []
    explicit = os.environ.get("AUTOCVD_CONFIG")
    if explicit:
        paths.append(Path(explicit).expanduser())
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        paths.append(Path(local_app_data) / "AutoCVD" / "settings.toml")
    program_data = os.environ.get("PROGRAMDATA")
    if program_data:
        paths.append(Path(program_data) / "AutoCVD" / "settings.toml")
    paths.append(Path(__file__).resolve().parents[2] / "settings.local.toml")
    return paths


def _load_local_config() -> tuple[dict[str, Any], Path | None]:
    paths = _candidate_config_paths()
    if os.environ.get("AUTOCVD_CONFIG") and not paths[0].is_file():
        raise FileNotFoundError(f"AUTOCVD_CONFIG does not exist: {paths[0]}")
    for path in paths:
        if path.is_file():
            with path.open("rb") as handle:
                payload = tomllib.load(handle)
            if int(payload.get("config_version", 0)) != 1:
                raise ValueError(f"Unsupported AutoCVD configuration version in {path}")
            return payload, path
    return {}, None


def _table(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"AutoCVD configuration section [{name}] must be a table")
    return value


def _int_map(value: Any, fallback: Mapping[int, int]) -> Dict[int, int]:
    if not isinstance(value, Mapping):
        return dict(fallback)
    return {int(key): int(item) for key, item in value.items()}


def _pair_map(value: Any, fallback: Mapping[int, Tuple[int, int]]) -> Dict[int, Tuple[int, int]]:
    if not isinstance(value, Mapping):
        return dict(fallback)
    return {int(key): (int(item[0]), int(item[1])) for key, item in value.items()}


def _float_pair_map(
    value: Any, fallback: Mapping[int, Tuple[float, float]]
) -> Dict[int, Tuple[float, float]]:
    if not isinstance(value, Mapping):
        return dict(fallback)
    return {int(key): (float(item[0]), float(item[1])) for key, item in value.items()}


CONFIG, CONFIG_PATH = _load_local_config()
USING_LOCAL_CONFIG = CONFIG_PATH is not None

_data = _table(CONFIG, "data")
_instruments = _table(CONFIG, "instruments")
_robot = _table(CONFIG, "robot")
_stage = _table(CONFIG, "stage")
_focus = _table(CONFIG, "focus")
_migrations = _table(CONFIG, "migrations")

# RFC 5737 documentation addresses are deliberately non-production defaults.
DATA_ROOT = Path(str(_data.get("root", Path.home() / "AutoCVD-data"))).expanduser()
ALICAT_ADDRESS = str(_instruments.get("alicat_address", "192.0.2.10"))
ALICAT_PORTS = {
    key: int(value)
    for key, value in dict(
        _instruments.get("alicat_ports", {"mfc1": 10001, "mfc2": 10002, "mfc3": 10003})
    ).items()
}
COMPORT = str(_instruments.get("com_port", "COM0"))
MECA500_ADDRESS = str(_instruments.get("meca500_address", "192.0.2.20"))
OLYMPUS_ADDRESS = str(_instruments.get("olympus_address", "192.0.2.30"))
OLYMPUS_PORT = int(_instruments.get("olympus_port", 10004))
PRIORII_ADDRESS = str(_instruments.get("prior_address", "192.0.2.40"))
PRIORII_PORT = int(_instruments.get("prior_port", 10005))
SMART_MOTOR_ADDRESS = str(_instruments.get("smart_motor_address", "192.0.2.40"))
SMART_MOTOR_PORT = int(_instruments.get("smart_motor_port", 10006))

_holder_programs = _robot.get(
    "holder_programs",
    {"1": {"pick": "example-pick-holder-1", "place": "example-place-holder-1"}},
)
MECA500_HOLDER_PROGRAMS = {
    int(position): {str(action): str(name) for action, name in dict(programs).items()}
    for position, programs in dict(_holder_programs).items()
}
MECA500_CRUCIBLE_PROGRAMS = {
    str(action): str(name)
    for action, name in dict(
        _robot.get(
            "crucible_programs",
            {"place": "example-place-crucible", "pick": "example-pick-crucible"},
        )
    ).items()
}
MECA500_PORTAL_CONFIRMED_PROGRAMS = frozenset(
    str(name) for name in _robot.get("confirmed_programs", [])
)

SCHEDULE_POSITION_COLUMNS = ["stage_x", "stage_y", "objective_z"]
SCHEDULE_LOG_HEADER = [
    "event", "t_perf_s", "t_iso",
    *SCHEDULE_POSITION_COLUMNS,
    "PV_1", "SV_1", "SPR_1", "PV_2", "SV_2", "SPR_2",
    "step1", "srun1", "step2", "srun2",
    "Z1_status", "Z2_status",
    "Ar_mass_flow", "Ar_setpoint",
    "O2_mass_flow", "O2_setpoint",
    "H2_mass_flow", "H2_setpoint",
    "frame_index", "video_base",
]

DEFAULT_OBJECTIVE_FOCUS_POSITION = int(_focus.get("default_position", 100000))
OBJECTIVE_FOCUS_TEMPLATE = _int_map(
    _focus.get("positions"), {idx: DEFAULT_OBJECTIVE_FOCUS_POSITION for idx in range(1, 7)}
)

Z1_xy_center = tuple(int(item) for item in _stage.get("z1_center", [1000, 1000]))
Z2_xy_center = tuple(int(item) for item in _stage.get("z2_center", [2000, 1000]))
LOAD_xy_position = tuple(int(item) for item in _stage.get("load_position", [3000, 1000]))
PRIOR_X_MIN_OBSERVED = int(_stage.get("prior_x_min_observed", 0))
Z2_CENTER_TRAVEL_VERIFIED = bool(_stage.get("z2_center_travel_verified", False))

OBJECTIVE_STAGE_OFFSET_TEMPLATE = _pair_map(
    _focus.get("stage_offsets"), {idx: Z2_xy_center for idx in range(1, 7)}
)
OBJECTIVE_CROSSHAIR_COORDINATES = _float_pair_map(
    _focus.get("crosshair"), {idx: (0.5, 0.5) for idx in range(1, 7)}
)
DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES = _int_map(
    _focus.get("autofocus_steps"), {idx: 2000 for idx in range(1, 7)}
)

PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE = _int_map(_migrations.get("previous_focus_positions"), {})
PREVIOUS_OBJECTIVE_STAGE_OFFSET_TEMPLATES = {
    str(name): _pair_map(value, {})
    for name, value in dict(_migrations.get("previous_stage_offsets", {})).items()
}

STAGE_STEP_SIZE_MIN = 1
STAGE_STEP_SIZE_MAX = 500
STAGE_STEP_SIZE_DEFAULT = 50


@dataclass(frozen=True)
class InstrumentConnectionDefaults:
    alicat_address: str = ALICAT_ADDRESS
    comport: str = COMPORT


def copy_focus_template() -> Dict[int, int]:
    return dict(OBJECTIVE_FOCUS_TEMPLATE)


def copy_stage_offset_template() -> Dict[int, Tuple[int, int]]:
    return dict(OBJECTIVE_STAGE_OFFSET_TEMPLATE)
