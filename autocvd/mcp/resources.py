"""FastMCP resources for AutoCVD."""

from __future__ import annotations

from autocvd.core.api import AutoCVDSystem
from autocvd.instruments import settings as instrument_settings


def register_resources(mcp, system: AutoCVDSystem | None = None):
    system = system or AutoCVDSystem()

    @mcp.resource(
        "config://instrument-settings",
        description="Current AutoCVD instrument addresses and default hardware positions.",
        mime_type="application/json",
    )
    def instrument_config() -> dict:
        return {
            "ALICAT_ADDRESS": instrument_settings.ALICAT_ADDRESS,
            "ALICAT_PORTS": instrument_settings.ALICAT_PORTS,
            "COMPORT": instrument_settings.COMPORT,
            "Z1_xy_center": instrument_settings.Z1_xy_center,
            "Z2_xy_center": instrument_settings.Z2_xy_center,
            "LOAD_xy_position": instrument_settings.LOAD_xy_position,
            "DEFAULT_OBJECTIVE_FOCUS_POSITION": instrument_settings.DEFAULT_OBJECTIVE_FOCUS_POSITION,
            "OBJECTIVE_CROSSHAIR_COORDINATES": instrument_settings.OBJECTIVE_CROSSHAIR_COORDINATES,
            "OBJECTIVE_FOCUS_TEMPLATE": instrument_settings.OBJECTIVE_FOCUS_TEMPLATE,
            "OBJECTIVE_STAGE_OFFSET_TEMPLATE": instrument_settings.OBJECTIVE_STAGE_OFFSET_TEMPLATE,
            "DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES": instrument_settings.DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES,
        }

    @mcp.resource(
        "state://system",
        description="Live hardware state snapshot read from the AutoCVD core API.",
        mime_type="application/json",
    )
    def system_state() -> dict:
        return system.read_system_state()

    @mcp.resource(
        "config://schedule-log-header",
        description="Column order used for schedule CSV log files.",
        mime_type="application/json",
    )
    def schedule_log_header() -> list[str]:
        return list(instrument_settings.SCHEDULE_LOG_HEADER)
