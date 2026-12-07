"""Headless AutoCVD system API."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import time
from typing import Callable, Dict, Iterator, Optional, Tuple

from . import autofocus as autofocus_module
from .recipes import load_recipe_json, recipe_to_schedule
from .hdf5_export import load_recipe_payload_from_h5
from .schedule_logging import ScheduleCsvLogger, ScheduleRunResult, make_timestamped_log_path
from .stage_positions import move_to_position, require_verified_z2_center
from ..instruments import alicat_comm, olympus_microscope, priorII, smart_motor, yudian_comm
from ..instruments.settings import ALICAT_ADDRESS, ALICAT_PORTS, COMPORT, LOAD_xy_position, Z1_xy_center, Z2_xy_center


@dataclass
class AutoCVDSystem:
    alicat_address: str = ALICAT_ADDRESS
    alicat_ports: Dict[str, int] = field(default_factory=lambda: dict(ALICAT_PORTS))
    comport: str = COMPORT
    _position_move_status: Dict[str, object] = field(
        default_factory=lambda: {"position": None, "state": "idle", "ready": False, "error": None},
        init=False,
    )

    def read_mfc(self, mfc_key: str) -> dict:
        port = self.alicat_ports[mfc_key]
        response = alicat_comm.command("a", self.alicat_address, port)
        return alicat_comm.read_flow_data(response)

    def set_mfc_flow(self, mfc_key: str, flow_sccm: float):
        port = self.alicat_ports[mfc_key]
        message = "as" + str(round(float(flow_sccm), 2))
        return alicat_comm.command(message, self.alicat_address, port)

    def set_flows(self, *, ar: Optional[float] = None, h2: Optional[float] = None, o2: Optional[float] = None):
        mapping = {
            "mfc1": h2,
            "mfc2": ar,
            "mfc3": o2,
        }
        results = {}
        for key, value in mapping.items():
            if value is not None:
                results[key] = self.set_mfc_flow(key, value)
        return results

    @contextmanager
    def yudian_session(self) -> Iterator:
        ser = yudian_comm.open_yudian_serial(self.comport)
        try:
            yield ser
        finally:
            try:
                ser.close()
            except Exception:
                pass

    def read_zone_status(self, addr: int) -> dict:
        with self.yudian_session() as ser:
            return yudian_comm.read_and_print_pv_sv_spr(ser, addr)

    def read_temperatures(self) -> Dict[str, dict]:
        with self.yudian_session() as ser:
            return {
                "z1": yudian_comm.read_and_print_pv_sv_spr(ser, 1),
                "z2": yudian_comm.read_and_print_pv_sv_spr(ser, 2),
            }

    def set_zone_target(self, zone: int, sv: float, ramp: float):
        with self.yudian_session() as ser:
            return yudian_comm.set_sv_and_ramp(ser, int(zone), float(sv), float(ramp))

    def read_system_state(self) -> Dict[str, object]:
        state: Dict[str, object] = {
            "temperatures": None,
            "mfcs": {},
            "microscope": {},
            "stage": {},
        }

        try:
            state["temperatures"] = self.read_temperatures()
        except Exception as exc:
            state["temperatures_error"] = str(exc)

        for mfc_key in self.alicat_ports:
            try:
                state["mfcs"][mfc_key] = self.read_mfc(mfc_key)
            except Exception as exc:
                state["mfcs"][mfc_key] = {"error": str(exc)}

        try:
            state["microscope"]["objective"] = self.get_objective()
        except Exception as exc:
            state["microscope"]["objective_error"] = str(exc)
        try:
            state["microscope"]["z"] = self.get_microscope_z()
        except Exception as exc:
            state["microscope"]["z_error"] = str(exc)

        try:
            x, y = self.get_stage_xy()
            state["stage"] = {"x": x, "y": y}
        except Exception as exc:
            state["stage"] = {"error": str(exc)}

        return state

    def run_schedule(
        self,
        schedule: Dict[str, float],
        *,
        poll_interval: float = 1.0,
        poll_callback: Optional[Callable[[], None]] = None,
        video_callback: Optional[Callable[[bool, int], None]] = None,
        autofocus_callback: Optional[Callable[[int, str], None]] = None,
        abort_callback: Optional[Callable[[], bool]] = None,
        log_path=None,
        log_dir=None,
        enable_logging: bool = True,
    ):
        started_at = datetime.now().isoformat(timespec="seconds")

        def _read_log_positions():
            positions = {}
            try:
                stage_x, stage_y = self.get_stage_xy()
                positions["stage_x"] = int(stage_x)
                positions["stage_y"] = int(stage_y)
            except Exception as exc:
                print(f"[HEADLESS LOGGING ERROR] Stage position read failed: {exc}")
            try:
                positions["objective_z"] = int(self.get_microscope_z())
            except Exception as exc:
                print(f"[HEADLESS LOGGING ERROR] Objective Z read failed: {exc}")
            return positions

        logger = None
        if enable_logging:
            target_log_path = Path(log_path) if log_path is not None else make_timestamped_log_path(log_dir)
            logger = ScheduleCsvLogger(target_log_path)
            logger.log_system_event(
                "schedule_start",
                t_perf_s=time.perf_counter(),
                t_iso=datetime.now().isoformat(timespec="milliseconds"),
                positions=_read_log_positions(),
            )

        def _poll_snapshot(ser):
            zone1 = yudian_comm.read_and_print_pv_sv_spr(ser, 1)
            time.sleep(0.01)
            zone2 = yudian_comm.read_and_print_pv_sv_spr(ser, 2)
            step1, srun1 = yudian_comm.read_step_and_state(ser, 1)
            step2, srun2 = yudian_comm.read_step_and_state(ser, 2)

            def _status_text(step, srun):
                status_map = {0: "RUN", 1: "StoP", 2: "HoLd"}
                if srun is None:
                    base = "UNKNOWN"
                else:
                    base = status_map.get(srun, f"UNKNOWN({srun})")
                return f"{base} (STEP {step})" if step is not None and step > 0 else base

            t_perf = time.perf_counter()
            t_iso = datetime.now().isoformat(timespec="milliseconds")
            yudian_data = {
                "t_perf_s": t_perf,
                "t_iso": t_iso,
                "PV_1": zone1["pv"],
                "SV_1": zone1["sv"],
                "SPR_1": zone1.get("spr"),
                "PV_2": zone2["pv"],
                "SV_2": zone2["sv"],
                "SPR_2": zone2.get("spr"),
                "step1": step1,
                "srun1": srun1,
                "step2": step2,
                "srun2": srun2,
                "Z1_status": _status_text(step1, srun1),
                "Z2_status": _status_text(step2, srun2),
            }
            alicat_data = {
                "t_perf_s": t_perf,
                "t_iso": t_iso,
                "alicat": {},
            }
            for mfc_key, port in self.alicat_ports.items():
                try:
                    response = alicat_comm.command("a", self.alicat_address, port)
                    parsed = alicat_comm.read_flow_data(response)
                    if not isinstance(parsed, dict):
                        raise ValueError("Alicat parsing error")
                    alicat_data["alicat"][port] = parsed
                except Exception as exc:
                    print(f"[ALICAT ERROR] {mfc_key} port {port}: {exc}")
                    alicat_data["alicat"][port] = {
                        "Standard (Mass) Flow": 0.0,
                        "Setpoint": 0.0,
                    }
            return yudian_data, alicat_data

        def _set_mfc_flow(mfc_id: str, flow_sccm: float):
            self.set_mfc_flow(mfc_id, flow_sccm)

        def _combined_poll_callback(ser):
            if logger is not None:
                try:
                    yudian_data, alicat_data = _poll_snapshot(ser)
                    positions = _read_log_positions()
                    logger.log_yudian(yudian_data, positions=positions)
                    logger.log_alicat(
                        alicat_data,
                        port_map=self.alicat_ports,
                        positions=positions,
                    )
                except Exception as exc:
                    print(f"[HEADLESS LOGGING ERROR] {exc}")
            if poll_callback is not None:
                poll_callback()

        def _combined_video_callback(enabled: bool, step: int):
            if logger is not None:
                event_name = f"video_{'on' if enabled else 'off'}_step_{step}"
                logger.log_system_event(
                    event_name,
                    t_perf_s=time.perf_counter(),
                    t_iso=datetime.now().isoformat(timespec="milliseconds"),
                    positions=_read_log_positions(),
                )
            if video_callback is not None:
                video_callback(enabled, step)

        def _combined_autofocus_callback(step: int, reason: str):
            if logger is not None:
                logger.log_system_event(
                    f"autofocus_{reason}_step_{step}",
                    t_perf_s=time.perf_counter(),
                    t_iso=datetime.now().isoformat(timespec="milliseconds"),
                    positions=_read_log_positions(),
                )
            if autofocus_callback is not None:
                autofocus_callback(step, reason)

        with self.yudian_session() as ser:
            try:
                yudian_comm.run_schedule_manual_sv_ramp_and_mfcs(
                    ser,
                    1,
                    schedule,
                    addr2=2,
                    poll_interval=float(poll_interval),
                    set_mfc_flow=_set_mfc_flow,
                    poll_callback=(lambda: _combined_poll_callback(ser)),
                    video_callback=_combined_video_callback,
                    autofocus_callback=_combined_autofocus_callback,
                    abort_callback=abort_callback,
                )
                finished_at = datetime.now().isoformat(timespec="seconds")
                if logger is not None:
                    logger.log_system_event("schedule_complete", t_perf_s=time.perf_counter(), t_iso=datetime.now().isoformat(timespec="milliseconds"))
                return ScheduleRunResult(
                    log_path=None if logger is None else logger.path,
                    started_at=started_at,
                    finished_at=finished_at,
                )
            except Exception:
                if logger is not None:
                    logger.log_system_event("schedule_failed", t_perf_s=time.perf_counter(), t_iso=datetime.now().isoformat(timespec="milliseconds"))
                raise
            finally:
                if logger is not None:
                    logger.close()

    def run_recipe_file(self, recipe_path, *, output_dir=None, base_name=None, **kwargs):
        path = Path(recipe_path)
        if path.suffix.lower() in {".h5", ".hdf5"}:
            recipe = load_recipe_payload_from_h5(path)
        else:
            recipe = load_recipe_json(path)
        schedule = recipe_to_schedule(recipe)
        if output_dir is not None and "log_dir" not in kwargs:
            kwargs["log_dir"] = output_dir
        return self.run_schedule(schedule, **kwargs)

    def get_run_status(self) -> dict:
        return {
            "control_mode": "headless",
            "active": False,
            "note": "Blocking headless runs cannot be monitored through this system instance.",
        }

    def abort_schedule(self):
        raise RuntimeError(
            "Headless abort is not exposed as a separate command. Use the GUI bridge "
            "for monitored runs and safe-state aborts."
        )

    def microscope_login(self):
        return olympus_microscope.login()

    def microscope_logout(self):
        return olympus_microscope.logout()

    def get_objective(self) -> int:
        return olympus_microscope.get_current_objective()

    def set_objective(self, objective: int):
        return olympus_microscope.change_objective_with_safe_z(int(objective))

    def get_microscope_z(self) -> int:
        return olympus_microscope.get_z_position()

    def move_microscope_z(self, position: int):
        olympus_microscope.move_z_absolute(int(position))
        return olympus_microscope.wait_for_z_position(int(position))

    def autofocus(self, z_step_size: int, frame_getter=None) -> int:
        return autofocus_module.autofocus_hill_climb(int(z_step_size), frame_getter=frame_getter)

    def get_stage_xy(self) -> Tuple[int, int]:
        return priorII.get_xy_position()

    def move_stage_xy(self, x: int, y: int):
        priorII.set_standard_mode()
        priorII.wait_for_stage_idle(timeout_s=2.0)
        priorII.move_xy_absolute(int(x), int(y), timeout_s=5.0)
        return priorII.wait_for_xy_position(int(x), int(y))

    def move_stage_to_center(self, zone: str):
        zone_key = str(zone).strip().upper()
        if zone_key == "Z1":
            return self.move_stage_xy(*Z1_xy_center)
        if zone_key == "Z2":
            require_verified_z2_center()
            return self.move_stage_xy(*Z2_xy_center)
        raise ValueError("zone must be 'Z1' or 'Z2'")

    def load_position(self) -> dict:
        return self._move_to_position("load")

    def growth_position(self) -> dict:
        return self._move_to_position("growth")

    def _move_to_position(self, position: str) -> dict:
        self._position_move_status = {"position": position, "state": "moving", "ready": False, "error": None}
        try:
            result = move_to_position(position)
        except Exception as exc:
            self._position_move_status = {**self._position_move_status, "state": "error", "error": str(exc)}
            raise
        self._position_move_status = {**result, "state": "ready", "error": None}
        return dict(self._position_move_status)

    def stage_out(self) -> dict:
        x, y = self.move_stage_xy(*LOAD_xy_position)
        self._position_move_status = {"position": "stage_out", "state": "ready", "ready": True, "x": x, "y": y, "error": None}
        return dict(self._position_move_status)

    def get_position_move_status(self) -> dict:
        return dict(self._position_move_status)

    def crucible_in(self):
        return smart_motor.crucible_in()

    def crucible_out(self):
        return smart_motor.crucible_out()

    def crucible_off(self):
        return smart_motor.crucible_off()
