# -*- coding: utf-8 -*-
# import python libraries
import json
import os
import re
import sys
import threading
import time
from datetime import datetime

from PyQt5 import QtWidgets, uic, QtCore
from PyQt5.QtWidgets import QMainWindow
from PyQt5.QtCore import QSettings
from PyQt5 import QtGui

from prototypes.lateral_drift_compensation import (
    LateralDriftCompensationThread,
)
from prototypes.focus_maintenance import FocusMaintenanceThread
from prototypes.temperature_focus_guidance import TemperatureFocusGuide
from prototypes.thermal_drift_autofocus import autofocus_thermal_drift
from autocvd.core.hdf5_export import (
    create_h5_from_saved_files,
    load_metadata_rows_from_h5,
    load_recipe_payload_from_h5,
)
from autocvd.core.utils import schedule_to_timeseries
from autocvd.core.stage_positions import move_to_position, require_verified_z2_center, stop_position_motion
from autocvd.gui.settings_migrations import (
    migrate_objective_focus_positions,
    migrate_objective_stage_offsets,
)
from autocvd.gui.workers.instrument_position_worker import (
    InstrumentPositionWorker,
)
from autocvd.gui.workers.schedule_log_worker import ScheduleLogWorker
from autocvd.gui.workers.toupcam_worker import ToupcamWorker
from autocvd.gui.workers.video_stream_worker import VideoStreamWorker
from autocvd.gui.workers.yudian_worker import YudianWorker
from autocvd.instruments import alicat_comm as Alicat_comm
from autocvd.instruments import olympus_microscope
from autocvd.instruments import priorII
from autocvd.instruments import smart_motor
from autocvd.instruments.settings import (
    ALICAT_ADDRESS,
    ALICAT_PORTS,
    COMPORT,
    DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES,
    DEFAULT_OBJECTIVE_FOCUS_POSITION,
    OBJECTIVE_CROSSHAIR_COORDINATES,
    OBJECTIVE_FOCUS_TEMPLATE,
    OBJECTIVE_STAGE_OFFSET_TEMPLATE,
    SCHEDULE_LOG_HEADER,
    STAGE_STEP_SIZE_DEFAULT,
    STAGE_STEP_SIZE_MAX,
    STAGE_STEP_SIZE_MIN,
    LOAD_xy_position,
    Z1_xy_center,
    Z2_xy_center,
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

AliCat1_PORT = ALICAT_PORTS["mfc1"]
AliCat2_PORT = ALICAT_PORTS["mfc2"]
AliCat3_PORT = ALICAT_PORTS["mfc3"]

GUI_DIR = os.path.dirname(__file__)
UI_PATH = os.path.join(GUI_DIR, "assets", "mini-cvd-gui-251124.ui")
THERMAL_DRIFT_STAGE_LABEL = "thermal drift compensation"
CROSSHAIR_COLOR_RGBA = (0, 255, 255, 230)
CROSSHAIR_SHADOW_COLOR_RGBA = (0, 0, 0, 180)
CROSSHAIR_LINE_WIDTH = 2
CROSSHAIR_SHADOW_LINE_WIDTH = 4

class GeneralReader(QtCore.QThread):
    """
    A general background reader thread.
    Reads:
      • Alicat mass flow controllers
    Emits a dictionary with Alicat dataset.
    """
    data_ready = QtCore.pyqtSignal(dict)

    def __init__(self, address, port_list, interval=1):
        super().__init__()
        self.address = address
        self.port_list = port_list
        self.interval = interval
        self._running = True

    def _poll_once(self):
        results = {
            "t_perf_s": time.perf_counter(),
            "t_iso": datetime.now().isoformat(timespec="milliseconds"),
            "alicat": {},
        }

        for port in self.port_list:
            try:
                response = Alicat_comm.command('a', self.address, port)

                if not response:
                    raise ValueError("Empty response")

                values = Alicat_comm.read_flow_data(response)

                if not isinstance(values, dict):
                    raise ValueError("Parsing error")

                results["alicat"][port] = values

            except Exception as e:
                print(f"[Alicat ERROR] Port {port}: {e}")
                results["alicat"][port] = {"error": str(e)}

        results["t_perf_s"] = time.perf_counter()
        results["t_iso"] = datetime.now().isoformat(timespec="milliseconds")
        return results

    def run(self):
        while self._running:
            self.data_ready.emit(self._poll_once())

            self.sleep(self.interval)

    def stop(self):
        self._running = False


class AutofocusThread(QtCore.QThread):
    autofocus_finished = QtCore.pyqtSignal(int)
    autofocus_failed = QtCore.pyqtSignal(str)

    def __init__(
        self,
        z_step_size,
        frame_getter=None,
        state_key=None,
        autofocus_options=None,
        parent=None,
    ):
        super().__init__(parent)
        self.z_step_size = int(z_step_size)
        self.frame_getter = frame_getter
        self.state_key = state_key
        self.autofocus_options = dict(autofocus_options or {})
        self.result_details = None

    def run(self):
        try:
            target_z = autofocus_thermal_drift(
                self.z_step_size,
                frame_getter=self.frame_getter,
                state_key=self.state_key,
                return_details=True,
                **self.autofocus_options,
            )
        except Exception as e:
            self.autofocus_failed.emit(str(e))
        else:
            if isinstance(target_z, dict):
                self.result_details = dict(target_z)
                target_z = self.result_details["z"]
            self.autofocus_finished.emit(int(target_z))


class StageMoveThread(QtCore.QThread):
    move_finished = QtCore.pyqtSignal(str, int, int)
    move_failed = QtCore.pyqtSignal(str, str)

    def __init__(
        self,
        label,
        target_x=None,
        target_y=None,
        delta_x=None,
        delta_y=None,
        position_tolerance=10,
        parent=None,
    ):
        super().__init__(parent)
        self.label = str(label)
        self.target_x = None if target_x is None else int(target_x)
        self.target_y = None if target_y is None else int(target_y)
        self.delta_x = None if delta_x is None else int(delta_x)
        self.delta_y = None if delta_y is None else int(delta_y)
        self.position_tolerance = max(0, int(position_tolerance))
        self.start_x = None
        self.start_y = None
        self.cancel_event = threading.Event()
        self.command_lock = threading.Lock()

    def run(self):
        try:
            try:
                priorII.set_standard_mode()
            except Exception:
                pass
            try:
                priorII.wait_for_stage_idle(timeout_s=2.0)
            except Exception:
                pass
            if self.target_x is None or self.target_y is None:
                if self.delta_x is None or self.delta_y is None:
                    raise ValueError("StageMoveThread requires either a target or a delta move.")
                current_x, current_y = priorII.get_xy_position(timeout_s=5.0)
                self.start_x = int(current_x)
                self.start_y = int(current_y)
                self.target_x = int(current_x + self.delta_x)
                self.target_y = int(current_y + self.delta_y)
            else:
                try:
                    current_x, current_y = priorII.get_xy_position(timeout_s=5.0)
                    self.start_x = int(current_x)
                    self.start_y = int(current_y)
                except Exception:
                    pass
            with self.command_lock:
                if self.cancel_event.is_set():
                    raise RuntimeError("Stage move cancelled.")
                priorII.move_xy_absolute(self.target_x, self.target_y, timeout_s=5.0)
            actual_x, actual_y = priorII.wait_for_xy_position(
                self.target_x,
                self.target_y,
                tolerance=self.position_tolerance,
                cancel_event=self.cancel_event,
            )
        except Exception as e:
            self.move_failed.emit(self.label, str(e))
        else:
            self.move_finished.emit(self.label, int(actual_x), int(actual_y))


class PositionMoveThread(QtCore.QThread):
    move_finished = QtCore.pyqtSignal(dict)
    move_failed = QtCore.pyqtSignal(str)

    def __init__(self, position, parent=None):
        super().__init__(parent)
        self.position = str(position)
        self.cancel_event = threading.Event()
        self.command_lock = threading.Lock()

    def run(self):
        try:
            result = move_to_position(
                self.position,
                cancel_event=self.cancel_event,
                command_lock=self.command_lock,
            )
        except Exception as exc:
            self.move_failed.emit(str(exc))
        else:
            self.move_finished.emit(result)


class App(QMainWindow):
    """Class which creates the main window of the application."""
    # load Qt designer XML .ui GUI file
    Ui_MainWindow, QtBaseClass = uic.loadUiType(UI_PATH)

    def __init__(self):

        # create application instance
        super(App, self).__init__()
        self.ui = App.Ui_MainWindow()
        self.ui.setupUi(self)

        # --- Camera streaming / recording worker ---
        # ToupcamWorker acquires frames; this worker scales preview images and
        # writes video files away from the GUI thread.
        self.video_stream_worker = VideoStreamWorker(parent=self, preview_fps=30.0)
        self.video_stream_worker.preview_ready.connect(self.on_toupcam_preview)
        self.video_stream_worker.frame_recorded.connect(self.on_video_frame_recorded)
        self.video_stream_worker.recording_started.connect(self.on_video_recording_started)
        self.video_stream_worker.recording_stopped.connect(self.on_video_recording_stopped)
        self.video_stream_worker.recording_failed.connect(self.on_video_recording_failed)
        self.video_stream_worker.recording_warning.connect(self.on_video_recording_warning)
        self.video_stream_worker.start()

        # --- Toupcam camera worker ---
        # device_index=0 means "first Toupcam found"; adjust if needed
        self.toupcam_worker = ToupcamWorker(parent=self, device_index=0)
        self.toupcam_worker.frame_ready.connect(self.on_toupcam_frame)
        self.toupcam_worker.resolutions_ready.connect(self.on_toupcam_resolutions)
        self.toupcam_worker.camera_settings_ready.connect(self.on_toupcam_camera_settings)
        self.toupcam_worker.start()

        self.ui.cameraResolutionComboBox.currentIndexChanged.connect(self.on_camera_resolution_changed)

        # --- Camera exposure/gain controls ---
        # Initialize labels with current slider values
        exp_val = self.ui.exposureSlider.value()
        self.ui.exposureValueLabel.setText(f"Exposure: {exp_val} ms")

        gain_val = self.ui.gainSlider.value()
        self.ui.gainValueLabel.setText(f"Gain: {gain_val}")

        # Connect sliders and checkbox to slots
        self.ui.exposureSlider.valueChanged.connect(self.on_exposure_slider_changed)
        self.ui.gainSlider.valueChanged.connect(self.on_gain_slider_changed)
        self.ui.autoExposureCheckBox.toggled.connect(self.on_auto_exposure_toggled)

        # --- Snapshot / recording state ---
        self._last_frame = None          # last QImage from camera
        self._last_frame_marker = None   # frame timestamp marker for autofocus/live capture
        self._last_preview_qimg = None
        self._is_recording = False
        self._video_fps = 60.0
        self._frame_index = 0
        self._recording_base = None      # base name for video + log files
        self._toupcam_resolutions = []

        self.ui.captureFrameButton.clicked.connect(self.on_capture_frame_clicked)
        self.ui.startRecordingButton.clicked.connect(self.on_start_recording_clicked)
        self.ui.stopRecordingButton.clicked.connect(self.on_stop_recording_clicked)
        
        # --- Camera Capture/output directory ---
        self.settings = QSettings("YourLab", "mini-cvd-gui")  # change names if you want
        self._capture_dir = self.settings.value("capture_dir", "", type=str)
        self._h5_base_name = self._sanitize_filename_component(
            self.settings.value("h5_base_name", "experiment_archive", type=str),
            default="experiment_archive",
        )
        
        # Wire the directory picker button
        self.ui.DirectoryPickButton.clicked.connect(self.on_pick_capture_directory)
        h5_base_edit = getattr(self.ui, "h5BaseNameLineEdit", None)
        if h5_base_edit is not None:
            h5_base_edit.setText(self._h5_base_name)
            h5_base_edit.editingFinished.connect(self.on_h5_base_name_changed)
        
        # Optional: if you have a label/lineEdit to show it, update it here
        self.ui.captureDirLineEdit.setText(self._capture_dir)

        # --- Live Plotting Timer ---
        self.plot_timer = QtCore.QTimer()
        self.plot_timer.timeout.connect(self.update_live_plot)

        # --- Schedule logging / live plot data ---
        self.schedule_log_worker = ScheduleLogWorker(parent=self)
        self.schedule_log_worker.log_started.connect(self.on_schedule_log_started)
        self.schedule_log_worker.log_stopped.connect(self.on_schedule_log_stopped)
        self.schedule_log_worker.log_error.connect(self.on_schedule_log_error)
        self.schedule_log_worker.start()
        self._schedule_positions = {
            "stage_x": "",
            "stage_y": "",
            "objective_z": "",
        }
        self.instrument_position_worker = InstrumentPositionWorker(parent=self)
        self.instrument_position_worker.positions_ready.connect(
            self.on_instrument_positions_ready
        )
        self.instrument_position_worker.status_message.connect(print)
        self.instrument_position_worker.start()
        self._sched_logging = False
        self._sched_log_path = None
        self._live_t0 = None
        self._live_yudian = {}
        self._live_alicat = {}
        self._latest_yudian_data = None
        self._latest_alicat_data = None
        self._last_hdf5_path = None
        self._reset_active_run_state()
        self._reset_live_plot_buffers()

        # ---- Matplotlib figure embedded in schedulePlotWidget ----
        self.fig = Figure()
        self.canvas = FigureCanvas(self.fig)
        layout = QtWidgets.QVBoxLayout(self.ui.schedulePlotWidget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self.ax_temp = self.fig.add_subplot(111)
        self.ax_flow = self.ax_temp.twinx()
        self._live_plot_initialized = False
        self._live_plot_lines = {}

        self.ui.tableWidget.itemChanged.connect(self.on_table_item_changed)
        self.refresh_schedule_plot_from_table()

        # Alicat background reader
        self.reader = GeneralReader(
            address=ALICAT_ADDRESS,
            port_list=[AliCat1_PORT, AliCat2_PORT, AliCat3_PORT],
            interval=1
        )
        self.reader.data_ready.connect(self.update_displays)  # Alicat only now
        self._alicat_reader_started = False

        # NEW: Yudian worker owns COMPORT and does all Yudian I/O
        self.yudian_worker = YudianWorker(COMPORT, poll_interval=1.0,
                                          alicat_address=ALICAT_ADDRESS,
                                          mfc_ports={
                                                "mfc1": AliCat1_PORT,
                                                "mfc2": AliCat2_PORT,
                                                "mfc3": AliCat3_PORT,
                                                })
        self.yudian_worker.schedule_running.connect(self.on_schedule_running)
        self.yudian_worker.schedule_finished.connect(self.on_schedule_finished)
        self.yudian_worker.schedule_video_state.connect(self.on_schedule_video_state)
        self.yudian_worker.schedule_autofocus_requested.connect(self.on_schedule_autofocus_requested)
        self.yudian_worker.data_ready.connect(self.update_displays_yudian)
        self.yudian_worker.start()
        
        # Connect PID settings menu action
        self.ui.actionPID_Settings.triggered.connect(self.open_pid_settings_dialog)

        # Connect the buttons to functions_Ar
        self.ui.Alicat1setButtonAr.clicked.connect(self.Alicat1_change_setpoint)
        self.ui.Alicat1_close_Ar_button.clicked.connect(self.Alicat1_close_full)
        # Connect the buttons to functions_H2
        self.ui.Alicat3setButtonH2.clicked.connect(self.Alicat3_change_setpoint)
        self.ui.Alicat3_close_H2_button.clicked.connect(self.Alicat3_close_full)
        # Connect the buttons to functions_O2
        self.ui.Alicat2setButtonO2.clicked.connect(self.Alicat2_change_setpoint)
        self.ui.Alicat2_close_O2_button.clicked.connect(self.Alicat2_close_full)

        # Crucible stage motor buttons
        self.ui.Crucible_in_button.clicked.connect(self.on_crucible_in_clicked)
        self.ui.Crucible_out_button.clicked.connect(self.on_crucible_out_clicked)
        self.ui.Crucible_off_button.clicked.connect(self.on_crucible_off_clicked)
        self.ui.Load_position_button.clicked.connect(self.on_load_position_clicked)
        self.ui.Growth_position_button.clicked.connect(self.on_growth_position_clicked)

        # Yudian buttons (now send requests to worker via set_SV_Ramp / build_schedule_dict)
        self.ui.Zone1_setButton.clicked.connect(lambda: self.set_SV_Ramp(COMPORT, 1))
        self.ui.Zone2_setButton.clicked.connect(lambda: self.set_SV_Ramp(COMPORT, 2))

        self.ui.Table_program_run_button.clicked.connect(lambda: self.build_schedule_dict(COMPORT))
        save_btn = getattr(self.ui, "Table_program_save_button", None)
        if save_btn is not None:
            save_btn.clicked.connect(self.on_table_program_save_clicked)
        load_btn = getattr(self.ui, "Table_program_load_button", None)
        if load_btn is not None:
            load_btn.clicked.connect(self.on_table_program_load_clicked)
        stop_btn = getattr(self.ui, "Table_program_stop_button", None)
        if stop_btn is not None:
            stop_btn.clicked.connect(self.on_table_program_stop_clicked)

        # Olympus microscope controls
        self._microscope_control_enabled = False
        self._current_objective = 6
        self._objective_step_sizes = {
            idx: {
                "coarse": 1000,
                "fine": 200,
                "autofocus": int(DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES.get(idx, 2000)),
            }
            for idx in range(1, 7)
        }
        self._objective_focus_positions = self._load_objective_focus_positions()
        self._objective_stage_offsets = self._load_objective_stage_offsets()
        self._objective_crosshair_coordinates = self._default_objective_crosshair_coordinates()
        self._crosshair_enabled = False
        self._autofocus_thread = None
        self._autofocus_running = False
        self._active_autofocus_request = None
        self._pending_schedule_autofocus = None
        self._schedule_running_active = False
        self._schedule_start_pending = False
        self._focus_maintenance_active = False
        self._latest_zone2_temperature = None
        self._temperature_focus_guide = TemperatureFocusGuide()
        self._stage_move_thread = None
        self._stage_move_running = False
        self._position_move_thread = None
        self._position_move_status = {"position": None, "state": "idle", "ready": False, "error": None}
        self._lateral_drift_active = False
        self._objective_buttons = {
            1: self.ui.Objective1_button,
            2: self.ui.Objective2_button,
            3: self.ui.Objective3_button,
            4: self.ui.Objective4_button,
            5: self.ui.Objective5_button,
            6: self.ui.Objective6_button,
        }
        self._objective_button_group = QtWidgets.QButtonGroup(self)
        self._objective_button_group.setExclusive(True)
        for idx, button in self._objective_buttons.items():
            button.setCheckable(True)
            button.setStyleSheet(
                "QPushButton { background-color: white; }"
                "QPushButton:checked { background-color: #98e6a3; }"
            )
            self._objective_button_group.addButton(button, idx)
        self._objective_button_group.buttonClicked[int].connect(self.on_objective_button_clicked)

        self.ui.Microscope_control_button.clicked.connect(self.on_microscope_control_clicked)
        self.ui.Microscope_coarse_near_button.clicked.connect(
            lambda: self.on_microscope_z_move_clicked("coarse", "near")
        )
        self.ui.Microscope_coarse_far_button.clicked.connect(
            lambda: self.on_microscope_z_move_clicked("coarse", "far")
        )
        self.ui.Microscope_fine_near_button.clicked.connect(
            lambda: self.on_microscope_z_move_clicked("fine", "near")
        )
        self.ui.Microscope_fine_far_button.clicked.connect(
            lambda: self.on_microscope_z_move_clicked("fine", "far")
        )
        self.ui.Microscope_coarse_step_box.setRange(1, 3000000)
        self.ui.Microscope_fine_step_box.setRange(1, 3000000)
        self.ui.Microscope_autofocus_step_box.setRange(1, 3000000)
        self.ui.Microscope_autofocus_button.clicked.connect(self.on_microscope_autofocus_clicked)
        self.ui.Microscope_coarse_step_box.valueChanged.connect(self.on_microscope_step_value_changed)
        self.ui.Microscope_fine_step_box.valueChanged.connect(self.on_microscope_step_value_changed)
        self.ui.Microscope_autofocus_step_box.valueChanged.connect(self.on_microscope_step_value_changed)
        self._setup_crosshair_button()

        self._microscope_widgets = [
            *self._objective_buttons.values(),
            self.ui.Microscope_coarse_near_button,
            self.ui.Microscope_coarse_far_button,
            self.ui.Microscope_fine_near_button,
            self.ui.Microscope_fine_far_button,
            self.ui.Microscope_autofocus_button,
            self.ui.Microscope_coarse_step_box,
            self.ui.Microscope_fine_step_box,
            self.ui.Microscope_autofocus_step_box,
        ]

        self._set_microscope_led(False)
        self._set_microscope_widgets_enabled(False)
        self._load_step_sizes_for_objective(self._current_objective)
        self._set_active_objective(self._current_objective)
        self._agent_chat_dock = None
        self._setup_agent_menu()
        self._control_dispatcher = None
        self._gui_bridge_server = None
        self._build_stage_controls()
        from autocvd.gui.robot_control import RobotControl, RobotDock
        self.robot_control = RobotControl(self)
        self.robot_dock = RobotDock(self.robot_control, self)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.robot_dock)
        self.menuBar().addMenu("&Robot").addAction(self.robot_dock.toggleViewAction())
        self._lateral_drift_worker = LateralDriftCompensationThread(parent=self)
        self._lateral_drift_worker.stage_move_requested.connect(
            self.on_lateral_drift_stage_move_requested
        )
        self._lateral_drift_worker.status_message.connect(
            self.on_lateral_drift_status_message
        )
        self._lateral_drift_worker.start()
        self._focus_maintenance_worker = FocusMaintenanceThread(parent=self)
        self._focus_maintenance_worker.focus_drop_detected.connect(
            self.on_focus_maintenance_requested
        )
        self._focus_maintenance_worker.status_message.connect(print)
        self._focus_maintenance_worker.start()
        QtCore.QTimer.singleShot(0, self.initialize_microscope)
        
    def start_schedule_log(self):
        if self._sched_logging:
            return
    
        out_dir = self._active_run_dir or self.raw_data_dir()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._sched_log_path = os.path.join(out_dir, f"schedule_log_{ts_str}.csv")
        self._sched_logging = True
        self._reset_live_plot_buffers()
        self.schedule_log_worker.start_log(self._sched_log_path, SCHEDULE_LOG_HEADER)
    
    def stop_schedule_log(self):
        if not self._sched_logging:
            return
        self._sched_logging = False
        self.schedule_log_worker.stop_log()
        self._sched_log_path = None

    def _reset_live_plot_buffers(self):
        self._live_t0 = None
        self._live_plot_initialized = False
        self._live_yudian = {
            "t_min": [],
            "PV_1": [],
            "SV_1": [],
            "PV_2": [],
            "SV_2": [],
        }
        self._live_alicat = {
            "t_min": [],
            "Ar_mass_flow": [],
            "H2_mass_flow": [],
            "O2_mass_flow": [],
        }

    def _setup_agent_menu(self):
        agent_menu = self.menuBar().addMenu("&Agent")
        self.actionOpenAgentChat = QtWidgets.QAction("Open Chat", self)
        self.actionOpenAgentChat.triggered.connect(self.open_agent_chat)
        agent_menu.addAction(self.actionOpenAgentChat)

    def open_agent_chat(self):
        if self._agent_chat_dock is None:
            try:
                from autocvd.bridge import InProcessGuiControlClient
                from autocvd.gui.chat_dock import AgentChatDock

                if self._control_dispatcher is None:
                    raise RuntimeError("The GUI control dispatcher is unavailable.")
                control_system = InProcessGuiControlClient(self._control_dispatcher)
                self._agent_chat_dock = AgentChatDock(self, system=control_system)
                self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self._agent_chat_dock)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Agent Chat",
                    f"Unable to open the agent chat.\n\n{exc}",
                )
                return
        self._agent_chat_dock.show()
        self._agent_chat_dock.raise_()

    def _relative_minutes(self, t_perf_s):
        try:
            t_perf_s = float(t_perf_s)
        except Exception:
            return None

        if self._live_t0 is None:
            self._live_t0 = t_perf_s
        return (t_perf_s - self._live_t0) / 60.0

    def _as_float_or_none(self, value):
        try:
            return float(value)
        except Exception:
            return None

    def _enqueue_schedule_row(self, row):
        if self._sched_logging and self.schedule_log_worker is not None:
            row = list(row)
            row[3:3] = [
                self._schedule_positions.get("stage_x", ""),
                self._schedule_positions.get("stage_y", ""),
                self._schedule_positions.get("objective_z", ""),
            ]
            self.schedule_log_worker.write_row(row)

    @QtCore.pyqtSlot(dict)
    def on_instrument_positions_ready(self, positions):
        for key in ("stage_x", "stage_y", "objective_z"):
            if key in positions:
                self._schedule_positions[key] = int(positions[key])

    def _append_live_alicat(self, data):
        t_min = self._relative_minutes(data.get("t_perf_s", ""))
        if t_min is None:
            return

        al = data.get("alicat", {})
        a1 = al.get(AliCat1_PORT, {})
        a2 = al.get(AliCat2_PORT, {})
        a3 = al.get(AliCat3_PORT, {})

        self._live_alicat["t_min"].append(t_min)
        self._live_alicat["Ar_mass_flow"].append(self._as_float_or_none(a2.get("Standard (Mass) Flow", "")))
        self._live_alicat["O2_mass_flow"].append(self._as_float_or_none(a3.get("Standard (Mass) Flow", "")))
        self._live_alicat["H2_mass_flow"].append(self._as_float_or_none(a1.get("Standard (Mass) Flow", "")))

    def _append_live_yudian(self, data):
        t_min = self._relative_minutes(data.get("t_perf_s", ""))
        if t_min is None:
            return

        self._live_yudian["t_min"].append(t_min)
        for key in ("PV_1", "SV_1", "PV_2", "SV_2"):
            self._live_yudian[key].append(self._as_float_or_none(data.get(key, "")))

    def _setup_live_plot_artists(self):
        self.ax_temp.clear()
        self.ax_flow.clear()

        for leg in list(self.fig.legends):
            leg.remove()

        self._live_plot_lines = {}
        temp_series = [
            ("PV_1", "Z1", "red", "-"),
            ("SV_1", "Z1 SP", "red", "--"),
            ("PV_2", "Z2", "orange", "-"),
            ("SV_2", "Z2 SP", "orange", "--"),
        ]
        flow_series = [
            ("Ar_mass_flow", "Ar", "purple", "-"),
            ("H2_mass_flow", "H2", "green", "-"),
            ("O2_mass_flow", "O2", "blue", "-"),
        ]

        for key, label, color, style in temp_series:
            line, = self.ax_temp.plot([], [], label=label, color=color, linestyle=style)
            self._live_plot_lines[key] = line

        for key, label, color, style in flow_series:
            line, = self.ax_flow.plot([], [], label=label, color=color, linestyle=style)
            self._live_plot_lines[key] = line

        self.ax_temp.set_xlabel("Time (min)", fontsize=9)
        self.ax_temp.set_ylabel("Temp (C)", fontsize=9)
        self.ax_flow.set_ylabel("Flow (sccm)", fontsize=9)
        self.ax_temp.grid(True, alpha=0.2)
        self.ax_temp.yaxis.set_label_position("left")
        self.ax_temp.yaxis.tick_left()
        self.ax_flow.yaxis.set_label_position("right")
        self.ax_flow.yaxis.tick_right()

        handles = [line for line in self._live_plot_lines.values()]
        labels = [line.get_label() for line in handles]
        self.fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            ncol=4,
            fontsize=7,
            frameon=False,
        )
        self.fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.90)
        self._live_plot_initialized = True

    def _reset_active_run_state(self):
        self._active_run_dir = None
        self._active_run_recipe_path = None
        self._active_run_recipe_payload = None
        self._active_run_metadata = []
        self._active_run_video_metadata = {}
        self._active_run_cleanup_pending = False
        self._active_run_export_pending = False
        self._active_run_hdf5_path = None
        self._active_run_stem = None
        self._run_schedule_log_open = False
        self._run_video_open = False

    def _metadata_table_headers(self):
        table = getattr(self.ui, "metadataTable", None)
        if table is None:
            return []

        headers = []
        for col in range(table.columnCount()):
            item = table.horizontalHeaderItem(col)
            headers.append(item.text() if item is not None else f"col_{col}")
        return headers

    def _serialize_metadata_table(self):
        table = getattr(self.ui, "metadataTable", None)
        if table is None:
            return []

        rows = []
        for row in range(table.rowCount()):
            header_item = table.verticalHeaderItem(row)
            key = header_item.text().strip() if header_item is not None else f"metadata_{row + 1}"
            value_item = table.item(row, 0)
            notes_item = table.item(row, 1) if table.columnCount() > 1 else None
            rows.append(
                {
                    "key": key,
                    "value": value_item.text().strip() if value_item is not None else "",
                    "unit_or_notes": notes_item.text().strip() if notes_item is not None else "",
                }
            )
        return rows

    def _apply_metadata_table_rows(self, rows):
        table = getattr(self.ui, "metadataTable", None)
        if table is None:
            return

        original_row_count = table.rowCount()
        normalized_rows = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Metadata rows must be dictionaries.")
            normalized_rows.append(
                {
                    "key": "" if row.get("key") is None else str(row.get("key")).strip(),
                    "value": "" if row.get("value") is None else str(row.get("value")).strip(),
                    "unit_or_notes": (
                        "" if row.get("unit_or_notes") is None else str(row.get("unit_or_notes")).strip()
                    ),
                }
            )

        existing_headers = []
        header_map = {}
        for row_index in range(original_row_count):
            header_item = table.verticalHeaderItem(row_index)
            header_text = header_item.text().strip() if header_item is not None else ""
            existing_headers.append(header_text)
            if header_text and header_text not in header_map:
                header_map[header_text] = row_index

        blocker = QtCore.QSignalBlocker(table)
        try:
            table.clearContents()
            table.setRowCount(max(original_row_count, len(normalized_rows)))
            used_rows = set()
            next_extra_row = original_row_count

            for entry in normalized_rows:
                key = entry["key"]
                row_index = header_map.get(key)
                if row_index is None or row_index in used_rows:
                    row_index = next_extra_row
                    next_extra_row += 1
                    if row_index >= table.rowCount():
                        table.setRowCount(row_index + 1)
                    table.setVerticalHeaderItem(row_index, QtWidgets.QTableWidgetItem(key or f"metadata {row_index + 1}"))

                used_rows.add(row_index)

                if row_index < len(existing_headers) and existing_headers[row_index]:
                    header_item = table.verticalHeaderItem(row_index)
                    if header_item is None:
                        table.setVerticalHeaderItem(row_index, QtWidgets.QTableWidgetItem(existing_headers[row_index]))
                    else:
                        header_item.setText(existing_headers[row_index])

                value = entry["value"]
                notes = entry["unit_or_notes"]
                if value != "":
                    table.setItem(row_index, 0, QtWidgets.QTableWidgetItem(value))
                if table.columnCount() > 1 and notes != "":
                    table.setItem(row_index, 1, QtWidgets.QTableWidgetItem(notes))
        finally:
            del blocker

    def _sanitize_filename_component(self, value, *, default: str):
        text = "" if value is None else str(value).strip()
        if text.lower().endswith(".h5"):
            text = text[:-3]
        text = re.sub(r"\s+", "_", text)
        text = re.sub(r"[^A-Za-z0-9._-]", "_", text)
        text = text.strip("._-")
        return text or default

    def _current_h5_base_name(self):
        widget = getattr(self.ui, "h5BaseNameLineEdit", None)
        raw_value = widget.text() if widget is not None else self._h5_base_name
        return self._sanitize_filename_component(raw_value, default="experiment_archive")

    def _current_camera_resolution(self):
        combo = getattr(self.ui, "cameraResolutionComboBox", None)
        if combo is None:
            return None

        index = combo.currentIndex()
        if 0 <= index < len(self._toupcam_resolutions):
            resolution = olympus_microscope.normalize_camera_resolution(
                self._toupcam_resolutions[index]
            )
            if resolution is not None:
                return resolution

        return olympus_microscope.normalize_camera_resolution(combo.currentText())

    def _build_active_video_metadata(self, *, resolution=None):
        active_objective = int(getattr(self, "_current_objective", 0) or 0)
        normalized_resolution = olympus_microscope.normalize_camera_resolution(resolution)
        if normalized_resolution is None:
            normalized_resolution = self._current_camera_resolution()

        metadata = {
            "active_objective": active_objective,
            "pixel_scale_units": "pixels_per_micron",
        }

        if normalized_resolution is not None:
            width, height = normalized_resolution
            metadata["camera_resolution"] = f"{width}x{height}"
            metadata["camera_resolution_width"] = int(width)
            metadata["camera_resolution_height"] = int(height)
        else:
            metadata["camera_resolution"] = "n/a"

        pixel_scale = olympus_microscope.get_objective_pixel_scale(
            active_objective,
            normalized_resolution,
        )
        metadata["objective_pixels_per_micron"] = (
            float(pixel_scale) if pixel_scale is not None else "n/a"
        )
        return metadata

    def _create_recipe_run_paths(self):
        output_dir = self.data_dir()
        raw_root = self.raw_data_dir()
        base_name = self._current_h5_base_name()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        for suffix in range(1000):
            stem = f"{base_name}_{ts_str}" if suffix == 0 else f"{base_name}_{ts_str}_{suffix:02d}"
            run_dir = os.path.join(raw_root, stem)
            h5_path = os.path.join(output_dir, f"{stem}.h5")
            if not os.path.exists(run_dir) and not os.path.exists(h5_path):
                os.makedirs(run_dir, exist_ok=False)
                return run_dir, h5_path, stem

        raise RuntimeError("Unable to allocate unique raw-data and HDF5 output paths.")

    def _prepare_recipe_run_outputs(self, schedule):
        run_dir, h5_path, run_stem = self._create_recipe_run_paths()
        metadata_rows = self._serialize_metadata_table()
        video_metadata = self._build_active_video_metadata()
        recipe_path = os.path.join(run_dir, f"recipe_{run_stem}.json")
        payload = {
            "format": "autocvd_recipe_run_v1",
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "columns": self._table_headers(),
            "rows": self._serialize_schedule_table(),
            "schedule": dict(schedule),
            "metadata_columns": self._metadata_table_headers(),
            "metadata_rows": metadata_rows,
            "video_metadata": dict(video_metadata),
        }

        self._active_run_recipe_payload = payload
        with open(recipe_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        self._active_run_dir = run_dir
        self._active_run_recipe_path = recipe_path
        self._active_run_metadata = metadata_rows
        self._active_run_video_metadata = dict(video_metadata)
        self._active_run_cleanup_pending = False
        self._active_run_export_pending = False
        self._active_run_hdf5_path = h5_path
        self._active_run_stem = run_stem
        self._run_schedule_log_open = False
        self._run_video_open = False
        return run_dir, h5_path

    def _ensure_active_run_recipe_file(self):
        if not self._active_run_recipe_path or self._active_run_recipe_payload is None:
            return
        if os.path.exists(self._active_run_recipe_path):
            return

        recipe_dir = os.path.dirname(self._active_run_recipe_path)
        if recipe_dir:
            os.makedirs(recipe_dir, exist_ok=True)

        with open(self._active_run_recipe_path, "w", encoding="utf-8") as f:
            json.dump(self._active_run_recipe_payload, f, indent=2)

    def _maybe_finalize_recipe_hdf5(self):
        if not self._active_run_cleanup_pending or not self._active_run_dir:
            return

        if self._run_schedule_log_open or self._run_video_open:
            return

        if self._active_run_export_pending:
            try:
                self._ensure_active_run_recipe_file()
                h5_path = create_h5_from_saved_files(
                    self._active_run_dir,
                    self._active_run_metadata,
                    output_path=self._active_run_hdf5_path,
                    recipe_payload=self._active_run_recipe_payload,
                    recipe_filename=os.path.basename(self._active_run_recipe_path)
                    if self._active_run_recipe_path
                    else None,
                    video_metadata=self._active_run_video_metadata,
                )
            except Exception as exc:
                print(
                    f"[HDF5 ERROR] Failed to create the final recipe archive for "
                    f"{self._active_run_dir}: {exc}"
                )
            else:
                self._active_run_hdf5_path = str(h5_path)
                self._last_hdf5_path = str(h5_path)
                print(f"[HDF5] Created final recipe archive: {h5_path}")

        self._reset_active_run_state()

    @QtCore.pyqtSlot(str)
    def on_schedule_log_started(self, path: str):
        print(f"[LOG] Schedule log started: {path}")
        if self._active_run_dir:
            self._run_schedule_log_open = True

    @QtCore.pyqtSlot(str)
    def on_schedule_log_stopped(self, path: str):
        print(f"[LOG] Schedule log closed: {path}")
        if self._active_run_dir or self._active_run_cleanup_pending:
            self._run_schedule_log_open = False
            self._maybe_finalize_recipe_hdf5()

    @QtCore.pyqtSlot(str)
    def on_schedule_log_error(self, message: str):
        print(message)
    
    @QtCore.pyqtSlot(bool)
    def on_schedule_running(self, running: bool):
        self._schedule_running_active = bool(running)
        self._schedule_start_pending = False
        if running:
            self._pending_schedule_autofocus = None
            self._temperature_focus_guide.reset(self._latest_zone2_temperature)
            self.instrument_position_worker.start_polling(
                read_objective_z=self._microscope_control_enabled
            )
            self._start_lateral_drift_compensation()
            self._start_focus_maintenance()
            self.start_schedule_log()
            self.plot_timer.start(1000)  # Update plot every 1 second
        else:
            self._pending_schedule_autofocus = None
            self._temperature_focus_guide.reset()
            self._stop_lateral_drift_compensation()
            self._stop_focus_maintenance()
            self.instrument_position_worker.stop_polling()
            self.plot_timer.stop()
            self.stop_schedule_log()
            if self._is_recording:
                self.on_stop_recording_clicked()
            # Revert plot to show the planned schedule from the table
            self.refresh_schedule_plot_from_table()

    @QtCore.pyqtSlot(bool, str)
    def on_schedule_finished(self, success: bool, message: str):
        self._schedule_start_pending = False
        print(f"[SCHED] {message}")
        self._active_run_cleanup_pending = bool(self._active_run_dir)
        self._active_run_export_pending = bool(success and self._active_run_dir)
        self._maybe_finalize_recipe_hdf5()
        
    @QtCore.pyqtSlot(bool, int)
    def on_schedule_video_state(self, enabled: bool, step: int):
        if enabled:
            if not self._is_recording:
                print(f"[SCHED] Video ON at step {step}")
                self.on_start_recording_clicked()
        else:
            if self._is_recording:
                print(f"[SCHED] Video OFF at step {step}")
                self.on_stop_recording_clicked()
                
    def open_pid_settings_dialog(self):
        """
        Open the PID settings dialog for both controllers.
        """
        dlg = PIDSettingsDialog(self, yudian_worker=self.yudian_worker)
        dlg.exec_()

    def data_dir(self, default_only: bool = False):
        """
        If user picked a directory, use it.
        Otherwise, return ./data next to this script (and create it).
        """
        if not default_only and getattr(self, "_capture_dir", ""):
            os.makedirs(self._capture_dir, exist_ok=True)
            return self._capture_dir
    
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(base_dir, "data")
        os.makedirs(data_path, exist_ok=True)
        return data_path

    def raw_data_dir(self):
        raw_path = os.path.join(self.data_dir(), "raw_data")
        os.makedirs(raw_path, exist_ok=True)
        return raw_path

    def recipe_dir(self):
        base = self.data_dir(default_only=True)
        recipe_path = os.path.join(base, "recipes")
        os.makedirs(recipe_path, exist_ok=True)
        return recipe_path

    #% Alicat functions
    def Alicat1_change_setpoint(self):
        setpoint = self.ui.Alicat1SpinboxAr.value()
        msg = 'as' + str(round(setpoint, 2))
        while True:
            try:
                Alicat_comm.command(msg, ALICAT_ADDRESS, AliCat1_PORT)
            except Exception:
                continue
            break

    def Alicat1_close_full(self):
        Alicat_comm.command('as0', ALICAT_ADDRESS, AliCat1_PORT)

    def Alicat2_change_setpoint(self):
        setpoint = self.ui.Alicat2SpinboxO2.value()
        msg = 'as' + str(round(setpoint, 2))
        # print(msg)
        while True:
            try:
                Alicat_comm.command(msg, ALICAT_ADDRESS, AliCat2_PORT)
            except Exception:
                continue
            break

    def Alicat2_close_full(self):
        Alicat_comm.command('as0', ALICAT_ADDRESS, AliCat2_PORT)

    def Alicat3_change_setpoint(self):
        setpoint = self.ui.Alicat3SpinboxH2.value()
        msg = 'as' + str(round(setpoint, 2))
        # print(msg)
        while True:
            try:
                Alicat_comm.command(msg, ALICAT_ADDRESS, AliCat3_PORT)
            except Exception:
                continue
            break

    def Alicat3_close_full(self):
        Alicat_comm.command('as0', ALICAT_ADDRESS, AliCat3_PORT)

    def on_crucible_in_clicked(self):
        if self._stage_move_running:
            print("[MOTOR] Position move in progress.")
            return
        try:
            self._position_move_status = {"position": None, "ready": False, "state": "unknown"}
            smart_motor.crucible_in()
            print("[MOTOR] Crucible IN command sent.")
        except Exception as e:
            print(f"[MOTOR ERROR] Crucible IN failed: {e}")

    def on_crucible_out_clicked(self):
        if self._stage_move_running:
            print("[MOTOR] Position move in progress.")
            return
        try:
            self._position_move_status = {"position": None, "ready": False, "state": "unknown"}
            smart_motor.crucible_out()
            print("[MOTOR] Crucible OUT command sent.")
        except Exception as e:
            print(f"[MOTOR ERROR] Crucible OUT failed: {e}")

    def on_crucible_off_clicked(self):
        if getattr(self, "robot_control", None) is not None and self.robot_control.motion_blocked:
            return self.robot_control.stop()
        thread = self._position_move_thread or self._stage_move_thread
        result = stop_position_motion(
            cancel_event=thread.cancel_event if thread is not None else None,
            command_lock=thread.command_lock if thread is not None else None,
        )
        self._position_move_status = {
            **self._position_move_status,
            "state": "error" if result["errors"] else "stopping" if thread is not None else "stopped",
            "ready": False,
            "error": "; ".join(result["errors"]) if result["errors"] else None,
        }
        if result["errors"]:
            print(f"[MOTOR ERROR] OFF failed: {'; '.join(result['errors'])}")
        else:
            print("[MOTOR] Prior controlled stop and crucible OFF sent.")
        return result

    def start_position_move(self, position):
        if self._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        if self._schedule_running_active or self._schedule_start_pending:
            raise RuntimeError("A recipe is active or waiting to start.")
        if position == "growth":
            try:
                require_verified_z2_center()
            except RuntimeError as exc:
                self._position_move_status = {
                    "position": position, "state": "error", "ready": False, "error": str(exc)
                }
                raise
        thread = PositionMoveThread(position, parent=self)
        thread.move_finished.connect(self.on_position_move_finished)
        thread.move_failed.connect(self.on_position_move_failed)
        self._position_move_thread = thread
        self._position_move_status = {"position": position, "state": "moving", "ready": False, "error": None}
        self._set_stage_move_running(True, label=position)
        thread.start()
        return dict(self._position_move_status)

    def on_load_position_clicked(self):
        try:
            self.start_position_move("load")
        except Exception as exc:
            print(f"[POSITION ERROR] Load position failed: {exc}")

    def on_growth_position_clicked(self):
        try:
            self.start_position_move("growth")
        except Exception as exc:
            print(f"[POSITION ERROR] Growth position failed: {exc}")

    @QtCore.pyqtSlot(dict)
    def on_position_move_finished(self, result):
        thread = self._position_move_thread
        self._position_move_thread = None
        self._set_stage_move_running(False)
        if thread is not None:
            thread.deleteLater()
        if thread is not None and thread.cancel_event.is_set():
            if self._position_move_status["state"] != "error":
                self._position_move_status = {**self._position_move_status, "state": "stopped", "ready": False, "error": "Position move cancelled."}
            return
        self._schedule_positions["stage_x"] = result["x"]
        self._schedule_positions["stage_y"] = result["y"]
        self._position_move_status = {**result, "state": "ready", "error": None}
        print(f"[POSITION] {result['position'].title()} position ready at X={result['x']}, Y={result['y']}.")

    @QtCore.pyqtSlot(str)
    def on_position_move_failed(self, message):
        thread = self._position_move_thread
        self._position_move_thread = None
        self._set_stage_move_running(False)
        if thread is not None:
            thread.deleteLater()
        if self._position_move_status["state"] != "error":
            state = "stopped" if "cancelled" in message.lower() else "error"
            self._position_move_status = {**self._position_move_status, "state": state, "ready": False, "error": message}
        print(f"[POSITION ERROR] {message}")

    def _set_microscope_led(self, enabled):
        color = "#2ecc71" if enabled else "#7f8c8d"
        self.ui.Microscope_control_led.setStyleSheet(
            "border: 1px solid #3f3f3f; "
            "border-radius: 8px; "
            f"background-color: {color};"
        )

    def _set_microscope_widgets_enabled(self, enabled):
        for widget in self._microscope_widgets:
            widget.setEnabled(enabled)

    def _store_step_sizes_for_current_objective(self):
        if self._current_objective not in self._objective_step_sizes:
            return

        self._objective_step_sizes[self._current_objective] = {
            "coarse": int(self.ui.Microscope_coarse_step_box.value()),
            "fine": int(self.ui.Microscope_fine_step_box.value()),
            "autofocus": int(self.ui.Microscope_autofocus_step_box.value()),
        }

    def _load_step_sizes_for_objective(self, objective):
        objective = int(objective)
        sizes = self._objective_step_sizes.get(
            objective,
            {
                "coarse": 1000,
                "fine": 200,
                "autofocus": int(DEFAULT_OBJECTIVE_AUTOFOCUS_STEP_SIZES.get(objective, 2000)),
            },
        )
        blockers = [
            QtCore.QSignalBlocker(self.ui.Microscope_coarse_step_box),
            QtCore.QSignalBlocker(self.ui.Microscope_fine_step_box),
            QtCore.QSignalBlocker(self.ui.Microscope_autofocus_step_box),
        ]

        try:
            self.ui.Microscope_coarse_step_box.setValue(int(sizes["coarse"]))
            self.ui.Microscope_fine_step_box.setValue(int(sizes["fine"]))
            self.ui.Microscope_autofocus_step_box.setValue(int(sizes["autofocus"]))
        finally:
            del blockers

    def _default_objective_focus_positions(self):
        return {
            idx: int(DEFAULT_OBJECTIVE_FOCUS_POSITION)
            for idx in range(1, 7)
        }

    def _default_objective_stage_offsets(self):
        return {
            idx: {
                "x": int(OBJECTIVE_STAGE_OFFSET_TEMPLATE.get(idx, (0, 0))[0]),
                "y": int(OBJECTIVE_STAGE_OFFSET_TEMPLATE.get(idx, (0, 0))[1]),
            }
            for idx in range(1, 7)
        }

    def _default_objective_crosshair_coordinates(self):
        return {
            idx: {
                "x": self._clamp_relative_coordinate(
                    OBJECTIVE_CROSSHAIR_COORDINATES.get(idx, (0.5, 0.5))[0]
                ),
                "y": self._clamp_relative_coordinate(
                    OBJECTIVE_CROSSHAIR_COORDINATES.get(idx, (0.5, 0.5))[1]
                ),
            }
            for idx in range(1, 7)
        }

    def _clamp_relative_coordinate(self, value):
        try:
            return max(0.0, min(1.0, float(value)))
        except Exception:
            return 0.5

    def _load_objective_focus_positions(self):
        defaults = self._default_objective_focus_positions()
        raw = self.settings.value("microscope_focus_positions", "", type=str)
        if not raw:
            return defaults

        try:
            loaded = json.loads(raw)
        except Exception:
            return defaults

        result = dict(defaults)
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                try:
                    idx = int(key)
                    if idx in result:
                        result[idx] = int(value)
                except Exception:
                    continue

        return migrate_objective_focus_positions(result, OBJECTIVE_FOCUS_TEMPLATE)

    def _save_objective_focus_positions(self):
        payload = {
            str(idx): int(pos)
            for idx, pos in sorted(self._objective_focus_positions.items())
        }
        self.settings.setValue("microscope_focus_positions", json.dumps(payload))

    def _load_objective_stage_offsets(self):
        defaults = self._default_objective_stage_offsets()
        raw = self.settings.value("microscope_stage_offsets", "", type=str)
        if not raw:
            payload = {
                str(idx): {"x": int(offset["x"]), "y": int(offset["y"])}
                for idx, offset in sorted(defaults.items())
            }
            self.settings.setValue("microscope_stage_offsets", json.dumps(payload))
            return defaults

        try:
            loaded = json.loads(raw)
        except Exception:
            payload = {
                str(idx): {"x": int(offset["x"]), "y": int(offset["y"])}
                for idx, offset in sorted(defaults.items())
            }
            self.settings.setValue("microscope_stage_offsets", json.dumps(payload))
            return defaults

        result = dict(defaults)
        migrated = False
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                try:
                    idx = int(key)
                    if idx not in result:
                        continue

                    if isinstance(value, dict):
                        x_val = int(value.get("x", result[idx]["x"]))
                        y_val = int(value.get("y", result[idx]["y"]))
                    elif isinstance(value, (list, tuple)) and len(value) >= 2:
                        x_val = int(value[0])
                        y_val = int(value[1])
                    else:
                        continue

                    result[idx] = {"x": x_val, "y": y_val}
                except Exception:
                    continue

        result, migrated = migrate_objective_stage_offsets(result, defaults)

        if migrated:
            payload = {
                str(idx): {"x": int(offset["x"]), "y": int(offset["y"])}
                for idx, offset in sorted(result.items())
            }
            self.settings.setValue("microscope_stage_offsets", json.dumps(payload))

        return result

    def _save_objective_stage_offsets(self):
        payload = {
            str(idx): {"x": int(offset["x"]), "y": int(offset["y"])}
            for idx, offset in sorted(self._objective_stage_offsets.items())
        }
        self.settings.setValue("microscope_stage_offsets", json.dumps(payload))

    def _get_objective_focus_target(self, objective):
        objective = int(objective)
        return int(self._objective_focus_positions.get(objective, DEFAULT_OBJECTIVE_FOCUS_POSITION))

    def _get_objective_stage_offset(self, objective):
        objective = int(objective)
        defaults = self._default_objective_stage_offsets()
        offset = self._objective_stage_offsets.get(objective, defaults.get(objective, {"x": 0, "y": 0}))
        return {
            "x": int(offset.get("x", 0)),
            "y": int(offset.get("y", 0)),
        }

    def _get_objective_crosshair_coordinate(self, objective):
        objective = int(objective)
        default_coordinate = {"x": 0.5, "y": 0.5}
        coordinate = self._objective_crosshair_coordinates.get(objective, default_coordinate)
        return {
            "x": self._clamp_relative_coordinate(coordinate.get("x", default_coordinate["x"])),
            "y": self._clamp_relative_coordinate(coordinate.get("y", default_coordinate["y"])),
        }

    def _setup_crosshair_button(self):
        button = getattr(self.ui, "CrosshairpushButton", None)
        if button is None:
            button = QtWidgets.QPushButton(self.ui.centralwidget)
            button.setObjectName("CrosshairpushButton")
            button.setGeometry(QtCore.QRect(1790, 550, 75, 23))
            button.setText("Crosshair")
            button.show()
            self.ui.CrosshairpushButton = button

        button.setCheckable(True)
        button.setChecked(self._crosshair_enabled)
        button.setToolTip("Toggle the objective-specific camera crosshair overlay.")
        button.setStyleSheet(
            "QPushButton { background-color: white; }"
            "QPushButton:checked { background-color: #98e6a3; }"
        )
        button.toggled.connect(self.on_crosshair_toggled)

    def _draw_crosshair(self, qimg):
        if (
            not self._crosshair_enabled
            or qimg is None
            or qimg.isNull()
            or qimg.width() <= 0
            or qimg.height() <= 0
        ):
            return qimg

        image = qimg.copy()
        coordinate = self._get_objective_crosshair_coordinate(self._current_objective)
        x = int(round(coordinate["x"] * max(0, image.width() - 1)))
        y = int(round(coordinate["y"] * max(0, image.height() - 1)))

        painter = QtGui.QPainter(image)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
            shadow_pen = QtGui.QPen(QtGui.QColor(*CROSSHAIR_SHADOW_COLOR_RGBA))
            shadow_pen.setWidth(CROSSHAIR_SHADOW_LINE_WIDTH)
            painter.setPen(shadow_pen)
            painter.drawLine(x, 0, x, image.height() - 1)
            painter.drawLine(0, y, image.width() - 1, y)

            crosshair_pen = QtGui.QPen(QtGui.QColor(*CROSSHAIR_COLOR_RGBA))
            crosshair_pen.setWidth(CROSSHAIR_LINE_WIDTH)
            painter.setPen(crosshair_pen)
            painter.drawLine(x, 0, x, image.height() - 1)
            painter.drawLine(0, y, image.width() - 1, y)
        finally:
            painter.end()

        return image

    def _refresh_camera_preview(self):
        if self._last_preview_qimg is None:
            return

        label = self.ui.cameraLabel
        if label is None:
            return

        label.setPixmap(QtGui.QPixmap.fromImage(self._draw_crosshair(self._last_preview_qimg)))

    def _reanchor_objective_focus_positions(self, focused_objective, focused_z):
        focused_objective = int(focused_objective)
        focused_z = int(focused_z)

        template_focus = OBJECTIVE_FOCUS_TEMPLATE.get(
            focused_objective,
            DEFAULT_OBJECTIVE_FOCUS_POSITION,
        )
        delta = focused_z - int(template_focus)

        for objective in range(1, 7):
            base = OBJECTIVE_FOCUS_TEMPLATE.get(objective, DEFAULT_OBJECTIVE_FOCUS_POSITION)
            self._objective_focus_positions[objective] = int(base + delta)

        self._save_objective_focus_positions()

    def _move_microscope_to_default_z(self):
        target_z = self._get_objective_focus_target(self._current_objective)
        olympus_microscope.move_z_absolute(target_z)
        olympus_microscope.wait_for_z_position(target_z)
        return target_z

    def _build_stage_controls(self):
        existing_group = getattr(self.ui, "Microscope_stage_group", None)
        if existing_group is not None:
            self.stage_group = existing_group
            self.stage_step_value_label = self.ui.Stage_step_value_label
            self.stage_step_slider = self.ui.Stage_step_slider
            self.stage_up_button = self.ui.Stage_up_button
            self.stage_left_button = self.ui.Stage_left_button
            self.stage_right_button = self.ui.Stage_right_button
            self.stage_down_button = self.ui.Stage_down_button
            self.stage_go_z2_center_button = self.ui.Stage_go_Z2_center_button
            self.stage_go_z1_center_button = self.ui.Stage_go_Z1_center_button
            self.stage_out_button = self.ui.Stage_out_button

            self.stage_step_slider.setRange(STAGE_STEP_SIZE_MIN, STAGE_STEP_SIZE_MAX)
            self.stage_step_slider.setPageStep(100)
            self.stage_step_slider.valueChanged.connect(self.on_stage_step_size_changed)
            self.stage_up_button.clicked.connect(lambda: self.on_stage_nudge_clicked("up"))
            self.stage_left_button.clicked.connect(lambda: self.on_stage_nudge_clicked("left"))
            self.stage_right_button.clicked.connect(lambda: self.on_stage_nudge_clicked("right"))
            self.stage_down_button.clicked.connect(lambda: self.on_stage_nudge_clicked("down"))
            self.stage_go_z2_center_button.clicked.connect(self.on_stage_go_z2_center_clicked)
            self.stage_go_z1_center_button.clicked.connect(self.on_stage_go_z1_center_clicked)
            self.stage_out_button.clicked.connect(self.on_stage_out_clicked)
            self.on_stage_step_size_changed(self.stage_step_slider.value())
            return

        self.stage_group = QtWidgets.QGroupBox(self.ui.centralwidget)
        self.stage_group.setObjectName("Microscope_stage_group")
        self.stage_group.setGeometry(QtCore.QRect(1060, 875, 841, 70))
        stage_font = QtGui.QFont("Arial", 12)
        self.stage_group.setFont(stage_font)
        self.stage_group.setStyleSheet("background-color: white;")
        self.stage_group.setTitle("Microscope Stage")

        self.stage_step_value_label = QtWidgets.QLabel(self.stage_group)
        self.stage_step_value_label.setGeometry(QtCore.QRect(10, 30, 88, 18))
        self.stage_step_value_label.setFont(QtGui.QFont("Arial", 10))

        self.stage_step_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.stage_group)
        self.stage_step_slider.setObjectName("Stage_step_slider")
        self.stage_step_slider.setGeometry(QtCore.QRect(104, 28, 115, 22))
        self.stage_step_slider.setRange(STAGE_STEP_SIZE_MIN, STAGE_STEP_SIZE_MAX)
        self.stage_step_slider.setValue(STAGE_STEP_SIZE_DEFAULT)
        self.stage_step_slider.setPageStep(100)
        self.stage_step_slider.valueChanged.connect(self.on_stage_step_size_changed)

        move_btn_font = QtGui.QFont("Arial", 11)
        move_btn_font.setBold(True)

        self.stage_up_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_up_button.setObjectName("Stage_up_button")
        self.stage_up_button.setGeometry(QtCore.QRect(222, 24, 55, 30))
        self.stage_up_button.setFont(move_btn_font)
        self.stage_up_button.setText("Up")
        self.stage_up_button.clicked.connect(lambda: self.on_stage_nudge_clicked("up"))

        self.stage_left_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_left_button.setObjectName("Stage_left_button")
        self.stage_left_button.setGeometry(QtCore.QRect(280, 24, 55, 30))
        self.stage_left_button.setFont(move_btn_font)
        self.stage_left_button.setText("Left")
        self.stage_left_button.clicked.connect(lambda: self.on_stage_nudge_clicked("left"))

        self.stage_right_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_right_button.setObjectName("Stage_right_button")
        self.stage_right_button.setGeometry(QtCore.QRect(338, 24, 55, 30))
        self.stage_right_button.setFont(move_btn_font)
        self.stage_right_button.setText("Right")
        self.stage_right_button.clicked.connect(lambda: self.on_stage_nudge_clicked("right"))

        self.stage_down_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_down_button.setObjectName("Stage_down_button")
        self.stage_down_button.setGeometry(QtCore.QRect(396, 24, 55, 30))
        self.stage_down_button.setFont(move_btn_font)
        self.stage_down_button.setText("Down")
        self.stage_down_button.clicked.connect(lambda: self.on_stage_nudge_clicked("down"))

        self.stage_go_z2_center_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_go_z2_center_button.setObjectName("Stage_go_Z2_center_button")
        self.stage_go_z2_center_button.setGeometry(QtCore.QRect(460, 24, 100, 30))
        btn_font = QtGui.QFont("Arial", 11)
        btn_font.setBold(True)
        self.stage_go_z2_center_button.setFont(btn_font)
        self.stage_go_z2_center_button.setText("Go Z2 Center")
        self.stage_go_z2_center_button.clicked.connect(self.on_stage_go_z2_center_clicked)

        self.stage_go_z1_center_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_go_z1_center_button.setObjectName("Stage_go_Z1_center_button")
        self.stage_go_z1_center_button.setGeometry(QtCore.QRect(564, 24, 100, 30))
        self.stage_go_z1_center_button.setFont(btn_font)
        self.stage_go_z1_center_button.setText("Go Z1 Center")
        self.stage_go_z1_center_button.clicked.connect(self.on_stage_go_z1_center_clicked)
        self.stage_out_button = QtWidgets.QPushButton(self.stage_group)
        self.stage_out_button.setObjectName("Stage_out_button")
        self.stage_out_button.setGeometry(QtCore.QRect(668, 24, 100, 30))
        self.stage_out_button.setFont(btn_font)
        self.stage_out_button.setText("Stage Out")
        self.stage_out_button.clicked.connect(self.on_stage_out_clicked)
        self.on_stage_step_size_changed(self.stage_step_slider.value())

    def _set_stage_move_running(self, running, label=None):
        self._stage_move_running = bool(running)
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(bool(running))
        for widget_name in (
            "stage_step_slider",
            "stage_up_button",
            "stage_down_button",
            "stage_left_button",
            "stage_right_button",
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(not running)
        if hasattr(self, "stage_go_z2_center_button") and self.stage_go_z2_center_button is not None:
            self.stage_go_z2_center_button.setEnabled(not running)
            self.stage_go_z2_center_button.setText("Moving..." if running and label == "Z2" else "Go Z2 Center")
        if hasattr(self, "stage_go_z1_center_button") and self.stage_go_z1_center_button is not None:
            self.stage_go_z1_center_button.setEnabled(not running)
            self.stage_go_z1_center_button.setText("Moving..." if running and label == "Z1" else "Go Z1 Center")
        if hasattr(self, "stage_out_button") and self.stage_out_button is not None:
            self.stage_out_button.setEnabled(not running)
            self.stage_out_button.setText("Moving..." if running and label == "Load" else "Stage Out")
        for button in (self.ui.Load_position_button, self.ui.Growth_position_button,
                       self.ui.Crucible_in_button, self.ui.Crucible_out_button):
            button.setEnabled(not running)

    def _prepare_stage_for_absolute_motion(self, idle_timeout_s=2.0):
        try:
            priorII.set_standard_mode()
        except Exception:
            pass
        try:
            priorII.wait_for_stage_idle(timeout_s=float(idle_timeout_s))
        except Exception:
            pass

    def _apply_objective_stage_offset_change(self, from_objective, to_objective):
        from_offset = self._get_objective_stage_offset(from_objective)
        to_offset = self._get_objective_stage_offset(to_objective)

        delta_x = int(to_offset["x"] - from_offset["x"])
        delta_y = int(to_offset["y"] - from_offset["y"])

        if delta_x == 0 and delta_y == 0:
            return None

        current_x, current_y = priorII.get_xy_position()
        target_x = int(current_x + delta_x)
        target_y = int(current_y + delta_y)

        self._prepare_stage_for_absolute_motion()
        priorII.move_xy_absolute(target_x, target_y, timeout_s=5.0)
        actual_x, actual_y = priorII.wait_for_xy_position(target_x, target_y)
        self._schedule_positions["stage_x"] = int(actual_x)
        self._schedule_positions["stage_y"] = int(actual_y)

        return {
            "from_offset": from_offset,
            "to_offset": to_offset,
            "delta_x": delta_x,
            "delta_y": delta_y,
            "target_x": int(actual_x),
            "target_y": int(actual_y),
        }

    def _stop_stage_velocity_motion(self):
        try:
            priorII.stop_stage_motion()
        except Exception:
            pass
        self._prepare_stage_for_absolute_motion()

    def _move_stage_to_center(self, center_xy, label):
        if tuple(center_xy) == Z2_xy_center:
            require_verified_z2_center()
        self._stop_stage_velocity_motion()
        target_x = int(center_xy[0])
        target_y = int(center_xy[1])
        self._stage_move_thread = StageMoveThread(
            label=f"{label} position" if label == "Load" else f"{label} center",
            target_x=target_x,
            target_y=target_y,
            parent=self,
        )
        self._stage_move_thread.move_finished.connect(self.on_stage_move_finished)
        self._stage_move_thread.move_failed.connect(self.on_stage_move_failed)
        self._set_stage_move_running(True, label=label)
        print(f"[PRIOR] Moving stage to {label} center at X={target_x}, Y={target_y}.")
        self._stage_move_thread.start()

    def _get_stage_step_size(self):
        slider = getattr(self, "stage_step_slider", None)
        if slider is None:
            return int(STAGE_STEP_SIZE_DEFAULT)
        return int(slider.value())

    def _move_stage_by_delta(
        self,
        delta_x,
        delta_y,
        label,
        *,
        position_tolerance=10,
    ):
        self._stop_stage_velocity_motion()
        self._stage_move_thread = StageMoveThread(
            label=label,
            delta_x=int(delta_x),
            delta_y=int(delta_y),
            position_tolerance=int(position_tolerance),
            parent=self,
        )
        self._stage_move_thread.move_finished.connect(self.on_stage_move_finished)
        self._stage_move_thread.move_failed.connect(self.on_stage_move_failed)
        self._set_stage_move_running(True)
        print(f"[PRIOR] Moving stage {label} by dX={int(delta_x)}, dY={int(delta_y)}.")
        self._stage_move_thread.start()

    def _start_lateral_drift_compensation(self):
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is None:
            return
        if not self._microscope_control_enabled:
            self._lateral_drift_active = False
            worker.stop_tracking()
            print(
                "[DRIFT] Lateral compensation was not started because "
                "microscope control is disabled."
            )
            return

        resolution = self._current_camera_resolution()
        if resolution is None and self._last_frame is not None:
            resolution = (
                int(self._last_frame.width()),
                int(self._last_frame.height()),
            )
        pixel_scale = olympus_microscope.get_objective_pixel_scale(
            self._current_objective,
            resolution,
        )
        if pixel_scale is None:
            self._lateral_drift_active = False
            worker.stop_tracking()
            print(
                f"[DRIFT] Lateral compensation is unavailable for objective "
                f"{self._current_objective} at resolution {resolution}; "
                "no pixel-scale calibration is defined."
            )
            return

        self._lateral_drift_active = True
        worker.start_tracking(
            float(pixel_scale),
            objective=int(self._current_objective),
            resolution=resolution,
            initial_pixels_per_stage_unit=float(pixel_scale),
        )
        print(
            f"[DRIFT] Lateral compensation enabled for objective "
            f"{self._current_objective} at {resolution[0]}x{resolution[1]} "
            f"({float(pixel_scale):.6g} pixels/micron). "
            "Using the objective scale as the initial signed stage response; "
            "live corrections will refine it."
        )

    def _stop_lateral_drift_compensation(self):
        self._lateral_drift_active = False
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is not None:
            worker.stop_tracking()

    def _lateral_drift_calibration_pending(self):
        worker = getattr(self, "_lateral_drift_worker", None)
        return bool(
            self._lateral_drift_active
            and worker is not None
            and not worker.is_calibrated()
        )

    def _start_focus_maintenance(self):
        worker = getattr(self, "_focus_maintenance_worker", None)
        if worker is None:
            return
        if not self._microscope_control_enabled:
            self._focus_maintenance_active = False
            worker.stop_monitoring()
            print(
                "[FOCUS MONITOR] Focus maintenance was not started because "
                "microscope control is disabled."
            )
            return
        self._focus_maintenance_active = True
        worker.start_monitoring()
        print(
            "[FOCUS MONITOR] Sustained focus-loss detection enabled for "
            "this recipe."
        )

    def _stop_focus_maintenance(self):
        self._focus_maintenance_active = False
        worker = getattr(self, "_focus_maintenance_worker", None)
        if worker is not None:
            worker.stop_monitoring()

    def _update_temperature_focus_guidance(self, temperature_c):
        if (
            not self._schedule_running_active
            or not self._microscope_control_enabled
        ):
            return

        request_info = self._temperature_focus_guide.observe(temperature_c)
        if request_info is None:
            return
        if self._autofocus_running or self._stage_move_running:
            return

        normal_step = self._get_current_autofocus_step_size()
        guided_step = max(500, int(round(normal_step / 2.0)))
        request = {
            "source": "temperature_guidance",
            "reason": "thermal_focus_prediction",
            "z_step_size": guided_step,
            "autofocus_options": {
                "min_step_size": max(125, guided_step // 4),
                "max_iterations": 3,
                "max_coarse_moves": 4,
                "frames_per_position": 2,
            },
            "message": (
                "[TEMP FOCUS] Zone 2 "
                f"{request_info['phase']} predicts "
                f"{request_info['expected_shift_z_units'] / 100.0:.1f} microns "
                "of accumulated focus drift; starting image-verified "
                f"autofocus with Z step size {guided_step}."
            ),
        }
        self._temperature_focus_guide.mark_requested()
        self._start_autofocus_request(request)

    @QtCore.pyqtSlot(float, float, float)
    def on_focus_maintenance_requested(self, score, baseline, ratio):
        if (
            not self._focus_maintenance_active
            or not self._schedule_running_active
            or not self._microscope_control_enabled
        ):
            return
        if self._lateral_drift_calibration_pending():
            print(
                "[FOCUS MONITOR] Focus correction deferred until the stage "
                "response calibration is complete."
            )
            return
        if self._autofocus_running or self._stage_move_running:
            print(
                "[FOCUS MONITOR] Sustained focus drop detected, but a "
                "microscope or stage move is already running."
            )
            return

        worker = getattr(self, "_focus_maintenance_worker", None)
        if worker is None:
            return
        fast_retry = bool(worker.consume_fast_retry_request())
        normal_step = self._get_current_autofocus_step_size()
        quick_step = max(250, int(round(normal_step / 2.0)))
        if fast_retry:
            source = "focus_maintenance_retry"
            z_step_size = normal_step
            autofocus_options = {
                "min_step_size": max(125, normal_step // 8),
                "max_iterations": 4,
                "max_coarse_moves": 6,
                "frames_per_position": 2,
            }
            search_text = "full verification"
        else:
            source = "focus_maintenance"
            z_step_size = quick_step
            autofocus_options = {
                "min_step_size": max(125, quick_step // 4),
                "max_iterations": 3,
                "max_coarse_moves": 3,
                "frames_per_position": 2,
            }
            search_text = "quick local"
        request = {
            "source": source,
            "reason": "focus_drop",
            "z_step_size": z_step_size,
            "autofocus_options": autofocus_options,
            "message": (
                "[FOCUS MONITOR] Sharpness remained low "
                f"({float(score):.6g} vs baseline {float(baseline):.6g}, "
                f"{float(ratio) * 100.0:.0f}%); starting {search_text} "
                f"autofocus with Z step size {z_step_size}."
            ),
        }
        self._start_autofocus_request(request)

    @QtCore.pyqtSlot(str, int, float, float, float)
    def on_lateral_drift_stage_move_requested(
        self,
        move_kind,
        delta_x,
        shift_x_pixels,
        shift_y_pixels,
        confidence,
    ):
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is None:
            return

        if (
            not self._lateral_drift_active
            or not self._schedule_running_active
            or self._autofocus_running
            or self._stage_move_running
        ):
            worker.stage_move_deferred()
            return

        label = (
            f"{THERMAL_DRIFT_STAGE_LABEL}: {str(move_kind)}: "
            f"image dX={float(shift_x_pixels):+.1f}px"
        )
        try:
            self._move_stage_by_delta(
                int(delta_x),
                0,
                label,
                position_tolerance=0,
            )
        except Exception as exc:
            worker.stage_move_finished(False, 0)
            print(f"[DRIFT] Stage correction failed to start: {exc}")
            return

        if str(move_kind) == "correction":
            print(
                f"[DRIFT] Image shift dX={float(shift_x_pixels):+.1f}px, "
                f"dY={float(shift_y_pixels):+.1f}px, "
                f"confidence={float(confidence):.3f}; "
                f"requesting stage dX={int(delta_x)}."
            )
        else:
            print(
                f"[DRIFT] Stage calibration {move_kind}: requesting "
                f"dX={int(delta_x)}."
            )

    @QtCore.pyqtSlot(str)
    def on_lateral_drift_status_message(self, message):
        message = str(message)
        if message.startswith("[DRIFT SAFETY]"):
            self._lateral_drift_active = False
        print(message)
        if (
            "Stage response calibration complete:" in message
            or message.startswith("[DRIFT SAFETY]")
        ):
            self._start_pending_schedule_autofocus_if_any()

    def _set_active_objective(self, objective):
        objective = int(objective)
        if objective not in self._objective_buttons:
            return

        self._current_objective = objective
        self.ui.Microscope_current_objective_value_label.setText(str(objective))

        blockers = [QtCore.QSignalBlocker(btn) for btn in self._objective_buttons.values()]
        try:
            self._objective_buttons[objective].setChecked(True)
        finally:
            del blockers

        self._load_step_sizes_for_objective(objective)
        self._refresh_camera_preview()

    @QtCore.pyqtSlot()
    def initialize_microscope(self):
        try:
            olympus_microscope.login()
            self._microscope_control_enabled = True
            self._set_microscope_led(True)
            self._set_microscope_widgets_enabled(True)

            try:
                current_objective = olympus_microscope.get_current_objective()
                self._set_active_objective(current_objective)
                print(f"[MICROSCOPE] Control enabled at startup. Current objective: {current_objective}")
            except Exception as e:
                print(f"[MICROSCOPE] Control enabled at startup, but objective read failed: {e}")

            try:
                target_z = self._move_microscope_to_default_z()
                self._schedule_positions["objective_z"] = int(target_z)
                print(
                    f"[MICROSCOPE] Startup Z moved to the stored focus "
                    f"position {target_z} for objective {self._current_objective}."
                )
            except Exception as e:
                print(f"[MICROSCOPE ERROR] Startup move to stored focus Z failed: {e}")
        except Exception as e:
            self._microscope_control_enabled = False
            self._set_microscope_led(False)
            self._set_microscope_widgets_enabled(False)
            print(f"[MICROSCOPE ERROR] Startup login failed: {e}")
        finally:
            QtCore.QTimer.singleShot(1000, self._finish_hardware_startup)

    @QtCore.pyqtSlot()
    def _finish_hardware_startup(self):
        if not self._alicat_reader_started:
            self.reader.start()
            self._alicat_reader_started = True

        if self._gui_bridge_server is None:
            try:
                from autocvd.gui.control_bridge import start_gui_bridge

                self._control_dispatcher, self._gui_bridge_server = start_gui_bridge(self)
            except Exception as exc:
                print(f"[AGENT ERROR] Failed to start GUI control bridge: {exc}")

    @QtCore.pyqtSlot()
    def on_microscope_control_clicked(self):
        target_state = not self._microscope_control_enabled

        try:
            if target_state:
                olympus_microscope.login()
                self._microscope_control_enabled = True
                self._set_microscope_led(True)
                self._set_microscope_widgets_enabled(True)

                try:
                    current_objective = olympus_microscope.get_current_objective()
                    self._set_active_objective(current_objective)
                    print(f"[MICROSCOPE] Control enabled. Current objective: {current_objective}")
                except Exception as e:
                    print(f"[MICROSCOPE] Control enabled, but objective read failed: {e}")
            else:
                olympus_microscope.logout()
                self._microscope_control_enabled = False
                self._set_microscope_led(False)
                self._set_microscope_widgets_enabled(False)
                print("[MICROSCOPE] Control disabled.")
        except Exception as e:
            print(f"[MICROSCOPE ERROR] Control toggle failed: {e}")

    @QtCore.pyqtSlot(int)
    def on_objective_button_clicked(self, objective):
        if getattr(self, "robot_control", None) is not None and self.robot_control.motion_blocked:
            print("[ROBOT] Wait for sample transfer before changing objectives.")
            return
        objective = int(objective)

        if not self._microscope_control_enabled:
            print("[MICROSCOPE] Enable control before changing objectives.")
            self._set_active_objective(self._current_objective)
            return

        if objective == self._current_objective:
            print(f"[MICROSCOPE] Objective {objective} is already active.")
            return

        self._store_step_sizes_for_current_objective()
        previous_objective = self._current_objective
        target_focus_z = self._get_objective_focus_target(objective)
        self._stop_stage_velocity_motion()
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(True)

        try:
            result = olympus_microscope.change_objective_with_safe_z(
                objective,
                return_z=target_focus_z,
            )
            self._set_active_objective(result["objective"])
            self._schedule_positions["objective_z"] = int(result["return_z"])
            stage_result = None
            try:
                stage_result = self._apply_objective_stage_offset_change(
                    previous_objective,
                    result["objective"],
                )
            except Exception as stage_error:
                print(
                    f"[PRIOR ERROR] Objective centering offset move failed for "
                    f"{previous_objective} -> {result['objective']}: {stage_error}"
                )
            print(
                f"[MICROSCOPE] Objective {result['objective']} active. "
                f"Z parked at {result['safe_z']} and moved to {result['return_z']} "
                f"(previous objective Z was {result['original_z']})."
            )
            if stage_result is not None:
                print(
                    f"[PRIOR] Applied objective centering offset for "
                    f"{previous_objective} -> {result['objective']}: "
                    f"dX={stage_result['delta_x']}, dY={stage_result['delta_y']}. "
                    f"Stage now at X={stage_result['target_x']}, Y={stage_result['target_y']}."
                )
            if self._lateral_drift_active:
                self._start_lateral_drift_compensation()
        except Exception as e:
            print(f"[MICROSCOPE ERROR] Objective change to {objective} failed: {e}")
            try:
                actual_objective = olympus_microscope.get_current_objective()
                self._set_active_objective(actual_objective)
            except Exception:
                self._set_active_objective(previous_objective)
        finally:
            if position_worker is not None:
                position_worker.set_suspended(False)

    @QtCore.pyqtSlot(int)
    def on_stage_step_size_changed(self, value):
        value = int(value)
        if hasattr(self, "stage_step_value_label") and self.stage_step_value_label is not None:
            self.stage_step_value_label.setText(f"Step size: {value}")

    @QtCore.pyqtSlot(str)
    def on_stage_nudge_clicked(self, direction):
        if self._stage_move_running:
            print("[PRIOR] Stage move already in progress.")
            return

        step = self._get_stage_step_size()
        delta_x = 0
        delta_y = 0
        direction = str(direction).lower()

        if direction == "up":
            delta_y = step
        elif direction == "down":
            delta_y = -step
        elif direction == "left":
            delta_x = -step
        elif direction == "right":
            delta_x = step
        else:
            print(f"[PRIOR ERROR] Unknown stage move direction: {direction}")
            return

        try:
            self._move_stage_by_delta(delta_x, delta_y, f"{direction} step")
        except Exception as e:
            self._set_stage_move_running(False)
            print(f"[PRIOR ERROR] Stage {direction} move failed: {e}")

    @QtCore.pyqtSlot()
    def on_stage_go_z2_center_clicked(self):
        if self._stage_move_running:
            print("[PRIOR] Stage move already in progress.")
            return
        try:
            self._move_stage_to_center(Z2_xy_center, "Z2")
        except Exception as e:
            self._set_stage_move_running(False)
            print(f"[PRIOR ERROR] Move to Z2 center failed: {e}")

    @QtCore.pyqtSlot()
    def on_stage_go_z1_center_clicked(self):
        if self._stage_move_running:
            print("[PRIOR] Stage move already in progress.")
            return
        try:
            self._move_stage_to_center(Z1_xy_center, "Z1")
        except Exception as e:
            self._set_stage_move_running(False)
            print(f"[PRIOR ERROR] Move to Z1 center failed: {e}")

    def start_stage_out(self):
        if self._stage_move_running:
            raise RuntimeError("A stage move is already in progress.")
        if self._schedule_running_active or self._schedule_start_pending:
            raise RuntimeError("A recipe is active or waiting to start.")
        self._position_move_status = {"position": "stage_out", "state": "moving", "ready": False, "error": None}
        try:
            self._move_stage_to_center(LOAD_xy_position, "Load")
        except Exception as exc:
            self._position_move_status = {**self._position_move_status, "state": "error", "error": str(exc)}
            raise
        return dict(self._position_move_status)

    @QtCore.pyqtSlot()
    def on_stage_out_clicked(self):
        try:
            self.start_stage_out()
        except Exception as exc:
            print(f"[PRIOR ERROR] Stage Out failed: {exc}")

    @QtCore.pyqtSlot(str, int, int)
    def on_stage_move_finished(self, label, actual_x, actual_y):
        thread = self._stage_move_thread
        was_cancelled = thread is not None and thread.cancel_event.is_set()
        actual_delta_x = 0
        actual_delta_y = 0
        if thread is not None and thread.start_x is not None:
            actual_delta_x = int(actual_x) - int(thread.start_x)
        if thread is not None and thread.start_y is not None:
            actual_delta_y = int(actual_y) - int(thread.start_y)
        self._stage_move_thread = None
        self._set_stage_move_running(False)
        self._schedule_positions["stage_x"] = int(actual_x)
        self._schedule_positions["stage_y"] = int(actual_y)
        if label == "Load position" and not was_cancelled:
            self._position_move_status = {
                "position": "stage_out", "state": "ready", "ready": True,
                "x": int(actual_x), "y": int(actual_y), "error": None,
            }
        elif label == "Load position":
            if self._position_move_status["state"] != "error":
                self._position_move_status = {**self._position_move_status, "state": "stopped", "ready": False, "error": "Stage move cancelled."}
        if thread is not None:
            thread.deleteLater()
        worker = getattr(self, "_lateral_drift_worker", None)
        is_drift_move = str(label).startswith(THERMAL_DRIFT_STAGE_LABEL)
        if worker is not None and is_drift_move:
            worker.stage_move_finished(True, actual_delta_x)
            print(
                f"[DRIFT] Prior reported actual stage dX="
                f"{actual_delta_x:+d}."
            )
        elif worker is not None and self._lateral_drift_active:
            worker.reanchor()
        print(
            f"[PRIOR] Stage move complete for {label} at "
            f"X={int(actual_x)}, Y={int(actual_y)}."
        )
        calibration_still_running = (
            is_drift_move
            and ": calibration_probe:" in str(label)
        )
        if not calibration_still_running:
            self._start_pending_schedule_autofocus_if_any()

    @QtCore.pyqtSlot(str, str)
    def on_stage_move_failed(self, label, message):
        thread = self._stage_move_thread
        self._stage_move_thread = None
        self._set_stage_move_running(False)
        if label == "Load position":
            if self._position_move_status["state"] != "error":
                state = "stopped" if "cancelled" in message.lower() else "error"
                self._position_move_status = {**self._position_move_status, "state": state, "ready": False, "error": message}
        if thread is not None:
            thread.deleteLater()
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is not None and str(label).startswith(THERMAL_DRIFT_STAGE_LABEL):
            worker.stage_move_finished(False, 0)
        elif worker is not None and self._lateral_drift_active:
            worker.reanchor()
        print(f"[PRIOR ERROR] Stage move failed for {label}: {message}")
        self._start_pending_schedule_autofocus_if_any()

    @QtCore.pyqtSlot(int)
    def on_microscope_step_value_changed(self, _value):
        self._store_step_sizes_for_current_objective()

    def _get_autofocus_frame(self):
        frame = self._last_frame
        marker = self._last_frame_marker
        if frame is None or marker is None:
            return None
        return frame.copy(), marker

    def _schedule_autofocus_reason_text(self, reason):
        if reason == "step_start":
            return "step start"
        if reason == "ramp":
            return "ramp interval"
        return str(reason)

    def _get_current_autofocus_step_size(self):
        self._store_step_sizes_for_current_objective()
        sizes = self._objective_step_sizes.get(self._current_objective, {})
        return int(sizes.get("autofocus", self.ui.Microscope_autofocus_step_box.value()))

    def _start_autofocus_request(self, request):
        z_step_size = int(request["z_step_size"])
        self._active_autofocus_request = dict(request)
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is not None and self._lateral_drift_active:
            worker.set_suspended(True)
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(True)
        focus_worker = getattr(self, "_focus_maintenance_worker", None)
        if focus_worker is not None and self._focus_maintenance_active:
            focus_worker.autofocus_started()
        self._autofocus_thread = AutofocusThread(
            z_step_size=z_step_size,
            frame_getter=self._get_autofocus_frame,
            state_key=int(self._current_objective),
            autofocus_options=request.get("autofocus_options"),
            parent=self,
        )
        self._autofocus_thread.autofocus_finished.connect(self.on_microscope_autofocus_finished)
        self._autofocus_thread.autofocus_failed.connect(self.on_microscope_autofocus_failed)

        print(request["message"])
        self._set_autofocus_running(True)
        self._autofocus_thread.start()

    def _build_manual_autofocus_request(self):
        if not self._microscope_control_enabled:
            print("[MICROSCOPE] Enable control before running autofocus.")
            return None

        if self._last_frame is None or self._last_frame_marker is None:
            print("[MICROSCOPE] No live camera frame available for autofocus.")
            return None

        z_step_size = self._get_current_autofocus_step_size()
        if z_step_size <= 0:
            print("[MICROSCOPE] Autofocus step size must be positive.")
            return None

        return {
            "source": "manual",
            "z_step_size": z_step_size,
            "message": f"[MICROSCOPE] Starting thermal-drift autofocus with Z step size {z_step_size}.",
        }

    def _build_schedule_autofocus_request(self, step, reason):
        if not self._schedule_running_active:
            return None

        if not self._microscope_control_enabled:
            print(f"[SCHED][MICROSCOPE] Skipping autofocus for step {step}; microscope control is disabled.")
            return None

        if self._last_frame is None or self._last_frame_marker is None:
            print(f"[SCHED][MICROSCOPE] Skipping autofocus for step {step}; no live camera frame is available.")
            return None

        z_step_size = self._get_current_autofocus_step_size()
        if z_step_size <= 0:
            print(f"[SCHED][MICROSCOPE] Skipping autofocus for step {step}; autofocus step size must be positive.")
            return None

        reason_text = self._schedule_autofocus_reason_text(reason)
        return {
            "source": "schedule",
            "step": int(step),
            "reason": str(reason),
            "z_step_size": z_step_size,
            "message": (
                f"[SCHED][MICROSCOPE] Starting thermal-drift autofocus at {reason_text} "
                f"for step {int(step)} with Z step size {z_step_size}."
            ),
        }

    def _start_pending_schedule_autofocus_if_any(self):
        pending = self._pending_schedule_autofocus
        if pending is None:
            return
        if not self._schedule_running_active:
            self._pending_schedule_autofocus = None
            return
        if (
            self._autofocus_running
            or self._stage_move_running
            or self._lateral_drift_calibration_pending()
        ):
            return

        self._pending_schedule_autofocus = None
        request = self._build_schedule_autofocus_request(
            pending["step"],
            pending["reason"],
        )
        if request is not None:
            self._start_autofocus_request(request)

    def _set_autofocus_running(self, running):
        self._autofocus_running = bool(running)
        self.ui.Microscope_control_button.setEnabled(not running)
        self.ui.Microscope_autofocus_button.setText("Running..." if running else "Autofocus")

        if running:
            self._set_microscope_widgets_enabled(False)
        else:
            self._set_microscope_widgets_enabled(self._microscope_control_enabled)

    @QtCore.pyqtSlot()
    def on_microscope_autofocus_clicked(self):
        if self._autofocus_running:
            print("[MICROSCOPE] Autofocus is already running.")
            return
        if self._stage_move_running:
            print("[MICROSCOPE] Wait for the stage move before running autofocus.")
            return

        request = self._build_manual_autofocus_request()
        if request is None:
            return

        self._start_autofocus_request(request)

    @QtCore.pyqtSlot(int, str)
    def on_schedule_autofocus_requested(self, step, reason):
        step = int(step)
        reason = str(reason)

        if not self._schedule_running_active:
            return

        if self._lateral_drift_calibration_pending():
            pending = {"step": step, "reason": reason}
            if self._pending_schedule_autofocus != pending:
                self._pending_schedule_autofocus = pending
                print(
                    f"[SCHED][MICROSCOPE] Queued autofocus at "
                    f"{self._schedule_autofocus_reason_text(reason)} for step "
                    f"{step}; waiting for stage response calibration."
                )
            return

        if self._autofocus_running or self._stage_move_running:
            pending = {"step": step, "reason": reason}
            if self._pending_schedule_autofocus != pending:
                self._pending_schedule_autofocus = pending
                print(
                    f"[SCHED][MICROSCOPE] Queued autofocus at "
                    f"{self._schedule_autofocus_reason_text(reason)} for step {step}; "
                    "autofocus or a stage correction is already running."
                )
            else:
                self._pending_schedule_autofocus = pending
            return

        request = self._build_schedule_autofocus_request(step, reason)
        if request is not None:
            self._start_autofocus_request(request)

    @QtCore.pyqtSlot(int)
    def on_microscope_autofocus_finished(self, target_z):
        thread = self._autofocus_thread
        request = self._active_autofocus_request
        self._active_autofocus_request = None
        self._autofocus_thread = None
        self._set_autofocus_running(False)
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is not None and self._lateral_drift_active:
            worker.reanchor(reset_session_offset=False)
            worker.set_suspended(False)
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(False)
        self._schedule_positions["objective_z"] = int(target_z)
        focus_worker = getattr(self, "_focus_maintenance_worker", None)
        if focus_worker is not None and self._focus_maintenance_active:
            details = getattr(thread, "result_details", None) or {}
            focus_worker.autofocus_finished(
                start_score=details.get("start_score"),
                best_score=details.get("best_score"),
                allow_fast_retry=bool(
                    request and request.get("source") == "focus_maintenance"
                ),
            )
        self._temperature_focus_guide.autofocus_finished(
            self._latest_zone2_temperature
        )
        if thread is not None:
            thread.deleteLater()
        self._reanchor_objective_focus_positions(self._current_objective, int(target_z))
        if request and request.get("source") == "schedule":
            reason_text = self._schedule_autofocus_reason_text(request.get("reason", ""))
            print(
                f"[SCHED][MICROSCOPE] Autofocus complete at {reason_text} "
                f"for step {request.get('step')}."
            )
        print(
            f"[MICROSCOPE] Autofocus complete on objective {self._current_objective}. "
            f"Best-focus Z: {int(target_z)}. "
            f"Stored focus targets updated from this calibration."
        )
        self._start_pending_schedule_autofocus_if_any()

    @QtCore.pyqtSlot(str)
    def on_microscope_autofocus_failed(self, message):
        thread = self._autofocus_thread
        request = self._active_autofocus_request
        self._active_autofocus_request = None
        self._autofocus_thread = None
        self._set_autofocus_running(False)
        worker = getattr(self, "_lateral_drift_worker", None)
        if worker is not None and self._lateral_drift_active:
            worker.reanchor(reset_session_offset=False)
            worker.set_suspended(False)
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(False)
        focus_worker = getattr(self, "_focus_maintenance_worker", None)
        if focus_worker is not None and self._focus_maintenance_active:
            focus_worker.autofocus_failed()
        self._temperature_focus_guide.autofocus_failed()
        if thread is not None:
            thread.deleteLater()
        if request and request.get("source") == "schedule":
            reason_text = self._schedule_autofocus_reason_text(request.get("reason", ""))
            print(
                f"[SCHED][MICROSCOPE ERROR] Autofocus failed at {reason_text} "
                f"for step {request.get('step')}: {message}"
            )
        print(f"[MICROSCOPE ERROR] Autofocus failed: {message}")
        self._start_pending_schedule_autofocus_if_any()

    def on_microscope_z_move_clicked(self, step_kind, direction):
        if getattr(self, "robot_control", None) is not None and self.robot_control.motion_blocked:
            print("[ROBOT] Wait for sample transfer before moving microscope Z.")
            return
        if not self._microscope_control_enabled:
            print("[MICROSCOPE] Enable control before moving Z.")
            return

        if step_kind == "coarse":
            step = int(self.ui.Microscope_coarse_step_box.value())
        else:
            step = int(self.ui.Microscope_fine_step_box.value())

        if step <= 0:
            print("[MICROSCOPE] Step size must be positive.")
            return

        self._store_step_sizes_for_current_objective()
        position_worker = getattr(self, "instrument_position_worker", None)
        if position_worker is not None:
            position_worker.set_suspended(True)

        try:
            start_pos = olympus_microscope.get_z_position()
            if direction == "near":
                olympus_microscope.move_z_near(step)
                target_pos = start_pos + step
            else:
                olympus_microscope.move_z_far(step)
                target_pos = max(0, start_pos - step)

            olympus_microscope.wait_for_z_position(target_pos)
            self._schedule_positions["objective_z"] = int(target_pos)
            print(
                f"[MICROSCOPE] {step_kind.capitalize()} Z move {direction} by {step}. "
                f"Current Z: {target_pos}"
            )
        except Exception as e:
            print(f"[MICROSCOPE ERROR] Z move failed: {e}")
        finally:
            if position_worker is not None:
                position_worker.set_suspended(False)

    #% Yudian Temperature controller functions
    # NOTE: now this does NOT talk to the serial port directly; it just
    # sends a command to the YudianWorker, which owns the COMPORT.
    def set_SV_Ramp(self, comport, addr):
        if addr == 1:
            target_sv = float(self.ui.Zone1_SV_spinbox.value())
            ramp_rate = float(self.ui.Zone1_Ramp_spinbox.value())
        elif addr == 2:
            target_sv = float(self.ui.Zone2_SV_spinbox.value())
            ramp_rate = float(self.ui.Zone2_Ramp_spinbox.value())
        else:
            return

        # Delegate to worker (comport ignored here; worker already knows port)
        self.yudian_worker.request_set_sv_ramp(addr, target_sv, ramp_rate)

    def build_schedule_dict(self, comport):
        if getattr(self, "robot_control", None) is not None and self.robot_control.motion_blocked:
            raise RuntimeError("Wait for the robot operation before starting a recipe.")
        if self._schedule_running_active or self._schedule_start_pending:
            print("[RUN ERROR] A schedule is already active or waiting to start.")
            return self.build_schedule_dict_only()

        table = self.ui.tableWidget
        schedule = {}

        row_count = table.rowCount()
        step_index = 1

        for row in range(row_count):

            # Skip empty "New Row" rows
            row_is_empty = True
            for col in range(table.columnCount()):
                item = table.item(row, col)
                if item and item.text().strip() != "":
                    row_is_empty = False
                    break

            if row_is_empty:
                continue

            # Table columns are labeled by gas: Ar, O2, H2.
            Z1 = float(table.item(row, 0).text()) if table.item(row, 0) else 0.0
            Z2 = float(table.item(row, 1).text()) if table.item(row, 1) else 0.0
            Time = float(table.item(row, 2).text()) if table.item(row, 2) else 0.0
            Ar = float(table.item(row, 3).text()) if table.item(row, 3) else 0.0
            O2 = float(table.item(row, 4).text()) if table.item(row, 4) else 0.0
            H2 = float(table.item(row, 5).text()) if table.item(row, 5) else 0.0
            Video = int(float(table.item(row, 6).text())) if table.item(row, 6) else 0
            # clamp to 0/1
            Video = 1 if Video == 1 else 0

            # ---- Save to dictionary ----
            schedule[f"SP{step_index}"] = Z1
            schedule[f"Z2_{step_index}"] = Z2     # or use your own naming
            schedule[f"t{step_index}"] = Time     # this is your "time" column
            schedule[f"mfc1_{step_index}"] = H2
            schedule[f"mfc2_{step_index}"] = Ar
            schedule[f"mfc3_{step_index}"] = O2
            schedule[f"video_{step_index}"] = Video

            step_index += 1

        print(schedule)

        try:
            run_dir, h5_path = self._prepare_recipe_run_outputs(schedule)
            print(f"[RUN] Capturing raw recipe outputs in {run_dir}")
            print(f"[RUN] Final HDF5 will be written to {h5_path}")
        except Exception as e:
            print(f"[RUN ERROR] Failed to prepare recipe run outputs: {e}")
            self._reset_active_run_state()
            return schedule

        # Delegate running the schedule to the worker
        self._schedule_start_pending = True
        try:
            self.yudian_worker.request_run_schedule(schedule)
        except Exception:
            self._schedule_start_pending = False
            raise

        return schedule

    def _table_headers(self):
        headers = []
        table = self.ui.tableWidget
        for col in range(table.columnCount()):
            item = table.horizontalHeaderItem(col)
            headers.append(item.text() if item is not None else f"col_{col}")
        return headers

    def _serialize_schedule_table(self):
        table = self.ui.tableWidget
        rows = []
        for row in range(table.rowCount()):
            row_values = []
            for col in range(table.columnCount()):
                item = table.item(row, col)
                row_values.append(item.text() if item is not None else "")
            rows.append(row_values)
        return rows

    def _apply_schedule_table_rows(self, rows):
        table = self.ui.tableWidget
        row_count = max(1, len(rows))
        col_count = table.columnCount()
        blocker = QtCore.QSignalBlocker(table)
        try:
            table.clearContents()
            table.setRowCount(row_count)
            for row in range(row_count):
                header_item = table.verticalHeaderItem(row)
                if header_item is None:
                    table.setVerticalHeaderItem(row, QtWidgets.QTableWidgetItem(f"step {row + 1}"))
                else:
                    header_item.setText(f"step {row + 1}")

            for row_idx, row_values in enumerate(rows):
                for col_idx in range(min(col_count, len(row_values))):
                    value = "" if row_values[col_idx] is None else str(row_values[col_idx])
                    if value != "":
                        table.setItem(row_idx, col_idx, QtWidgets.QTableWidgetItem(value))
        finally:
            del blocker

        self.refresh_schedule_plot_from_table()

    @QtCore.pyqtSlot()
    def on_table_program_save_clicked(self):
        try:
            recipe_dir = self.recipe_dir()
            default_name = f"recipe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            default_path = os.path.join(recipe_dir, default_name)
            file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Save recipe",
                default_path,
                "AutoCVD Recipe (*.json);;JSON Files (*.json);;All Files (*)",
            )
            if not file_path:
                return

            if not file_path.lower().endswith(".json"):
                file_path = f"{file_path}.json"

            payload = {
                "format": "autocvd_recipe_v1",
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "columns": self._table_headers(),
                "rows": self._serialize_schedule_table(),
                "schedule": self.build_schedule_dict_only(),
            }

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            print(f"[RECIPE] Saved recipe to {file_path}")
        except Exception as e:
            print(f"[RECIPE ERROR] Failed to save recipe: {e}")

    @QtCore.pyqtSlot()
    def on_table_program_load_clicked(self):
        try:
            start_dir = self.data_dir() if getattr(self, "_capture_dir", "") else self.recipe_dir()
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Load recipe",
                start_dir,
                "AutoCVD Recipe or HDF5 (*.json *.h5 *.hdf5);;AutoCVD Recipe (*.json);;HDF5 Files (*.h5 *.hdf5);;All Files (*)",
            )
            if not file_path:
                return

            ext = os.path.splitext(file_path)[1].lower()
            if ext in (".h5", ".hdf5"):
                payload = load_recipe_payload_from_h5(file_path)
                metadata_rows = payload.get("metadata_rows")
                if not isinstance(metadata_rows, list):
                    metadata_rows = load_metadata_rows_from_h5(file_path)
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                metadata_rows = payload.get("metadata_rows")

            if not isinstance(payload, dict):
                raise ValueError("Recipe payload is not a JSON object.")

            rows = payload.get("rows")
            if not isinstance(rows, list):
                raise ValueError("Recipe file does not contain a valid 'rows' list.")

            normalized_rows = []
            for row in rows:
                if isinstance(row, list):
                    normalized_rows.append(row)
                else:
                    raise ValueError("Recipe rows must be lists.")

            self._apply_schedule_table_rows(normalized_rows)
            if isinstance(metadata_rows, list):
                self._apply_metadata_table_rows(metadata_rows)
            print(f"[RECIPE] Loaded recipe from {file_path}")
        except Exception as e:
            print(f"[RECIPE ERROR] Failed to load recipe: {e}")

    @QtCore.pyqtSlot()
    def on_table_program_stop_clicked(self):
        """
        Abort a running schedule, stop schedule/camera file writing, and ramp
        both zones to a safe standby state while zeroing all MFCs.
        """
        safe_sv = 20.0
        safe_ramp = 50.0
        safe_mfc_flow = 0.0

        self.ui.Zone1_SV_spinbox.setValue(safe_sv)
        self.ui.Zone2_SV_spinbox.setValue(safe_sv)
        self.ui.Zone1_Ramp_spinbox.setValue(safe_ramp)
        self.ui.Zone2_Ramp_spinbox.setValue(safe_ramp)

        self.plot_timer.stop()
        self.stop_schedule_log()

        if self._is_recording:
            self.on_stop_recording_clicked()

        if self.yudian_worker is not None:
            self.yudian_worker.request_abort_schedule(
                safe_sv=safe_sv,
                safe_ramp=safe_ramp,
                safe_mfc_flow=safe_mfc_flow,
            )

        print(
            f"[SCHED] Stop requested. Aborting schedule and ramping both zones "
            f"to {safe_sv} C at {safe_ramp} C/min while setting all MFCs to "
            f"{safe_mfc_flow} sccm."
        )

    def update_displays(self, data):
        """
        Alicat display update.
        Yudian is now handled separately in update_displays_yudian().
        """
        self._latest_alicat_data = data

        # ----- Alicat -----
        v1 = data["alicat"].get(AliCat1_PORT, {}).get("Standard (Mass) Flow", 0.0)
        v2 = data["alicat"].get(AliCat2_PORT, {}).get("Standard (Mass) Flow", 0.0)
        v3 = data["alicat"].get(AliCat3_PORT, {}).get("Standard (Mass) Flow", 0.0)

        self.ui.Alicat1_PV_Display.display('{:.02f}'.format(v1))
        self.ui.Alicat2_PV_Display.display('{:.02f}'.format(v2))
        self.ui.Alicat3_PV_Display.display('{:.02f}'.format(v3))

        v1 = data["alicat"].get(AliCat1_PORT, {}).get("Setpoint", 0.0)
        v2 = data["alicat"].get(AliCat2_PORT, {}).get("Setpoint", 0.0)
        v3 = data["alicat"].get(AliCat3_PORT, {}).get("Setpoint", 0.0)

        self.ui.Alicat1_SV_Display.display('{:.02f}'.format(v1))
        self.ui.Alicat2_SV_Display.display('{:.02f}'.format(v2))
        self.ui.Alicat3_SV_Display.display('{:.02f}'.format(v3))

        if self._sched_logging:
            al = data.get("alicat", {})
            a1 = al.get(AliCat1_PORT, {})
            a2 = al.get(AliCat2_PORT, {})
            a3 = al.get(AliCat3_PORT, {})

            self._append_live_alicat(data)
            self._enqueue_schedule_row([
                "alicat",
                data.get("t_perf_s", ""),
                data.get("t_iso", ""),
                "", "", "", "", "", "",   # yudian fields blank on alicat rows
                "", "", "", "",
                "", "",
                a2.get("Standard (Mass) Flow", ""), a2.get("Setpoint", ""),
                a3.get("Standard (Mass) Flow", ""), a3.get("Setpoint", ""),
                a1.get("Standard (Mass) Flow", ""), a1.get("Setpoint", ""),
                "", "",                   # frame fields blank
            ])

    def update_displays_yudian(self, data):
        """
        Yudian display update (called from YudianWorker's data_ready signal).
        Expects data dict with keys: PV_1, SV_1, PV_2, SV_2, and status strings.
        """
        self._latest_yudian_data = data

        # PV/SV
        self.ui.Z1_PV_Display.display('{:.02f}'.format(data.get('PV_1', 0.0)))
        self.ui.Z1_SV_Display.display('{:.02f}'.format(data.get('SV_1', 0.0)))
        #self.ui.Z1_Ramp_Display.display('{:.02f}'.format(data.get('SPR_1', 0.0)))

        self.ui.Z2_PV_Display.display('{:.02f}'.format(data.get('PV_2', 0.0)))
        self.ui.Z2_SV_Display.display('{:.02f}'.format(data.get('SV_2', 0.0)))
        try:
            self._latest_zone2_temperature = float(data.get("PV_2"))
        except (TypeError, ValueError):
            self._latest_zone2_temperature = None
        if self._latest_zone2_temperature is not None:
            self._update_temperature_focus_guidance(
                self._latest_zone2_temperature
            )
        #self.ui.Z2_Ramp_Display.display('{:.02f}'.format(data.get('SPR_2', 0.0)))

        # Status + step number, e.g. "RUN (STEP 3)" or "StoP"
        z1_status = data.get("Z1_status", "")
        z2_status = data.get("Z2_status", "")

        self.ui.Z1_status_label.setText(z1_status)
        self.ui.Z2_status_label.setText(z2_status)
        
        if self._sched_logging:
            self._append_live_yudian(data)
            self._enqueue_schedule_row([
                "yudian",
                data.get("t_perf_s", ""),
                data.get("t_iso", ""),
                data.get("PV_1", ""), data.get("SV_1", ""), data.get("SPR_1", ""),
                data.get("PV_2", ""), data.get("SV_2", ""), data.get("SPR_2", ""),
                data.get("step1", ""), data.get("srun1", ""), data.get("step2", ""), data.get("srun2", ""),
                data.get("Z1_status", ""), data.get("Z2_status", ""),
                "", "", "", "", "", "",  # Alicat fields blank on yudian rows
                "", "",                  # frame fields blank
            ])

    def build_schedule_dict_only(self):
        table = self.ui.tableWidget
        schedule = {}

        row_count = table.rowCount()
        step_index = 1

        for row in range(row_count):

            # Skip empty "New Row" rows
            row_is_empty = True
            for col in range(table.columnCount()):
                item = table.item(row, col)
                if item and item.text().strip() != "":
                    row_is_empty = False
                    break

            if row_is_empty:
                continue

            # Columns: 0=Z1, 1=Z2, 2=Time, 3=Ar, 4=O2, 5=H2, 6=Video (optional)
            
            def get_float(col):
                item = table.item(row, col)
                return float(item.text()) if item and item.text().strip() != "" else 0.0

            def get_int01(col):
                item = table.item(row, col)
                if not item or item.text().strip() == "":
                    return 0
                try:
                    v = int(float(item.text()))
                    return 1 if v == 1 else 0
                except Exception:
                    return 0
                    
            Z1 = get_float(0)
            Z2 = get_float(1)
            Time = get_float(2)
            Ar = get_float(3)
            O2 = get_float(4)
            H2 = get_float(5)
            Video = get_int01(6)

            schedule[f"SP{step_index}"] = Z1
            schedule[f"Z2_{step_index}"] = Z2
            schedule[f"t{step_index}"] = Time
            schedule[f"mfc1_{step_index}"] = H2
            schedule[f"mfc2_{step_index}"] = Ar
            schedule[f"mfc3_{step_index}"] = O2
            schedule[f"video_{step_index}"] = Video

            step_index += 1

        return schedule

    def refresh_schedule_plot_from_table(self):
        schedule = self.build_schedule_dict_only()
        self.update_schedule_plot(schedule)

    def update_schedule_plot(self, schedule: dict):
        if not schedule:
            # Nothing to plot
            self.ax_temp.clear()
            self.ax_flow.clear()
            self.canvas.draw_idle()
            return

        times, z1, z2, mfc1, mfc2, mfc3 = schedule_to_timeseries(
            schedule
        )

        # Clear axes
        self.ax_temp.clear()
        self.ax_flow.clear()

        # ---- Temperature curves (left axis) ----
        line_z1, = self.ax_temp.plot(
            times, z1, label="Z1", color="orange"
        )
        line_z2, = self.ax_temp.plot(
            times, z2, label="Z2", color="red"
        )
        self.ax_temp.set_xlabel("Time (min)", fontsize=10)
        self.ax_temp.set_ylabel("Temperature", fontsize=10)

        # ---- Flow curves (right axis) ----
        line_ar, = self.ax_flow.step(
            times, mfc2, where="post", label="Ar", color="purple"
        )
        line_h2, = self.ax_flow.step(
            times, mfc1, where="post", label="H2", color="green"
        )
        line_o2, = self.ax_flow.step(
            times, mfc3, where="post", label="O2", color="blue"
        )
        self.ax_flow.set_ylabel("Flow rate", fontsize=10)

        # Ensure y-axes are on correct sides
        self.ax_temp.yaxis.set_label_position("left")
        self.ax_temp.yaxis.tick_left()
        self.ax_flow.yaxis.set_label_position("right")
        self.ax_flow.yaxis.tick_right()

        # Tick label font sizes
        for lbl in self.ax_temp.get_xticklabels() + self.ax_temp.get_yticklabels():
            lbl.set_fontsize(8)
        for lbl in self.ax_flow.get_yticklabels():
            lbl.set_fontsize(8)

        # ---- Legend (inside figure, above axes, short labels) ----
        handles = [line_z1, line_z2, line_ar, line_h2, line_o2]
        labels = ["Z1", "Z2", "Ar", "H2", "O2"]

        # Remove any previous figure-level legends
        for leg in self.fig.legends:
            leg.remove()

        self.fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.92),
            ncol=5,
            fontsize=8,
            frameon=False,      
        )

        # Leave space at top for the legend
        self.fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.88))
        self.ax_temp.set_xlim(left=0)

        self.canvas.draw_idle()

    def on_table_item_changed(self, item):
        table = self.ui.tableWidget
        row = item.row()

        # Define which columns must be filled to consider the row "complete"
        required_cols = [0, 1, 2, 3, 4, 5]  # Z1, Z2, Time, Ar, O2, H2

        row_filled = True
        for col in required_cols:
            cell = table.item(row, col)
            if cell is None or cell.text().strip() == "":
                row_filled = False
                break

        if not row_filled:
            return

        # Row is fully filled; rebuild whole schedule and update plot
        schedule = self.build_schedule_dict_only()
        self.update_schedule_plot(schedule)

    @QtCore.pyqtSlot(QtGui.QImage, float)
    def on_toupcam_frame(self, qimg, ts):
        """
        Receive full-resolution frames from ToupcamWorker.
        Heavy preview scaling and video writing are handled by
        VideoStreamWorker so this GUI slot stays lightweight.
        """
        label = self.ui.cameraLabel  # make sure this is the objectName in Qt Designer
        if label is None:
            return

        # QImage already owns its bytes from ToupcamWorker, so this assignment
        # avoids an expensive full-frame copy on every preview frame.
        self._last_frame = qimg
        self._last_frame_marker = ts
        drift_worker = getattr(self, "_lateral_drift_worker", None)
        if drift_worker is not None and self._lateral_drift_active:
            drift_worker.submit_frame(qimg, ts)
        focus_worker = getattr(self, "_focus_maintenance_worker", None)
        if (
            focus_worker is not None
            and self._focus_maintenance_active
            and not self._autofocus_running
            and not self._stage_move_running
        ):
            focus_worker.submit_frame(qimg, ts)

        if self.video_stream_worker is not None:
            self.video_stream_worker.enqueue_frame(qimg, ts, label.size())

    @QtCore.pyqtSlot(QtGui.QImage)
    def on_toupcam_preview(self, qimg):
        label = self.ui.cameraLabel
        if label is None or qimg.isNull():
            return

        self._last_preview_qimg = qimg
        label.setPixmap(QtGui.QPixmap.fromImage(self._draw_crosshair(qimg)))

    @QtCore.pyqtSlot(bool)
    def on_crosshair_toggled(self, checked):
        self._crosshair_enabled = bool(checked)
        self._refresh_camera_preview()

    @QtCore.pyqtSlot(int, float, str)
    def on_video_frame_recorded(self, frame_index: int, ts: float, recording_base: str):
        self._frame_index = frame_index

        if not self._sched_logging:
            return

        self._enqueue_schedule_row([
            "frame",
            ts, "",                    # ts is perf_counter; iso time optional
            "", "", "", "", "", "",     # yudian PV/SV/SPR fields blank
            "", "", "", "",             # yudian step fields blank
            "", "",                      # yudian status fields blank
            "", "", "", "", "", "",     # alicat fields blank
            frame_index,
            recording_base or "",
        ])

    @QtCore.pyqtSlot(str, str, float, int, int)
    def on_video_recording_started(self, video_path: str, log_path: str, fps: float, width: int, height: int):
        if self._active_run_dir:
            self._run_video_open = True
            self._active_run_video_metadata = self._build_active_video_metadata(
                resolution=(width, height)
            )
            self._active_run_video_metadata["recorded_fps"] = float(fps)
        print(f"[CAM] Recording to {video_path} at {fps} fps, size {width}x{height}")
        if log_path:
            print(f"[CAM] Logging frame timestamps to {log_path}")

    @QtCore.pyqtSlot()
    def on_video_recording_stopped(self):
        if self._active_run_dir or self._active_run_cleanup_pending:
            self._run_video_open = False
        if self._sched_logging:
            self.schedule_log_worker.flush_log()
        print("[CAM] Recording stopped and files closed.")
        self._maybe_finalize_recipe_hdf5()

    @QtCore.pyqtSlot(str)
    def on_video_recording_failed(self, message: str):
        print(message)
        self._is_recording = False
        self._recording_base = None
        if self._active_run_dir or self._active_run_cleanup_pending:
            self._run_video_open = False
            self._maybe_finalize_recipe_hdf5()

    @QtCore.pyqtSlot(str)
    def on_video_recording_warning(self, message: str):
        print(message)

    @QtCore.pyqtSlot()
    def on_start_recording_clicked(self):
        """
        Arm recording; VideoStreamWorker creates the VideoWriter on the next
        frame when the frame size is known.
        """
        if self._is_recording:
            print("[CAM] Already recording.")
            return

        self._is_recording = True
        self._frame_index = 0

        # create base name for both video and CSV log
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._recording_base = f"video_{ts_str}"
        out_dir = self._active_run_dir or self.raw_data_dir()

        self.video_stream_worker.start_recording(out_dir, self._recording_base, self._video_fps)
        print("[CAM] Recording started (worker will create video file on next frame).")

    @QtCore.pyqtSlot()
    def on_stop_recording_clicked(self):
        """
        Stop recording and close the video + CSV log file in VideoStreamWorker.
        """
        if not self._is_recording:
            print("[CAM] Not currently recording.")
            return

        self._is_recording = False
        self.video_stream_worker.stop_recording()
        self._recording_base = None
        self._frame_index = 0

        print("[CAM] Recording stop requested.")

    @QtCore.pyqtSlot()
    def on_capture_frame_clicked(self):
        """
        Save the last received frame to PNG inside ./data/raw_data.
        """
        if self._last_frame is None:
            print("[CAM] No frame available to capture.")
            return

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = self.raw_data_dir()
        filename = os.path.join(out_dir, f"snapshot_{ts_str}.png")

        ok = self._last_frame.save(filename, "PNG")
        if ok:
            print(f"[CAM] Saved snapshot to {filename}")
        else:
            print(f"[CAM] Failed to save snapshot to {filename}")

    @QtCore.pyqtSlot(int)
    def on_exposure_slider_changed(self, value: int):
        self.ui.exposureValueLabel.setText(f"Exposure: {value} ms")
        if not self.ui.autoExposureCheckBox.isChecked():
            if self.toupcam_worker:
                self.toupcam_worker.set_exposure_ms(value)

    @QtCore.pyqtSlot(int)
    def on_gain_slider_changed(self, value: int):
        self.ui.gainValueLabel.setText(f"Gain: {value}")
        if not self.ui.autoExposureCheckBox.isChecked():
            if self.toupcam_worker:
                self.toupcam_worker.set_gain(value)

    @QtCore.pyqtSlot(bool)
    def on_auto_exposure_toggled(self, checked: bool):
        if self.toupcam_worker:
            self.toupcam_worker.set_auto_exposure(checked)
        self.ui.exposureSlider.setEnabled(not checked)
        self.ui.gainSlider.setEnabled(not checked)

    @QtCore.pyqtSlot(dict)
    def on_toupcam_camera_settings(self, settings: dict):
        """
        Synchronize exposure/gain controls to the camera's current startup
        values without writing those same values back to the camera.
        """
        blockers = [
            QtCore.QSignalBlocker(self.ui.exposureSlider),
            QtCore.QSignalBlocker(self.ui.gainSlider),
            QtCore.QSignalBlocker(self.ui.autoExposureCheckBox),
        ]

        try:
            exposure_us = settings.get("exposure_us")
            exposure_min_us = settings.get("exposure_min_us")
            exposure_max_us = settings.get("exposure_max_us")
            gain = settings.get("gain")
            gain_min = settings.get("gain_min")
            gain_max = settings.get("gain_max")
            auto_exposure = bool(settings.get("auto_exposure", False))

            if exposure_min_us is not None and exposure_max_us is not None:
                exp_min_ms = max(1, int((int(exposure_min_us) + 999) // 1000))
                exp_max_ms = max(exp_min_ms, int((int(exposure_max_us) + 999) // 1000))
                self.ui.exposureSlider.setRange(exp_min_ms, exp_max_ms)

            if exposure_us is not None:
                exp_ms = max(1, int(round(int(exposure_us) / 1000.0)))
                exp_ms = max(self.ui.exposureSlider.minimum(), min(self.ui.exposureSlider.maximum(), exp_ms))
                self.ui.exposureSlider.setValue(exp_ms)
                self.ui.exposureValueLabel.setText(f"Exposure: {exp_ms} ms")

            if gain_min is not None and gain_max is not None:
                gain_min = int(gain_min)
                gain_max = max(gain_min, int(gain_max))
                self.ui.gainSlider.setRange(gain_min, gain_max)

            if gain is not None:
                gain = int(gain)
                gain = max(self.ui.gainSlider.minimum(), min(self.ui.gainSlider.maximum(), gain))
                self.ui.gainSlider.setValue(gain)
                self.ui.gainValueLabel.setText(f"Gain: {gain}")

            self.ui.autoExposureCheckBox.setChecked(auto_exposure)
            self.ui.exposureSlider.setEnabled(not auto_exposure)
            self.ui.gainSlider.setEnabled(not auto_exposure)

            print(
                "[CAM] Startup camera settings: "
                f"exposure={self.ui.exposureSlider.value()} ms, "
                f"gain={self.ui.gainSlider.value()}, "
                f"auto_exposure={auto_exposure}"
            )
        finally:
            del blockers

    @QtCore.pyqtSlot(list)
    def on_toupcam_resolutions(self, resolutions):
        """
        Slot gets list of resolutions from worker.
        Worker likely sends e.g. [(2592, 1944), (1296, 972), ...] or strings.
        Convert everything to nice text labels for the combo box.
        """
        # keep raw list in case the worker needs the index later
        self._toupcam_resolutions = resolutions

        self.ui.cameraResolutionComboBox.clear()

        text_labels = []
        for item in resolutions:
            if isinstance(item, str):
                # already a label
                text_labels.append(item)
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                w, h = item[0], item[1]
                text_labels.append(f"{w} x {h}")
            else:
                # fallback: stringify whatever it is
                text_labels.append(str(item))

        self.ui.cameraResolutionComboBox.addItems(text_labels)

    @QtCore.pyqtSlot(int)
    def on_camera_resolution_changed(self, idx: int):
        if self.toupcam_worker:
            self.toupcam_worker.set_resolution_index(idx)
        if self._lateral_drift_active:
            self._stop_lateral_drift_compensation()
            QtCore.QTimer.singleShot(
                1000,
                lambda: (
                    self._start_lateral_drift_compensation()
                    if self._schedule_running_active
                    else None
                ),
            )

    def closeEvent(self, event):
        if getattr(self, "robot_control", None) is not None and self.robot_control.busy:
            print("[ROBOT] Stop Robot and wait for it to finish before closing.")
            event.ignore()
            return
        if getattr(self, "_stage_move_running", False):
            print("[POSITION] A stage move is running. Press OFF and wait for it to stop before closing.")
            event.ignore()
            return
        if getattr(self, "_autofocus_running", False):
            print("[MICROSCOPE] Autofocus is running. Wait for it to finish before closing.")
            event.ignore()
            return

        try:
            if getattr(self, "_agent_chat_dock", None) is not None:
                self._agent_chat_dock.shutdown()
        except Exception:
            pass

        try:
            if getattr(self, "_gui_bridge_server", None) is not None:
                self._gui_bridge_server.stop()
        except Exception:
            pass

        try:
            if getattr(self, "_microscope_control_enabled", False):
                olympus_microscope.logout()
        except Exception as e:
            print(f"[MICROSCOPE ERROR] Logout on close failed: {e}")

        # Stop Toupcam worker
        try:
            if hasattr(self, "toupcam_worker") and self.toupcam_worker is not None:
                self.toupcam_worker.stop()
                self.toupcam_worker.wait(500)
        except Exception:
            pass

        # Stop camera streaming / recording worker
        try:
            if hasattr(self, "video_stream_worker") and self.video_stream_worker is not None:
                self.video_stream_worker.stop()
                self.video_stream_worker.wait(1000)
        except Exception:
            pass

        try:
            self._stop_stage_velocity_motion()
        except Exception:
            pass

        try:
            if (
                hasattr(self, "_lateral_drift_worker")
                and self._lateral_drift_worker is not None
            ):
                self._lateral_drift_worker.stop()
                self._lateral_drift_worker.wait(1000)
        except Exception:
            pass

        try:
            if (
                hasattr(self, "_focus_maintenance_worker")
                and self._focus_maintenance_worker is not None
            ):
                self._focus_maintenance_worker.stop()
                self._focus_maintenance_worker.wait(1000)
        except Exception:
            pass

        # Stop Yudian worker
        try:
            if hasattr(self, "yudian_worker") and self.yudian_worker is not None:
                self.yudian_worker.stop()
                self.yudian_worker.wait(500)
        except Exception:
            pass

        # Stop Alicat reader
        try:
            if hasattr(self, "reader") and self.reader is not None:
                self.reader.stop()
                self.reader.wait(500)
        except Exception:
            pass

        try:
            if (
                hasattr(self, "instrument_position_worker")
                and self.instrument_position_worker is not None
            ):
                self.instrument_position_worker.stop()
                self.instrument_position_worker.wait(1000)
        except Exception:
            pass

        # Stop schedule log worker after producers have stopped.
        try:
            if hasattr(self, "plot_timer") and self.plot_timer is not None:
                self.plot_timer.stop()
            if hasattr(self, "schedule_log_worker") and self.schedule_log_worker is not None:
                self._sched_logging = False
                self.schedule_log_worker.stop()
                self.schedule_log_worker.wait(1000)
        except Exception:
            pass

        try:
            if getattr(self, "robot_control", None) is not None:
                self.robot_control.shutdown()
        except Exception as exc:
            print(f"[ROBOT] Disconnect on close failed: {exc}")
        super().closeEvent(event)
        
    @QtCore.pyqtSlot()
    def on_pick_capture_directory(self):
        start_dir = self._capture_dir if self._capture_dir else self.data_dir(default_only=True)
    
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select folder for camera captures / videos",
            start_dir,
            QtWidgets.QFileDialog.ShowDirsOnly
        )
    
        if not chosen:
            return  # user cancelled
    
        chosen = os.path.abspath(chosen)
        os.makedirs(chosen, exist_ok=True)
    
        self._capture_dir = chosen
        self.settings.setValue("capture_dir", chosen)
    
        print(f"[DATA] Output directory set to: {chosen}")
        print(f"[DATA] Raw files will be stored in: {os.path.join(chosen, 'raw_data')}")
    
        # Optional UI display if you have something like this:
        self.ui.captureDirLineEdit.setText(chosen)
        # or self.statusBar().showMessage(f"Capture dir: {chosen}", 5000)

    @QtCore.pyqtSlot()
    def on_h5_base_name_changed(self):
        base_name = self._current_h5_base_name()
        self._h5_base_name = base_name
        self.settings.setValue("h5_base_name", base_name)
        widget = getattr(self.ui, "h5BaseNameLineEdit", None)
        if widget is not None and widget.text() != base_name:
            widget.setText(base_name)
        print(f"[HDF5] Base filename set to: {base_name}")
        
    def update_live_plot(self):
            """
            Updates the embedded Matplotlib plot from in-memory live data.
            """
            if not self._sched_logging:
                return
    
            try:
                if not self._live_yudian.get("t_min") and not self._live_alicat.get("t_min"):
                    return

                if not self._live_plot_initialized:
                    self._setup_live_plot_artists()

                t_y = self._live_yudian["t_min"]
                for key in ("PV_1", "SV_1", "PV_2", "SV_2"):
                    self._live_plot_lines[key].set_data(t_y, self._live_yudian[key])

                t_a = self._live_alicat["t_min"]
                for key in ("Ar_mass_flow", "H2_mass_flow", "O2_mass_flow"):
                    self._live_plot_lines[key].set_data(t_a, self._live_alicat[key])

                self.ax_temp.relim()
                self.ax_temp.autoscale_view()
                self.ax_flow.relim()
                self.ax_flow.autoscale_view()

                max_t = 0.0
                if t_y:
                    max_t = max(max_t, t_y[-1])
                if t_a:
                    max_t = max(max_t, t_a[-1])
                self.ax_temp.set_xlim(left=0, right=max(1.0, max_t * 1.05))
                self.canvas.draw_idle()
                return
    
                # Clear current axes
                self.ax_temp.clear()
                self.ax_flow.clear()
    
                # --- Plot Temperature (Left Axis) ---
                temp_series = [
                    ("PV_1", "Z1", "red", "-"),
                    ("SV_1", "Z1 SP", "red", "--"),
                    ("PV_2", "Z2", "orange", "-"),
                    ("SV_2", "Z2 SP", "orange", "--"),
                ]
                for col, label, color, style in temp_series:
                    y = self._live_yudian.get(col, [])
                    if y:
                        self.ax_temp.plot(
                            self._live_yudian["t_min"],
                            y,
                            label=label,
                            color=color,
                            linestyle=style,
                        )
    
                # --- Plot Gas Flows (Right Axis) ---
                flow_map = [("Ar", "purple"), ("H2", "green"), ("O2", "blue")]
                for base, color in flow_map:
                    col_flow = f"{base}_mass_flow"
                    y = self._live_alicat.get(col_flow, [])
                    if y:
                        self.ax_flow.plot(
                            self._live_alicat["t_min"],
                            y,
                            label=base,
                            color=color,
                        )
    
                # --- Formatting ---
                self.ax_temp.set_xlabel("Time (min)", fontsize=9)
                self.ax_temp.set_ylabel("Temp (°C)", fontsize=9)
                self.ax_flow.set_ylabel("Flow (sccm)", fontsize=9)
                self.ax_temp.grid(True, alpha=0.2)
                
                # Update Legend
                h1, l1 = self.ax_temp.get_legend_handles_labels()
                h2, l2 = self.ax_flow.get_legend_handles_labels()
                
                # Remove old legend and add unified one at the top
                for leg in list(self.fig.legends):
                    leg.remove()
                self.fig.legend(h1 + h2, l1 + l2, loc="upper center", 
                                bbox_to_anchor=(0.5, 0.95), ncol=4, fontsize=7, frameon=False)
    
                self.fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.90)
                self.canvas.draw_idle()
    
            except Exception as e:
                print(f"[LIVE PLOT ERROR] {e}")

        
class PIDSettingsDialog(QtWidgets.QDialog):
    """
    Simple dialog for editing PID gains on two Yudian controllers (addr 1 & 2).
    - Zone 1 -> addr 1
    - Zone 2 -> addr 2
    """
    def __init__(self, parent=None, yudian_worker=None):
        super().__init__(parent)
        self.yudian_worker = yudian_worker
        self.setWindowTitle("PID Settings")

        main_layout = QtWidgets.QVBoxLayout(self)

        # ---- Zone 1 PID ----
        group_z1 = QtWidgets.QGroupBox("Zone 1 (addr 1)")
        form_z1 = QtWidgets.QFormLayout(group_z1)

        self.z1_p_edit = QtWidgets.QLineEdit()
        self.z1_i_edit = QtWidgets.QLineEdit()
        self.z1_d_edit = QtWidgets.QLineEdit()

        # Optional: validators
        double_validator = QtGui.QDoubleValidator()
        for w in (self.z1_p_edit, self.z1_i_edit, self.z1_d_edit):
            w.setValidator(double_validator)

        form_z1.addRow("P:", self.z1_p_edit)
        form_z1.addRow("I:", self.z1_i_edit)
        form_z1.addRow("D:", self.z1_d_edit)

        self.z1_apply_btn = QtWidgets.QPushButton("Apply Zone 1")
        form_z1.addRow(self.z1_apply_btn)

        # ---- Zone 2 PID ----
        group_z2 = QtWidgets.QGroupBox("Zone 2 (addr 2)")
        form_z2 = QtWidgets.QFormLayout(group_z2)

        self.z2_p_edit = QtWidgets.QLineEdit()
        self.z2_i_edit = QtWidgets.QLineEdit()
        self.z2_d_edit = QtWidgets.QLineEdit()

        for w in (self.z2_p_edit, self.z2_i_edit, self.z2_d_edit):
            w.setValidator(double_validator)

        form_z2.addRow("P:", self.z2_p_edit)
        form_z2.addRow("I:", self.z2_i_edit)
        form_z2.addRow("D:", self.z2_d_edit)

        self.z2_apply_btn = QtWidgets.QPushButton("Apply Zone 2")
        form_z2.addRow(self.z2_apply_btn)

        # ---- Dialog buttons ----
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Close
        )
        button_box.rejected.connect(self.reject)

        # ---- Layout ----
        main_layout.addWidget(group_z1)
        main_layout.addWidget(group_z2)
        main_layout.addWidget(button_box)

        # ---- Signals ----
        self.z1_apply_btn.clicked.connect(self.on_apply_z1)
        self.z2_apply_btn.clicked.connect(self.on_apply_z2)
        
        if self.yudian_worker is not None:
            # When worker finishes reading PID, update our fields
            self.yudian_worker.pid_values_ready.connect(self.on_pid_values)

            # Request current PID for both controllers
            self.yudian_worker.request_read_pid(1)
            self.yudian_worker.request_read_pid(2)

    def _get_pid_values(self, p_edit, i_edit, d_edit):
        """
        Read PID values from line edits as floats.
        Empty fields default to 0.0.
        """
        def val(e):
            text = e.text().strip()
            return float(text) if text != "" else 0.0

        return val(p_edit), val(i_edit), val(d_edit)

    def on_apply_z1(self):
        if not self.yudian_worker:
            return
        p, i, d = self._get_pid_values(self.z1_p_edit, self.z1_i_edit, self.z1_d_edit)
        # Queue command to worker: addr 1
        self.yudian_worker.request_set_pid(1, p, i, d)

    def on_apply_z2(self):
        if not self.yudian_worker:
            return
        p, i, d = self._get_pid_values(self.z2_p_edit, self.z2_i_edit, self.z2_d_edit)
        # Queue command to worker: addr 2
        self.yudian_worker.request_set_pid(2, p, i, d)
        
    @QtCore.pyqtSlot(int, float, float, float)
    def on_pid_values(self, addr, p, i, d):
        """
        Receive PID values from YudianWorker and populate the appropriate fields.
        """
        if addr == 1:
            self.z1_p_edit.setText(str(p))
            self.z1_i_edit.setText(str(i))
            self.z1_d_edit.setText(str(d))
        elif addr == 2:
            self.z2_p_edit.setText(str(p))
            self.z2_i_edit.setText(str(i))
            self.z2_d_edit.setText(str(d))
            


# %% ====================== run application ===============================

if __name__ == "__main__":
    if not QtWidgets.QApplication.instance():
        app = QtWidgets.QApplication(sys.argv)
    else:
        app = QtWidgets.QApplication.instance()
    window = App()
    app.setStyle("fusion")
    window.show()
    sys.exit(app.exec_())
