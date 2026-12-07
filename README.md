# AutoCVD

AutoCVD is a Python application for controlling an automated CVD furnace,
camera, microscope, microscope stage, crucible motor, and supporting gas-flow
hardware.

The codebase is organized into three main areas:

- `autocvd/instruments/`
  - instrument communication adapters
  - hardware addresses and persistent instrument defaults
- `autocvd/gui/`
  - Qt application entrypoint
  - UI assets
  - Qt worker threads used by the GUI
- `autocvd/core/`
  - headless orchestration API
  - recipe helpers
  - autofocus logic
  - schedule execution and data logging

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for environment and lockfile management
- Windows, for the packaged camera driver assets and current hardware setup

## Installation

Clone the repository and create the project environment:

```powershell
git clone https://github.com/sumner-harris/AutoCVD.git
cd AutoCVD
uv sync
```

The repository includes a `uv.lock` file. After cloning, `uv sync` will create
an environment from the locked dependency set.

## Machine-local configuration

Production addresses, ports, paths, robot program names, and calibrated stage
and focus values are intentionally kept outside Git. Copy
`settings.example.toml` to `%LOCALAPPDATA%\AutoCVD\settings.toml` and replace
the examples with values for that machine. You can instead set
`AUTOCVD_CONFIG` to an absolute TOML path or use
`%PROGRAMDATA%\AutoCVD\settings.toml`. A repository-local
`settings.local.toml` is supported and ignored by Git, but an external path is
safer because pulls, cleanups, and reinstalls cannot overwrite it.

## Launching the GUI

The GUI can be launched in any of these ways:

```powershell
uv run autocvd-gui
```

```powershell
uv run python -m autocvd gui
```

```powershell
uv run python launch_gui.py
```

If you prefer an installed command in the project environment, activate the
environment created by `uv sync` and run:

```powershell
autocvd-gui
```

## Agent chat

AutoCVD includes a tool-aware chat interface for operator-in-the-loop control.
The chat backend uses the OpenAI API, and hardware-changing actions require an
explicit approval step unless you opt into automatic approval.

Set your API key in the environment, then launch the chat from the command line:

```powershell
$env:OPENAI_API_KEY = "your_api_key_here"
uv run autocvd-chat
```

By default, both CLI chat and the in-GUI chat dock use the running GUI as the
hardware authority. The GUI owns the configured serial port, executes commands on its existing
`YudianWorker`, and keeps the normal recipe video/log/HDF5 lifecycle. Start the
GUI first. Direct headless control is an explicit fallback and requires the GUI
to be closed:

```powershell
uv run autocvd-chat --headless
```

You can also launch the main GUI and open the chat dock from the `Agent` menu.

Chat shortcuts:

- `/approve` executes the pending hardware action
- `/cancel` clears the pending hardware action
- `/clear` resets the conversation
- `/exit` leaves the CLI chat

The package-level command router also supports:

```powershell
uv run python -m autocvd chat
```

The default chat model is `gpt-5.4`. You can override it by setting
`AUTOCVD_AGENT_MODEL` or by passing `--model` to `autocvd-chat`.

## MCP server

AutoCVD includes a FastMCP server that exposes a curated set of tools,
resources, and prompts. The default server connects to the authenticated local
bridge published by the running GUI; it never opens COM3 itself.

Launch it over stdio:

```powershell
uv run autocvd-mcp
```

Or over HTTP:

```powershell
uv run autocvd-mcp --transport http --host 127.0.0.1 --port 8000
```

For direct headless operation with the GUI closed:

```powershell
uv run autocvd-mcp --headless
```

GUI-backed recipe starts return immediately with the allocated raw-run and
HDF5 paths. Agents can poll `get_run_status` and can request the GUI's normal
safe-state stop with `abort_schedule`. `run_recipe_file` accepts JSON, H5, and
HDF5 inputs plus optional `output_dir` and `base_name` values.

`load_position` starts a Prior move to the configured load coordinate together
with crucible OUT; `growth_position` moves to the configured Z2 center together
with crucible IN. `stage_out` moves only the Prior stage to the configured load coordinate. GUI-backed
calls return with `ready: false` while motion is in progress. Poll
`get_position_move_status` until `ready: true` or an error is reported. The
Crucible Stage `OFF` control (also exposed as `crucible_off` in GUI-backed mode)
sends a controlled Prior stop and crucible OFF.
The operator-confirmed Z2 center is guarded against the configured -X limit.
A newly observed limit or a failed readback prevents `ready: true`.

### GUI control bridge

The bridge uses an authenticated, per-process local named pipe on Windows (a
Unix-domain socket on other platforms). Its discovery record is written under
the current user's local application-data directory. Requests are marshalled
onto the Qt GUI thread, and all temperature/schedule/MFC commands are queued on
the GUI's existing worker. Cached GUI readings serve agent state requests, so
the bridge does not create a second Yudian serial session.

You can also use the package router:

```powershell
uv run python -m autocvd mcp
```

## Meca500 sample transfer

The GUI includes a **Meca500 Sample Transfer** dock for the configured robot.
Select holder position 1–10, then use **Load Sample**,
**Remove Sample**, or **Transfer Demo** with a configurable wait. The dock also
provides the four individual saved-program functions, a hardware-free plan
preview, and explicit Connect, Prepare, and Stop controls.

Only position 1 is configured initially, using the four supplied program
names. Positions 2–10 remain unavailable until their exact pick/place pairs
are added to `[robot].holder_programs` in the machine-local settings file.
Robot commands are GUI-owned, asynchronous, and completion-checked. There is
no headless robot fallback and no automatic connection or homing at startup.

MCP exposes `get_robot_status`, `preview_sample_transfer`, `connect_robot`,
`prepare_robot`, `load_sample`, `remove_sample`, `run_transfer_demo`,
`run_robot_function`, and `stop_robot`. All physical actions require operator
intent; transfer starts require approval of the previewed plan. See
[the robot workflow](docs/robot_transfer.md) for setup, exact sequences,
recipe integration, stop behavior, and offline verification.

## Headless usage

AutoCVD exposes a package-level API for headless control:

```python
import autocvd

temps = autocvd.read_temperatures()
result = autocvd.run_schedule(schedule_dict)
print(result.log_path)
```

Use this direct API only while the GUI is closed. It intentionally remains a
separate operating mode from the GUI bridge.

The package also includes a small headless smoke test:

```powershell
uv run python headless_example.py
```

## Offline post-processing

AutoCVD includes hardware-independent workflows for correcting recorded-video
playback timing and segmenting a video-relative time range. Inputs may be a
standalone video or an AutoCVD H5/HDF5 archive containing encoded video and
frame timestamps.

```powershell
uv run autocvd-video-process "C:\data\run\video.avi"
uv run autocvd-segment "C:\data\run.h5" 960 1030
```

The video workflow uses a fast encoded-stream timing correction for AVI files
by default. Telemetry overlays are optional because they require re-encoding
and can interfere with segmentation. See
`autocvd/postprocessing/README.md` for Python APIs and additional options.

## Hardware assets

The repository includes:

- `toupcam.py`
- `toupcam.dll`

These are used by the camera integration and are expected to live at the
repository root.

## Verification

To run the package verification helper:

```powershell
uv run python verify_package.py
```
