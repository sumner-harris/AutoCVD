# AutoCVD GUI and Agent Operating Guide

This file governs work in this repository. AutoCVD controls production CVD,
gas-flow, microscope, stage, camera, and crucible hardware. Treat every live
control call as a real laboratory action.

Read `README.md` before changing or operating the system.

## Core architecture: one hardware owner, two control surfaces

The supported production arrangement is:

```text
Operator at visible GUI ─┐
                         ├─> AutoCVD GUI ─> YudianWorker ─> configured serial port
Codex/chat/MCP agent ────┘          └─────> GUI-managed MFC/video/logging
```

- Keep the AutoCVD GUI open and visible during an experiment.
- Use MCP tools instead of computer control when possible.
- The GUI is the sole owner of the configured serial port. Its `YudianWorker` performs temperature
  polling, temperature commands, recipe execution, and schedule MFC commands.
- In-GUI chat calls the GUI dispatcher directly.
- External chat and MCP clients use the authenticated local GUI bridge in
  `autocvd/bridge.py`; requests are marshalled onto the GUI thread by
  `autocvd/gui/control_bridge.py`.
- Cached GUI readings serve agent read requests. A read must not open another
  Yudian serial session.
- “Dual GUI and agent use” means two coordinated interfaces to one GUI-owned
  control path. It never means two processes independently controlling COM3.
- Do not instantiate `AutoCVDSystem` for live control while the GUI is open.
- Do not add `--headless`, retry the serial port directly, or silently fall back to the
  headless API when the bridge is unavailable.

An operator may use GUI controls while an agent is connected, but both must
coordinate. Never submit duplicate commands, start two recipes, or edit the
loaded recipe table while a start is pending or a recipe is active.

## Starting the system

Preferred production order:

1. Start the GUI from this repository with `autocvd-gui.bat` or
   `uv run autocvd-gui`.
2. Wait for the GUI to display valid temperature and Alicat readings.
3. Start or reconnect the external agent/MCP client.
4. Perform the read-only acceptance check below before any write.

The normal MCP command is:

```powershell
uv run autocvd-mcp
```

It connects to the current GUI bridge and does not open COM3. The discovering
client resolves the bridge again on each call, so an MCP process can survive a
GUI restart.

Headless mode is a separate, mutually exclusive operating mode:

```powershell
uv run autocvd-mcp --headless
```

Use headless mode only when the GUI is closed and the user explicitly asks for
headless operation. Never choose it merely because the GUI bridge failed.

## Mandatory read-only acceptance check

After a restart or reconnect, use the MCP tools rather than a direct serial
probe:

1. Call `read_system_state`.
2. Call `get_run_status`.
3. Confirm `control_mode` is `gui_bridge`.
4. Confirm Z1 and Z2 values and controller states are present and plausible.
5. Confirm all three MFC records are present with the expected gases.
6. Confirm whether `active`, `start_pending`, and `recording` are true or
   false. Never assume the system is idle.

An empty record, missing field, stale timestamp, bridge error, or inconsistent
GUI display is a failed check. Report it and stop; do not substitute zeroes or
open COM3 separately.

Read-only checks do not authorize any hardware change.

## Hardware map and recipe columns

The production source of truth is the machine-local TOML file loaded by
`autocvd/instruments/settings.py`. Keep that file outside Git; see
`settings.example.toml` for its schema.

| Logical key | Gas |
| --- | --- |
| `mfc1` | H2 |
| `mfc2` | Ar |
| `mfc3` | O2 |

The configured Alicat server provides all three MFCs. Yudian addresses 1 and 2
are Z1 and Z2 on the configured serial port.

Recipe rows normally use this order:

```text
Z1, Z2, time, Ar, O2, H2, Video
```

Schedule dictionaries map those columns as follows:

- `SPn`: Z1 temperature
- `Z2_n`: Z2 temperature
- `tn`: transition/dwell time in minutes
- `mfc1_n`: H2 flow
- `mfc2_n`: Ar flow
- `mfc3_n`: O2 flow
- `video_n`: `1` to record, otherwise `0`

Do not infer gas identity from port order or legacy standalone GUI labels.
Verify the gas names and values in every populated recipe row.

## Recipe inspection and modification

Recipes may come from JSON or from the embedded recipe in an AutoCVD `.h5` or
`.hdf5` archive. Never select a recipe merely because it is the newest file.
Match the path and description supplied by the user.

Before requesting approval to run:

1. Use `load_recipe_file` or the offline HDF5 helpers to inspect the source.
2. Preserve the source recipe; never overwrite a historical archive.
3. Identify every populated row and explain the schedule semantics.
4. Apply only the requested edits and show the exact before/after values and
   affected row numbers.
5. Recheck Z1, Z2, time, Ar, O2, H2, and Video for every populated row.
6. Verify the GUI metadata table, output directory, HDF5 base name, objective,
   camera, stage, microscope Z, temperatures, and gas readbacks.

`run_recipe_file` replays the recipe as stored. For a modified experiment,
prefer creating a new derived JSON recipe with the original metadata and the
reviewed edits, then run that derived file. Give it a descriptive name and do
not modify the source HDF5. `run_schedule_json` may be used for an explicitly
reviewed schedule dictionary, but it does not by itself restore source
metadata into the GUI table.

Schedule step numbers must be contiguous from 1. Every step requires `SPn` and
`tn`; normal two-zone recipes should explicitly include Z2, all three gases,
and Video values for every step. Missing flow keys mean “leave unchanged,” not
zero, so specify intended zeroes explicitly.

Timing semantics are safety-critical:

- On a non-final row, positive `tn` is the transition time from that row's
  temperatures to the next row's temperatures; it is not a dwell on the same
  row.
- Positive `tn` on the final row is a dwell.
- `tn == 0` places both controllers in HOLD and ends the schedule.
- `tn == -121` places both controllers in STOP and ends the schedule.
- Any other negative time is invalid.

## Output requirements

All experiment output must be beneath the machine-local `[data].root` directory.

Before a run, choose a descriptive subfolder and base name. Do not overwrite an
existing run. The GUI bridge enforces the data-root boundary for `output_dir`.

`run_recipe_file` accepts `recipe_path`, optional `output_dir`, and optional
`base_name`. A GUI-backed start allocates a unique raw-run directory and HDF5
path, then returns immediately with `state: queued`. Queued means accepted, not
started or completed.

The GUI manages the complete lifecycle: recipe snapshot, CSV logging, video,
frame timestamps, autofocus/focus support, raw-run preservation, and final
HDF5 export. Do not reproduce these in a parallel headless process.

## Approval boundary

Reading state and loading/inspecting a recipe are non-mutating. The following
are hardware-changing actions and require clear user intent:

- starting a recipe or schedule;
- changing temperatures or gas flows;
- moving the stage, objective, microscope Z, or crucible;
- starting autofocus;
- changing camera/recording state;
- stopping or aborting a run, except when the user has explicitly commanded
  an immediate abort.

Before starting an experiment, present a concise final run summary containing:

- source recipe and derived recipe, if any;
- every requested modification;
- output directory and base name;
- key temperature, timing, gas, and Video settings;
- current idle/readiness status.

Obtain a final go-ahead for that exact plan. Do not treat “the system is ready,”
a substrate being loaded, or approval of an earlier run as approval to start a
new or modified recipe. MCP itself has no approval dialog; the calling agent is
responsible for enforcing this boundary.

An explicit instruction such as “abort the run” is authorization to call
`abort_schedule` immediately. Do not delay an explicit abort to ask for another
confirmation.

## Running and monitoring

Start GUI-backed work with `run_recipe_file` or `run_schedule_json`. Never call
both for the same experiment.

After submission:

1. Confirm the response says `accepted: true` and capture `run_dir`, `h5_path`,
   and `run_stem` when returned.
2. Poll `get_run_status`; do not infer completion from elapsed time.
3. Keep the GUI visible for operator supervision.
4. Use `read_system_state`, `read_temperatures`, or `read_mfc` for readbacks.
   Values are GUI-cached and may lag by a polling interval.
5. Avoid aggressive polling. A several-second interval is normally adequate.
6. Report meaningful transitions, errors, completion, or required operator
   action; do not flood the user with unchanged readings.
7. Consider the run complete only when `active` and `start_pending` are false,
   recording has stopped, and the expected output has finalized.
8. Verify and report the final HDF5 path. On failure or abort, preserve and
   report the raw-run directory even when no final HDF5 is produced.

The operator may manually start a recipe in the GUI. In that case an agent may
monitor the same run and respond to an explicit abort request, but must not
queue another recipe.

## Abort and safe state

`abort_schedule` invokes the GUI's normal Stop path. It is the supported abort
mechanism while the GUI owns the system. It requests schedule termination,
stops schedule/video file writing, commands both zones toward 20 C at 50 C/min,
and commands all three MFCs to 0 sccm.

After an abort request:

1. Poll `get_run_status` until `active`, `start_pending`, and `recording` are
   false or an error is reported.
2. Read back both zones and all MFCs.
3. Report the observed state; never claim a safe state solely because the abort
   call was accepted.
4. Preserve partial recipe, CSV, video, timestamp, and raw-run files.

Do not use `crucible_off` as a whole-system emergency stop. Do not test abort or
safe-state behavior against live hardware without explicit operator approval.

## MCP tool policy

Read/inspect tools:

- `read_system_state`, `read_temperatures`, `read_mfc`
- `get_run_status`
- `get_stage_xy`, `get_objective`, `get_microscope_z`
- `load_recipe_file`

Write/run tools:

- `run_recipe_file`, `run_schedule_json`, `abort_schedule`
- `set_zone_target`, `set_flows`
- `move_stage_xy`, `move_stage_to_center`
- `set_objective`, `move_microscope_z`, `autofocus`
- `crucible_in`, `crucible_out`, `crucible_off`

Tool success has specific meanings:

- `queued` means the GUI worker accepted a command; verify its readback.
- `accepted` on a recipe means the start was admitted; monitor status.
- A transport response does not prove the physical device reached its target.
- Never manufacture a successful value after a timeout or missing reading.

## Offline video processing

Video timing correction and segmentation in `autocvd/postprocessing` are
offline operations and must not connect to hardware.

When the user requests real-time playback correction after a run, wait until
recording is closed, then process the recorded video or final HDF5 using the
post-processing workflow. Preserve the original recording. Run segmentation
only after the user supplies the desired video-relative time range.

## Development and verification

Software work must preserve the single-owner invariant. Any new external API,
chat tool, automation, or MCP tool must route GUI-mode hardware operations
through the GUI bridge. It must not instantiate a competing COM3 owner.

Safe software-only checks include:

```powershell
uv run python verify_package.py
uv run python -m unittest discover -s tests -v
```

Tests must use fakes, cached data, or local IPC test endpoints. Do not launch
the production GUI, open COM3, move hardware, set temperatures/flows, start a
camera recording, or run a recipe as an ordinary test. A live acceptance test
requires an operator, an explicit request, and the read-only acceptance check
first.

When changing the bridge or control API, verify at minimum:

- the MCP server starts without opening hardware;
- its tool list is available;
- a read-only call reaches the running GUI;
- no second serial connection is attempted;
- duplicate recipe submission is rejected;
- queued-run abort remains effective;
- GUI shutdown removes or invalidates its discovery endpoint;
- unrelated user changes and experimental data remain untouched.
