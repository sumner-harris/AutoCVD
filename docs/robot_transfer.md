# Meca500 sample transfer

AutoCVD uses Mecademic's official `mecademicpy` SDK with a single persistent
robot control session owned by the visible GUI. External MCP and in-GUI chat
route to the same GUI controller. Firmware **10.2.1** supports starting named
saved programs. Its compatibility path uses the four exact program names
confirmed working by the operator in MecaPortal, without sending the SDK's
listing request that timed out on this firmware. The GUI reports program
availability as **operator-confirmed**, not verified by a robot listing.
Firmware upgrades are not required for this path.

References: [the supplied user manual](https://resources.mecademic.com/en/doc/MC-UM-MECA500/2025.A/manual/index.html),
[Mecademic Python API](https://github.com/Mecademic/mecademicpy), and
[firmware 10.2 programming manual](https://hs.mecademic.com/hubfs/Support%20Knowledge%20Base/Robots/Downloads/Programming%20Manuals/MC-PM-EN-10-2-A.pdf).

## Setup and operator test

Use Python 3.11 for the initial test. Run `uv sync --python 3.11` to install the
locked SDK dependency. Keep the GUI visible, and start it normally with
`uv run autocvd-gui`. The Robot menu can restore a hidden sample-transfer dock.
The robot session is not connected automatically when the GUI opens.

1. After starting/reconnecting the GUI and MCP, complete the AGENTS.md read-only
   acceptance check: `read_system_state` and `get_run_status`. Require valid,
   current furnace/gas readings and `control_mode: gui_bridge`.
2. In the dock, select position **1** and click **Preview Demo Plan (no motion)**.
   This is entirely offline; it does not connect to the robot or stage.
3. Release MecaPortal's controlling connection. Its monitoring view may remain
   open. Ensure the taught paths, gripper, holder, crucible, and working area are
   ready for the proposed transfer. AutoCVD does not infer clearance, sample
   presence, grasp success, or an appropriate transfer temperature from a
   completed robot program.
4. With operator authorization, use **Connect Robot**. Inspect connected/ready
   state. **Prepare (Activate / Home / Resume)** is a separate approved physical
   action; it may move the arm. Preparation refuses a nonempty queue and does
   not reset robot errors or switch off simulation/recovery modes automatically.
   If already activated, homed, unpaused, and idle, preparation is unnecessary.
5. Select a demo wait, inspect the exact eight-step confirmation, and approve
   **Transfer Demo** only when ready. The default wait is **5 seconds**; the
   allowed range is 0–3600 seconds. No recipe is started by a demo.
6. Observe the visible GUI and the work area. Poll `get_robot_status` every few
   seconds. `accepted: true` / `state: queued` means admission, not completion.
   Require `active: false`, `state: completed`, and valid robot readiness at the
   end of a successful operation.

The sample-location note is informational: AutoCVD has no sample-location
sensor. It does not cause a transfer rejection. A failed preflight now reports
whether it was checking robot readiness or saved programs, before transfer
motion. SDK listing timeouts on other firmware remain failures; there is no
automatic fallback to operator confirmation after a timeout. The console also
prints the original traceback. Preserve that message for diagnosis. Keep
MecaPortal in monitoring mode while AutoCVD controls the robot.

No live motion was used in the development tests. Initial live acceptance must
be performed with an operator and explicit approval of the exact plan.

## Transfer sequences

| Step | Load Sample (holder → crucible) | Remove Sample (crucible → holder) |
| --- | --- | --- |
| 1 | Coordinated load position, wait for ready | Coordinated load position, wait for ready |
| 2 | Holder pick program, wait for completion | Configured crucible-pick program, wait for completion |
| 3 | Configured crucible-place program, wait for completion | Holder place program, wait for completion |
| 4 | Coordinated growth position, wait for ready | Done; crucible stays at load position |

**Transfer Demo** performs all four Load steps, waits the configured duration,
then performs all three Remove steps. It leaves the crucible at load position,
matching the requested eight-step sequence. Each positioning step uses
AutoCVD's existing verified Prior/crucible coordinator, including its limit
guards and observed SmartMotor trajectory completion. A failed position check
prevents the next robot program from starting.

For an experiment, complete **Load Sample**, then inspect and approve the
recipe with the existing `run_recipe_file` workflow. Wait for the run to finish,
recording to close, and HDF5 output to finalize; determine when the sample is
ready for transfer. Then approve **Remove Sample**. Recipe execution, output
directories, and furnace/gas safe-state behavior remain GUI-managed.

## Configuring ten holder positions

Edit the machine-local TOML file with exact commissioned on-robot names. Keep
that file outside Git; `settings.example.toml` documents the complete schema:

```toml
[instruments]
meca500_address = "192.0.2.20"

[robot]
holder_programs = { "1" = { pick = "example-pick-holder-1", place = "example-place-holder-1" } }
crucible_programs = { place = "example-place-crucible", pick = "example-pick-crucible" }
confirmed_programs = []
```

Restart the GUI when idle after changing configuration. Missing positions are
unavailable in the GUI and rejected through MCP before any motion. Names are
validated before sending a command. On firmware 10.2, also add each newly
commissioned name to `confirmed_programs` only after the operator
verifies it in MecaPortal. An unconfirmed name rejects the entire plan before
stage motion. On other firmware, every program must be present and valid in
the robot's SDK file listing before coordinated stage motion. AutoCVD never
uploads, edits, or overwrites taught programs.

## MCP calls

| Tool | Arguments / purpose |
| --- | --- |
| `get_robot_status` | Cached GUI transfer and SDK-monitor status; no connection opened |
| `preview_sample_transfer` | `operation="load"`, `"remove"`, or `"demo"`, `sample_position=1`, optional `wait_seconds=5` |
| `connect_robot` | Explicitly acquire the GUI-owned robot connection |
| `prepare_robot` | Explicit activate/home/resume of an empty queue |
| `load_sample` | `sample_position=1` |
| `remove_sample` | `sample_position=1` |
| `run_transfer_demo` | `sample_position=1`, optional `wait_seconds=5` |
| `run_robot_function` | `function="pick_holder"`, `"place_crucible"`, `"pick_crucible"`, or `"place_holder"`; optional `sample_position=1` |
| `stop_robot` | Cancel queued/active transfer, pause/clear robot motion, stop transfer stage motion |

An individual function runs only its saved program. First execute
`load_position` and wait for `get_position_move_status.ready: true`. The robot
worker also checks fresh stage coordinates, stage idle, and crucible trajectory
idle. Direct crucible commands invalidate the earlier load-position readiness.
Individual functions can also be previewed with `preview_sample_transfer`.

All starts return promptly, while a Qt worker executes the admitted task. The
GUI reserves shared motion controls before returning; duplicate starts and
overlapping recipe/stage/autofocus actions are rejected. Programs use the exact
quoted syntax `StartProgram("name")`. A start acknowledgement (2063) is followed
by a motion checkpoint and `WaitIdle`, so receipt of the acknowledgement alone
never advances the sequence. A program-not-found response (3017) fails the
operation before a completion checkpoint is queued. If a confirmed program
was deleted or changed on the robot after commissioning, its availability or
validity cannot be checked ahead of the first stage move on firmware 10.2.
Inspect the taught programs before commissioning a transfer.

In-GUI chat marks every physical robot action as requiring confirmation. MCP
has no approval dialog: the calling agent must enforce operator authorization
and review the exact plan. There is no direct/headless robot-control API.

## Stop and recovery

**Stop Robot / Transfer** and `stop_robot` request cancellation, robot
`PauseMotion` and `ClearMotion`, and controlled Prior/crucible stops when the
transfer used those devices. Crucible Stage **OFF** routes to this stop while a
robot operation is active. The worker checks paused/empty robot state and, when
needed, stage/trajectory stopped readbacks. It reports readback and stop errors
instead of claiming completion after a transport acknowledgment.

A cancelled transfer ends in `state: error`, even when its stop readbacks are
confirmed. Inspect `robot`, `robot_stop`, `stop_errors`, and `position_stop` in the final
status. A deactivated robot can also confirm stopped state with engaged brakes
and a verified empty command queue. A stop with unverified motion sets
`motion_uncertain` and prevents new
transfers/preparation until a subsequent stop is verified. Reconnecting alone
does not clear this condition. There is no automatic retry or reverse sequence.
Sample location is not sensed; inspect it before recovery or repeating a step.

Robot Stop does not abort the furnace recipe or change furnace temperatures or
gas flows. The existing `abort_schedule` continues to own the furnace safe-state
path. The GUI refuses to close while a robot task is active; stop and wait first.

## Offline checks

```powershell
uv run python verify_package.py
uv run python -m unittest discover -s tests -v
```

Tests use fakes and local IPC endpoints, including ordering, missing programs,
time/slot validation, start acknowledgment versus completion, cancellation of
queued work, overlap rejection, cached state, MCP discovery, confirmation
flags, stop readbacks, and failed-stop interlocks. They do not instantiate a
live production window or connect to laboratory hardware.
