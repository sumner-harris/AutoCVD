# -*- coding: utf-8 -*-
# utils.py

from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def plot_schedule_log(log_path_or_dir, *, save_png=True, show=True):
    """
    Modified single-plot view with custom color schemes and external legend.
    """

    p = Path(log_path_or_dir)
    if p.is_dir():
        logs = sorted(p.glob("schedule_log_*.csv"), key=lambda x: x.stat().st_mtime)
        if not logs:
            raise FileNotFoundError(f"No schedule_log_*.csv found in {p}")
        log_path = logs[-1]
    else:
        log_path = p

    df = pd.read_csv(log_path)

    if "t_perf_s" not in df.columns:
        raise ValueError("schedule log missing 't_perf_s' column")

    df["t_perf_s"] = pd.to_numeric(df["t_perf_s"], errors="coerce")
    df = df.dropna(subset=["t_perf_s"]).copy()
    t0 = df["t_perf_s"].min()
    df["t_min"] = (df["t_perf_s"] - t0) / 60.0

    if "event" in df.columns:
        df_y = df[df["event"] == "yudian"].sort_values("t_min").copy()
        df_a = df[df["event"] == "alicat"].sort_values("t_min").copy()
        df_f = df[df["event"] == "frame"].sort_values("t_min").copy()
    else:
        df_y, df_a, df_f = df, df.iloc[0:0], df.iloc[0:0]

    # Camera intervals
    intervals = []
    if not df_f.empty and "video_base" in df_f.columns:
        g = df_f.dropna(subset=["video_base"]).copy()
        g = g[g["video_base"].astype(str).str.len() > 0]
        for _, gg in g.groupby("video_base"):
            intervals.append((float(gg["t_min"].min()), float(gg["t_min"].max())))

    # Build plot
    fig, axT = plt.subplots(figsize=(10, 6))
    axF = axT.twinx()

    for s, e in intervals:
        axT.axvspan(s, e, color="0.85", alpha=0.5, zorder=0)

    # ---- Temperature Plotting ----
    # Mapping: (column, label, color, linestyle, alpha)
    temp_series = [
        ("PV_1", "Z1 PV", "red", "-", 1.0),
        ("SV_1", "Z1 SV", "red", "--", 0.8),
        ("PV_2", "Z2 PV", "orange", "-", 1.0),
        ("SV_2", "Z2 SV", "orange", "--", 0.8),
    ]
    
    for col, label, color, style, alpha in temp_series:
        if col in df_y.columns:
            y = pd.to_numeric(df_y[col], errors="coerce")
            axT.plot(df_y["t_min"], y, label=label, color=color, linestyle=style, alpha=alpha)

    axT.set_xlabel("Time (min)")
    axT.set_ylabel("Temperature (°C)")

    # ---- Gas Flow Plotting ----
    # Mapping: (base_col, label_prefix, color)
    flow_map = [
        ("Ar", "Ar", "purple"),
        ("H2", "H2", "yellow"),
        ("O2", "O2", "blue"),
    ]

    for base, label, color in flow_map:
        # Actual Flow
        col_flow = f"{base}_mass_flow"
        if col_flow in df_a.columns:
            y = pd.to_numeric(df_a[col_flow], errors="coerce")
            axF.plot(df_a["t_min"], y, label=f"{label}", color=color, linestyle="-",alpha=0.7)
        
        # Setpoint
        col_sp = f"{base}_setpoint"
        if col_sp in df_a.columns:
            y = pd.to_numeric(df_a[col_sp], errors="coerce")
            axF.plot(df_a["t_min"], y, label=f"{label} SP", color=color, linestyle="--", alpha=0.7)

    axF.set_ylabel("Flow (sccm)")
    axT.grid(True, alpha=0.3)

    # ---- Simplified External Legend ----
    h1, l1 = axT.get_legend_handles_labels()
    h2, l2 = axF.get_legend_handles_labels()
    
    # Place legend to the right of the plot area
    axT.legend(h1 + h2, l1 + l2, 
               loc='upper left', 
               bbox_to_anchor=(1.15, 1.0),
               fontsize='small',
               frameon=False)

    if save_png:
        out_path = log_path.with_name(log_path.stem + "_plot.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight", transparent=False)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return log_path

def build_example_schedule() -> Dict[str, float]:
    """
    Build a simulated schedule dictionary in the same style as your app:

      - Z1 (addr 1) temperature setpoints in SPn
      - Z2 (addr 2) temperature setpoints in Z2_n
      - Step durations tn (minutes)
      - MFC setpoints mfc1_n (H2), mfc2_n (Ar), mfc3_n (O2) in sccm

    Scenario:

      1) Start at 20 °C
         Ramp Z1 to 250 °C and Z2 to 800 °C in 10 minutes
         Ar = 5 sccm, H2 = 0, O2 = 0

      2) Hold Z1/Z2 at 250/800 for 5 minutes
         Ar = 4.5 sccm, H2 = 0.5 sccm, O2 = 0

      3) Cool Z1/Z2 from 250/800 to 20/20 in 10 minutes
         Ar = 4.5 sccm, H2 = 0.5 sccm, O2 = 0

      4) Finally set all gas flows to 0 (no extra time; final point)
    """
    schedule = {
    # Step 1: 20 -> 100 / 100 in 1.6 min, Ar = 5
    "SP1": 100.0,
    "Z2_1": 100.0,
    "t1": 1.6,
    "mfc1_1": 0.0,
    "mfc2_1": 5.0,
    "mfc3_1": 0.0,

    # Step 2: Z1 hold 100, Z2 100 -> 650 in 11 min, Ar = 5
    "SP2": 100.0,
    "Z2_2": 650.0,
    "t2": 11.0,
    "mfc1_2": 0.0,
    "mfc2_2": 0.0,
    "mfc3_2": 0.0,

    # Step 3: 100 -> 250, 650 -> 800 in 3 min, Ar = 5
    "SP3": 250.0,
    "Z2_3": 800.0,
    "t3": 3.0,
    "mfc1_3": 0.0,
    "mfc2_3": 5.0,
    "mfc3_3": 0.0,

    # Step 4: hold 250 / 800 for 5 min, Ar = 5
    "SP4": 250.0,
    "Z2_4": 800.0,
    "t4": 5.0,
    "mfc1_4": 0.0,
    "mfc2_4": 5.0,
    "mfc3_4": 0.0,

    # Step 5: 250 -> 100, 800 -> 650 in 3 min, Ar = 5
    "SP5": 100.0,
    "Z2_5": 650.0,
    "t5": 3.0,
    "mfc1_5": 0.0,
    "mfc2_5": 5.0,
    "mfc3_5": 0.0,

    # Step 6: 100 -> 20, 650 -> 20 in 13 min, Ar = 5
    "SP6": 20.0,
    "Z2_6": 20.0,
    "t6": 13.0,
    "mfc1_6": 0.0,
    "mfc2_6": 5.0,
    "mfc3_6": 0.0,
    
    # Step7: everything off.
    "SP7":20.0,
    "Z2_7":20.00,
    "t7": 0.0,
    "mfc1_7":0.0,
    "mfc2_7":0.0,
    "mfc3_8":0.0
   }
    return schedule


def schedule_to_timeseries(
    schedule: Dict[str, float]
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float]]:
    """
    Convert a schedule dict into time series for plotting.
    - Initial temps are pulled from Step 1.
    - Durations are offset: Step N uses duration t_{n-1}.
    """
    times, z1_vals, z2_vals = [], [], []
    mfc1_vals, mfc2_vals, mfc3_vals = [], [], []

    if "SP1" not in schedule:
        return [], [], [], [], [], []

    # Initialize from Step 1
    current_time = 0.0
    prev_z1 = float(schedule["SP1"])
    prev_z2 = float(schedule.get("Z2_1", prev_z1))

    step = 1
    while True:
        sp_key = f"SP{step}"
        # OFFSET LOGIC: Time for Step N is read from t_{step-1}
        # For Step 1, duration is effectively 0 (the starting point)
        t_key = f"t{step-1}" 
        
        if sp_key not in schedule:
            break 

        # Determine duration (Step 1 has no 't0', so duration is 0)
        duration = float(schedule.get(t_key, 0.0))
        if duration == -121:
            duration = 0
            
        z1_target = float(schedule[sp_key])
        z2_target = float(schedule.get(f"Z2_{step}", prev_z2))

        def prev_or_zero(vals: List[float]) -> float:
            return vals[-1] if vals else 0.0

        mfc1 = float(schedule.get(f"mfc1_{step}", prev_or_zero(mfc1_vals)))
        mfc2 = float(schedule.get(f"mfc2_{step}", prev_or_zero(mfc2_vals)))
        mfc3 = float(schedule.get(f"mfc3_{step}", prev_or_zero(mfc3_vals)))

        # Update time before appending to shift the window
        current_time += duration

        # Add data point for this step
        times.append(current_time)
        z1_vals.append(z1_target)
        z2_vals.append(z2_target)
        mfc1_vals.append(mfc1)
        mfc2_vals.append(mfc2)
        mfc3_vals.append(mfc3)

        # Prepare for next loop
        prev_z1, prev_z2 = z1_target, z2_target
        step += 1

    return times, z1_vals, z2_vals, mfc1_vals, mfc2_vals, mfc3_vals

def schedule_to_timeseries_old(      
    schedule: Dict[str, float],
    start_temp_z1: float = 20.0,
    start_temp_z2: float = 20.0,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float]]:
    """
    Convert a schedule dict into time series for plotting.

    We assume:
      - SPn are setpoints for Z1 (addr 1)
      - Z2_n are setpoints for Z2 (addr 2), optional
      - tn are durations (in minutes)
      - mfc1_n, mfc2_n, mfc3_n are H2/Ar/O2 flows in sccm for each step.

    We approximate the program as piecewise-linear in temperature:
      - For each step n:
          * Start at the previous setpoint (or initial temperature)
          * End at SPn (and Z2_n) after tn minutes
      - Flows are piecewise constant per step.

    Returns:
      times, z1_temps, z2_temps, mfc1_flows, mfc2_flows, mfc3_flows
    """
    times: List[float] = []
    z1_vals: List[float] = []
    z2_vals: List[float] = []
    mfc1_vals: List[float] = []
    mfc2_vals: List[float] = []
    mfc3_vals: List[float] = []

    current_time = 0.0
    prev_z1 = start_temp_z1
    prev_z2 = start_temp_z2

    step = 1
    while True:
        sp_key = f"SP{step}"
        t_key = f"t{step}"

        if sp_key not in schedule or t_key not in schedule:
            break  # no more steps

        duration = float(schedule[t_key])
        z1_target = float(schedule[sp_key])

        z2_key = f"Z2_{step}"
        if z2_key in schedule:
            z2_target = float(schedule[z2_key])
        else:
            # if Z2_n is missing, keep previous Z2 setpoint
            z2_target = prev_z2

        # MFC setpoints for this step (piecewise constant)
        # If missing for some step, default to previous value or 0
        def prev_or_zero(vals: List[float]) -> float:
            return vals[-1] if vals else 0.0

        mfc1 = float(schedule.get(f"mfc1_{step}", prev_or_zero(mfc1_vals)))
        mfc2 = float(schedule.get(f"mfc2_{step}", prev_or_zero(mfc2_vals)))
        mfc3 = float(schedule.get(f"mfc3_{step}", prev_or_zero(mfc3_vals)))

        # Start of step: use previous temps
        times.append(current_time)
        z1_vals.append(prev_z1)
        z2_vals.append(prev_z2)
        mfc1_vals.append(mfc1)
        mfc2_vals.append(mfc2)
        mfc3_vals.append(mfc3)

        # End of step: after 'duration' minutes, at target temps
        end_time = current_time + duration
        times.append(end_time)
        z1_vals.append(z1_target)
        z2_vals.append(z2_target)
        mfc1_vals.append(mfc1)
        mfc2_vals.append(mfc2)
        mfc3_vals.append(mfc3)

        # Update for next iteration
        current_time = end_time
        prev_z1 = z1_target
        prev_z2 = z2_target
        step += 1
        

    return times, z1_vals, z2_vals, mfc1_vals, mfc2_vals, mfc3_vals


def plot_example_schedule():
    """
    Build the example schedule and plot:
      - Z1 / Z2 temperature setpoints vs time on the left y-axis
      - Ar / H2 / O2 flow setpoints vs time on the right y-axis
    """
    schedule = build_example_schedule()
    (
        times,
        z1_temps,
        z2_temps,
        mfc1_flows,
        mfc2_flows,
        mfc3_flows,
    ) = schedule_to_timeseries(schedule, start_temp_z1=20.0, start_temp_z2=20.0)

    fig, ax_temp = plt.subplots()
    ax_flow = ax_temp.twinx()

    # Temperature curves (left axis) with specified colors
    line_z1, = ax_temp.plot(
        times, z1_temps, label="Z1", color="orange"
    )
    line_z2, = ax_temp.plot(
        times, z2_temps, linestyle="--", label="Z2", color="red"
    )

    # Axis labels + font sizes
    ax_temp.set_xlabel("Time (min)", fontsize=10)
    ax_temp.set_ylabel("Temperature", fontsize=10)

    # Flow curves (right axis) with specified colors
    line_ar, = ax_flow.step(
        times, mfc2_flows, where="post", label="Ar", color="purple"
    )
    line_h2, = ax_flow.step(
        times, mfc1_flows, where="post", label="H2", color="green"
    )
    line_o2, = ax_flow.step(
        times, mfc3_flows, where="post", label="O2", color="blue"
    )

    ax_flow.set_ylabel("Flow rate", fontsize=10)

    # Ensure y-axes are on correct sides
    ax_temp.yaxis.set_label_position("left")
    ax_temp.yaxis.tick_left()
    ax_flow.yaxis.set_label_position("right")
    ax_flow.yaxis.tick_right()

    # Tick label font sizes
    for lbl in ax_temp.get_xticklabels() + ax_temp.get_yticklabels():
        lbl.set_fontsize(8)
    for lbl in ax_flow.get_yticklabels():
        lbl.set_fontsize(8)

    # Legend: 5 items, horizontal, above but within figure, 8 pt, short labels
    handles = [line_z1, line_z2, line_ar, line_h2, line_o2]
    labels = ["Z1", "Z2", "Ar", "H2", "O2"]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=5,
        fontsize=8,
        frameon=False,
    )

    # Leave room for legend at top
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))

    plt.show()

#if __name__ == "__main__":
#    # Run as a script to quickly see the example plot
#    plot_example_schedule()
