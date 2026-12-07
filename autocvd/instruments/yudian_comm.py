"""
yudian_comm.py

Control a Yudian 516P temperature controller over AIBUS and coordinate
mass flow controllers (MFCs) using a single unified schedule dictionary.

Unified schedule format example:

schedule = {
    "SP1": 100.0, "t1": 2.0,
    "mfc1_1": 5.0,  "mfc2_1": 0.0, "mfc3_1": 2.5,

    "SP2": 150.0, "t2": 5.0,
    "mfc1_2": 10.0, "mfc2_2": 0.0, "mfc3_2": 0.0,

    "SP3": 200.0, "t3": 10.0,
    "mfc1_3": 10.0, "mfc2_3": 5.0, "mfc3_3": 0.0,
}

- SPn : setpoint for step n (same units as PV, e.g. °C)
- tn  : duration for step n (minutes or hours, depending on `time_unit`)
- mfcX_n : flow setpoint for MFC X during step n (sccm)
"""

import time
from typing import Dict, Tuple, Optional, Callable

import serial
import serial.rs485

RAMP_AUTOFOCUS_INTERVAL_S = 120.0


# ---------------------------------------------------------------------------
# AIBUS parameter codes
# ---------------------------------------------------------------------------

AIBUS: Dict[str, int] = {
    "SV":   0x00,  # 40001
    "dPt":  0x0C,  # 40013
    "MODEL":0x15,  # 40022
    "ADDR": 0x16,  # 40023
    "AMAn": 0x18,  # 40025
    "Loc":  0x19,  # 40026
    "MV":   0x1A,  # 40027
    "Srun": 0x1B,  # 40028  (0=run,1=StoP,2=HoLd)
    "SPL":  0x1E,  # 40031
    "SPH":  0x1F,  # 40032

    "SPr":  0x2A,  # 40043  ramp slope limit (continuous mode)
    "Pno":  0x2B,  # 40044  number of program steps (0 disables program)
    "PonP": 0x2C,  # 40045  program run mode after power restart
    "PAF":  0x2D,  # 40046  program running mode (bits for ramp/soak & time unit)
    "STEP": 0x2E,  # 40047  current program step number

    "MV_RUN_BITS": 0x4D,  # 40078  MV/run/stop/hold bits

    # Program steps: SPn / tn, n = 1..30
    "SP1":   0x50,
    "t1":    0x51,
    "SP2":   0x52,
    "t2":    0x53,
    "SP3":   0x54,
    "t3":    0x55,
    "SP4":   0x56,
    "t4":    0x57,
    "SP5":   0x58,
    "t5":    0x59,
    "SP6":   0x5A,
    "t6":    0x5B,
    "SP7":   0x5C,
    "t7":    0x5D,
    "SP8":   0x5E,
    "t8":    0x5F,
    "SP9":   0x60,
    "t9":    0x61,
    "SP10":  0x62,
    "t10":   0x63,
    "SP11":  0x64,
    "t11":   0x65,
    "SP12":  0x66,
    "t12":   0x67,
    "SP13":  0x68,
    "t13":   0x69,
    "SP14":  0x6A,
    "t14":   0x6B,
    "SP15":  0x6C,
    "t15":   0x6D,
    "SP16":  0x6E,
    "t16":   0x6F,
    "SP17":  0x70,
    "t17":   0x71,
    "SP18":  0x72,
    "t18":   0x73,
    "SP19":  0x74,
    "t19":   0x75,
    "SP20":  0x76,
    "t20":   0x77,
    "SP21":  0x78,
    "t21":   0x79,
    "SP22":  0x7A,
    "t22":   0x7B,
    "SP23":  0x7C,
    "t23":   0x7D,
    "SP24":  0x7E,
    "t24":   0x7F,
    "SP25":  0x80,
    "t25":   0x81,
    "SP26":  0x82,
    "t26":   0x83,
    "SP27":  0x84,
    "t27":   0x85,
    "SP28":  0x86,
    "t28":   0x87,
    "SP29":  0x88,
    "t29":   0x89,
    "SP30":  0x8A,
    "t30":   0x8B,
}

AIBUS_RETRY_COUNT = 3
AIBUS_RETRY_DELAY_S = 0.05


# ---------------------------------------------------------------------------
# Serial helper
# ---------------------------------------------------------------------------

def open_yudian_serial(
    port: str,
    baudrate: int = 9600,
    timeout: float = 0.4,
) -> serial.Serial:
    """
    Open and configure a serial port for a Yudian controller on RS-485.
    """
    ser = serial.Serial(
        port=port,
        baudrate=baudrate,
        bytesize=8,
        parity="N",
        stopbits=1,
        timeout=timeout,
    )
    # Try enabling RS485 direction control (some adapters need this, others ignore it)
    try:
        ser.rs485_mode = serial.rs485.RS485Settings(
            rts_level_for_tx=True,
            rts_level_for_rx=False,
            delay_before_tx=None,
            delay_before_rx=None,
        )
    except Exception:
        pass
    return ser


# ---------------------------------------------------------------------------
# Low-level AIBUS helpers
# ---------------------------------------------------------------------------

def aibus_ecc_read(addr: int, code: int) -> Tuple[int, int]:
    """
    ECC for AIBUS READ:
      s = code*256 + 0x52 + addr (mod 65536)
    Returns (low_byte, high_byte).
    """
    s = ((code << 8) + 0x52 + addr) & 0xFFFF
    return s & 0xFF, (s >> 8) & 0xFF


def aibus_ecc_write(addr: int, code: int, value: int) -> Tuple[int, int]:
    """
    ECC for AIBUS WRITE:
      s = code*256 + 0x43 + value + addr (mod 65536)
    Returns (low_byte, high_byte).
    """
    value &= 0xFFFF
    s = ((code << 8) + 0x43 + value + addr) & 0xFFFF
    return s & 0xFF, (s >> 8) & 0xFF


def aibus_read(ser: serial.Serial, addr: int, code: int) -> bytes:
    """
    Send an AIBUS READ frame (8 bytes). Returns 10-byte reply or b'' on timeout.

    Request frame:
      [0]=[1]=0x80+addr, [2]=0x52, [3]=code, [4]=[5]=0, [6]=ecc_lo, [7]=ecc_hi
    """
    a = 0x80 + (addr & 0x7F)
    lo, hi = aibus_ecc_read(addr, code & 0xFF)
    frame = bytes([a, a, 0x52, code & 0xFF, 0x00, 0x00, lo, hi])
    ser.reset_input_buffer()
    ser.write(frame)
    return ser.read(10)


def aibus_write(ser: serial.Serial, addr: int, code: int, value: int) -> bytes:
    """
    Send an AIBUS WRITE frame (8 bytes). Returns 10-byte reply or b'' on timeout.

    Request frame:
      [0]=[1]=0x80+addr, [2]=0x43, [3]=code, [4]=value_lo, [5]=value_hi,
      [6]=ecc_lo, [7]=ecc_hi
    """
    a = 0x80 + (addr & 0x7F)
    value &= 0xFFFF
    v_lo, v_hi = value & 0xFF, (value >> 8) & 0xFF
    ecc_lo, ecc_hi = aibus_ecc_write(addr, code & 0xFF, value)
    frame = bytes([a, a, 0x43, code & 0xFF, v_lo, v_hi, ecc_lo, ecc_hi])
    ser.reset_input_buffer()
    ser.write(frame)
    return ser.read(10)


def parse_aibus_reply(resp: bytes, addr: int):
    """
    Parse 10-byte AIBUS reply -> (pv_raw, sv_raw, statusA, mv_orB, value, ecc_ok, ecc_rx, ecc_calc).

    Reply format:
      [0..1] PV (i16),
      [2..3] SV (i16),
      [4]    MV or StatusB (u8),
      [5]    StatusA (u8),
      [6..7] value (i16),
      [8..9] ECC (u16), sum check over PV,SV,StatusA/MV,value,addr
    """
    if len(resp) != 10:
        return None
    pv     = int.from_bytes(resp[0:2], "little", signed=True)
    sv     = int.from_bytes(resp[2:4], "little", signed=True)
    mv_orB = resp[4]
    status = resp[5]
    value  = int.from_bytes(resp[6:8], "little", signed=True)
    ecc_rx = int.from_bytes(resp[8:10], "little", signed=False)
    ecc_calc = (pv + sv + ((status << 8) | mv_orB) + value + addr) & 0xFFFF
    return pv, sv, status, mv_orB, value, (ecc_rx == ecc_calc), ecc_rx, ecc_calc


def _normalized_retry_count(retries: int) -> int:
    return max(1, int(retries))


def _sleep_before_retry(attempt_index: int, retries: int):
    if attempt_index + 1 < retries and AIBUS_RETRY_DELAY_S > 0.0:
        time.sleep(float(AIBUS_RETRY_DELAY_S))


def _get_dpt_cache(ser: serial.Serial) -> Dict[int, int]:
    cache = getattr(ser, "_yudian_dpt_cache", None)
    if cache is None:
        cache = {}
        setattr(ser, "_yudian_dpt_cache", cache)
    return cache


# ---------------------------------------------------------------------------
# Parameter access + scaling
# ---------------------------------------------------------------------------

def read_code_u16(
    ser: serial.Serial,
    addr: int,
    code: int,
    retries: int = AIBUS_RETRY_COUNT,
) -> Optional[int]:
    """
    Read a 16-bit parameter via AIBUS and return its value (or None on error/ECC fail).
    """
    retries = _normalized_retry_count(retries)
    last_ecc = None

    for attempt in range(retries):
        try:
            r = aibus_read(ser, addr, code)
        except Exception:
            _sleep_before_retry(attempt, retries)
            continue

        p = parse_aibus_reply(r, addr)
        if not p:
            _sleep_before_retry(attempt, retries)
            continue

        _pv, _sv, _status, _mv_orB, val, ok, ecc_rx, ecc_calc = p
        if ok:
            return val

        last_ecc = (ecc_rx, ecc_calc)
        _sleep_before_retry(attempt, retries)

    if last_ecc is not None:
        ecc_rx, ecc_calc = last_ecc
        print(
            f"Addr {addr}: ECC BAD on read code 0x{code:02X}: "
            f"rx=0x{ecc_rx:04X}, calc=0x{ecc_calc:04X}"
        )
    return None


def write_code_i16(
    ser: serial.Serial,
    addr: int,
    code: int,
    value: int,
    retries: int = AIBUS_RETRY_COUNT,
) -> bool:
    """
    Write a signed 16-bit parameter via AIBUS and verify ECC in the reply.
    Returns True on ECC OK, False otherwise.
    """
    retries = _normalized_retry_count(retries)
    last_error = None
    last_ecc = None

    for attempt in range(retries):
        try:
            resp = aibus_write(ser, addr, code, value)
        except Exception as e:
            last_error = e
            _sleep_before_retry(attempt, retries)
            continue

        parsed = parse_aibus_reply(resp, addr)
        if not parsed:
            last_error = TimeoutError(f"Addr {addr}: no reply for write code 0x{code:02X}")
            _sleep_before_retry(attempt, retries)
            continue

        *_pv_sv, _status, _mv_orB, _val, ecc_ok, ecc_rx, ecc_calc = parsed
        if ecc_ok:
            return True

        last_ecc = (ecc_rx, ecc_calc)
        _sleep_before_retry(attempt, retries)

    if last_ecc is not None:
        ecc_rx, ecc_calc = last_ecc
        print(
            f"Addr {addr}: ECC BAD on write code 0x{code:02X}: "
            f"rx=0x{ecc_rx:04X}, calc=0x{ecc_calc:04X}"
        )
        return False

    if last_error is None:
        last_error = TimeoutError(f"Addr {addr}: no reply for write code 0x{code:02X}")

    raise TimeoutError(
        f"Addr {addr}: no reply for write code 0x{code:02X} "
        f"after {retries} attempt(s)"
    ) from last_error


def read_dpt(
    ser: serial.Serial,
    addr: int,
    *,
    refresh: bool = False,
    retries: int = AIBUS_RETRY_COUNT,
) -> int:
    """
    Read dPt (decimal point position) parameter.
    Controller typically uses 0..3 decimal places.
    """
    addr = int(addr)
    retries = _normalized_retry_count(retries)
    cache = _get_dpt_cache(ser)

    if not refresh and addr in cache:
        return int(cache[addr])

    last_error = None
    last_ecc = None

    for attempt in range(retries):
        try:
            r = aibus_read(ser, addr, AIBUS["dPt"])
        except Exception as e:
            last_error = e
            _sleep_before_retry(attempt, retries)
            continue

        parsed = parse_aibus_reply(r, addr)
        if not parsed:
            last_error = TimeoutError(f"Addr {addr}: no reply for dPt")
            _sleep_before_retry(attempt, retries)
            continue

        _pv, _sv, _status, _mv_orB, dpt, ok, ecc_rx, ecc_calc = parsed
        if ok:
            cache[addr] = int(dpt)
            return int(dpt)

        last_ecc = (ecc_rx, ecc_calc)
        _sleep_before_retry(attempt, retries)

    if last_ecc is not None:
        raise ValueError(f"Addr {addr}: ECC error reading dPt after {retries} attempt(s)")

    if last_error is not None:
        raise last_error

    raise TimeoutError(f"Addr {addr}: no reply for dPt after {retries} attempt(s)")


def scale_by_dpt(raw: int, dpt: int) -> float:
    """
    Scale a raw value using the controller's dPt (decimal places).
    """
    places = max(0, min(int(dpt) & 0x7F, 3))
    return raw / (10 ** places)


def scale_to_raw(value: float, dpt: int) -> int:
    """
    Convert an engineering value into the signed 16-bit integer the controller uses,
    based on dPt (decimal places).
    """
    places = max(0, min(int(dpt) & 0x7F, 3))
    factor = 10 ** places
    raw = int(round(value * factor))
    if raw < -32768:
        raw = -32768
    elif raw > 32767:
        raw = 32767
    return raw


# ---------------------------------------------------------------------------
# Program step helper
# ---------------------------------------------------------------------------

def program_step_codes(step: int) -> Tuple[int, int]:
    """
    For step N (1..30), return (code_SPn, code_tn) for AIBUS.

    SP1/t1 start at 0x50 / 0x51; each step consumes 2 codes.
    """
    if not (1 <= step <= 30):
        raise ValueError("step must be between 1 and 30")
    base = 0x50 + 2 * (step - 1)
    return base, base + 1


# ---------------------------------------------------------------------------
# High-level inspect helper
# ---------------------------------------------------------------------------

def read_and_print_pv_sv_spr(
    ser: serial.Serial,
    addr: int,
    retries: int = AIBUS_RETRY_COUNT,
) -> Dict[str, float]:
    """
    Read and print PV, SV, and SPr for a given controller address.
    Returns a dict with the values.
    """
    retries = _normalized_retry_count(retries)
    dpt = read_dpt(ser, addr, retries=retries)

    parsed = None
    last_ecc = None
    for attempt in range(retries):
        try:
            resp = aibus_read(ser, addr, AIBUS["SV"])
        except Exception:
            _sleep_before_retry(attempt, retries)
            continue

        parsed = parse_aibus_reply(resp, addr)
        if not parsed:
            _sleep_before_retry(attempt, retries)
            continue

        if parsed[5]:
            break

        last_ecc = (parsed[6], parsed[7])
        parsed = None
        _sleep_before_retry(attempt, retries)

    if not parsed:
        if last_ecc is not None:
            ecc_rx, ecc_calc = last_ecc
            print(
                f"Addr {addr}: ECC BAD reading PV/SV: "
                f"rx=0x{ecc_rx:04X}, calc=0x{ecc_calc:04X}"
            )
        else:
            print(f"Addr {addr}: timeout reading PV/SV")
        return {}

    pv_raw, sv_raw, statusA, mv_orB, value, ecc_ok, ecc_rx, ecc_calc = parsed
    pv = scale_by_dpt(pv_raw, dpt)
    sv = scale_by_dpt(sv_raw, dpt)

    # SPr: ramp slope limit (continuous mode)
    spr_raw = read_code_u16(ser, addr, AIBUS["SPr"], retries=retries)
    spr = scale_by_dpt(spr_raw, dpt) if spr_raw is not None else None

    #print(
    #    f"Addr {addr}: PV={pv:.3f}, SV={sv:.3f}, "
    #    f"SPr={spr:.3f if spr is not None else float('nan'):.3f} units/min "
    #    f"(raw PV={pv_raw}, SV={sv_raw}, SPr={spr_raw}, dPt={dpt}, "
    #    f"statusA=0x{statusA:02X}, mv_orB={mv_orB}, ECC={'OK' if ecc_ok else 'BAD'})"
    #)

    return {
        "pv": pv,
        "sv": sv,
        "spr": spr,
        "pv_raw": pv_raw,
        "sv_raw": sv_raw,
        "spr_raw": spr_raw,
        "dpt": dpt,
        "statusA": statusA,
        "mv_orB": mv_orB,
        "ecc_ok": ecc_ok,
    }


def read_step_and_state(ser: serial.Serial, addr: int) -> Tuple[Optional[int], Optional[int]]:
    """
    Read current STEP and Srun.
    Returns (step, srun) or (None, None) on failure.

    Srun meanings:
      0 = run
      1 = StoP
      2 = HoLd
    """
    step = read_code_u16(ser, addr, AIBUS["STEP"])
    srun = read_code_u16(ser, addr, AIBUS["Srun"])
    return step, srun


# ---------------------------------------------------------------------------
# Unified schedule parsing (temperature + 3 MFCs)
# ---------------------------------------------------------------------------

def parse_unified_schedule(schedule: Dict[str, float], max_mfcs: int = 3):
    """
    Parse a unified schedule dict that contains:
      - SPn, tn         (temperature program for zone 1 / addr 1)
      - Z2_n            (temperature setpoints for zone 2 / addr 2)
      - mfcX_n          (MFC setpoints per step, X=1..max_mfcs)

    Example keys:
      'SP1', 't1', 'mfc1_1', 'mfc2_1', 'mfc3_1',
      'SP2', 't2', 'mfc1_2', ...
      'Z2_1', 'Z2_2', ...   (optional, for a second controller)

    Returns:
      steps:        sorted list of step numbers
      temp_program: {n: {'SP': float, 't': float}}   (zone 1)
      mfc_program:  {n: {'mfc1': float, 'mfc2': float, ...}}
      z2_program:   {n: {'SP': float}}               (zone 2, if provided)
    """
    step_nums = set()

    for key in schedule:
        if key.startswith("SP"):
            try:
                step_nums.add(int(key[2:]))
            except ValueError:
                pass
        elif key.startswith("t"):
            try:
                step_nums.add(int(key[1:]))
            except ValueError:
                pass
        elif key.startswith("mfc"):
            try:
                _, step_str = key.split("_", 1)
                step_nums.add(int(step_str))
            except Exception:
                pass
        # Z2_n keys do not define new steps; they attach to existing ones

    if not step_nums:
        raise ValueError("schedule must contain keys like 'SP1','t1','mfc1_1',...")

    max_step = max(step_nums)
    steps = sorted(step_nums)

    # Enforce contiguous 1..max_step for simplicity (Pno = max_step)
    if steps != list(range(1, max_step + 1)):
        raise ValueError(f"Steps must be contiguous from 1..{max_step}, got {steps}")

    temp_program: Dict[int, Dict[str, float]] = {}
    mfc_program: Dict[int, Dict[str, float]] = {n: {} for n in steps}
    z2_program: Dict[int, Dict[str, float]] = {}

    for n in steps:
        sp_key = f"SP{n}"
        t_key = f"t{n}"
        if sp_key not in schedule or t_key not in schedule:
            raise ValueError(f"Missing {sp_key} or {t_key} in schedule")

        temp_program[n] = {
            "SP": float(schedule[sp_key]),
            "t": float(schedule[t_key]),
        }

        # MFCs
        for m in range(1, max_mfcs + 1):
            mfc_key = f"mfc{m}_{n}"
            if mfc_key in schedule:
                mfc_program[n][f"mfc{m}"] = float(schedule[mfc_key])

        # Optional zone 2 / address 2 setpoint: Z2_n
        z2_key = f"Z2_{n}"
        if z2_key in schedule:
            z2_program[n] = {"SP": float(schedule[z2_key])}

    return steps, temp_program, mfc_program, z2_program

# ---------------------------------------------------------------------------
# MFC control hook
# ---------------------------------------------------------------------------

def default_set_mfc_flow(mfc_id: str, flow_sccm: float):
    """
    Default MFC setter – replace this with your real MFC communication.
    """
    print(f"[MFC] (stub) Setting {mfc_id} to {flow_sccm} sccm")


def apply_mfc_for_step(
    step: int,
    mfc_program: Dict[int, Dict[str, float]],
    set_mfc_flow: Callable[[str, float], None],
):
    """
    Apply MFC setpoints defined for a given step.
    """
    if step not in mfc_program:
        print(f"[MFC] No MFC entries for step {step}; leaving flows as-is.")
        return

    for mfc_id, flow in mfc_program[step].items():
        set_mfc_flow(mfc_id, flow)


# ---------------------------------------------------------------------------
# High-level: program temp profile + run + drive MFCs
# ---------------------------------------------------------------------------

def run_schedule_temperature_and_mfcs(
    ser: serial.Serial,
    addr: int,
    schedule: Dict[str, float],
    *,
    addr2: Optional[int] = None,          # <-- NEW: optional second controller address
    time_unit: str = "min",               # "min" or "hour"
    mode: str = "ramp",                   # "ramp" or "soak"
    poll_interval: float = 1.0,
    set_mfc_flow: Callable[[str, float], None] = default_set_mfc_flow,
    poll_callback: Optional[Callable[[], None]] = None,  # called once per poll loop
):
    """
    Use a unified 'schedule' dict to:
      1) Program the AI-516P at addr with SPn/tn steps (Z1 column)
      2) Optionally program a second controller at addr2 with Z2_n & same tn
      3) Start the program(s)
      4) Follow the current STEP (on addr) and command the MFCs accordingly

    schedule example:
        {
            "SP1": 100.0, "t1": 2.0, "Z2_1":  80.0,
            "mfc1_1": 5.0, "mfc2_1": 0.0, "mfc3_1": 2.5,

            "SP2": 150.0, "t2": 5.0, "Z2_2": 120.0,
            "mfc1_2": 10.0, "mfc2_2": 0.0, "mfc3_2": 0.0,
            ...
        }

    - time_unit: "min" (minutes) or "hour" (hours); controller uses 0.1 units.
    - mode: "ramp" or "soak" for program behavior (PAF bit 1).
    - poll_interval: polling period (seconds).
    - set_mfc_flow: callback (mfc_id: str, flow_sccm: float) -> None
    - poll_callback: optional function called at each poll (e.g. to emit PV/SV).
    """

    # 1) Parse unified schedule (now also returns z2_program)
    steps, temp_program, mfc_program, z2_program = parse_unified_schedule(
        schedule, max_mfcs=3
    )
    max_step = max(steps)

    # 2) Setup temperature program on controller(s)

    # 2a) Decimal point(s)
    dpt1 = read_dpt(ser, addr)
    dpt2 = read_dpt(ser, addr2) if addr2 is not None else None

    # 2b) Stop any existing program/control and set Pno & PAF on all involved addresses
    for a in (addr, addr2):
        if a is None:
            continue

        # Stop
        write_code_i16(ser, a, AIBUS["Srun"], 1)  # StoP

        # Set number of steps (Pno) -> enables program mode
        write_code_i16(ser, a, AIBUS["Pno"], max_step)

        # Configure PAF (mode and time unit), preserving other bits
        paf = read_code_u16(ser, a, AIBUS["PAF"])
        if paf is None:
            paf = 0
        # Clear bits 1 & 2 (mode/time-unit)
        paf &= ~0b110

        # mode: ramp/soak -> bit1
        mode_lower = mode.lower()
        if mode_lower == "ramp":
            b_bit = 0
        elif mode_lower == "soak":
            b_bit = 1
        else:
            raise ValueError("mode must be 'ramp' or 'soak'")

        # time unit: min/hour -> bit2
        tu_lower = time_unit.lower()
        if tu_lower in ("min", "minute", "minutes"):
            c_bit = 0
        elif tu_lower in ("hour", "hours", "hr", "hrs"):
            c_bit = 1
        else:
            raise ValueError("time_unit must be 'min' or 'hour'")

        paf |= (b_bit << 1) | (c_bit << 2)
        write_code_i16(ser, a, AIBUS["PAF"], paf)

    # 2c) Write SPn / tn for each step for addr (and addr2 if provided)
    for n in steps:
        sp1_val = temp_program[n]["SP"]
        t_val = temp_program[n]["t"]

        sp1_raw = scale_to_raw(sp1_val, dpt1)

        #if t_val < 0:
        #    raise ValueError(f"t{n} is negative; this helper expects non-negative times.")
        # controller uses 0.1 min or 0.1 hour units
        t_raw = int(round(t_val * 10.0))

        code_sp, code_t = program_step_codes(n)
        # Program zone 1 / addr
        write_code_i16(ser, addr, code_sp, sp1_raw)
        write_code_i16(ser, addr, code_t, t_raw)

        # Program zone 2 / addr2 if we have values
        if addr2 is not None and n in z2_program:
            if dpt2 is None:
                raise RuntimeError("addr2 provided but dPt could not be read")
            sp2_val = z2_program[n]["SP"]
            sp2_raw = scale_to_raw(sp2_val, dpt2)
            write_code_i16(ser, addr2, code_sp, sp2_raw)
            write_code_i16(ser, addr2, code_t, t_raw)

    # 3) Start the temperature program at STEP 1 on both controllers
    write_code_i16(ser, addr, AIBUS["STEP"], 1)
    write_code_i16(ser, addr, AIBUS["Srun"], 0)  # run

    if addr2 is not None:
        write_code_i16(ser, addr2, AIBUS["STEP"], 1)
        write_code_i16(ser, addr2, AIBUS["Srun"], 0)  # run

    msg_addrs = f"addr {addr}" + (f" and addr {addr2}" if addr2 is not None else "")
    print(f"[TEMP] Program started on {msg_addrs}, steps 1..{max_step}, mode={mode}, time_unit={time_unit}")

    # Immediately apply MFCs for step 1
    current_step = 1
    apply_mfc_for_step(current_step, mfc_program, set_mfc_flow)

    # 4) Poll STEP (on addr) and drive MFCs as program progresses
    while True:
        step, srun = read_step_and_state(ser, addr)

        if step is None or srun is None:
            print("[TEMP] Failed to read STEP/Srun; retrying...")

            if poll_callback is not None:
                try:
                    poll_callback()
                except Exception as e:
                    print(f"[TEMP] poll_callback error: {e}")

            time.sleep(poll_interval)
            continue
        
        # Apply MFC on step changes
        if step is not None and step != current_step:
            print(f"[TEMP] STEP change: {current_step} -> {step}")
            current_step = step
            apply_mfc_for_step(current_step, mfc_program, set_mfc_flow)

        # Srun: 0=run, 1=StoP, 2=HoLd
        if srun != 0:
            print(f"[TEMP] Controller not running anymore (Srun={srun}, STEP={step}). Exiting loop.")
            break

        if step != current_step:
            print(f"[TEMP] STEP change: {current_step} -> {step}")
            current_step = step
            apply_mfc_for_step(current_step, mfc_program, set_mfc_flow)

        # Let caller do periodic work (e.g. PV/SV polling + emit)
        if poll_callback is not None:
            try:
                poll_callback()
            except Exception as e:
                print(f"[TEMP] poll_callback error: {e}")

        time.sleep(poll_interval)
        
def set_sv_and_ramp(
    ser: serial.Serial,
    addr: int,
    target_sv: float,
    ramp_rate: float,
):
    """
    Disable program mode on AI-516P, then ramp to target_sv at ramp_rate.

    target_sv : desired temperature, same units as PV (e.g. °C)
    ramp_rate : units of PV per minute (°C/min) assuming SPr is in units/min.
    """

    # --- 1) Read decimal point and convert engineering values to raw ---
    dpt = read_dpt(ser, addr)
    sv_raw = scale_to_raw(target_sv, dpt)
    spr_raw = scale_to_raw(ramp_rate, dpt)
    print("[set_sv_and_ramp] dPt=", dpt, "SV_raw=", sv_raw, "SPr_raw=", spr_raw)

    # SPr range 0..3200 units/min (before dPt scaling)
    if spr_raw < 0:
        spr_raw = 0
    max_spr_raw = scale_to_raw(3200.0, dpt)
    if spr_raw > max_spr_raw:
        spr_raw = max_spr_raw

    # --- 2) Stop control/program so we can change mode safely ---
    write_code_i16(ser, addr, AIBUS["Srun"], 1)  # 1 = StoP

    # --- 3) Force program mode OFF: Pno = 0 ---
    #     Pno=0 ⇒ program disabled, behaves like AI-516; SPr still limits ramp.
    write_code_i16(ser, addr, AIBUS["Pno"], 0)

    # Optional: make sure power-up won't auto-start program
    write_code_i16(ser, addr, AIBUS["PonP"], 1)  # 1 = StoP after power-up

    # --- 4) Write ramp limit and new SV ---
    write_code_i16(ser, addr, AIBUS["SPr"], spr_raw)
    write_code_i16(ser, addr, AIBUS["SV"],  sv_raw)

    # --- 5) Start closed-loop control in non-program mode ---
    write_code_i16(ser, addr, AIBUS["Srun"], 0)  # 0 = run (no program because Pno=0)

    # --- 6) Read back for confirmation ---
    return read_and_print_pv_sv_spr(ser, addr)


def run_schedule_manual_sv_ramp_and_mfcs(
    ser,
    addr: int,
    schedule: Dict[str, float],
    *,
    addr2: Optional[int] = None,
    time_unit: str = "min",               # "min" or "hour"
    poll_interval: float = 1.0,
    set_mfc_flow: Callable[[str, float], None] = default_set_mfc_flow,
    poll_callback: Optional[Callable[[], None]] = None,
    video_callback: Optional[Callable[[bool, int], None]] = None,
    autofocus_callback: Optional[Callable[[int, str], None]] = None,
    abort_callback: Optional[Callable[[], bool]] = None,
):
    """
    Host-clock, time-synchronized schedule runner.

    IMPORTANT SEMANTICS (per your request):
      - time on step i is the duration to go from step i temperatures -> step i+1 temperatures.
        (i.e. transition time / ramp time to next step, not a dwell at the current step.)
      - time == -121  : shut controllers OFF (after applying this step's MFCs)
      - time == 0     : controllers go to HOLD (after applying this step's MFCs)
      - any other negative time is treated as an error.

    MFC behavior:
      - MFC setpoints for a given step are applied at the start of that step.
      - If consecutive steps have the same "Video" or similar flag, you can mirror this pattern
        with a callback on step boundaries.
    """

    steps, temp_program, mfc_program, z2_program = parse_unified_schedule(schedule, max_mfcs=3)

    def _time_to_seconds_and_minutes(t_val: float):
        tu = time_unit.lower()
        if tu in ("min", "minute", "minutes"):
            return (t_val * 60.0), t_val
        if tu in ("hour", "hours", "hr", "hrs"):
            return (t_val * 3600.0), (t_val * 60.0)
        raise ValueError("time_unit must be 'min' or 'hour'")

    def _set_hold():
        # Controller "HoLd" mode (matches your status map: 2 = HoLd)
        write_code_i16(ser, addr, AIBUS["Srun"], 2)
        if addr2 is not None:
            write_code_i16(ser, addr2, AIBUS["Srun"], 2)

    def _set_stop():
        # Controller "StoP" (matches your status map: 1 = StoP)
        write_code_i16(ser, addr, AIBUS["Srun"], 1)
        if addr2 is not None:
            write_code_i16(ser, addr2, AIBUS["Srun"], 1)
            
    # Build per-step desired video state
    def _video_for_step(n: int) -> bool:
        # accept either "video_3" or "video3"
        v = schedule.get(f"video_{n}", schedule.get(f"video{n}", 0))
        try:
            return int(float(v)) == 1
        except Exception:
            return False
        
    video_on = False
    
    def _update_video(step_n: int):
        nonlocal video_on
        if video_callback is None:
            return
        want = _video_for_step(step_n)
        if want and not video_on:
            video_callback(True, step_n)   # start new video
            video_on = True
        elif (not want) and video_on:
            video_callback(False, step_n)  # stop current video
            video_on = False

    def _abort_requested() -> bool:
        if abort_callback is None:
            return False
        try:
            return bool(abort_callback())
        except Exception as e:
            print(f"[SCHED] abort_callback error: {e}")
            return False

    def _request_autofocus(step_n: int, reason: str):
        if autofocus_callback is None:
            return
        try:
            autofocus_callback(int(step_n), str(reason))
        except Exception as e:
            print(f"[SCHED] autofocus_callback error: {e}")

    # ---- 0) Prime controllers to step 1 setpoints immediately (so step1 time is for step1->step2)
    step1 = steps[0]
    sp1_curr = float(temp_program[step1]["SP"])
    sp2_curr = None
    if addr2 is not None:
        if step1 in z2_program:
            sp2_curr = float(z2_program[step1]["SP"])
        else:
            sp2_curr = float(read_and_print_pv_sv_spr(ser, addr2).get("sv", 0.0))

    # Apply MFCs for step 1 at schedule start
    apply_mfc_for_step(step1, mfc_program, set_mfc_flow)
    _update_video(step1)

    # Set initial SVs to step 1 immediately (fast ramp / effectively immediate)
    set_sv_and_ramp(ser, addr, sp1_curr, 100.0)
    if addr2 is not None and sp2_curr is not None:
        set_sv_and_ramp(ser, addr2, sp2_curr, 100.0)

    print(f"[SCHED] Manual schedule start (transition-time semantics). steps={steps}, time_unit={time_unit}")
    aborted = False
    try:
        # ---- 1) Iterate over steps
        for i, step in enumerate(steps):
            if _abort_requested():
                print("[SCHED] Abort requested. Leaving schedule loop.")
                aborted = True
                break

            t_val = float(temp_program[step]["t"])
            periodic_autofocus_for_step = False
    
            # Apply MFCs at the start of THIS step (step 1 already applied above, but harmless to reapply)
            if i != 0:
                apply_mfc_for_step(step, mfc_program, set_mfc_flow)
                _update_video(step)

            _request_autofocus(step, "step_start")
    
            # Handle special time codes
            if t_val == -121:
                print(f"[SCHED] Step {step}: time=-121 => SHUT OFF controllers (after applying MFCs).")
                _set_stop()
                if poll_callback:
                    try:
                        poll_callback()
                    except Exception as e:
                        print(f"[SCHED] poll_callback error during shutdown: {e}")
                break
    
            if t_val == 0:
                print(f"[SCHED] Step {step}: time=0 => HOLD controllers (after applying MFCs).")
                _set_hold()
                if poll_callback:
                    try:
                        poll_callback()
                    except Exception as e:
                        print(f"[SCHED] poll_callback error during hold: {e}")
                break
    
            if t_val < 0:
                raise ValueError(f"[SCHED] Step {step}: unsupported negative time {t_val}. "
                                 "Only -121 is recognized as shutdown.")
    
            # If there is a next step, we ramp to NEXT step setpoints over t_val
            has_next = (i + 1) < len(steps)
            if has_next:
                step_next = steps[i + 1]
                sp1_next = float(temp_program[step_next]["SP"])
    
                sp2_next = None
                if addr2 is not None:
                    # If Z2 not specified for next step, keep current
                    if step_next in z2_program:
                        sp2_next = float(z2_program[step_next]["SP"])
                    else:
                        sp2_next = sp2_curr
    
                step_seconds, step_minutes = _time_to_seconds_and_minutes(t_val)
    
                # Compute ramp rates for the transition (step -> step_next)
                z1_delta = abs(sp1_next - sp1_curr)
                z2_delta = 0.0
                if addr2 is not None and sp2_next is not None and sp2_curr is not None:
                    z2_delta = abs(sp2_next - sp2_curr)

                if step_minutes <= 0:
                    ramp1 = 100.0
                    ramp2 = 100.0 if (addr2 is not None and sp2_next is not None) else None
                else:
                    ramp1 = z1_delta / step_minutes
                    ramp2 = z2_delta / step_minutes if (addr2 is not None and sp2_next is not None and sp2_curr is not None) else None

                is_ramping_step = (z1_delta > 1e-9) or (z2_delta > 1e-9)
                periodic_autofocus_for_step = is_ramping_step
    
                print(f"[SCHED] Step {step}: ramp Z1 {sp1_curr} -> {sp1_next} over {t_val} {time_unit} (ramp={ramp1:.3f}/min)")
                set_sv_and_ramp(ser, addr, sp1_next, ramp1)
    
                if addr2 is not None and sp2_next is not None and ramp2 is not None:
                    print(f"[SCHED] Step {step}: ramp Z2 {sp2_curr} -> {sp2_next} over {t_val} {time_unit} (ramp={ramp2:.3f}/min)")
                    set_sv_and_ramp(ser, addr2, sp2_next, ramp2)
    
                # Wait exactly t_val with host clock, polling GUI if desired
                t0 = time.monotonic()
                next_autofocus_elapsed_s = RAMP_AUTOFOCUS_INTERVAL_S
                while True:
                    if _abort_requested():
                        print("[SCHED] Abort requested during schedule wait.")
                        aborted = True
                        break

                    elapsed = time.monotonic() - t0
                    remaining = step_seconds - elapsed
                    if remaining <= 0:
                        break

                    while periodic_autofocus_for_step and elapsed >= next_autofocus_elapsed_s and remaining > 0:
                        _request_autofocus(step, "ramp")
                        next_autofocus_elapsed_s += RAMP_AUTOFOCUS_INTERVAL_S
    
                    if poll_callback is not None:
                        try:
                            poll_callback()
                        except Exception as e:
                            print(f"[SCHED] poll_callback error: {e}")
    
                    time.sleep(min(poll_interval, max(0.05, remaining)))

                if aborted:
                    break
    
                # Update "current" setpoints to what we just commanded (for next transition math)
                sp1_curr = sp1_next
                if addr2 is not None:
                    sp2_curr = sp2_next
    
            else:
                # No next step: interpret positive time as a dwell at final setpoints (rare in your usage)
                step_seconds, _ = _time_to_seconds_and_minutes(t_val)
                print(f"[SCHED] Final step {step}: no next step; dwelling for {t_val} {time_unit}.")
                t0 = time.monotonic()
                while time.monotonic() - t0 < step_seconds:
                    if _abort_requested():
                        print("[SCHED] Abort requested during final dwell.")
                        aborted = True
                        break

                    if poll_callback:
                        try:
                            poll_callback()
                        except Exception as e:
                            print(f"[SCHED] poll_callback error: {e}")
                    time.sleep(poll_interval)
                if aborted:
                    break
    finally:
        if video_callback is not None and video_on:
            video_callback(False, -1)  # -1 just means "schedule ended"

    if aborted:
        print("[SCHED] Manual schedule aborted.")
    else:
        print("[SCHED] Manual schedule complete.")
    return aborted

# ---------------------------------------------------------------------------
# Example usage (run directly for a demo structure)
# ---------------------------------------------------------------------------
"""
if __name__ == "__main__":
    # Example only – replace PORT with your actual COM port
    PORT = "COM4"
    ADDR = 1

    schedule_example = {
        "SP1": 100.0, "t1": 2.0,
        "mfc1_1": 5.0, "mfc2_1": 0.0, "mfc3_1": 2.5,

        "SP2": 150.0, "t2": 5.0,
        "mfc1_2": 10.0, "mfc2_2": 0.0, "mfc3_2": 0.0,

        "SP3": 200.0, "t3": 10.0,
        "mfc1_3": 10.0, "mfc2_3": 5.0, "mfc3_3": 0.0,
    }

    ser = open_yudian_serial(PORT)
    try:
        # Quick sanity read
        read_and_print_pv_sv_spr(ser, ADDR)

        # Run full schedule (using stubbed MFC control)
        run_schedule_temperature_and_mfcs(
            ser,
            addr=ADDR,
            schedule=schedule_example,
            time_unit="min",
            mode="ramp",
            poll_interval=1.0,
        )
    finally:
        ser.close()
"""
