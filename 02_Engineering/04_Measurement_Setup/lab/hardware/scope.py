"""RIGOL MSO1074Z over VISA (RIGOL DS1000Z programming guide: :WAVeform pp. 2-177 ... 2-184)."""

import numpy as np
import pyvisa

RIGOL_USB_VID = "0X1AB1"         # vendor id inside the USB resource name
MAX_POINTS_PER_READ = 250_000    # BYTE format, guide p. 2-179


# Open the scope: resource from instruments.toml, else the first RIGOL USB device
def open_scope(settings: dict):
    # 1. VISA library: given, else NI-VISA, else pyvisa-py
    if settings["visa_library"]:
        rm = pyvisa.ResourceManager(settings["visa_library"])
    else:
        try:
            rm = pyvisa.ResourceManager()
        except (OSError, ValueError):
            rm = pyvisa.ResourceManager("@py")

    # 2. Resource
    name = settings["resource"]
    if not name:
        for resource in rm.list_resources():
            if RIGOL_USB_VID in resource.upper():
                name = resource
                break
    if not name:
        raise RuntimeError(f"No RIGOL USB resource ({rm.visalib}). Check the cable and NI-VISA, "
                           "or set scope.resource in instruments.toml.")
    return rm.open_resource(name, timeout=settings["timeout_ms"])


# Maker, model, serial number, firmware
def identify(scope) -> str:
    return scope.query("*IDN?").strip()


# Read one channel: time in s, voltage in V, sample rate, preamble. Mode NORM = screen, RAW = memory (scope stopped)
def capture(scope, channel: int, mode: str) -> dict:
    # 1. Source, mode, byte format
    scope.write(f":WAV:SOUR CHAN{channel}")
    scope.write(f":WAV:MODE {mode}")
    scope.write(":WAV:FORM BYTE")

    # 2. Preamble: 10 numbers that scale this capture (p. 2-184)
    keys = ["format", "type", "points", "count", "xincrement", "xorigin", "xreference",
            "yincrement", "yorigin", "yreference"]
    values = scope.query(":WAV:PRE?").split(",")
    preamble = {}
    for key, value in zip(keys, values):
        preamble[key] = float(value)
    points = int(preamble["points"])

    # 3. 8-bit codes, read in parts of at most 250000 points
    parts = []
    start = 1
    while start <= points:
        stop = min(start + MAX_POINTS_PER_READ - 1, points)
        scope.write(f":WAV:STAR {start}")
        scope.write(f":WAV:STOP {stop}")
        parts.append(scope.query_binary_values(":WAV:DATA?", datatype="B", container=np.array))
        start = stop + 1
    codes = np.concatenate(parts).astype(float)

    # 4. Volts (p. 2-181) and seconds
    voltage = (codes - preamble["yorigin"] - preamble["yreference"]) * preamble["yincrement"]
    index = np.arange(len(codes))
    time = (index - preamble["xreference"]) * preamble["xincrement"] + preamble["xorigin"]
    return {"time": time, "voltage": voltage, "sample_rate": 1 / preamble["xincrement"], "preamble": preamble}


# Switch one channel on or off (p. 2-9)
def display(scope, channel: int, on: bool) -> None:
    scope.write(f":CHAN{channel}:DISP {'ON' if on else 'OFF'}")


# Channel on, probe ratio, coupling, V/div and offset (pp. 2-9 ... 2-13); BNC cable = probe 1
def setup_channel(scope, channel: int, scale: float, offset: float = 0.0, coupling: str = "DC",
                  probe: float = 1) -> None:
    display(scope, channel, True)
    scope.write(f":CHAN{channel}:PROB {probe}")
    scope.write(f":CHAN{channel}:COUP {coupling}")
    scope.write(f":CHAN{channel}:SCAL {scale}")
    scope.write(f":CHAN{channel}:OFFS {offset}")


# Main timebase in s/div; the screen holds 12 divisions (p. 2-124)
def setup_timebase(scope, scale: float) -> None:
    scope.write(f":TIM:MAIN:SCAL {scale}")


# Edge trigger on a channel at a level in V; sweep AUTO, NORMal or SINGle (pp. 2-125 ... 2-129)
def setup_trigger(scope, channel: int, level: float = 0.0, sweep: str = "AUTO") -> None:
    scope.write(":TRIG:MODE EDGE")
    scope.write(f":TRIG:EDG:SOUR CHAN{channel}")
    scope.write(f":TRIG:EDG:LEV {level}")
    scope.write(f":TRIG:SWE {sweep}")


# Memory depth in points; one channel on: 12000, 120000, 1200000, 12000000 or 24000000 (p. 2-5)
def set_memory_depth(scope, points: int) -> None:
    scope.write(f":ACQ:MDEP {points}")


# Current sample rate in Sa/s
def sample_rate(scope) -> float:
    return float(scope.query(":ACQ:SRAT?"))


# Start continuous acquisition (p. 2-2)
def run(scope) -> None:
    scope.write(":RUN")


# Stop acquisition; needed before a RAW capture (p. 2-2)
def stop(scope) -> None:
    scope.write(":STOP")


# One single-shot acquisition (p. 2-3)
def single(scope) -> None:
    scope.write(":SINGle")


# Let the scope choose vertical, horizontal and trigger settings (p. 2-2)
def autoscale(scope) -> None:
    scope.write(":AUToscale")


# Screen image as PNG bytes: colour on, invert off (p. 2-55)
def screenshot(scope) -> bytes:
    return bytes(scope.query_binary_values(":DISP:DATA? ON,0,PNG", datatype="B", container=bytearray))


# One built-in measurement of a channel (:MEASure:ITEM?, p. 2-110), e.g. VPP, VRMS, VAVG, FREQuency;
# None when the scope cannot measure it (it answers 9.9e37)
def measure_item(scope, channel: int, item: str) -> float | None:
    value = float(scope.query(f":MEAS:ITEM? {item},CHAN{channel}"))
    if abs(value) > 1e30:
        return None
    return value


# Built-in FFT of a channel on the screen (:MATH:..., pp. 2-79 ... 2-87): Hann window, dB, from memory
def show_fft(scope, channel: int, center_hz: float, hz_per_div: float) -> None:
    scope.write(":MATH:DISP ON")
    scope.write(":MATH:OPER FFT")
    scope.write(f":MATH:FFT:SOUR CHAN{channel}")
    scope.write(":MATH:FFT:WIND HANN")
    scope.write(":MATH:FFT:UNIT DB")
    scope.write(":MATH:FFT:MODE MEM")
    scope.write(f":MATH:FFT:HSC {hz_per_div}")
    scope.write(f":MATH:FFT:HCEN {center_hz}")


# Math display off again
def hide_math(scope) -> None:
    scope.write(":MATH:DISP OFF")


# Next entry of the error queue (p. 2-118), "0,No error" when empty
def error(scope) -> str:
    return scope.query(":SYST:ERR?").strip()
