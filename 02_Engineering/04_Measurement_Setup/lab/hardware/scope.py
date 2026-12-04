"""
RIGOL MSO1074Z over VISA (USB-TMC with NI-VISA, or LAN with pyvisa-py).

Commands from the RIGOL DS1000Z programming guide, :WAVeform subsystem, pp. 2-177 ... 2-184.
"""

import numpy as np
import pyvisa

RIGOL_USB_VID = "0X1AB1"         # vendor id inside the USB resource name


def open_scope(settings: dict):
    """
    Open the oscilloscope.

    Parameters
    ----------
    settings : dict
        "scope" section of instruments.toml.

    Returns
    -------
    pyvisa.resources.MessageBasedResource
        Open session; close it with .close().
    """
    # 1. VISA library: given, else NI-VISA, else pyvisa-py
    if settings["visa_library"]:
        rm = pyvisa.ResourceManager(settings["visa_library"])
    else:
        try:
            rm = pyvisa.ResourceManager()
        except (OSError, ValueError):
            rm = pyvisa.ResourceManager("@py")

    # 2. Resource: given, else the first RIGOL USB device
    name = settings["resource"]
    if not name:
        found = [r for r in rm.list_resources() if RIGOL_USB_VID in r.upper()]
        if not found:
            raise RuntimeError(f"No RIGOL USB resource ({rm.visalib}). Check cable and NI-VISA, "
                               "or set scope.resource in instruments.toml.")
        name = found[0]
    return rm.open_resource(name, timeout=settings["timeout_ms"])


def identify(scope) -> str:
    """Return the *IDN? answer: maker, model, serial number, firmware."""
    return scope.query("*IDN?").strip()


def capture(scope, channel: int, mode: str) -> dict:
    """
    Read one channel as voltage samples.

    The scope sends 8-bit codes; the preamble gives the scale:
    voltage = (code - YORigin - YREFerence) * YINCrement   (guide p. 2-181)
    time    = (index - XREFerence) * XINCrement + XORigin

    Parameters
    ----------
    scope : pyvisa resource
        Open session from open_scope.
    channel : int
        Analog channel 1 ... 4.
    mode : str
        "NORM" (screen data) or "RAW" (internal memory; stop the scope first).

    Returns
    -------
    dict
        "time" (s), "voltage" (V), "sample_rate" (Sa/s), "preamble" (dict of the 10 fields).
    """
    # 1. Source, mode, byte format
    scope.write(f":WAV:SOUR CHAN{channel}")
    scope.write(f":WAV:MODE {mode}")
    scope.write(":WAV:FORM BYTE")

    # 2. Scale of this capture
    keys = ("format", "type", "points", "count", "xincrement", "xorigin", "xreference",
            "yincrement", "yorigin", "yreference")
    pre = dict(zip(keys, (float(v) for v in scope.query(":WAV:PRE?").split(","))))
    points = int(pre["points"])

    # 3. Codes; at most 250000 points per read in BYTE format (guide p. 2-179)
    codes = []
    for start in range(1, points + 1, 250_000):
        scope.write(f":WAV:STAR {start}")
        scope.write(f":WAV:STOP {min(start + 249_999, points)}")
        codes.append(scope.query_binary_values(":WAV:DATA?", datatype="B", container=np.array))
    codes = np.concatenate(codes).astype(float)

    # 4. Volts and seconds
    voltage = (codes - pre["yorigin"] - pre["yreference"]) * pre["yincrement"]
    time = (np.arange(len(codes)) - pre["xreference"]) * pre["xincrement"] + pre["xorigin"]
    return {"time": time, "voltage": voltage, "sample_rate": 1 / pre["xincrement"], "preamble": pre}
