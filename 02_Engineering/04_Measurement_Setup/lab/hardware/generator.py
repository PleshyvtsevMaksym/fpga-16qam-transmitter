"""Aim-TTi TGF4162 over the USB virtual COM port (TGF4000 manual pp. 146-149, commands pp. 163-166)."""

import numpy as np
import serial
from serial.tools import list_ports

# Remote commands, TGF4000 manual pp. 163-166. Commands end with LF (p. 159).
COMMANDS = {
    "channel": "CHN {channel}",                       # 1 or 2, target of the next commands
    "wave": "WAVE {wave}",                            # SINE, SQUARE, RAMP, TRIANG, PULSE, NOISE, PRBSPN.., ARB
    "frequency": "FREQ {value}",                      # Hz
    "amplitude": "AMPL {value}",                      # Vpp into the set load
    "offset": "DCOFFS {value}",                       # V
    "load": "ZLOAD {value}",                          # 1 ... 10000 ohm or OPEN
    "output": "OUTPUT {state}",                       # ON or OFF
    "arb_define": "ARBDEF ARB{slot},{name},OFF",      # name, point interpolation off
    "arb_resize": "ARBRESIZE ARB{slot},{points}",     # number of points
    "arb_data": "ARB{slot} ",                         # + block #<n><length><2 bytes per point, high byte first>
    "arb_select": "ARBLOAD ARB{slot}",                # play this arb on the channel
}
ARB_MAX_POINTS = 8192         # manual p. 128 and specification p. 189
ARB_FULL_SCALE = 32767        # point value limit, errors -21 / -22 (p. 176)


# Open the generator COM port: given in instruments.toml, else the first Aim-TTi port
def open_generator(settings: dict) -> serial.Serial:
    port = settings["port"]
    if not port:
        for candidate in list_ports.comports():
            if candidate.vid == settings["usb_vid"]:
                port = candidate.device
                break
    if not port:
        raise RuntimeError("No Aim-TTi COM port. Check the cable or set generator.port in instruments.toml.")
    return serial.Serial(port, timeout=settings["timeout_s"])


# Send one command
def write(generator: serial.Serial, command: str) -> None:
    generator.write((command + "\n").encode("ascii"))


# Send one command and read the answer line (ends with CR LF)
def query(generator: serial.Serial, command: str) -> str:
    generator.reset_input_buffer()
    write(generator, command)
    return generator.readline().decode("ascii", errors="replace").strip()


# Maker, model, serial number, firmware
def identify(generator: serial.Serial) -> str:
    return query(generator, "*IDN?")


# Refuse a value outside [generator.limits] before anything is sent
def check_limits(settings: dict, amplitude: float | None = None, offset: float | None = None,
                 frequency: float | None = None) -> None:
    limits = settings["limits"]
    if amplitude is not None and not 0 < amplitude <= limits["max_vpp"]:
        raise ValueError(f"Amplitude {amplitude} Vpp is outside 0 ... {limits['max_vpp']} Vpp.")
    if offset is not None and abs(offset) > limits["max_offset_v"]:
        raise ValueError(f"Offset {offset} V is outside +-{limits['max_offset_v']} V.")
    if frequency is not None and not 0 < frequency <= limits["max_frequency_hz"]:
        raise ValueError(f"Frequency {frequency} Hz is outside 0 ... {limits['max_frequency_hz']} Hz.")


# Set waveform, load, frequency, amplitude and offset of one channel; output state unchanged
def setup(generator: serial.Serial, settings: dict, channel: int, wave: str, frequency: float | None = None,
          amplitude: float | None = None, offset: float | None = None, load: str | None = None) -> None:
    # 1. Check everything first, so a refused value sends nothing
    if channel not in (1, 2):
        raise ValueError("Channel must be 1 or 2.")
    check_limits(settings, amplitude, offset, frequency)

    # 2. Channel, waveform, load
    write(generator, COMMANDS["channel"].format(channel=channel))
    write(generator, COMMANDS["wave"].format(wave=wave.upper()))
    if load is not None:
        write(generator, COMMANDS["load"].format(value=load))

    # 3. Numbers
    if frequency is not None:
        write(generator, COMMANDS["frequency"].format(value=frequency))
    if amplitude is not None:
        write(generator, COMMANDS["amplitude"].format(value=amplitude))
    if offset is not None:
        write(generator, COMMANDS["offset"].format(value=offset))


# Switch one channel output on or off
def output(generator: serial.Serial, channel: int, on: bool) -> None:
    if channel not in (1, 2):
        raise ValueError("Channel must be 1 or 2.")
    write(generator, COMMANDS["channel"].format(channel=channel))
    write(generator, COMMANDS["output"].format(state="ON" if on else "OFF"))


# Load one period of samples into ARB<slot> and play it on the channel; returns the number of points
def upload_arb(generator: serial.Serial, settings: dict, samples, channel: int, slot: int = 1, name: str = "QAM16",
               frequency: float | None = None, amplitude: float | None = None) -> int:
    # 1. Checks
    x = np.asarray(samples, dtype=float).ravel()
    if len(x) < 2 or len(x) > ARB_MAX_POINTS:
        raise ValueError(f"The waveform has {len(x)} points; the generator takes 2 ... {ARB_MAX_POINTS}.")
    if channel not in (1, 2):
        raise ValueError("Channel must be 1 or 2.")
    check_limits(settings, amplitude, None, frequency)

    # 2. Scale the peak to full scale, 16-bit signed, high byte first
    peak = np.max(np.abs(x))
    if peak == 0:
        peak = 1.0
    data = np.round(x / peak * ARB_FULL_SCALE).astype(">i2").tobytes()
    length = str(len(data))
    block = ("#" + str(len(length)) + length).encode("ascii") + data

    # 3. Define, size, send the data, play it
    write(generator, COMMANDS["channel"].format(channel=channel))
    write(generator, COMMANDS["arb_define"].format(slot=slot, name=name))
    write(generator, COMMANDS["arb_resize"].format(slot=slot, points=len(x)))
    generator.write(COMMANDS["arb_data"].format(slot=slot).encode("ascii") + block + b"\n")
    write(generator, COMMANDS["arb_select"].format(slot=slot))
    write(generator, COMMANDS["wave"].format(wave="ARB"))

    # 4. Repetition frequency of the whole record and amplitude
    if frequency is not None:
        write(generator, COMMANDS["frequency"].format(value=frequency))
    if amplitude is not None:
        write(generator, COMMANDS["amplitude"].format(value=amplitude))
    return len(x)
