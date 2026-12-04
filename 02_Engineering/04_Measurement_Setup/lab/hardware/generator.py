"""
Aim-TTi TGF4162 over USB virtual COM port (pyserial).

TGF4000 instruction manual: USB is a CDC virtual COM port, baud rate ignored (pp. 146-149);
commands end with LF, responses with CR LF (p. 159).
"""

import serial
from serial.tools import list_ports


def open_generator(settings: dict) -> serial.Serial:
    """
    Open the generator COM port.

    Parameters
    ----------
    settings : dict
        "generator" section of instruments.toml.

    Returns
    -------
    serial.Serial
        Open port; close it with .close().
    """
    port = settings["port"]
    if not port:
        found = [p.device for p in list_ports.comports() if p.vid == settings["usb_vid"]]
        if not found:
            raise RuntimeError("No Aim-TTi COM port. Check the cable, or set generator.port "
                               "in instruments.toml (Device Manager shows the COM number).")
        port = found[0]
    return serial.Serial(port, timeout=settings["timeout_s"])


def write(generator: serial.Serial, command: str) -> None:
    """Send one command."""
    generator.write((command + "\n").encode("ascii"))


def query(generator: serial.Serial, command: str) -> str:
    """Send one command and return the response line."""
    generator.reset_input_buffer()
    write(generator, command)
    return generator.readline().decode("ascii", errors="replace").strip()


def identify(generator: serial.Serial) -> str:
    """Return the *IDN? answer: maker, model, serial number, firmware."""
    return query(generator, "*IDN?")
