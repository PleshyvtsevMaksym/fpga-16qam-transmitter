"""Common data acquisition: every level loop played and captured once, saved with metadata; loaded again offline."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import awg_signals
from hardware import generator, scope
from hardware.settings import load_settings

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SCOPE_ITEMS = ["VPP", "VRMS", "VMAX", "VMIN", "VAVG", "FREQuency", "PERiod"]


# The three level loops (8192 points each, see awg_signals)
def build_loops() -> dict:
    return {"L1": awg_signals.ideal_loop(), "L2": awg_signals.bit_true_loop(), "L3": awg_signals.physical_loop()}


# New dataset folder data/<date>_<time>
def new_dataset() -> Path:
    folder = DATA_DIR / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder.mkdir(parents=True)
    return folder


# Newest dataset folder that holds a metadata.json, or None
def latest_dataset() -> Path | None:
    folders = sorted(DATA_DIR.glob("*/metadata.json"))
    if not folders:
        return None
    return folders[-1].parent


# Save one capture (voltage as float32) with its preamble
def save_capture(path: Path, capture: dict) -> None:
    np.savez(path, voltage=capture["voltage"].astype(np.float32), sample_rate=capture["sample_rate"],
             time_origin=capture["time"][0], preamble=json.dumps(capture["preamble"]))


# Load one capture saved by save_capture
def load_capture(path: Path) -> dict:
    data = np.load(path)
    voltage = data["voltage"].astype(float)
    sample_rate = float(data["sample_rate"])
    time = float(data["time_origin"]) + np.arange(voltage.size) / sample_rate
    return {"voltage": voltage, "time": time, "sample_rate": sample_rate,
            "preamble": json.loads(str(data["preamble"]))}


# Scope view: run, only our channel on, V/div, timebase, edge trigger at 0 V, memory depth
def setup_scope(session, channel: int, volts_per_div: float, timebase: float, memory_depth: int) -> None:
    scope.run(session)
    for other in range(1, 5):
        if other != channel:
            scope.display(session, other, False)
    scope.setup_channel(session, channel, volts_per_div)
    scope.setup_timebase(session, timebase)
    scope.setup_trigger(session, channel, 0.0, "AUTO")
    scope.set_memory_depth(session, memory_depth)


# Built-in measurements (Method A) of one channel
def scope_measurements(session, channel: int) -> dict:
    values = {}
    for item in SCOPE_ITEMS:
        values[item] = scope.measure_item(session, channel, item)
    return values


# Method A pictures and numbers, then the raw memory (Method B) of what is on the scope now
def record(session, channel: int, folder: Path, name: str, setup: dict) -> dict:
    # 1. Built-in measurements and the waveform screenshot while the scope runs
    measurements = scope_measurements(session, channel)
    (folder / f"{name}_waveform.png").write_bytes(scope.screenshot(session))

    # 2. Built-in FFT screenshot
    scope.show_fft(session, channel, setup["fft_center_hz"], setup["fft_hz_per_div"])
    time.sleep(setup["settle_s"])
    (folder / f"{name}_fft.png").write_bytes(scope.screenshot(session))
    scope.hide_math(session)

    # 3. Raw memory (scope stopped for RAW)
    scope.stop(session)
    capture = scope.capture(session, channel, "RAW")
    scope.run(session)
    save_capture(folder / f"{name}.npz", capture)
    return {"scope_measurements": measurements, "sample_rate": capture["sample_rate"],
            "points": int(capture["voltage"].size)}


# Play one loop on the generator: output off, ARB with the loop, repeat rate = loop sample rate / points, output on
def play_loop(port, gen_settings: dict, loop: dict, setup: dict, name: str) -> float:
    points = len(loop["if_samples"])
    repeat_hz = loop["sample_rate"] / points
    channel = setup["generator_channel"]
    generator.output(port, channel, False)
    generator.setup(port, gen_settings, channel, "ARB", load=setup["load"])
    generator.upload_arb(port, gen_settings, loop["if_samples"], channel, setup["arb_slot"], name,
                         repeat_hz, setup["amplitude_vpp"])
    generator.output(port, channel, True)
    return repeat_hz


# Common QAM acquisition: the three level loops, one after another, everything into one dataset folder
def acquire_qam(folder: Path) -> dict:
    # 1. Instruments, settings, the loops that will be played (saved first)
    settings = load_settings()
    setup = settings["acquisition"]
    loops = build_loops()
    for level, loop in loops.items():
        np.savez(folder / f"loop_{level}.npz", **loop)
    session = scope.open_scope(settings["scope"])
    port = generator.open_generator(settings["generator"])
    metadata = {"date": datetime.now().isoformat(timespec="seconds"), "scope": scope.identify(session),
                "generator": generator.identify(port), "acquisition": setup, "levels": {}}

    # 2. One level at a time: play, settle, record
    setup_scope(session, setup["scope_channel"], setup["volts_per_div"], setup["timebase_s_per_div"],
                setup["memory_depth"])
    for level, loop in loops.items():
        repeat_hz = play_loop(port, settings["generator"], loop, setup, f"QAM{level}")
        time.sleep(setup["settle_s"])
        entry = record(session, setup["scope_channel"], folder, f"qam_{level}", setup)
        entry["repeat_hz"] = repeat_hz
        entry["loop_points"] = len(loop["if_samples"])
        entry["loop_sample_rate"] = loop["sample_rate"]
        entry["scope_error"] = scope.error(session)
        metadata["levels"][level] = entry
        print(f"{level}: captured {entry['points']} points at {entry['sample_rate'] / 1e6:g} MSa/s")

    # 3. Output off, metadata
    generator.output(port, setup["generator_channel"], False)
    session.close()
    port.close()
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return metadata


# M01 test signals: sine sweep, repeated sine captures, and the noise floor with the output off
def acquire_sine(folder: Path) -> dict:
    # 1. Instruments and settings
    settings = load_settings()
    setup = settings["acquisition"]
    sine = setup["sine"]
    channel = setup["generator_channel"]
    session = scope.open_scope(settings["scope"])
    port = generator.open_generator(settings["generator"])
    metadata = {"sine": sine, "sweep": {}, "repeats": [], "noise": {}}

    # 2. Frequency sweep: one capture per frequency, built-in measurements next to it
    setup_scope(session, setup["scope_channel"], setup["volts_per_div"], sine["timebase_s_per_div"],
                sine["memory_depth"])
    generator.output(port, channel, False)
    generator.setup(port, settings["generator"], channel, "SINE", sine["frequency_hz"], sine["amplitude_vpp"],
                    0.0, setup["load"])
    generator.output(port, channel, True)
    for frequency in sine["sweep_hz"]:
        generator.setup(port, settings["generator"], channel, "SINE", frequency)
        time.sleep(setup["settle_s"])
        name = f"sine_{frequency / 1e6:g}MHz"
        metadata["sweep"][name] = record(session, setup["scope_channel"], folder, name, setup)
        metadata["sweep"][name]["frequency_hz"] = frequency

    # 3. Repeatability: the same sine captured again and again
    generator.setup(port, settings["generator"], channel, "SINE", sine["frequency_hz"])
    time.sleep(setup["settle_s"])
    for k in range(sine["repeats"]):
        scope.stop(session)
        capture = scope.capture(session, setup["scope_channel"], "RAW")
        scope.run(session)
        save_capture(folder / f"repeat_{k}.npz", capture)
        entry = scope_measurements(session, setup["scope_channel"])
        metadata["repeats"].append(entry)
        time.sleep(0.5)

    # 4. Noise floor: output off, the same view as the QAM captures
    generator.output(port, channel, False)
    setup_scope(session, setup["scope_channel"], setup["volts_per_div"], setup["timebase_s_per_div"],
                setup["memory_depth"])
    time.sleep(setup["settle_s"])
    metadata["noise"] = record(session, setup["scope_channel"], folder, "noise", setup)

    session.close()
    port.close()
    (folder / "sine_metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return metadata


# Everything a measurement group needs from one dataset folder (None parts were not acquired)
def load_dataset(folder: Path | None) -> dict | None:
    if folder is None or not (folder / "metadata.json").exists():
        return None

    # 1. Metadata, played loops and QAM captures
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    dataset = {"folder": folder, "metadata": metadata, "loops": {}, "captures": {}, "sine": None}
    for level in metadata["levels"]:
        loop = {}
        with np.load(folder / f"loop_{level}.npz") as data:
            for key in data.files:
                loop[key] = data[key]
        loop["sample_rate"] = float(loop["sample_rate"])
        if "full_scale" in loop:
            loop["full_scale"] = float(loop["full_scale"])
        dataset["loops"][level] = loop
        dataset["captures"][level] = load_capture(folder / f"qam_{level}.npz")

    # 2. M01 sine captures, if they were taken
    sine_file = folder / "sine_metadata.json"
    if sine_file.exists():
        dataset["sine"] = json.loads(sine_file.read_text(encoding="utf-8"))
    return dataset
