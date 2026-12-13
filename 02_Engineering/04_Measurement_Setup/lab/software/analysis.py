"""Shared analysis: the three reference levels and the lab captures measured with the same virtual instruments."""

from fractions import Fraction
from functools import cache
from importlib import import_module

import numpy as np
from scipy import interpolate, signal

import params
import measurement_settings as settings
from measurement_pipeline import run_measurement_pipeline

transmit_model = import_module("main")
data_recovery = import_module("02_data_recovery")
_instruments = import_module("virtual_instruments")
compute_psd = _instruments.compute_psd
band_power_db = _instruments.band_power_db
estimate_cfo = _instruments.estimate_cfo

LEVELS = {"L1": "Ideal reference", "L2": "Bit-true FPGA", "L3": "Full transmitter"}


# Virtual instruments on IF samples: PSD, VSA (sync, symbols, EVM) and RF metrics
def measure(samples, reference_symbols, sampling_rate, full_scale, load_impedance=None) -> dict:
    result = run_measurement_pipeline(
        samples,
        reference_symbols,
        sampling_rate,
        params.IF_FREQUENCY,
        params.SYMBOL_RATE,
        settings.VSA_RRC_ROLLOFF,
        settings.VSA_RRC_SPAN,
        settings.SPECTRUM_RBW_HZ,
        full_scale,
        settings.RF_CHANNEL_BW_HZ,
        settings.RF_CHANNEL_SPACING_HZ,
        settings.RF_HARMONIC_ORDERS,
        settings.RF_SPURIOUS_START_HZ,
        load_impedance,
    )
    result["reference"] = np.asarray(reference_symbols)
    result["sampling_rate"] = sampling_rate
    return result


# Method C: the full transmit model with params, every level measured once per run
@cache
def model_levels() -> dict:
    # 1. Transmit model: 01 ideal, 02 bit-true FPGA, 03 PCB chain
    ideal, fpga, pcb = transmit_model.run_transmitter()
    reference = ideal["normalized_symbols"]

    # 2. Each level: its output, sample rate, full scale and load
    levels = {
        "L1": {"samples": ideal["if_samples"], "sample_rate": params.SAMPLE_RATE,
               "full_scale": float(np.max(np.abs(ideal["if_samples"]))), "load": None, "unit": "FS"},
        "L2": {"samples": fpga["if_samples"], "sample_rate": params.SAMPLE_RATE,
               "full_scale": fpga["full_scale"], "load": None, "unit": "FS"},
        "L3": {"samples": pcb["output"], "sample_rate": pcb["analog_sampling_rate"],
               "full_scale": pcb["full_scale"], "load": params.LOAD_IMPEDANCE_OHM, "unit": "V"},
    }

    # 3. Same measurement for all three
    for level in levels.values():
        level["measurement"] = measure(level["samples"], reference, level["sample_rate"],
                                       level["full_scale"], level["load"])

    return {"levels": levels, "bits": np.asarray(ideal["bits"]), "ideal": ideal, "fpga": fpga,
            "pcb": pcb}


# Resample a capture to the loop sample rate (the analyzer needs an integer number of samples per symbol)
def resample(samples: np.ndarray, from_rate: float, to_rate: float) -> np.ndarray:
    ratio = Fraction(to_rate / from_rate).limit_denominator(1000)
    return signal.resample_poly(samples, ratio.numerator, ratio.denominator)


# Measure a signal that repeats the loop; reference = the loop symbols, copies times
def measure_loop(samples: np.ndarray, loop: dict, full_scale: float, copies: int = 2) -> dict:
    # 1. First try on the whole record
    reference = np.tile(loop["normalized_symbols"], copies)
    result = measure(samples, reference, loop["sample_rate"], full_scale)

    # 2. The analyzer may lock inside the start-up of its matched filter (first RRC span of the record);
    #    then drop half a loop at the start, so the next lock is on settled samples
    settle = params.RRC_SPAN * int(loop["sample_rate"] / params.SYMBOL_RATE)
    if result["sync"]["delay_samples"] < settle:
        half_loop = len(loop["if_samples"]) // 2
        result = measure(samples[half_loop:], reference, loop["sample_rate"], full_scale)
    return result


# The simulated loop as the generator plays it (4 repeats): the direct reference of a capture
def measure_model_loop(loop: dict) -> dict:
    full_scale = loop.get("full_scale", float(np.max(np.abs(loop["if_samples"]))))
    return measure_loop(np.tile(loop["if_samples"], 4), loop, full_scale)


# Read a record with a clock that runs (1 + clock_error) faster: samples at n / (1 + clock_error) (cubic spline)
def correct_timebase(samples: np.ndarray, clock_error: float) -> np.ndarray:
    positions = np.arange(int((len(samples) - 1) * (1 + clock_error))) / (1 + clock_error)
    return interpolate.CubicSpline(np.arange(len(samples)), samples)(positions)


# Method B: capture in V -> loop sample rate -> carrier and timing recovery -> same measurement over as many
# loops as the record holds. Full scale in V: the generator puts the loop peak at amplitude_vpp / 2.
def measure_capture(capture: dict, loop: dict, amplitude_vpp: float) -> dict:
    # 1. Loop sample rate and full scale in volts
    samples = resample(capture["voltage"], capture["sample_rate"], loop["sample_rate"])
    peak = float(np.max(np.abs(loop["if_samples"])))
    loop_full_scale = loop.get("full_scale", peak)
    full_scale = amplitude_vpp / 2 * loop_full_scale / peak

    # 2. Carrier and timing recovery: generator and scope clocks differ by a few ppm. The carrier offset of a
    #    first pass over two loops gives that clock error and the record is read on the generator time base;
    #    a second pass over the whole record removes what is left.
    resampled = samples
    copies = max(2, len(samples) // len(loop["if_samples"]) - 2)
    clock_error = 0.0
    for pass_copies in (2, copies):
        result = measure_loop(samples, loop, full_scale, pass_copies)
        cfo_hz = estimate_cfo(result["symbols"], result["reference"], params.SYMBOL_RATE)["cfo_hz"]
        clock_error = (1 + clock_error) * (1 + cfo_hz / params.IF_FREQUENCY) - 1
        samples = correct_timebase(resampled, clock_error)

    # 3. Whole loops in the record (minus start-up and the half-loop retry) on the corrected time base
    result = measure_loop(samples, loop, full_scale, copies)
    result["samples"] = samples
    result["full_scale_v"] = full_scale
    result["clock"] = {"cfo_hz": clock_error * params.IF_FREQUENCY, "clock_error_ppm": 1e6 * clock_error}
    return result


# Loop samples in volts as the generator outputs them (peak at amplitude_vpp / 2)
def loop_in_volts(loop: dict, amplitude_vpp: float) -> np.ndarray:
    return loop["if_samples"] * (amplitude_vpp / 2) / np.max(np.abs(loop["if_samples"]))


# Data recovery after the analyzer: decisions, bits, symbol and bit errors against the reference
def recover_data(measurement: dict) -> dict:
    # 1. Decisions on the received and on the reference symbols
    received = measurement["symbols"]
    reference = measurement["reference"]
    rx_i, rx_q = data_recovery.slice_symbols(received, params.QAM_AVG_ENERGY)
    ref_i, ref_q = data_recovery.slice_symbols(reference, params.QAM_AVG_ENERGY)

    # 2. Bits through demapping and differential decoding, both sides the same way
    received_bits = data_recovery.recover_bits(received, params.QAM_AVG_ENERGY)
    sent_bits = data_recovery.recover_bits(reference, params.QAM_AVG_ENERGY)

    # 3. Errors
    symbol_errors = (rx_i != ref_i) | (rx_q != ref_q)
    return {
        "bits": data_recovery.count_errors(sent_bits, received_bits),
        "symbols": data_recovery.count_errors(np.zeros(received.size), symbol_errors.astype(int)),
        "symbol_error_mask": symbol_errors,
        "received_bits": received_bits,
        "sent_bits": sent_bits,
    }


_HARDWARE = {}


# Method B of every level in a dataset, measured once per run: capture, played loop and both measurements
def hardware_levels(dataset: dict | None) -> dict | None:
    if dataset is None:
        return None
    key = str(dataset["folder"])
    if key not in _HARDWARE:
        amplitude = dataset["metadata"]["acquisition"]["amplitude_vpp"]
        levels = {}
        for level, capture in dataset["captures"].items():
            loop = dataset["loops"][level]
            levels[level] = {"capture": capture, "loop": loop, "amplitude_vpp": amplitude,
                             "measurement": measure_capture(capture, loop, amplitude),
                             "loop_measurement": measure_model_loop(loop)}
        _HARDWARE[key] = levels
    return _HARDWARE[key]


# Power of a capture in the QAM channel (fc +- 0.575 MHz) in dBV (rms), from the same PSD as everything else
def channel_power_dbv(voltage: np.ndarray, sampling_rate: float) -> float:
    frequencies, psd = compute_psd(voltage, sampling_rate, settings.SPECTRUM_RBW_HZ, 1.0)
    half = settings.RF_CHANNEL_BW_HZ / 2
    power_db = band_power_db(frequencies, psd, params.IF_FREQUENCY - half, params.IF_FREQUENCY + half)
    return float(power_db + 10 * np.log10(0.5))      # dB relative to a 1 V peak sine (0.5 V^2) -> dBV^2
