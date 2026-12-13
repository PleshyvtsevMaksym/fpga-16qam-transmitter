"""M02 Pulse shaping: the transmit RRC in floating point and with 16-bit coefficients against EN 300 429."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import params
import report
from report import NOT_MEASURED, fmt

design_rrc = import_module("01_ideal_reference").design_rrc
quantize_coefficients = import_module("02_bit_true_fpga").quantize_coefficients

GROUP = "M02"
TITLE = "Pulse Shaping Analysis"
OBJECTIVE = "Check the RRC filter and its digital parameters (roll-off, span, coefficient width)."
REQUIREMENTS = ["SYS-006", "SYS-007", "SYS-008", "DSP-016", "FPGA-003"]
NYQUIST_HZ = params.SYMBOL_RATE / 2                   # fN = 500 kHz (EN 300 429 Annex A)
STOPBAND_HZ = (1 + params.RRC_ROLLOFF) * NYQUIST_HZ   # 1.15 fN = 575 kHz: rejection measured from here
LABELS = {"L1": "Floating point (ideal reference)", "L2": f"{params.FPGA_COEF_BITS}-bit coefficients (bit-true FPGA)"}


# Ideal SRRC amplitude: sqrt of the raised cosine, 1 at DC
def ideal_srrc(frequencies: np.ndarray) -> np.ndarray:
    alpha = params.RRC_ROLLOFF
    f = np.abs(frequencies) / params.SYMBOL_RATE        # in units of Rs
    low = (1 - alpha) / 2
    high = (1 + alpha) / 2
    raised = np.where(f <= low, 1.0, 0.0)
    edge = (f > low) & (f <= high)
    raised[edge] = 0.5 * (1 + np.cos(np.pi / alpha * (f[edge] - low)))
    return np.sqrt(raised)


# All filter numbers of one coefficient set
def filter_numbers(taps: np.ndarray, frequencies: np.ndarray) -> dict:
    # 1. Response normalized to DC
    _, response = signal.freqz(taps, worN=frequencies, fs=params.SAMPLE_RATE)
    magnitude = np.abs(response) / abs(np.sum(taps))
    magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-12))

    # 2. In-band deviation from the ideal SRRC up to fN, and rejection from 1.15 fN
    inband = frequencies <= NYQUIST_HZ
    deviation = magnitude_db[inband] - 20 * np.log10(ideal_srrc(frequencies[inband]))
    stopband = frequencies >= STOPBAND_HZ

    # 3. Roll-off from the raised-cosine slope: |H|^2 from 0.9 to 0.1 spans alpha * 0.5903 Rs
    power = magnitude ** 2
    f90 = frequencies[np.argmax(power < 0.9)]
    f10 = frequencies[np.argmax(power < 0.1)]
    rolloff = (f10 - f90) / params.SYMBOL_RATE / ((np.arccos(-0.8) - np.arccos(0.8)) / np.pi)

    # 4. Group delay up to fN (a symmetric FIR has a constant delay)
    gd_frequencies = frequencies[inband][1:]
    _, delay_samples = signal.group_delay((taps, [1.0]), w=gd_frequencies, fs=params.SAMPLE_RATE)
    delay_ns = 1e9 * delay_samples / params.SAMPLE_RATE

    # 5. Residual ISI after the matched filter (float RRC of the VSA), at the symbol instants
    float_rrc = design_rrc(params.RRC_ROLLOFF, params.RRC_SPAN, params.SAMPLES_PER_SYMBOL)
    overall = np.convolve(taps, float_rrc[::-1])
    centre = int(np.argmax(np.abs(overall)))
    instants = overall[centre % params.SAMPLES_PER_SYMBOL::params.SAMPLES_PER_SYMBOL]
    peak = overall[centre]
    isi = np.sum(instants ** 2) - peak ** 2

    return {
        "magnitude_db": magnitude_db,
        "passband_ripple_db": float(np.max(np.abs(deviation))),
        "stopband_db": float(-np.max(magnitude_db[stopband])),
        "rolloff": float(rolloff),
        "group_delay_ns": float(np.mean(delay_ns)),
        "group_delay_ripple_ns": float(np.max(delay_ns) - np.min(delay_ns)),
        "residual_isi_db": float(10 * np.log10(max(isi, 1e-30) / peak ** 2)),
    }


# One frequency-response panel up to the given frequency, with fN, 1.15 fN and the -43 dB line
def plot_response(axis, frequencies: np.ndarray, numbers: dict, limit: float) -> None:
    axis.plot(frequencies / 1e6, numbers["L1"]["magnitude_db"], color=report.COLORS["L1"], label=LABELS["L1"])
    axis.plot(frequencies / 1e6, numbers["L2"]["magnitude_db"], color=report.COLORS["L2"], linestyle=":",
              label=LABELS["L2"])
    axis.axvline(NYQUIST_HZ / 1e6, color="gray", linestyle="--", linewidth=0.7)
    axis.axvline(STOPBAND_HZ / 1e6, color="gray", linestyle="--", linewidth=0.7)
    axis.axhline(-43, color="red", linewidth=0.7, label="-43 dB (Annex A)")
    axis.set_xlim(0, limit / 1e6)
    axis.set_ylim(-140, 5)
    axis.set_xlabel("frequency, MHz")
    axis.set_ylabel("dB")


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)

    # 1. The two coefficient sets of the model: floating point and quantized as in the FPGA
    taps_float = design_rrc(params.RRC_ROLLOFF, params.RRC_SPAN, params.SAMPLES_PER_SYMBOL)
    taps_int, scale = quantize_coefficients(taps_float, params.FPGA_COEF_BITS)
    taps_fixed = taps_int / scale
    coefficient_error = taps_fixed - taps_float

    # 2. Numbers on one frequency grid: fine up to 3 MHz, coarse to Fs/2
    frequencies = np.concatenate([np.linspace(0, 3e6, 30001), np.linspace(3.001e6, params.SAMPLE_RATE / 2, 5000)])
    numbers = {"L1": filter_numbers(taps_float, frequencies), "L2": filter_numbers(taps_fixed, frequencies)}
    metrics = {}
    for level in numbers:
        a = {}
        for key, value in numbers[level].items():
            if key != "magnitude_db":
                a[key] = value
        metrics[level] = {"C": a, "B": {}}
    metrics["L2"]["C"]["coef_max_error_lsb"] = float(np.max(np.abs(taps_float * scale - taps_int)))
    metrics["L2"]["C"]["coef_sqnr_db"] = float(10 * np.log10(np.sum(taps_float ** 2) / np.sum(coefficient_error ** 2)))

    # 3. Figures, one graph each: impulse response, response near the channel, response up to Fs/2
    level_line = "L1 Ideal (float coefficients), L2 Bit-True FPGA (16-bit coefficients)"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    t = (np.arange(taps_float.size) - (taps_float.size - 1) / 2) / params.SAMPLES_PER_SYMBOL
    ax.plot(t, taps_float / np.max(taps_float), color=report.COLORS["L1"], label=LABELS["L1"])
    ax.plot(t, taps_fixed / np.max(taps_fixed), color=report.COLORS["L2"], linestyle=":", label=LABELS["L2"])
    ax.set_xlim(-6, 6)
    ax.set_xlabel("time, symbols")
    ax.set_title("Impulse response (peak = 1)")
    ax.legend(fontsize=7)
    figures = [report.save_figure(fig, folder, "m02_1_impulse_response", report.figure_header(
        "M02.1", "RRC Impulse Response", report.METHOD_SHORT["C"], level_line))]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_response(ax, frequencies, numbers, 1.5e6)
    near = frequencies < 1.5e6
    ideal_db = 20 * np.log10(np.maximum(ideal_srrc(frequencies[near]), 1e-7))
    ax.plot(frequencies[near] / 1e6, ideal_db, color="black", linewidth=0.6, label="ideal SRRC")
    ax.set_title("Frequency response near the channel (fN, 1.15 fN dashed)")
    ax.legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m02_2_channel_response", report.figure_header(
        "M02.2", "RRC Frequency Response near the Channel", report.METHOD_SHORT["C"], level_line)))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_response(ax, frequencies, numbers, params.SAMPLE_RATE / 2)
    ax.set_title("Frequency response up to Fs/2")
    ax.legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m02_3_wideband_response", report.figure_header(
        "M02.3", "RRC Frequency Response up to Fs/2", report.METHOD_SHORT["C"], level_line)))

    # 4. Table
    rows = []
    for level in ("L1", "L2"):
        v = metrics[level]["C"]
        rows.append([LABELS[level], fmt(v["rolloff"], 4), fmt(v["passband_ripple_db"], 4), fmt(v["stopband_db"], 1),
                     fmt(v["group_delay_ns"] / 1e3, 3), fmt(v["group_delay_ripple_ns"], 6), fmt(v["residual_isi_db"], 1),
                     fmt(v.get("coef_max_error_lsb", "n/a"), 3), fmt(v.get("coef_sqnr_db", "n/a"), 1)])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"roll-off": params.RRC_ROLLOFF, "span": f"{params.RRC_SPAN} symbols, {taps_float.size} taps",
                   "samples per symbol": params.SAMPLES_PER_SYMBOL, "coefficient width": f"{params.FPGA_COEF_BITS} bit",
                   "fN": "500 kHz", "stopband from": "1.15 fN = 575 kHz"},
        "methodology": [
            "Responses from the model coefficients (design_rrc, quantize_coefficients), normalized to DC.",
            "In-band ripple: largest deviation from the ideal SRRC amplitude up to fN.",
            "Stopband rejection: largest response from 1.15 fN to Fs/2 (Annex A out-of-band rejection > 43 dB).",
            "Roll-off: from the frequencies where |H|^2 crosses 0.9 and 0.1 (raised-cosine slope).",
            "Residual ISI: transmit filter convolved with the matched floating-point RRC, energy at the other "
            "symbol instants relative to the main tap.",
        ],
        "methods": {"C": "done", "B": NOT_MEASURED + " (optional; a replayed pulse is not an independent "
                                                      "measurement of the FPGA FIR)", "A": NOT_MEASURED},
        "tables": [{"title": "RRC filter", "columns": ["Coefficients", "Roll-off", "In-band ripple, dB",
                                                       "Stopband rejection, dB", "Group delay, us",
                                                       "Group-delay ripple, ns", "Residual ISI, dB",
                                                       "Max coef. error, LSB", "Coef. SQNR, dB"], "rows": rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "Only the coefficients are analysed; the FPGA accumulator and output rounding are in M06 (level 2 MER).",
            "The Annex A template is checked at its main points (ripple up to fN, rejection from 1.15 fN), "
            "not as the full mask drawing.",
        ],
    }
