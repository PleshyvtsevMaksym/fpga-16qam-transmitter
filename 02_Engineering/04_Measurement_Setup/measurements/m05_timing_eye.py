"""M05 Timing and eye analysis: I/Q eye diagrams from the matched-filter output, timing, carrier offset, phase."""

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measurement_settings as settings
import params
import report
from report import LEVELS, NOT_APPLICABLE, NOT_MEASURED, fmt
from virtual_instruments import estimate_cfo, eye_opening, eye_traces, timing_offset

GROUP = "M05"
TITLE = "Timing and Eye Analysis"
OBJECTIVE = "Check the timing of the signal and how well the symbols are separated at the sampling instant."
REQUIREMENTS = ["SYS-011", "SYS-013", "SYS-006"]


# Timing numbers and eye traces of one measurement
def timing(measurement: dict) -> dict:
    # 1. Values at the symbol instants
    received = measurement["symbols"]
    reference = measurement["reference"]
    sps = int(round(measurement["sampling_rate"] / params.SYMBOL_RATE))
    delay = measurement["sync"]["delay_samples"]
    carrier = estimate_cfo(received, reference, params.SYMBOL_RATE)
    opening = eye_opening(received, reference)

    # 2. Eye traces of the oversampled matched-filter output (before symbol sampling)
    time, traces = eye_traces(measurement["sync"]["matched"], delay, sps, settings.EYE_TRACES,
                              settings.EYE_POINTS_PER_SYMBOL)
    return {
        "delay_us": 1e6 * delay / measurement["sampling_rate"],
        "timing_offset_ui": timing_offset(measurement["sync"]["matched"], delay, sps, reference),
        "cfo_hz": carrier["cfo_hz"], "phase_drift_deg": carrier["phase_drift_deg"],
        "phase_jitter_deg": carrier["phase_jitter_deg"], "eye_opening_i_pct": opening["I"],
        "eye_opening_q_pct": opening["Q"], "eye_time": time, "eye_traces": traces,
    }


# One eye panel: real or imaginary part of the traces
def plot_eye(axis, values: dict | None, level: str, method: str, part: str) -> None:
    if values is None:
        axis.text(0, 0, NOT_MEASURED, ha="center", va="center")
    else:
        traces = values["eye_traces"].real if part == "I" else values["eye_traces"].imag
        for trace in traces:
            axis.plot(values["eye_time"], trace, color=report.COLORS[level], linewidth=0.3, alpha=0.25,
                      linestyle="-" if method == "C" else "--")
    axis.set_ylim(-1.4, 1.4)
    axis.set_xlabel("time, symbols")
    axis.set_title(f"{LEVELS[level]} {part}\n{report.METHOD_SHORT[method]}", fontsize=8)


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    model = analysis.model_levels()
    hardware = analysis.hardware_levels(dataset)

    # 1. Method C and B
    curves = {}
    metrics = {}
    for level in LEVELS:
        a = timing(model["levels"][level]["measurement"])
        b = None
        if hardware is not None:
            b = timing(hardware[level]["measurement"])
            b["clock_error_ppm"] = hardware[level]["measurement"]["clock"]["clock_error_ppm"]
            b["cfo_hz"] = hardware[level]["measurement"]["clock"]["cfo_hz"]    # before the recovery
        curves[level] = {"C": a, "B": b}
        metrics[level] = {"C": {}, "B": {}}
        for method in ("C", "B"):
            if curves[level][method] is None:
                continue
            for key, value in curves[level][method].items():
                if not key.startswith("eye_t"):
                    metrics[level][method][key] = value

    # 2. Residual ISI of the noise-free ideal level: error at the symbol instants without any impairment
    ideal = model["levels"]["L1"]["measurement"]
    metrics["L1"]["C"]["residual_isi_db"] = float(20 * np.log10(ideal["evm_percent"] / 100))

    # 3. Figures, one per component: rows = levels, columns = simulation (C), hardware (B)
    fig_i, ax_i = plt.subplots(3, 2, figsize=(8, 8), sharex=True, sharey=True)
    fig_q, ax_q = plt.subplots(3, 2, figsize=(8, 8), sharex=True, sharey=True)
    for row, level in enumerate(LEVELS):
        plot_eye(ax_i[row, 0], curves[level]["C"], level, "C", "I")
        plot_eye(ax_i[row, 1], curves[level]["B"], level, "B", "I")
        plot_eye(ax_q[row, 0], curves[level]["C"], level, "C", "Q")
        plot_eye(ax_q[row, 1], curves[level]["B"], level, "B", "Q")
    level_line = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter"
    figures = [report.save_figure(fig_i, folder, "m05_1_eye_i", report.figure_header(
        "M05.1", "Eye Diagram, I Component", report.methods_text(hardware is not None), level_line))]
    figures.append(report.save_figure(fig_q, folder, "m05_2_eye_q", report.figure_header(
        "M05.2", "Eye Diagram, Q Component", report.methods_text(hardware is not None), level_line)))

    # 4. Table
    rows = []
    for level in LEVELS:
        for method in ("C", "B"):
            v = metrics[level][method]
            if not v:
                rows.append([LEVELS[level], method] + [NOT_MEASURED] * 7)
                continue
            rows.append([LEVELS[level], method, fmt(v["delay_us"], 3), fmt(v["timing_offset_ui"], 4),
                         fmt(v["cfo_hz"], 2), fmt(v.get("clock_error_ppm", NOT_APPLICABLE), 2),
                         fmt(v["phase_drift_deg"], 3), fmt(v["phase_jitter_deg"], 3),
                         fmt(v["eye_opening_i_pct"], 1) + " / " + fmt(v["eye_opening_q_pct"], 1)])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"eye traces": settings.EYE_TRACES, "matched filter": "SRRC alpha 0.15, same as the VSA",
                   "symbol rate": f"{params.SYMBOL_RATE / 1e6:g} MBd"},
        "methodology": [
            "Eye diagrams are drawn from the oversampled matched-filter output after gain and phase correction, "
            "before symbol sampling, two symbols wide.",
            "Synchronization is data-aided: the known reference symbols are used, so this is measurement-grade "
            "synchronization, not autonomous receiver synchronization.",
            "Delay: position of the first symbol found by known-data correlation; timing offset: parabola through "
            "the correlation at delay -1, 0, +1 sample, in symbols (UI).",
            "Carrier offset, phase drift and phase jitter: straight-line fit of the symbol phase errors.",
            "Hardware: the carrier offset is measured before the timebase correction of the analysis; it is the "
            "clock difference between generator and scope, given also in ppm.",
            "Eye opening: smallest gap between neighbouring levels at the symbol instants, % of the ideal spacing.",
            f"Residual ISI (L1, C): error of the noise-free ideal level = {fmt(metrics['L1']['C']['residual_isi_db'], 1)} dB.",
        ],
        "methods": {"C": "done", "B": "done" if hardware is not None else NOT_MEASURED, "A": NOT_APPLICABLE},
        "tables": [{"title": "Timing", "columns": ["Level", "Method", "Delay, us", "Timing offset, UI",
                                                   "Carrier offset, Hz", "Clock error, ppm", "Phase drift, deg",
                                                   "Phase jitter, deg", "Eye opening I / Q, %"], "rows": rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "The hardware carrier offset mixes the generator and the scope clock errors; neither is a reference.",
            "The timing offset resolution is limited by the sample grid (1/50 or 1/64 symbol) and the parabola.",
        ],
    }
