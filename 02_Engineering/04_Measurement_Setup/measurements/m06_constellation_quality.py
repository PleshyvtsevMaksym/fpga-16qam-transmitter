"""M06 Constellation and modulation quality: received 16-QAM symbols, EVM, MER and IQ errors of the three levels."""

import matplotlib.pyplot as plt
import numpy as np

import analysis
import params
import report
from report import LEVELS, NOT_APPLICABLE, NOT_MEASURED, fmt
from virtual_instruments import compute_mer, error_components, iq_impairments

GROUP = "M06"
TITLE = "Constellation and Modulation Quality Analysis"
OBJECTIVE = "Check how accurately every level reproduces the intended complex 16-QAM symbols (constellation, EVM, MER)."
REQUIREMENTS = ["SYS-004", "SYS-005", "SYS-012", "DSP-001", "DSP-002", "DSP-003", "DSP-004", "OUT-008", "MEAS-001"]
AXIS_LIMIT = 1.3
EVM_TR_FACTOR = 1.8 ** 0.5       # [STD TR 101 290 Annex C.1] 16-QAM: peak / mean symbol amplitude = 1.341


# Per constellation point: count, mean amplitude and phase deviation, symbol errors
def point_statistics(received: np.ndarray, reference: np.ndarray, error_mask: np.ndarray) -> list:
    points = np.unique(np.round(reference, 6))
    rows = []
    for point in points:
        mine = np.isclose(reference, point, atol=1e-5)
        rx = received[mine]
        amplitude = 100 * (np.mean(np.abs(rx)) / abs(point) - 1)
        phase = np.degrees(np.mean(np.angle(rx * np.conj(point))))
        rows.append({"point": [float(point.real), float(point.imag)], "count": int(np.count_nonzero(mine)),
                     "amplitude_dev_pct": float(amplitude), "phase_dev_deg": float(phase),
                     "symbol_errors": int(np.count_nonzero(error_mask[mine]))})
    return rows


# Constellation and quality numbers of one measurement, from the same recovered symbols
def quality(measurement: dict) -> dict:
    # 1. Constellation: per point deviations and symbol errors
    received = measurement["symbols"]
    reference = measurement["reference"]
    recovered = analysis.recover_data(measurement)
    points = point_statistics(received, reference, recovered["symbol_error_mask"])
    counts = []
    amplitudes = []
    phases = []
    for point in points:
        counts.append(point["count"])
        amplitudes.append(abs(point["amplitude_dev_pct"]))
        phases.append(abs(point["phase_dev_deg"]))

    # 2. Modulation quality: EVM (two normalizations), MER, error components, IQ impairments
    errors = error_components(received, reference)
    values = {
        "symbols": int(received.size), "count_min": min(counts), "count_max": max(counts),
        "worst_amplitude_dev_pct": max(amplitudes), "worst_phase_dev_deg": max(phases),
        "symbol_errors": int(np.count_nonzero(recovered["symbol_error_mask"])), "points": points,
        "evm_pct": float(measurement["evm_percent"]),
        "evm_tr_pct": float(measurement["evm_percent"] / EVM_TR_FACTOR),
        "mer_db": compute_mer(received, reference),
        "magnitude_error_pct": errors["magnitude_error_pct"],
        "phase_error_deg": errors["phase_error_deg"],
        "max_evm_pct": errors["max_evm_pct"],
        "gain_correction": measurement["sync"]["gain"],
        "phase_correction_deg": measurement["sync"]["phase_deg"],
    }
    values.update(iq_impairments(received, reference))
    return values


# One constellation panel: received symbols and the ideal points (+)
def plot_constellation(axis, measurement, level: str, method: str) -> None:
    if measurement is None:
        axis.text(0, 0, NOT_MEASURED, ha="center", va="center")
    else:
        symbols = measurement["symbols"]
        axis.scatter(symbols.real, symbols.imag, **report.marker_style(level, method))
        ideal = np.unique(np.round(measurement["reference"], 6))
        axis.scatter(ideal.real, ideal.imag, marker="+", color="black", s=40, linewidths=0.8)
    axis.set_xlim(-AXIS_LIMIT, AXIS_LIMIT)
    axis.set_ylim(-AXIS_LIMIT, AXIS_LIMIT)
    axis.set_aspect("equal")
    axis.set_title(f"{LEVELS[level]}\n{report.METHOD_SHORT[method]}")
    axis.set_xlabel("I (Es = 1)")
    axis.set_ylabel("Q (Es = 1)")


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    model = analysis.model_levels()
    hardware = analysis.hardware_levels(dataset)

    # 1. Method C and B with the same definitions; SYS-004 mean symbol energy from the model mapper
    metrics = {}
    energies = {"L1": model["ideal"]["normalized_symbols"], "L2": model["fpga"]["normalized_symbols"],
                "L3": model["fpga"]["normalized_symbols"]}
    for level in LEVELS:
        metrics[level] = {"C": quality(model["levels"][level]["measurement"]), "B": {}}
        metrics[level]["C"]["mean_energy_error_pct"] = float(100 * (np.mean(np.abs(energies[level]) ** 2) - 1))
        if hardware is not None:
            metrics[level]["B"] = quality(hardware[level]["measurement"])

    # 2. Figure: 3 levels x (simulation, hardware), same axes and normalization (Es = 1)
    fig, ax = plt.subplots(3, 2, figsize=(7, 10))
    for row, level in enumerate(LEVELS):
        plot_constellation(ax[row, 0], model["levels"][level]["measurement"], level, "C")
        if hardware is None:
            plot_constellation(ax[row, 1], None, level, "B")
        else:
            plot_constellation(ax[row, 1], hardware[level]["measurement"], level, "B")
    method_line = f"{report.METHOD_SHORT['C']} vs {report.METHOD_SHORT['B']}" if hardware is not None else report.METHOD_SHORT["C"]
    level_line = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter"
    figures = [report.save_figure(fig, folder, "m06_1_constellations",
                                  report.figure_header("M06.1", "Constellation Diagrams", method_line, level_line))]

    # 3. Figures, one graph each: MER per level and method with the targets; error vector distribution
    fig_mer, ax_mer = plt.subplots(figsize=(9, 4.5))
    fig_evm, ax_evm = plt.subplots(figsize=(9, 4.5))
    ax = [ax_mer, ax_evm]
    positions = np.arange(len(LEVELS))
    for index, level in enumerate(LEVELS):
        ax[0].bar(index - 0.2, metrics[level]["C"]["mer_db"], 0.4, color=report.COLORS[level])
        report.label_points(ax[0], [index - 0.2], [metrics[level]["C"]["mer_db"]], 1, 2)
        if metrics[level]["B"]:
            ax[0].bar(index + 0.2, metrics[level]["B"]["mer_db"], 0.4, color="white",
                      edgecolor=report.COLORS[level], hatch="//")
            report.label_points(ax[0], [index + 0.2], [metrics[level]["B"]["mer_db"]], 1, 2)
    ax[0].axhline(params.MER_TARGET_DB, color="red", label=f"SYS-012 {params.MER_TARGET_DB} dB")
    ax[0].axhline(params.HW_MER_TARGET_DB, color="red", linestyle="--", label=f"DSP-001/002 {params.HW_MER_TARGET_DB} dB")
    ax[0].set_xticks(positions, list(LEVELS.values()))
    ax[0].set_ylabel("MER, dB")
    ax[0].set_title(f"MER: filled = {report.METHOD_SHORT['C']}, hatched = {report.METHOD_SHORT['B']}")
    ax[0].legend(loc="lower right")
    for level in LEVELS:
        c_errors = error_components(model["levels"][level]["measurement"]["symbols"],
                                    model["levels"][level]["measurement"]["reference"])["error_magnitude_pct"]
        ax[1].hist(c_errors, bins=60, histtype="step", density=True, **report.line_style(level, "C"))
        if hardware is not None:
            b_errors = error_components(hardware[level]["measurement"]["symbols"],
                                        hardware[level]["measurement"]["reference"])["error_magnitude_pct"]
            ax[1].hist(b_errors, bins=60, histtype="step", density=True, **report.line_style(level, "B"))
    ax[1].set_xscale("log")
    ax[1].set_xlabel("error vector magnitude, % of RMS symbol")
    ax[1].set_ylabel("density")
    ax[1].set_title("Error vector distribution")
    ax[1].legend(fontsize=7, loc="upper right")
    figures.append(report.save_figure(fig_mer, folder, "m06_2_mer",
                                      report.figure_header("M06.2", "MER per Level", method_line, level_line)))
    figures.append(report.save_figure(fig_evm, folder, "m06_3_error_vector_distribution",
                                      report.figure_header("M06.3", "Error Vector Distribution", method_line, level_line)))

    # 4. Tables: constellation summary and modulation quality
    constellation_rows = []
    quality_rows = []
    for level in LEVELS:
        for method in ("C", "B"):
            v = metrics[level][method]
            if not v:
                constellation_rows.append([LEVELS[level], method] + [NOT_MEASURED] * 5)
                quality_rows.append([LEVELS[level], method] + [NOT_MEASURED] * 10)
                continue
            constellation_rows.append([LEVELS[level], method, v["symbols"], f"{v['count_min']} / {v['count_max']}",
                                       fmt(v["worst_amplitude_dev_pct"]), fmt(v["worst_phase_dev_deg"]),
                                       v["symbol_errors"]])
            quality_rows.append([LEVELS[level], method, fmt(v["evm_pct"], 3), fmt(v["evm_tr_pct"], 3),
                                 fmt(v["mer_db"], 1), fmt(v["magnitude_error_pct"], 3), fmt(v["phase_error_deg"], 3),
                                 fmt(v["max_evm_pct"], 2), fmt(v["origin_offset_db"], 1),
                                 fmt(v["amplitude_imbalance_pct"], 3), fmt(v["quadrature_error_deg"], 3)])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"symbols (C)": params.NUM_SYMBOLS, "normalization": "Es = 1 (EN 300 429 Fig. 7 / sqrt(10))",
                   "MER target": f"{params.MER_TARGET_DB} dB", "budget target": f"{params.HW_MER_TARGET_DB} dB",
                   "EVM_TR target": f"{params.EVM_TR_TARGET_PCT:.2f} %",
                   "receiver": "VSA: matched SRRC alpha 0.15, known-data sync, one complex gain"},
        "methodology": [
            "Each level is demodulated by the same VSA (matched SRRC, known-data timing, complex gain correction); "
            "the constellation and every quality number come from the same recovered symbols.",
            "Applied corrections: timing (known-data correlation), carrier frequency (Method B), one complex gain "
            "(amplitude and phase, least squares). No equaliser, no IQ-imbalance or origin-offset correction before "
            "MER (DSP-004).",
            "EVM = RMS error / RMS reference (mean-normalised); EVM_TR = EVM / 1.341, normalised to the outermost "
            "point (TR 101 290 Annex C.1). The two are always given apart.",
            "MER = 10 log(sum |ref|^2 / sum |error|^2) (TR 101 290 cl. 6.9.2).",
            "Origin offset, amplitude imbalance and quadrature error: linear fit of received I/Q on reference I/Q.",
            "Points are compared with the 16 ideal EN 300 429 points; deviations are averaged per point.",
        ],
        "methods": {"C": "done", "B": "done" if hardware is not None else NOT_MEASURED, "A": NOT_APPLICABLE},
        "method_notes": {"A": "Not Applicable: the scope has no vector signal analysis; constellation and MER need "
                              "the Python VSA (Method B)."},
        "tables": [{"title": "Constellation summary",
                    "columns": ["Level", "Method", "Symbols", "Count min / max", "Worst amplitude dev, %",
                                "Worst phase dev, deg", "Symbol errors"], "rows": constellation_rows},
                   {"title": "Modulation quality",
                    "columns": ["Level", "Method", "EVM, %", "EVM_TR, %", "MER, dB", "Magnitude err, %",
                                "Phase err, deg", "Max EVM, %", "Origin offset, dB", "Ampl. imbalance, %",
                                "Quad. error, deg"], "rows": quality_rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "The lab MER of all three levels is about the same although the models differ by more than 20 dB: the "
            "lab replay (generator, scope, resampling and sync of the record) limits it, not the levels; see M01.",
            "The VSA corrects one complex gain with known data; constant amplitude and phase errors are removed "
            "before the points are compared.",
            "Hardware records hold the short generator loop repeated, so every point has few distinct occurrences.",
            "Generator replay of level 3 checks the modelled signal and the measuring chain, not the AD9744 or the PCB.",
        ],
    }
