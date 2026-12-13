"""M03 Time-domain analysis: waveform, amplitude statistics, PAPR, clipping and the difference capture - model."""

import matplotlib.pyplot as plt
import numpy as np

import analysis
import params
import report
from report import LEVELS, NOT_APPLICABLE, NOT_MEASURED, fmt
from virtual_instruments import align_periodic, clipping_ratio, shifted_periodic, waveform_rmse, waveform_stats

GROUP = "M03"
TITLE = "Time-Domain Analysis"
OBJECTIVE = "Check the waveform shape and amplitude of every level, in simulation and in the lab."
REQUIREMENTS = ["OUT-007"]
SHOWN_S = 3e-6            # time window of the figure
SCOPE_CODES = (0, 255)    # 8-bit scope ADC limits (programming guide p. 2-181)


# Model samples without the RRC start-up and tail of the record
def settled(samples: np.ndarray, sample_rate: float) -> np.ndarray:
    edge = int(params.RRC_SPAN * sample_rate / params.SYMBOL_RATE)
    return samples[edge:-edge]


# Scope ADC codes back from volts (p. 2-181): code = V / YINC + YOR + YREF; clipped = at code 0 or 255
def scope_clipping(capture: dict) -> float | None:
    preamble = capture["preamble"]
    if not preamble:
        return None
    codes = capture["voltage"] / preamble["yincrement"] + preamble["yorigin"] + preamble["yreference"]
    return clipping_ratio(np.round(codes), SCOPE_CODES[0], SCOPE_CODES[1])


# The capture next to the loop it should be: loop in V, delay found by correlation (no amplitude fitting)
def compare_with_loop(hardware_level: dict) -> dict:
    measurement = hardware_level["measurement"]
    measured = measurement["samples"]                 # loop sample rate, generator time base
    reference = analysis.loop_in_volts(hardware_level["loop"], hardware_level["amplitude_vpp"])
    delay = align_periodic(measured, reference)
    aligned = shifted_periodic(reference, delay, measured.size)

    # RMSE without one symbol at each end (resampler start-up); AC = with the DC offset of the capture removed
    edge = int(hardware_level["loop"]["sample_rate"] / params.SYMBOL_RATE)
    inner = measured[edge:-edge]
    expected = aligned[edge:-edge]
    return {"measured": measured, "aligned": aligned, "rmse": waveform_rmse(inner, expected),
            "rmse_ac": waveform_rmse(inner - np.mean(inner), expected),
            "sample_rate": hardware_level["loop"]["sample_rate"]}


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    model = analysis.model_levels()
    hardware = analysis.hardware_levels(dataset)
    saturated = model["fpga"]["fixed_point"]["clipped_samples"]
    fpga_clipping = 100 * saturated / model["fpga"]["dac_codes"].size

    # 1. Method C: statistics of the full model output; clipping = samples the FPGA saturates (levels 2 and 3)
    metrics = {}
    comparisons = {}
    for level in LEVELS:
        a_level = model["levels"][level]
        a = waveform_stats(settled(a_level["samples"], a_level["sample_rate"]))
        a["unit"] = a_level["unit"]
        a["clipping_pct"] = None if level == "L1" else fpga_clipping
        metrics[level] = {"C": a, "B": {}, "A": {}}

        # 2. Method B: statistics of the capture, scope clipping, RMSE against the loop it plays
        if hardware is not None:
            b = waveform_stats(hardware[level]["capture"]["voltage"])
            b["unit"] = "V"
            b["clipping_pct"] = scope_clipping(hardware[level]["capture"])
            comparisons[level] = compare_with_loop(hardware[level])
            b["rmse_mv"] = 1e3 * comparisons[level]["rmse"]["rmse"]
            b["rmse_pct"] = comparisons[level]["rmse"]["rmse_pct"]
            b["rmse_ac_mv"] = 1e3 * comparisons[level]["rmse_ac"]["rmse"]
            metrics[level]["B"] = b

        # 3. Method A: built-in scope measurements of the same acquisition
        if dataset is not None:
            metrics[level]["A"] = dataset["metadata"]["levels"][level].get("scope_measurements", {})

    # 4. Figures, one graph each: capture over the aligned loop, and their difference (one panel per level)
    level_line = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter"
    fig_wave, ax_wave = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig_diff, ax_diff = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for row, level in enumerate(LEVELS):
        if level not in comparisons:
            ax_wave[row].text(0.5, 0.5, NOT_MEASURED, ha="center", transform=ax_wave[row].transAxes)
            ax_diff[row].text(0.5, 0.5, NOT_MEASURED, ha="center", transform=ax_diff[row].transAxes)
            continue
        c = comparisons[level]
        shown = int(SHOWN_S * c["sample_rate"])
        t = 1e6 * np.arange(shown) / c["sample_rate"]
        ax_wave[row].plot(t, c["aligned"][:shown], **report.line_style(level, "C"))
        ax_wave[row].plot(t, c["measured"][:shown], **report.line_style(level, "B"))
        ax_wave[row].set_ylabel("V")
        ax_wave[row].legend(fontsize=7, loc="upper right")
        ax_wave[row].set_title(f"{LEVELS[level]}: capture (B) over the played loop (C)", fontsize=9)
        ax_diff[row].plot(t, 1e3 * (c["measured"][:shown] - c["aligned"][:shown]), color=report.COLORS[level])
        ax_diff[row].set_ylabel("capture - model, mV")
        ax_diff[row].set_title(f"{LEVELS[level]}: difference B - C, RMSE {fmt(metrics[level]['B']['rmse_mv'], 1)} mV",
                               fontsize=9)
    ax_wave[2].set_xlabel("time, us")
    ax_diff[2].set_xlabel("time, us")
    figures = [report.save_figure(fig_wave, folder, "m03_1_waveform", report.figure_header(
        "M03.1", "16-QAM Waveform: Capture over the Played Loop", report.methods_text(hardware is not None), level_line))]
    figures.append(report.save_figure(fig_diff, folder, "m03_2_waveform_difference", report.figure_header(
        "M03.2", "16-QAM Waveform: Difference Capture - Model", report.methods_text(hardware is not None), level_line)))
    screens = []
    for level in LEVELS:
        screens.append(f"qam_{level}_waveform.png")
    figures += report.copy_screenshots(dataset, screens, folder)

    # 5. Table: C and B in their own units, A the scope numbers
    rows = []
    for level in LEVELS:
        for method in ("C", "B"):
            v = metrics[level][method]
            if not v:
                rows.append([LEVELS[level], method] + [NOT_MEASURED] * 10)
                continue
            rows.append([LEVELS[level], method, v["unit"], fmt(v["vpp"], 4), fmt(v["vrms"], 4), fmt(v["vmax"], 4),
                         fmt(v["vmin"], 4), fmt(v["dc"], 5), fmt(v["papr_db"], 2),
                         fmt(v["clipping_pct"], 3) if level != "L1" or method == "B" else NOT_APPLICABLE,
                         fmt(v.get("rmse_mv"), 2), fmt(v.get("rmse_ac_mv"), 2)])
    scope_rows = []
    for level in LEVELS:
        c = metrics[level]["A"]
        scope_rows.append([LEVELS[level], fmt(c.get("VPP"), 4), fmt(c.get("VRMS"), 4), fmt(c.get("VMAX"), 4),
                           fmt(c.get("VMIN"), 4), fmt(c.get("VAVG"), 5)])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"generator amplitude": "1.0 Vpp into high-Z (loop peak 0.5 V)", "figure window": "3 us",
                   "model units": "L1, L2 in DAC full-scale units (FS); L3 in V on the 50 ohm load"},
        "methodology": [
            "Model statistics over the whole record without the RRC start-up and tail.",
            "PAPR = peak / RMS of the AC part, in dB. Clipping: share of samples the FPGA output stage saturates "
            "(model, 02 pipeline count) or of scope ADC codes at 0 or 255 (capture).",
            "Capture against the played loop: loop in volts from the generator amplitude (peak = Vpp / 2, no "
            "fitting), delay by circular cross-correlation with sub-sample refinement, record on the generator "
            "time base (M06 carrier and timing recovery). The difference is not normalized; the RMSE is given "
            "with and without the DC offset of the capture.",
        ],
        "methods": {"C": "done", "B": "done" if hardware is not None else NOT_MEASURED,
                    "A": "scope VPP, VRMS, VMAX, VMIN, VAVG and screenshots" if len(figures) > 1 else NOT_MEASURED},
        "tables": [{"title": "Amplitude statistics (C model, B capture)",
                    "columns": ["Level", "Method", "Unit", "Vpp", "Vrms", "Vmax", "Vmin", "DC", "PAPR, dB",
                                "Clipping, %", "RMSE vs loop, mV", "RMSE without DC, mV"], "rows": rows},
                   {"title": "Scope built-in measurements (A)",
                    "columns": ["Level", "VPP, V", "VRMS, V", "VMAX, V", "VMIN, V", "VAVG, V"], "rows": scope_rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "Model levels 1 and 2 are in full-scale units and level 3 in volts on 50 ohm; the lab replays every "
            "level at the same 1 Vpp, so absolute amplitudes are compared only between capture and played loop.",
            "The RMSE includes the generator output hold and filter, the scope front end and its ADC quantization.",
            f"Clipping in L2 and L3: the FPGA output stage saturates {saturated} of {model['fpga']['dac_codes'].size} "
            f"samples ({fmt(fpga_clipping, 5)} %) at DAC_BACKOFF_DB = {params.DAC_BACKOFF_DB:g} dB (QAM peaks after "
            "the RRC exceed full scale). The scaling is not changed here: removing it needs a back-off, which costs "
            "SNR against the DAC noise and quantization (M01.7 SINAD over amplitude); a design decision.",
        ],
    }
