"""M08 Reconstruction filter design and trade-off analysis: the four 5th-order LC candidates of the DAC board compared on the requirements."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measurement_settings as settings
import params
import report
from report import NOT_APPLICABLE, NOT_MEASURED, fmt
from virtual_instruments import compute_mer

_pcb = import_module("03_pcb_chain")
lc_ladder_response = _pcb.lc_ladder_response
transformer_response = _pcb.transformer_response

GROUP = "M08"
TITLE = "Reconstruction Filter Design and Trade-off Analysis"
OBJECTIVE = "Choose the reconstruction filter of the DAC board from measurable requirements and trade-offs."
REQUIREMENTS = ["OUT-001", "OUT-002", "OUT-003", "DSP-009", "DSP-010", "SYS-012", "DSP-008"]
CANDIDATE_COLORS = ["tab:purple", "tab:red", "tab:brown", "tab:cyan"]
BAND = np.linspace(params.IF_FREQUENCY - 0.5e6, params.IF_FREQUENCY + 0.5e6, 201)   # fc +- fN (OUT-001, OUT-002)
IMAGES = [params.SAMPLE_RATE - params.IF_FREQUENCY, params.SAMPLE_RATE + params.IF_FREQUENCY]   # 45 and 55 MHz


# ZOH (sinc) and transformer responses at the given frequencies: the rest of the analog chain
def chain_without_filter(frequencies: np.ndarray) -> np.ndarray:
    zoh = np.sinc(frequencies / params.SAMPLE_RATE)
    transformer = transformer_response(frequencies, params.TRANSFORMER_TURNS_RATIO, params.TRANSFORMER_LOW_CORNER_HZ,
                                       params.TRANSFORMER_HIGH_CORNER_HZ)
    return zoh * transformer


# Response numbers of one set of part values (nominal or a Monte Carlo draw); parasitics of the nominal parts
def response_numbers(values: dict, nominal: dict) -> dict:
    # 1. Filter alone in the band and at the images; whole chain in the band
    lc = params.recon_lc_settings(nominal)
    lc["values"] = values
    in_band = lc_ladder_response(BAND, **lc)
    at_images = lc_ladder_response(np.array(IMAGES), **lc)
    at_carrier = abs(lc_ladder_response(np.array([params.IF_FREQUENCY]), **lc)[0])
    chain_db = 20 * np.log10(np.abs(in_band * chain_without_filter(BAND)))

    # 2. Group delay of filter + transformer in the band: -d(phase)/d(omega)
    phase = np.unwrap(np.angle(in_band * chain_without_filter(BAND)))
    delay_ns = -1e9 * np.gradient(phase, 2 * np.pi * BAND)

    return {
        "attenuation_at_fc_db": float(-20 * np.log10(at_carrier)),
        "filter_ripple_db": float(np.ptp(20 * np.log10(np.abs(in_band)))),
        "chain_ripple_db": float(np.ptp(chain_db)),
        "group_delay_ripple_ns": float(np.ptp(delay_ns)),
        "rejection_45_db": float(20 * np.log10(at_carrier / abs(at_images[0]))),
        "rejection_55_db": float(20 * np.log10(at_carrier / abs(at_images[1]))),
    }


# Level 3 of the model with one filter (None = no filter): output, PSD, EVM, MER, ACLR, images, power
def model_with_filter(lc_settings: dict | None) -> dict:
    model = analysis.model_levels()
    pcb = analysis.transmit_model.run_pcb_chain(model["fpga"], filter_lc=lc_settings)
    measurement = analysis.measure(pcb["output"], model["ideal"]["normalized_symbols"],
                                   pcb["analog_sampling_rate"], pcb["full_scale"], params.LOAD_IMPEDANCE_OHM)
    rf = measurement["rf"]
    images = []
    for image in IMAGES:
        half = settings.RF_CHANNEL_BW_HZ / 2
        power = analysis.band_power_db(measurement["frequencies"], measurement["psd_dbfs_hz"], image - half, image + half)
        images.append(float(power - rf["channel_power_dbfs"]))
    return {"measurement": measurement, "evm_pct": float(measurement["evm_percent"]),
            "mer_db": compute_mer(measurement["symbols"], measurement["reference"]),
            "aclr_min_db": float(min(rf["aclr_lower"], rf["aclr_upper"])),
            "output_power_dbm": rf["channel_power_dbm"], "image_45_dbc": images[0], "image_55_dbc": images[1],
            "image_dbc": max(images)}


# Monte Carlo of one candidate: every C and L drawn uniformly within +- tolerance
def monte_carlo(values: dict, unfiltered_images: list, rng: np.random.Generator) -> dict:
    image_levels = []
    ripples = []
    for _ in range(settings.MONTE_CARLO_RUNS):
        # 1. One draw of the part values (missing parts stay missing)
        drawn = {}
        for name, value in values.items():
            drawn[name] = None if value is None else value * (1 + params.RECON_LC_TOLERANCE * rng.uniform(-1, 1))

        # 2. Image level after the filter = level before + filter rejection of this draw
        numbers = response_numbers(drawn, values)
        image_45 = unfiltered_images[0] - numbers["rejection_45_db"]
        image_55 = unfiltered_images[1] - numbers["rejection_55_db"]
        image_levels.append(max(image_45, image_55))
        ripples.append(numbers["chain_ripple_db"])

    image_levels = np.array(image_levels)
    ripples = np.array(ripples)
    passing = (image_levels <= -43) & (ripples <= 0.4)
    return {"image_dbc": image_levels, "chain_ripple_db": ripples, "worst_image_dbc": float(np.max(image_levels)),
            "worst_chain_ripple_db": float(np.max(ripples)), "yield_pct": float(100 * np.mean(passing))}


# One part at a time +tolerance: change of the image rejection at 45 MHz and of the chain ripple
def sensitivity(values: dict) -> list:
    nominal = response_numbers(values, values)
    rows = []
    for name, value in values.items():
        if value is None:
            continue
        changed = dict(values)
        changed[name] = value * (1 + params.RECON_LC_TOLERANCE)
        numbers = response_numbers(changed, values)
        rows.append({"part": name, "rejection_45_change_db": numbers["rejection_45_db"] - nominal["rejection_45_db"],
                     "chain_ripple_change_db": numbers["chain_ripple_db"] - nominal["chain_ripple_db"]})
    return rows


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    rng = np.random.default_rng(settings.MONTE_CARLO_SEED)

    # 1. Without a filter: the images the filter has to remove
    unfiltered = model_with_filter(None)
    unfiltered_images = [unfiltered["image_45_dbc"], unfiltered["image_55_dbc"]]

    # 2. Every candidate: response, model level 3 with it, Monte Carlo, sensitivity
    candidates = {}
    for name, values in params.RECON_LC_VARIANTS.items():
        print(f"  {name}")
        candidate = response_numbers(values, values)
        simulated = model_with_filter(params.recon_lc_settings(values))
        candidate.update(simulated)
        candidate["monte_carlo"] = monte_carlo(values, unfiltered_images, rng)
        candidate["sensitivity"] = sensitivity(values)
        candidates[name] = candidate

    # 3. Requirement metrics of the variant that params puts into the chain, plus the ZOH droop alone (DSP-010)
    chosen = dict(candidates[params.RECON_LC_VARIANT])
    chosen["sinc_ripple_db"] = float(np.ptp(20 * np.log10(np.sinc(BAND / params.SAMPLE_RATE))))
    a = {}
    for key, value in chosen.items():
        if key not in ("measurement", "monte_carlo", "sensitivity"):
            a[key] = value
    metrics = {"L3": {"C": a, "B": {}}}

    # 4. Figures, one graph each: filter response, passband of the chain, group delay
    wide = np.linspace(0.1e6, 100e6, 4000)
    fig_filter, ax_filter = plt.subplots(figsize=(10, 4.5))
    fig_band, ax_band = plt.subplots(figsize=(10, 4.5))
    fig_delay, ax_delay = plt.subplots(figsize=(10, 4.5))
    ax = [ax_filter, ax_band, ax_delay]
    for index, name in enumerate(params.RECON_LC_VARIANTS):
        lc = params.recon_lc_settings(params.RECON_LC_VARIANTS[name])
        color = CANDIDATE_COLORS[index]
        ax[0].plot(wide / 1e6, 20 * np.log10(np.abs(lc_ladder_response(wide, **lc))), color=color, label=name)
        in_band = lc_ladder_response(BAND, **lc) * chain_without_filter(BAND)
        ax[1].plot(BAND / 1e6, 20 * np.log10(np.abs(in_band)), color=color, label=name)
        phase = np.unwrap(np.angle(in_band))
        ax[2].plot(BAND / 1e6, -1e9 * np.gradient(phase, 2 * np.pi * BAND), color=color, label=name)
    for image in IMAGES:
        ax[0].axvline(image / 1e6, color="gray", linestyle="--", linewidth=0.7)
    ax[0].set_ylim(-100, 5)
    ax[0].set_title("Filter response (45 / 55 MHz images dashed)")
    ax[1].set_title("Chain response in fc +- fN (ZOH, transformer, filter)")
    ax[2].set_title("Group delay in fc +- fN (transformer + filter)")
    ax[0].set_ylabel("dB")
    ax[1].set_ylabel("dB")
    ax[2].set_ylabel("ns")
    for axis in ax:
        axis.set_xlabel("frequency, MHz")
        axis.legend(fontsize=7)
    level_line = "L3 output chain, four LC candidates"
    figures = [report.save_figure(fig_filter, folder, "m08_1_filter_response", report.figure_header(
        "M08.1", "Filter Candidates: Frequency Response", report.METHOD_SHORT["C"], level_line))]
    figures.append(report.save_figure(fig_band, folder, "m08_2_chain_passband", report.figure_header(
        "M08.2", "Chain Response in the Channel", report.METHOD_SHORT["C"], level_line)))
    figures.append(report.save_figure(fig_delay, folder, "m08_3_group_delay", report.figure_header(
        "M08.3", "Group Delay in the Channel", report.METHOD_SHORT["C"], level_line)))

    # 5. Figure: output spectrum before and after the filter (one panel per candidate)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    before = unfiltered["measurement"]
    for index, name in enumerate(candidates):
        axis = ax[index // 2, index % 2]
        after = candidates[name]["measurement"]
        axis.plot(before["frequencies"] / 1e6, before["psd_dbfs_hz"], color="gray", linewidth=0.6, label="no filter")
        axis.plot(after["frequencies"] / 1e6, after["psd_dbfs_hz"], color=CANDIDATE_COLORS[index], linewidth=0.6,
                  label=name)
        axis.set_xlim(0, settings.SPECTRUM_PLOT_MAX_HZ / 1e6)
        axis.set_ylim(-200, -40)
        axis.set_title(f"{name}: image {fmt(candidates[name]['image_dbc'], 1)} dBc")
        axis.set_xlabel("frequency, MHz")
        axis.set_ylabel("PSD, dBFS/Hz")
        axis.legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m08_4_spectrum_before_after", report.figure_header(
        "M08.4", "Spectrum Before and After the Filter", report.METHOD_SHORT["C"], level_line)))

    # 6. Figures, one graph each: Monte Carlo of the worst image level and the chain ripple
    fig_image, ax_image = plt.subplots(figsize=(9, 4.5))
    fig_ripple, ax_ripple = plt.subplots(figsize=(9, 4.5))
    ax = [ax_image, ax_ripple]
    for index, name in enumerate(candidates):
        mc = candidates[name]["monte_carlo"]
        ax[0].hist(mc["image_dbc"], bins=40, histtype="step", color=CANDIDATE_COLORS[index], label=name)
        ax[1].hist(mc["chain_ripple_db"], bins=40, histtype="step", color=CANDIDATE_COLORS[index], label=name)
    ax[0].axvline(-43, color="red", linewidth=0.8)
    ax[1].axvline(0.4, color="red", linewidth=0.8)
    ax[0].set_xlabel("worst image (45 / 55 MHz), dBc")
    ax[1].set_xlabel("in-band ripple of the chain, dB")
    ax[0].set_title(f"Monte Carlo, {settings.MONTE_CARLO_RUNS} runs, +-{100 * params.RECON_LC_TOLERANCE:g} % parts")
    ax[1].set_title(f"Monte Carlo, {settings.MONTE_CARLO_RUNS} runs, +-{100 * params.RECON_LC_TOLERANCE:g} % parts")
    for axis in ax:
        axis.set_ylabel("runs")
        axis.legend(fontsize=7)
    figures.append(report.save_figure(fig_image, folder, "m08_5_monte_carlo_image", report.figure_header(
        "M08.5", "Monte Carlo: Worst Image Level", report.METHOD_SHORT["C"], level_line)))
    figures.append(report.save_figure(fig_ripple, folder, "m08_6_monte_carlo_ripple", report.figure_header(
        "M08.6", "Monte Carlo: In-Band Ripple of the Chain", report.METHOD_SHORT["C"], level_line)))

    # 7. Tables: comparison, Monte Carlo and the most sensitive part
    rows = []
    mc_rows = []
    for name, c in candidates.items():
        meets = c["chain_ripple_db"] <= 0.4 and c["group_delay_ripple_ns"] <= 100 and c["image_dbc"] <= -43 \
            and c["mer_db"] >= params.HW_MER_TARGET_DB and c["aclr_min_db"] >= params.ACLR_TARGET_DB
        rows.append([name, fmt(c["attenuation_at_fc_db"], 2), fmt(c["chain_ripple_db"], 3),
                     fmt(c["group_delay_ripple_ns"], 1), fmt(c["rejection_45_db"], 1) + " / " + fmt(c["rejection_55_db"], 1),
                     fmt(c["image_dbc"], 1), fmt(c["output_power_dbm"], 2), fmt(c["evm_pct"], 3), fmt(c["mer_db"], 1),
                     fmt(c["aclr_min_db"], 1), "yes" if meets else "no"])
        worst_part = c["sensitivity"][0]
        for part in c["sensitivity"]:
            if abs(part["rejection_45_change_db"]) > abs(worst_part["rejection_45_change_db"]):
                worst_part = part
        mc = c["monte_carlo"]
        mc_rows.append([name, fmt(mc["worst_image_dbc"], 1), fmt(mc["worst_chain_ripple_db"], 3),
                        fmt(mc["yield_pct"], 1), f"{worst_part['part']} ({fmt(worst_part['rejection_45_change_db'], 2)} dB)"])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"candidates": ", ".join(params.RECON_LC_VARIANTS), "variant in params": params.RECON_LC_VARIANT,
                   "source / load": f"{params.RECON_LC_SOURCE_OHM:.2f} / {params.RECON_LC_LOAD_OHM:g} ohm",
                   "parasitics": "Coilcraft 1008CS DCR and SRF, 0.5 nH capacitor ESL",
                   "tolerance": f"+-{100 * params.RECON_LC_TOLERANCE:g} % uniform, {settings.MONTE_CARLO_RUNS} runs",
                   "in-band": "fc +- fN = 4.5 ... 5.5 MHz", "images": "45 and 55 MHz"},
        "methodology": [
            "Responses from the model LC ladder (04-02 lc_ladder_response) with the part values and parasitics of "
            "params; chain = ZOH sinc x transformer x filter.",
            "Each candidate is put into level 3 of the model (run_pcb_chain with filter_lc) and measured with the "
            "same virtual instruments: EVM, MER, ACLR, output power on 50 ohm, image levels at 45 / 55 MHz.",
            "Monte Carlo: every C and L drawn uniformly within the tolerance; image level after the filter = "
            "image level without a filter + filter rejection of the draw; chain ripple in fc +- fN.",
            "Sensitivity: one part at a time +5 %, change of the 45 MHz rejection.",
            "The requirement rows below use the variant that params puts into the chain.",
        ],
        "methods": {"C": "done", "B": NOT_APPLICABLE + " (the 64 MSa/s replay cannot carry the 45 / 55 MHz images)",
                    "A": NOT_MEASURED + " (after the DAC board is built)"},
        "tables": [{"title": "Candidate comparison (nominal parts)",
                    "columns": ["Candidate", "Loss at fc, dB", "Chain ripple, dB", "GD ripple, ns",
                                "Rejection 45 / 55, dB", "Worst image, dBc", "Output, dBm", "EVM, %", "MER, dB",
                                "ACLR min, dB", "Meets all"], "rows": rows},
                   {"title": "Component tolerance",
                    "columns": ["Candidate", "Worst image, dBc", "Worst chain ripple, dB", "Yield, %",
                                "Most sensitive part (45 MHz rejection, +5 %)"], "rows": mc_rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "Model only: the board does not exist yet. Inductor AC loss (Q) is not modelled, the capacitor ESL "
            "is an assumption (no Murata datasheet in the project).",
            "The Monte Carlo moves the filter only; the image level without a filter is taken from the nominal run.",
        ],
    }
