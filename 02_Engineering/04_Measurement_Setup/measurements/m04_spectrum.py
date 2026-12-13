"""M04 Spectrum and RF analysis: PSD, channel power, ACLR, occupied bandwidth, harmonics, spurs and DAC images."""

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measurement_settings as settings
import params
import report
from report import LEVELS, NOT_MEASURED, fmt
from virtual_instruments import band_power_db, compute_psd, occupied_bandwidth

GROUP = "M04"
TITLE = "Spectrum and RF Analysis"
OBJECTIVE = "Check the frequency-domain properties of every level against the spectrum requirements."
REQUIREMENTS = ["SYS-009", "SYS-013", "DSP-005", "DSP-006", "DSP-007", "DSP-008", "DSP-009", "FPGA-004", "MEAS-006"]


# Power in one channel bandwidth around a frequency, relative to the channel power (dBc); None above Nyquist
def band_dbc(frequencies, psd, center, channel_power) -> float | None:
    half = settings.RF_CHANNEL_BW_HZ / 2
    if center + half > frequencies[-1]:
        return None
    return float(band_power_db(frequencies, psd, center - half, center + half) - channel_power)


# RF numbers of one measurement; image_rate = sample rate of the DAC that makes images (None = no images)
def rf_numbers(measurement: dict, image_rate: float | None, full_scale: float, unit: str) -> dict:
    # 1. Values of the measurement pipeline
    rf = measurement["rf"]
    frequencies = measurement["frequencies"]
    psd = measurement["psd_dbfs_hz"]
    obw = occupied_bandwidth(frequencies, psd, params.IF_FREQUENCY, settings.OBW_SEARCH_HZ, settings.OBW_FRACTION)

    # 2. Worst of harmonics and spurs
    worst = rf["spurious"]["worst_dbc"]
    for value in rf["harmonics"].values():
        if value is not None:
            worst = max(worst, value)

    # 3. DAC images at Fs - fc and Fs + fc
    images = {}
    if image_rate is not None:
        images["low"] = band_dbc(frequencies, psd, image_rate - params.IF_FREQUENCY, rf["channel_power_dbfs"])
        images["high"] = band_dbc(frequencies, psd, image_rate + params.IF_FREQUENCY, rf["channel_power_dbfs"])

    # 4. Channel power in dBV only when the samples are volts
    dbv = None
    if unit == "V":
        dbv = rf["channel_power_dbfs"] + 20 * np.log10(full_scale / np.sqrt(2))

    return {
        "channel_power_dbfs": rf["channel_power_dbfs"], "channel_power_dbm": rf["channel_power_dbm"],
        "channel_power_dbv": dbv, "aclr_lower_db": rf["aclr_lower"], "aclr_upper_db": rf["aclr_upper"],
        "aclr_min_db": min(rf["aclr_lower"], rf["aclr_upper"]), "obw_hz": obw["bandwidth_hz"],
        "carrier_hz": obw["centroid_hz"], "hd2_dbc": rf["harmonics"].get(2), "hd3_dbc": rf["harmonics"].get(3),
        "spur_dbc": rf["spurious"]["worst_dbc"], "spur_hz": rf["spurious"]["frequency"],
        "worst_spur_dbc": worst, "image_low_dbc": images.get("low"), "image_high_dbc": images.get("high"),
    }


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    model = analysis.model_levels()
    hardware = analysis.hardware_levels(dataset)
    image_rates = {"L1": None, "L2": None, "L3": params.SAMPLE_RATE}

    # 1. Method C and B with the same analyzer settings
    metrics = {}
    wideband = {}
    for level in LEVELS:
        a_level = model["levels"][level]
        metrics[level] = {"C": rf_numbers(a_level["measurement"], image_rates[level], a_level["full_scale"],
                                          a_level["unit"]), "B": {}}
        if hardware is not None:
            h = hardware[level]
            metrics[level]["B"] = rf_numbers(h["measurement"], None, h["measurement"]["full_scale_v"], "V")

            # Wideband view of the capture at the scope sample rate (generator images at Fs_loop +- fc)
            capture = h["capture"]
            frequencies, psd = compute_psd(capture["voltage"], capture["sample_rate"], settings.SPECTRUM_RBW_HZ,
                                           h["measurement"]["full_scale_v"])
            wideband[level] = (frequencies, psd)
            loop_rate = h["loop"]["sample_rate"]
            channel = metrics[level]["B"]["channel_power_dbfs"]
            metrics[level]["B"]["generator_image_low_dbc"] = band_dbc(frequencies, psd,
                                                                     loop_rate - params.IF_FREQUENCY, channel)
            metrics[level]["B"]["generator_image_high_dbc"] = band_dbc(frequencies, psd,
                                                                      loop_rate + params.IF_FREQUENCY, channel)

    # 2. Figures, one graph each: wideband spectrum and the channel in detail
    fig_wide, ax_wide = plt.subplots(figsize=(10, 4.5))
    fig_zoom, ax_zoom = plt.subplots(figsize=(10, 4.5))
    ax = [ax_wide, ax_zoom]
    for level in LEVELS:
        a = model["levels"][level]["measurement"]
        for axis in ax:
            axis.plot(a["frequencies"] / 1e6, a["psd_dbfs_hz"], linewidth=0.7, **report.line_style(level, "C"))
        if level in wideband:
            frequencies, psd = wideband[level]
            ax[0].plot(frequencies / 1e6, psd, linewidth=0.7, **report.line_style(level, "B"))
            b = hardware[level]["measurement"]
            ax[1].plot(b["frequencies"] / 1e6, b["psd_dbfs_hz"], linewidth=0.7, **report.line_style(level, "B"))
    ax[0].set_xlim(0, settings.SPECTRUM_PLOT_MAX_HZ / 1e6)
    ax[0].set_ylim(-200, -40)
    ax[0].set_title(f"Wideband PSD (RBW {settings.SPECTRUM_RBW_HZ / 1e3:g} kHz, Hann, dBFS/Hz)")
    zoom = settings.SPECTRUM_ZOOM_HZ / 1e6
    ax[1].set_xlim(params.IF_FREQUENCY / 1e6 - zoom, params.IF_FREQUENCY / 1e6 + zoom)
    ax[1].set_ylim(-160, -40)
    ax[1].set_title("Channel and adjacent channels")
    half = settings.RF_CHANNEL_BW_HZ / 2e6
    spacing = settings.RF_CHANNEL_SPACING_HZ / 1e6
    for center in (params.IF_FREQUENCY / 1e6 - spacing, params.IF_FREQUENCY / 1e6, params.IF_FREQUENCY / 1e6 + spacing):
        ax[1].axvspan(center - half, center + half, color="gray", alpha=0.08)
    for axis in ax:
        axis.set_xlabel("frequency, MHz")
        axis.set_ylabel("PSD, dBFS/Hz")
        axis.legend(fontsize=7, ncol=2)
    level_line = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter"
    figures = [report.save_figure(fig_wide, folder, "m04_1_wideband_spectrum", report.figure_header(
        "M04.1", "16-QAM Wideband Spectrum", report.methods_text(hardware is not None), level_line))]
    figures.append(report.save_figure(fig_zoom, folder, "m04_2_channel_spectrum", report.figure_header(
        "M04.2", "16-QAM Channel and Adjacent Channels", report.methods_text(hardware is not None), level_line)))

    # 3. Method A: built-in FFT screenshots of the scope
    screens = []
    for level in LEVELS:
        screens.append(f"qam_{level}_fft.png")
    figures += report.copy_screenshots(dataset, screens, folder)

    # 4. Table
    rows = []
    for level in LEVELS:
        for method in ("C", "B"):
            v = metrics[level][method]
            if not v:
                rows.append([LEVELS[level], method] + [NOT_MEASURED] * 9)
                continue
            rows.append([LEVELS[level], method, fmt(v["channel_power_dbfs"]), fmt(v["channel_power_dbm"]),
                         fmt(v["aclr_lower_db"], 1) + " / " + fmt(v["aclr_upper_db"], 1), fmt(v["obw_hz"] / 1e3, 1),
                         fmt(v["carrier_hz"] / 1e6, 4), fmt(v["hd2_dbc"], 1) + " / " + fmt(v["hd3_dbc"], 1),
                         f"{fmt(v['spur_dbc'], 1)} @ {fmt(v['spur_hz'] / 1e6, 2)} MHz",
                         fmt(v["image_low_dbc"], 1) + " / " + fmt(v["image_high_dbc"], 1),
                         fmt(v.get("generator_image_low_dbc"), 1) + " / " + fmt(v.get("generator_image_high_dbc"), 1)])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"RBW": f"{settings.SPECTRUM_RBW_HZ / 1e3:g} kHz (Welch, Hann, 50 % overlap)",
                   "channel bandwidth": f"{settings.RF_CHANNEL_BW_HZ / 1e6:g} MHz",
                   "channel spacing": f"{settings.RF_CHANNEL_SPACING_HZ / 1e6:g} MHz",
                   "normalization": "dBFS/Hz relative to a full-scale sine of the level",
                   "occupied bandwidth": f"{100 * settings.OBW_FRACTION:g} % power"},
        "methodology": [
            "The same PSD estimator (Welch, Hann, RBW 10 kHz) is used for the model samples and the captures.",
            "Channel power is integrated over 1.15 MHz (DSP-005); ACLR in the neighbour channels 1.15 MHz away.",
            "Spurs: strongest 1.15 MHz window outside the carrier +- 3 BW; harmonics at 2 fc and 3 fc.",
            "DAC images of level 3 are the band powers at Fs - fc = 45 MHz and Fs + fc = 55 MHz.",
            "Captures: RF numbers from the record resampled to 64 MSa/s (spur search up to 32 MHz); the "
            "wideband view and the generator images (64 MHz +- fc) from the raw capture at its own sample rate (images above its Nyquist frequency are Not Measured).",
            "Absolute power in dBm only on a known 50 ohm load (model level 3); the lab uses the 1 Mohm scope input.",
        ],
        "methods": {"C": "done", "B": "done" if hardware is not None else NOT_MEASURED,
                    "A": "scope FFT screenshots" if len(figures) > 1 else NOT_MEASURED},
        "tables": [{"title": "RF metrics",
                    "columns": ["Level", "Method", "Channel, dBFS", "Channel, dBm", "ACLR L / U, dB", "OBW, kHz",
                                "Carrier, MHz", "HD2 / HD3, dBc", "Worst spur", "DAC image 45 / 55, dBc",
                                "Generator image, dBc"], "rows": rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "Lab captures are taken on the 1 Mohm scope input without a 50 ohm termination: no dBm from the lab.",
            "The generator replays the loop at 64 MSa/s, so its images lie at 59 / 69 MHz, not at 45 / 55 MHz; "
            "level 3 images of the real DAC are only in the model (C).",
            "The scope has an 8-bit ADC and a 70 MHz bandwidth: its noise floor limits ACLR and spur readings.",
        ],
    }
