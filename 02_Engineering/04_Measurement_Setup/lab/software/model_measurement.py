"""Measure a transmit model signal with the virtual instruments and save the result of a level."""

from pathlib import Path

import matplotlib.pyplot as plt

import params
import measurement_settings as settings
from measurement_pipeline import run_measurement_pipeline


# Virtual instruments on transmitter samples (reference symbols from the ideal reference)
def measure(samples, ideal, sampling_rate, full_scale, load_impedance=None):
    return run_measurement_pipeline(
        samples,
        ideal["normalized_symbols"],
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


# Print the numbers against the targets and save spectrum + constellation into results/
def report(measurement, title, results_dir):

    # 1. Numbers
    rf = measurement["rf"]
    lines = [
        title,
        f"EVM:                {measurement['evm_percent']:.2f} % (target {params.EVM_TARGET_PCT:.2f} %)",
        f"Channel power:      {rf['channel_power_dbfs']:.2f} dBFS",
        f"ACLR lower / upper: {rf['aclr_lower']:.1f} / {rf['aclr_upper']:.1f} dB (target {params.ACLR_TARGET_DB:g} dB)",
    ]
    if rf["channel_power_dbm"] is not None:
        lines.append(f"Channel power:      {rf['channel_power_dbm']:.2f} dBm")
    print("\n".join(lines))

    # 2. Spectrum and received constellation
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(title)
    ax[0].plot(measurement["frequencies"] / 1e6, measurement["psd_dbfs_hz"])
    ax[0].set_xlim(0, 25)
    ax[0].set_title("Spectrum")
    ax[0].set_xlabel("frequency (MHz)")
    ax[0].set_ylabel("dBFS/Hz")

    symbols = measurement["symbols"]
    ax[1].scatter(symbols.real, symbols.imag, s=2)
    ax[1].set_title(f"Received symbols, EVM {measurement['evm_percent']:.2f} %")
    ax[1].set_aspect("equal")

    # 3. Save
    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)
    (results_dir / "model_measurement.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig.savefig(results_dir / "model_measurement.png", dpi=150)
    plt.show()
