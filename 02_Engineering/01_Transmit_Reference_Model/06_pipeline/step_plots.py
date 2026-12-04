"""06 Step plots: one simple figure per model step."""

import matplotlib.pyplot as plt
import numpy as np


# 01 Ideal reference: bits, constellation, RRC pulse and the IF signal
def plot_ideal(ideal, sample_rate):
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    fig.suptitle("01 Ideal reference")

    ax[0, 0].step(range(32), ideal["bits"][:32], where="post")
    ax[0, 0].set_title("First 32 PRBS bits")

    symbols = ideal["normalized_symbols"]
    ax[0, 1].scatter(symbols.real, symbols.imag, s=10)
    ax[0, 1].set_title("16-QAM constellation (Es = 1)")
    ax[0, 1].set_aspect("equal")

    ax[1, 0].plot(ideal["rrc_coefficients"])
    ax[1, 0].set_title("RRC pulse")
    ax[1, 0].set_xlabel("tap")

    start = len(ideal["rrc_coefficients"])   # skip the filter start-up
    t = np.arange(200) / sample_rate * 1e6
    ax[1, 1].plot(t, ideal["if_samples"][start:start + 200])
    ax[1, 1].set_title("IF signal")
    ax[1, 1].set_xlabel("time (us)")


# 02 Bit-true FPGA: DAC codes and their difference to the ideal IF
def plot_fpga(ideal, fpga, sample_rate):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    fig.suptitle("02 Bit-true FPGA")

    start = len(ideal["rrc_coefficients"])
    t = np.arange(200) / sample_rate * 1e6
    ax[0].plot(t, fpga["dac_codes"][start:start + 200])
    ax[0].set_title("DAC codes")
    ax[0].set_xlabel("time (us)")

    error = fpga["if_samples"] - ideal["if_samples"]
    ax[1].plot(t, error[start:start + 200])
    ax[1].set_title("Fixed-point error (FPGA - ideal)")
    ax[1].set_xlabel("time (us)")


# 03 Physical DAC: signal at the DAC pins (ZOH steps visible)
def plot_dac(dac):
    electrical = dac["electrical"]
    scale, unit = (1e3, "mA") if electrical["unit"] == "A" else (1.0, "V")
    fs_a = dac["analog_sampling_rate"]
    t = np.arange(400) / fs_a * 1e6

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, electrical["signal"][10000:10400] * scale)
    ax.set_title("03 Physical DAC: output at the pins")
    ax.set_xlabel("time (us)")
    ax.set_ylabel(unit)


# 04 Analog output: voltage on the load after transformer, filter and cable
def plot_analog(dac, analog):
    fs_a = dac["analog_sampling_rate"]
    t = np.arange(400) / fs_a * 1e6

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, analog["output"][10000:10400] * 1e3)
    ax.set_title("04 Analog output: voltage on the load")
    ax.set_xlabel("time (us)")
    ax.set_ylabel("mV")


# 05 Measurement: spectrum and received constellation with EVM
def plot_measurement(measurement):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("05 Measurement")

    ax[0].plot(measurement["frequencies"] / 1e6, measurement["psd_dbfs_hz"])
    ax[0].set_xlim(0, 25)
    ax[0].set_title("Spectrum")
    ax[0].set_xlabel("frequency (MHz)")
    ax[0].set_ylabel("dBFS/Hz")

    symbols = measurement["symbols"]
    ax[1].scatter(symbols.real, symbols.imag, s=2)
    ax[1].set_title(f"Received symbols, EVM {measurement['evm_percent']:.2f} %")
    ax[1].set_aspect("equal")


# All step figures in signal-chain order
def plot_all_steps(ideal, fpga, dac, analog, measurement, sample_rate):
    plot_ideal(ideal, sample_rate)
    if "dac_codes" in fpga:    # only the bit-true FPGA model has DAC codes
        plot_fpga(ideal, fpga, sample_rate)
    plot_dac(dac)
    plot_analog(dac, analog)
    plot_measurement(measurement)
    plt.show()
