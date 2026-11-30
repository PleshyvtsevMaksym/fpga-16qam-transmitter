"""
Entry point: run the five model pipelines, print the reports, show the figures.

    01 ideal reference -> 02 bit-true FPGA -> 03 physical DAC
    -> 04 analog output -> 05 virtual measurement instruments

From the 02_DSP_Model folder:
    py main.py

With GENERATE_REPORT = True every run first writes the DSP Engineering Report
(07_graph_report/24_eng_build, mode from report_config.REPORT_MODE) into
results/DSP_Engineering_Report/runNNN_<date>/, then shows the figures.
"""

import matplotlib.pyplot as plt
import numpy as np

from importlib import import_module

import params
import visualization

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline
run_physical_dac_pipeline = _pipeline.run_physical_dac_pipeline
run_analog_output_pipeline = _pipeline.run_analog_output_pipeline
run_measurement_pipeline = _pipeline.run_measurement_pipeline
print_pipeline_report = _pipeline.print_pipeline_report
print_fixed_point_report = _pipeline.print_fixed_point_report

apply_zero_order_hold = import_module("03_physical_dac").apply_zero_order_hold



# Engineering report (PDF + CSV/JSON exports) on every run; mode in 07_graph_report/report_config.py
GENERATE_REPORT = True

# FPGA model that feeds the hardware: True = bit-true fixed-point FPGA,
# False = ideal floating-point reference
USE_FIXED_POINT_FPGA = True

# Figures in signal-chain order; set one to False to skip it
SHOW_SYMBOL_MAPPING = True        # 1  01 mapping
SHOW_PULSE_SHAPING = True         # 2  01 RRC
SHOW_FPGA_OUTPUT = True           # 3  02 bit-true vs ideal
SHOW_DAC_TRANSFER = True          # 4  03-01..03
SHOW_DAC_CLOCK = True             # 5  03-04..05
SHOW_DAC_OUTPUT = True            # 6  03-06..07
SHOW_ANALOG_OUTPUT = True         # 7  03-08, 04-01..02 (volts on the load)
SHOW_MEASUREMENT = True           # 8  05 instruments
SHOW_EVM_VS_NSD = True            # 9  05 sweep
SHOW_THEORY_AWGN = False          # theory illustration

# SNR values (dB) for the theory figure
NOISE_SNR_LIST = [30, 20, 10, 5]

# DAC noise density sweep (dBFS/Hz) for the EVM vs NSD figure
EVM_NSD_SWEEP = np.arange(-160, -75, 5)
EVM_LIMIT_PERCENT = params.EVM_TARGET_PCT   # MER 28.2 dB = 3.89 % (EN 300 429, SYS-012)


# Source: [DESIGN] model entry / helper (own)
def main():

    # Engineering report first (runs the model, the studies and the exports itself)
    if GENERATE_REPORT:
        import_module("07_graph_report.24_eng_build").build_engineering_report()

    # 01 Ideal reference and 02 bit-true FPGA (feeds the DAC)
    results = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline() if USE_FIXED_POINT_FPGA else results

    # 03 Physical DAC and 04 analog output
    dac, analog = run_hardware(fpga)
    full_scale = dac["full_scale"]

    # 05 Virtual instruments on the transmitter output (volts on the load)
    measurement = measure(analog["output"], results, dac["analog_sampling_rate"],
                          analog["full_scale"])
    evm = measurement["evm_percent"]
    sync = measurement["sync"]

    # Terminal report
    print_pipeline_report(results)
    if USE_FIXED_POINT_FPGA:
        print_fixed_point_report(fpga["fixed_point"])
        fpga_snr = 10 * np.log10(np.mean(results["if_samples"] ** 2)
                                 / np.mean((fpga["if_samples"] - results["if_samples"]) ** 2))
        print(f"{'Fixed-point vs ideal SNR':<28}: {fpga_snr:.1f} dB")
    print_electrical_report(dac["electrical"], analog)

    # Figures in signal-chain order
    visualization.apply_plot_style()
    ideal_if = results["if_samples"]
    half_band = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE / 2
    start = len(results["rrc_coefficients"])    # waveform fully built up

    if SHOW_SYMBOL_MAPPING:
        visualization.plot_constellation(results["normalized_symbols"])

    if SHOW_PULSE_SHAPING:
        visualization.plot_pulse_shaping(
            results["normalized_symbols"], results["pulse_shaped_symbols"],
            results["rrc_coefficients"], params.SAMPLE_RATE,
            params.SAMPLES_PER_SYMBOL, params.SYMBOL_RATE, params.RRC_ROLLOFF,
            first_symbol=20, num_symbols=8,    # seed 0x0001 starts with zeros
        )

    if SHOW_FPGA_OUTPUT:
        visualization.plot_fpga_output(
            ideal_if, fpga["if_samples"], params.SAMPLE_RATE, full_scale,
            params.SPECTRUM_RBW_HZ, start_sample=start, duration=2e-6,
        )

    if SHOW_DAC_TRANSFER:
        visualization.plot_dac_transfer(
            ideal_if, dac["quantized"], dac["static"], params.SAMPLE_RATE,
            full_scale, params.SPECTRUM_RBW_HZ, params.IF_FREQUENCY, half_band,
        )

    if SHOW_DAC_CLOCK:
        visualization.plot_dac_clock(
            dac["static"], dac["clocked"], params.SAMPLE_RATE, full_scale,
            params.SPECTRUM_RBW_HZ, params.IF_FREQUENCY, half_band,
        )

    if SHOW_DAC_OUTPUT:
        visualization.plot_dac_output_dynamics(
            ideal_if, dac["held"], dac["glitched"], dac["output"],
            params.SAMPLE_RATE, params.ANALOG_OVERSAMPLING, full_scale,
            params.SPECTRUM_RBW_HZ, params.IF_FREQUENCY,
            start_sample=start, num_dac_samples=12,
        )

    if SHOW_ANALOG_OUTPUT:
        visualization.plot_analog_output(
            dac["electrical"], analog, dac["analog_sampling_rate"],
            start_sample=start * params.ANALOG_OVERSAMPLING,
            num_samples=40 * params.ANALOG_OVERSAMPLING,
        )

    if SHOW_MEASUREMENT:
        visualization.plot_measurement(
            measurement["frequencies"], measurement["psd_dbfs_hz"],
            measurement["symbols"], results["normalized_symbols"], evm,
            params.IF_FREQUENCY, params.SYMBOL_RATE, params.RRC_ROLLOFF,
            hardware_label(),
        )

    if SHOW_EVM_VS_NSD:
        print(f"EVM sweep: {len(EVM_NSD_SWEEP) + 1} runs of the hardware chain "
              "(figures open when it is done) ...")
        evm_measured, evm_theory = evm_nsd_sweep(fpga, results)
        visualization.plot_evm_sweep(
            EVM_NSD_SWEEP, evm_measured, evm_theory,
            "DAC noise spectral density (dBFS/Hz)", EVM_LIMIT_PERCENT,
        )

    if SHOW_THEORY_AWGN:
        visualization.plot_noisy_constellation(
            results["normalized_symbols"], NOISE_SNR_LIST, params.NOISE_SEED,
        )

    fpga_label = "fixed-point FPGA" if USE_FIXED_POINT_FPGA else "ideal FPGA"
    print(f"EVM at the transmitter output: {evm:.2f} % ({fpga_label}, {hardware_label()})")
    print_rf_report(measurement["rf"])
    print_scope_report(measurement["scope"])
    # VSA gain/delay relative to the ideal signal on the same analog grid
    ideal_sync = measure(apply_zero_order_hold(ideal_if, params.ANALOG_OVERSAMPLING),
                         results, dac["analog_sampling_rate"], full_scale)["sync"]
    delay_ns = ((sync["delay_samples"] - ideal_sync["delay_samples"])
                / dac["analog_sampling_rate"] * 1e9)
    print(f"Analyzer vs ideal: delay {delay_ns:+.2f} ns, "
          f"gain {sync['gain'] / ideal_sync['gain']:.4f}, "
          f"phase {sync['phase_deg'] - ideal_sync['phase_deg']:+.3f} deg")

    plt.show()


DAC_SETTINGS = ("full_scale", "dac_bits", "dac_backoff_db", "dac_hd2_dbc", "dac_hd3_dbc",
                "dac_hd_test_level_dbfs", "dac_offset_error_pct_fsr", "dac_gain_error_pct_fsr",
                "clock_jitter_rms", "dac_jitter_rms", "clock_phase_noise_offsets_hz",
                "clock_phase_noise_dbc_hz", "analog_oversampling", "dac_full_scale_voltage",
                "dac_glitch_impulse_vs", "dac_glitch_duration_s", "dac_settling_time_s",
                "dac_settling_accuracy", "dac_nsd_dbfs_hz", "dac_output_type",
                "dac_output_full_scale_v", "dac_output_midscale_v", "dac_current_mode",
                "dac_full_scale_current_a", "dac_iv_transimpedance_ohm", "dac_iv_bias_v", "seed", "dac_supply")


# Source: [DESIGN] model entry / helper (own)
def hardware_settings(fpga):
    """All 03 and 04 pipeline arguments from params."""

    return dict(
        full_scale=fpga.get("full_scale"),
        dac_bits=params.DAC_BITS,
        dac_backoff_db=params.DAC_BACKOFF_DB,
        dac_hd2_dbc=params.DAC_HD2_DBC,
        dac_hd3_dbc=params.DAC_HD3_DBC,
        dac_hd_test_level_dbfs=params.DAC_HD_TEST_LEVEL_DBFS,
        dac_offset_error_pct_fsr=params.DAC_OFFSET_ERROR_PCT_FSR,
        dac_gain_error_pct_fsr=params.DAC_GAIN_ERROR_PCT_FSR,
        clock_jitter_rms=params.CLOCK_JITTER_RMS,
        dac_jitter_rms=params.DAC_JITTER_RMS,
        clock_phase_noise_offsets_hz=params.CLOCK_PHASE_NOISE_OFFSETS_HZ,
        clock_phase_noise_dbc_hz=params.CLOCK_PHASE_NOISE_DBC_HZ,
        analog_oversampling=params.ANALOG_OVERSAMPLING,
        dac_full_scale_voltage=params.DAC_FULL_SCALE_VOLTAGE,
        dac_glitch_impulse_vs=params.DAC_GLITCH_IMPULSE_VS,
        dac_glitch_duration_s=params.DAC_GLITCH_DURATION_S,
        dac_settling_time_s=params.DAC_SETTLING_TIME_S,
        dac_settling_accuracy=params.DAC_SETTLING_ACCURACY,
        dac_nsd_dbfs_hz=params.DAC_NSD_DBFS_HZ,
        dac_output_type=params.DAC_OUTPUT_TYPE,
        dac_output_full_scale_v=params.DAC_OUTPUT_FULL_SCALE_V,
        dac_output_midscale_v=params.DAC_OUTPUT_MIDSCALE_V,
        dac_current_mode=params.DAC_CURRENT_MODE,
        dac_full_scale_current_a=params.DAC_FULL_SCALE_CURRENT_A,
        dac_iv_transimpedance_ohm=params.DAC_IV_TRANSIMPEDANCE_OHM,
        dac_iv_bias_v=params.DAC_IV_BIAS_V,
        seed=params.NOISE_SEED,
        dac_supply=params.DAC_SUPPLY,
        filter_type=params.RECON_FILTER_TYPE,
        filter_order=params.RECON_FILTER_ORDER,
        filter_cutoff_hz=params.RECON_FILTER_CUTOFF_HZ,
        filter_ripple_db=params.RECON_FILTER_RIPPLE_DB,
        filter_stopband_db=params.RECON_FILTER_STOPBAND_DB,
        buffer_enabled=params.OUTPUT_BUFFER_ENABLED,
        voltage_gain=params.OUTPUT_VOLTAGE_GAIN,
        voltage_min_v=params.OUTPUT_VOLTAGE_MIN_V,
        voltage_max_v=params.OUTPUT_VOLTAGE_MAX_V,
        output_impedance_ohm=params.OUTPUT_IMPEDANCE_OHM,
        load_impedance_ohm=params.LOAD_IMPEDANCE_OHM,
        opamp_voltage_noise_v_rthz=params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ,
        opamp_current_noise_a_rthz=params.OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ,
        source_resistance_ohm=params.OUTPUT_SOURCE_RESISTANCE_OHM,
        temperature_k=params.ANALOG_TEMPERATURE_K,
        noise_seed=None if params.NOISE_SEED is None else params.NOISE_SEED + 100,
        amp_bandwidth_hz=params.OUTPUT_AMP_BANDWIDTH_HZ,
        amp_slew_rate_v_per_s=params.OUTPUT_AMP_SLEW_RATE_V_PER_S,
        amp_current_limit_a=params.OUTPUT_AMP_CURRENT_LIMIT_A,
        cable_length_m=params.CABLE_LENGTH_M,
        cable_impedance_ohm=params.CABLE_IMPEDANCE_OHM,
        cable_velocity_factor=params.CABLE_VELOCITY_FACTOR,
        cable_loss_db_100m_sqrt_mhz=params.CABLE_LOSS_DB_100M_SQRT_MHZ,
        cable_loss_db_100m_per_mhz=params.CABLE_LOSS_DB_100M_PER_MHZ,
        filter_lc=params.RECON_LC,
        transformer_turns_ratio=params.TRANSFORMER_TURNS_RATIO,
        transformer_insertion_loss_db=params.TRANSFORMER_INSERTION_LOSS_DB,
        transformer_low_corner_hz=params.TRANSFORMER_LOW_CORNER_HZ,
        transformer_high_corner_hz=params.TRANSFORMER_HIGH_CORNER_HZ,
    )


# Source: [DESIGN] model entry / helper (own)
def run_hardware(fpga, **overrides):
    """
    03 physical DAC + 04 analog output with params values; overrides change single values.

    Returns (dac dict, analog dict): analog["output"] is the load voltage at Fs_a and
    analog["full_scale"] its peak at digital full scale (reference for dBFS).
    """

    settings = hardware_settings(fpga)
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"Unknown hardware setting(s): {sorted(unknown)}")
    settings.update(overrides)

    dac_settings = {key: settings.pop(key) for key in DAC_SETTINGS}
    dac = run_physical_dac_pipeline(fpga["if_samples"], params.SAMPLE_RATE, **dac_settings)
    analog = run_analog_output_pipeline(dac["electrical"], dac["analog_sampling_rate"], **settings)
    return dac, analog


# Source: [DESIGN] model entry / helper (own)
def print_electrical_report(electrical, analog):
    """Terminal lines for 03-08 and 04: physical levels from the DAC pins to the load."""

    unit = electrical["unit"]
    scale, name = (1e3, "mA") if unit == "A" else (1.0, "V")
    print(f"{'DAC output (03-08)':<28}: {output_label()}, "
          f"{electrical['full_scale'] * scale:.4g} {name} peak at FS, DC {electrical['dc_level'] * scale:.4g} {name}")
    load = analog["load_impedance"]
    line = (f"{'Load voltage (04-02)':<28}: {analog['full_scale']:.4g} V peak at FS, "
            f"signal {np.sqrt(np.mean((analog['output'] - np.mean(analog['output'])) ** 2)) * 1e3:.2f} mV RMS")
    if load is not None:
        power_w = np.mean((analog["output"] - np.mean(analog["output"])) ** 2) / load
        line += f", {10 * np.log10(power_w / 1e-3):.2f} dBm into {load:g} ohm"
    print(line + f", clipped {analog['clipped_samples']}")
    print(f"{'Amplifier noise (04-03)':<28}: {analog['noise_density'] * 1e9:.2f} nV/sqrt(Hz) on the load, "
          f"{analog['noise_rms'] * 1e6:.1f} uV RMS over Fs_a/2")


# Source: [DESIGN] model entry / helper (own)
def print_rf_report(rf):
    """Terminal lines for 05-03: channel power, ACLR, harmonics, worst spur."""

    power = f"{rf['channel_power_dbfs']:.2f} dBFS"
    if rf["channel_power_dbm"] is not None:
        power += f" = {rf['channel_power_dbm']:.2f} dBm"
    print(f"{'Channel power (05-03)':<28}: {power}")
    print(f"{'ACLR lower / upper':<28}: {rf['aclr_lower']:.1f} / {rf['aclr_upper']:.1f} dB "
          f"(target {params.ACLR_TARGET_DB:g} dB)")
    harmonics = ", ".join(f"HD{k} {'-' if v is None else f'{v:.1f}'}" for k, v in rf["harmonics"].items())
    print(f"{'Harmonics':<28}: {harmonics} dBc")
    spur = rf["spurious"]
    print(f"{'Worst spurious / SFDR':<28}: {spur['worst_dbc']:.1f} dBc at "
          f"{spur['frequency'] / 1e6:.2f} MHz, SFDR {spur['sfdr_db']:.1f} dB")


# Source: [DESIGN] model entry / helper (own)
def print_scope_report(scope):
    """Terminal line for 05-04: what the oscilloscope shows."""

    if scope is None:
        return
    m = scope["metrics"]
    print(f"{'Oscilloscope (05-04)':<28}: Vpp {m['vpp'] * 1e3:.1f} mV, Vrms {m['vrms'] * 1e3:.2f} mV, "
          f"crest factor {m['crest_factor_db']:.1f} dB, LSB {scope['lsb'] * 1e3:.2f} mV, "
          f"overrange {scope['clipped_samples']}")


# Source: [DESIGN] model entry / helper (own)
def output_label():
    """03-08 configuration in one line, e.g. "current differential, 20 mA, I/V 25 ohm"."""

    if params.DAC_OUTPUT_TYPE == "voltage":
        return (f"voltage, {params.DAC_OUTPUT_FULL_SCALE_V:g} V FS, "
                f"mid-scale {params.DAC_OUTPUT_MIDSCALE_V:g} V")
    label = (f"current {params.DAC_CURRENT_MODE}, "
             f"{params.DAC_FULL_SCALE_CURRENT_A * 1e3:g} mA")
    if params.DAC_IV_TRANSIMPEDANCE_OHM is not None:
        label += f", I/V {params.DAC_IV_TRANSIMPEDANCE_OHM:g} ohm"
    return label


# Source: [DESIGN] model entry / helper (own)
def stage_label():
    """04-02 / 04-03 configuration in one line."""

    parts = ["buffer" if params.OUTPUT_BUFFER_ENABLED else "no buffer"]
    if params.OUTPUT_VOLTAGE_GAIN is not None:
        parts.append(f"gain {params.OUTPUT_VOLTAGE_GAIN:g}")
    parts.append(f"Zout {params.OUTPUT_IMPEDANCE_OHM:g} ohm")
    if params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ is not None:
        parts.append(f"e_n {params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ * 1e9:g} nV/rtHz")
    parts.append("high-Z load" if params.LOAD_IMPEDANCE_OHM is None
                 else f"load {params.LOAD_IMPEDANCE_OHM:g} ohm")
    return ", ".join(parts)


# Source: [DESIGN] model entry / helper (own)
def hardware_label():
    """Short description of the hardware parameters for titles and the report."""

    if params.CLOCK_PHASE_NOISE_DBC_HZ is not None:
        clock = "clock L(f) mask " + "/".join(str(v) for v in params.CLOCK_PHASE_NOISE_DBC_HZ) + " dBc/Hz"
    elif params.CLOCK_JITTER_RMS is not None:
        clock = f"clock jitter {params.CLOCK_JITTER_RMS * 1e12} ps"
    else:
        clock = "ideal clock"
    return (f"DAC {params.DAC_BITS} bit, back-off {params.DAC_BACKOFF_DB} dB, "
            f"HD2/HD3 {params.DAC_HD2_DBC}/{params.DAC_HD3_DBC} dBc, "
            f"offset/gain {params.DAC_OFFSET_ERROR_PCT_FSR}/{params.DAC_GAIN_ERROR_PCT_FSR} % FSR, "
            f"NSD {params.DAC_NSD_DBFS_HZ} dBFS/Hz, {clock}, "
            f"glitch {params.DAC_GLITCH_IMPULSE_VS * 1e12} pV*s, "
            f"settling {params.DAC_SETTLING_TIME_S * 1e9} ns, "
            f"filter {filter_label()}, output {output_label()}, {stage_label()}")


# Source: [DESIGN] model entry / helper (own)
def filter_label():
    """Reconstruction filter in one line, e.g. "butter 5th order, 15 MHz"."""

    if params.RECON_LC_VARIANT is not None:
        return f"board LC ladder ({params.RECON_LC_VARIANT})"
    if params.RECON_FILTER_TYPE is None:
        return "none"
    return (f"{params.RECON_FILTER_TYPE} {params.RECON_FILTER_ORDER}th order, "
            f"{params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz")


# Source: [DESIGN] model entry / helper (own)
def measure(tx_samples, results, sampling_rate, full_scale):
    """05 virtual instruments on transmitter output samples (reference from 01)."""

    return run_measurement_pipeline(
        tx_samples,
        results["normalized_symbols"],
        sampling_rate,
        params.IF_FREQUENCY,
        params.SYMBOL_RATE,
        params.VSA_RRC_ROLLOFF,
        params.VSA_RRC_SPAN,
        params.SPECTRUM_RBW_HZ,
        full_scale,
        params.RF_CHANNEL_BW_HZ,
        params.RF_CHANNEL_SPACING_HZ,
        params.RF_HARMONIC_ORDERS,
        params.RF_SPURIOUS_START_HZ,
        params.LOAD_IMPEDANCE_OHM,
        params.SCOPE_BANDWIDTH_HZ,
        params.SCOPE_SAMPLE_RATE,
        params.SCOPE_VERTICAL_RANGE_V,
        params.SCOPE_ADC_BITS,
        params.SCOPE_NOISE_RMS_V,
        params.SCOPE_RECORD_LENGTH,
        None if params.NOISE_SEED is None else params.NOISE_SEED + 200,
    )


# Source: [DESIGN] model entry / helper (own)
def evm_nsd_sweep(fpga, results):
    """Measured and theoretical EVM (percent) for every NSD in EVM_NSD_SWEEP."""

    # 1. EVM floor: all hardware effects except the DAC output noise
    floor_dac, floor_analog = run_hardware(fpga, dac_nsd_dbfs_hz=None)
    fs_a, full_scale = floor_dac["analog_sampling_rate"], floor_dac["full_scale"]
    load_full_scale = floor_analog["full_scale"]
    evm_0 = measure(floor_analog["output"], results, fs_a, load_full_scale)["evm_percent"] / 100

    # 2. Measured EVM through the full hardware pipeline
    evm_measured = []
    for nsd in EVM_NSD_SWEEP:
        _, analog = run_hardware(fpga, dac_nsd_dbfs_hz=nsd)
        evm_measured.append(measure(analog["output"], results, fs_a, load_full_scale)["evm_percent"])

    # 3. Theory: N0 = P_FS * 10^(NSD/10), Es/N0 = P_signal / (N0 * Rs)
    p_signal = np.mean(fpga["if_samples"] ** 2)
    n0 = full_scale ** 2 / 2 * 10 ** (EVM_NSD_SWEEP / 10)
    es_n0 = p_signal / (n0 * params.SYMBOL_RATE)
    evm_theory = 100 * np.sqrt(evm_0 ** 2 + 1 / es_n0)

    return np.array(evm_measured), evm_theory


if __name__ == "__main__":
    main()
