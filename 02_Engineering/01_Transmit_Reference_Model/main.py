"""Run the transmit model (py main.py): pipelines 01-05, a short terminal report, one figure per step."""

import numpy as np

from importlib import import_module

import params

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline
run_physical_dac_pipeline = _pipeline.run_physical_dac_pipeline
run_analog_output_pipeline = _pipeline.run_analog_output_pipeline
run_measurement_pipeline = _pipeline.run_measurement_pipeline
step_plots = import_module("06_pipeline.step_plots")


# FPGA model that feeds the hardware: True = bit-true fixed-point FPGA,
# False = ideal floating-point reference
USE_FIXED_POINT_FPGA = True


def main():

    # 01 Ideal reference and 02 bit-true FPGA (feeds the DAC)
    results = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline() if USE_FIXED_POINT_FPGA else results

    # 03 Physical DAC and 04 analog output
    dac, analog = run_hardware(fpga)

    # 05 Virtual instruments on the transmitter output (volts on the load)
    measurement = measure(analog["output"], results, dac["analog_sampling_rate"],
                          analog["full_scale"])

    # Terminal report
    rf = measurement["rf"]
    print(f"EVM at the output:  {measurement['evm_percent']:.2f} % (target {params.EVM_TARGET_PCT:.2f} %)")
    print(f"Channel power:      {rf['channel_power_dbfs']:.2f} dBFS")
    print(f"ACLR lower / upper: {rf['aclr_lower']:.1f} / {rf['aclr_upper']:.1f} dB (target {params.ACLR_TARGET_DB:g} dB)")

    # One figure per step
    step_plots.plot_all_steps(results, fpga, dac, analog, measurement, params.SAMPLE_RATE)


DAC_SETTINGS = ("full_scale", "dac_bits", "dac_backoff_db", "dac_hd2_dbc", "dac_hd3_dbc",
                "dac_hd_test_level_dbfs", "dac_offset_error_pct_fsr", "dac_gain_error_pct_fsr",
                "clock_jitter_rms", "dac_jitter_rms", "clock_phase_noise_offsets_hz",
                "clock_phase_noise_dbc_hz", "analog_oversampling", "dac_full_scale_voltage",
                "dac_glitch_impulse_vs", "dac_glitch_duration_s", "dac_settling_time_s",
                "dac_settling_accuracy", "dac_nsd_dbfs_hz", "dac_output_type",
                "dac_output_full_scale_v", "dac_output_midscale_v", "dac_current_mode",
                "dac_full_scale_current_a", "dac_iv_transimpedance_ohm", "dac_iv_bias_v", "seed", "dac_supply")


# All 03 and 04 pipeline arguments from params
def hardware_settings(fpga):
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


# 03 physical DAC + 04 analog output with params values; overrides change single values
def run_hardware(fpga, **overrides):
    settings = hardware_settings(fpga)
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"Unknown hardware setting(s): {sorted(unknown)}")
    settings.update(overrides)

    dac_settings = {}
    for key in DAC_SETTINGS:
        dac_settings[key] = settings.pop(key)
    dac = run_physical_dac_pipeline(fpga["if_samples"], params.SAMPLE_RATE, **dac_settings)
    analog = run_analog_output_pipeline(dac["electrical"], dac["analog_sampling_rate"], **settings)
    return dac, analog


# 05 virtual instruments on transmitter output samples (reference from 01)
def measure(tx_samples, results, sampling_rate, full_scale):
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


if __name__ == "__main__":
    main()
