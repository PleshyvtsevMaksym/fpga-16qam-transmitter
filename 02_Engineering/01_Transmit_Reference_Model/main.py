"""Run the transmit model (py main.py): pipelines 01-04 and one figure per step."""

from importlib import import_module

import numpy as np

import params

_pipeline = import_module("05_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline
run_physical_dac_pipeline = _pipeline.run_physical_dac_pipeline
run_analog_output_pipeline = _pipeline.run_analog_output_pipeline
step_plots = import_module("05_pipeline.step_plots")


# FPGA model that feeds the hardware: True = bit-true fixed-point FPGA,
# False = ideal floating-point reference
USE_FIXED_POINT_FPGA = True


# 01 ideal reference, 02 bit-true FPGA, 03 physical DAC, 04 analog output
def run_transmitter():
    ideal = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline() if USE_FIXED_POINT_FPGA else ideal
    dac, analog = run_hardware(fpga)
    return ideal, fpga, dac, analog


def main():
    ideal, fpga, dac, analog = run_transmitter()
    step_plots.plot_all_steps(ideal, fpga, dac, analog, params.SAMPLE_RATE)


DAC_SETTINGS = ("full_scale", "dac_bits", "dac_hd2_dbc", "dac_hd3_dbc",
                "dac_hd_test_level_dbfs", "clock_jitter_rms", "analog_oversampling", "dac_nsd_dbfs_hz",
                "dac_full_scale_current_a", "dac_iv_transimpedance_ohm", "seed")


# All 03 and 04 pipeline arguments from params
def hardware_settings(fpga):
    return dict(
        full_scale=fpga["full_scale"] if "full_scale" in fpga else float(np.max(np.abs(fpga["if_samples"]))),
        dac_bits=params.DAC_BITS,
        dac_hd2_dbc=params.DAC_HD2_DBC,
        dac_hd3_dbc=params.DAC_HD3_DBC,
        dac_hd_test_level_dbfs=params.DAC_HD_TEST_LEVEL_DBFS,
        clock_jitter_rms=params.CLOCK_JITTER_RMS,
        analog_oversampling=params.ANALOG_OVERSAMPLING,
        dac_nsd_dbfs_hz=params.DAC_NSD_DBFS_HZ,
        dac_full_scale_current_a=params.DAC_FULL_SCALE_CURRENT_A,
        dac_iv_transimpedance_ohm=params.DAC_IV_TRANSIMPEDANCE_OHM,
        seed=params.NOISE_SEED,
        transformer_turns_ratio=params.TRANSFORMER_TURNS_RATIO,
        transformer_low_corner_hz=params.TRANSFORMER_LOW_CORNER_HZ,
        transformer_high_corner_hz=params.TRANSFORMER_HIGH_CORNER_HZ,
        filter_lc=params.RECON_LC,
        output_impedance_ohm=params.OUTPUT_IMPEDANCE_OHM,
        load_impedance_ohm=params.LOAD_IMPEDANCE_OHM,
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


if __name__ == "__main__":
    main()
