"""Run the transmit model (py main.py): pipelines 01-03; measurements and figures are in 04_Measurement_Setup."""

from importlib import import_module

import numpy as np

import params

_pipeline = import_module("04_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline
run_pcb_chain_pipeline = _pipeline.run_pcb_chain_pipeline


# FPGA model that feeds the hardware: True = bit-true fixed-point FPGA,
# False = ideal floating-point reference
USE_FIXED_POINT_FPGA = True


# 01 ideal reference, 02 bit-true FPGA, 03 PCB chain
def run_transmitter():
    ideal = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline() if USE_FIXED_POINT_FPGA else ideal
    pcb = run_pcb_chain(fpga)
    return ideal, fpga, pcb


# Run all levels and print what each one returns
def main():
    ideal, fpga, pcb = run_transmitter()
    print(f"01 ideal reference: {len(ideal['if_samples'])} samples at {params.SAMPLE_RATE / 1e6:g} MSa/s")
    print(f"02 bit-true FPGA:   {len(fpga['if_samples'])} samples at {params.SAMPLE_RATE / 1e6:g} MSa/s")
    print(f"03 PCB chain:       {len(pcb['output'])} samples on the load at {pcb['analog_sampling_rate'] / 1e6:g} MSa/s, "
          f"full scale {pcb['full_scale']:.3f} V")


# All 03 PCB chain pipeline arguments from params
def pcb_chain_settings(fpga):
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


# 03 PCB chain with params values; overrides change single values
def run_pcb_chain(fpga, **overrides):
    settings = pcb_chain_settings(fpga)
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"Unknown PCB chain setting(s): {sorted(unknown)}")
    settings.update(overrides)
    return run_pcb_chain_pipeline(fpga["if_samples"], params.SAMPLE_RATE, **settings)


if __name__ == "__main__":
    main()
