"""06 Pipelines: one per model folder 01-05."""

from importlib import import_module

run_ideal_reference_pipeline = import_module(
    "06_pipeline.01_ideal_reference_pipeline").run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = import_module(
    "06_pipeline.02_bit_true_fpga_pipeline").run_bit_true_fpga_pipeline
run_physical_dac_pipeline = import_module(
    "06_pipeline.03_physical_dac_pipeline").run_physical_dac_pipeline
run_analog_output_pipeline = import_module(
    "06_pipeline.04_analog_output_pipeline").run_analog_output_pipeline
run_measurement_pipeline = import_module(
    "06_pipeline.05_measurement_pipeline").run_measurement_pipeline

