"""04 Pipelines: one per model folder 01-03."""

from importlib import import_module

run_ideal_reference_pipeline = import_module(
    "04_pipeline.01_ideal_reference_pipeline").run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = import_module(
    "04_pipeline.02_bit_true_fpga_pipeline").run_bit_true_fpga_pipeline
run_pcb_chain_pipeline = import_module(
    "04_pipeline.03_pcb_chain_pipeline").run_pcb_chain_pipeline
