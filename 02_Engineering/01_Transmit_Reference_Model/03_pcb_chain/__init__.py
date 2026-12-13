"""03 PCB chain: the DAC board from FPGA codes to the voltage on the load (AD9744, T1, LC filter)."""

from importlib import import_module

_quantization = import_module("03_pcb_chain.01_dac_quantization")
_static = import_module("03_pcb_chain.02_nonlinearity")
_clock = import_module("03_pcb_chain.03_clock_jitter")
_output_dynamics = import_module("03_pcb_chain.04_zero_order_hold")
_dac_noise = import_module("03_pcb_chain.05_dac_noise")
_analog_output = import_module("03_pcb_chain.06_dac_analog_output")
_transformer = import_module("03_pcb_chain.07_transformer")
_filter = import_module("03_pcb_chain.08_reconstruction_filter")

quantize_dac = _quantization.quantize_dac
apply_dac_nonlinearity = _static.apply_dac_nonlinearity
add_clock_jitter = _clock.add_clock_jitter
apply_zero_order_hold = _output_dynamics.apply_zero_order_hold
add_dac_noise = _dac_noise.add_dac_noise
convert_dac_output = _analog_output.convert_dac_output
apply_transformer = _transformer.apply_transformer
transformer_response = _transformer.transformer_response
apply_lc_ladder_filter = _filter.apply_lc_ladder_filter
lc_ladder_response = _filter.lc_ladder_response
