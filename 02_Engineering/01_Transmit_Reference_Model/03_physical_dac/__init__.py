"""03 Physical DAC: from FPGA codes to the AD9744 output, every value from the datasheet."""

from importlib import import_module

_quantization = import_module("03_physical_dac.01_dac_quantization")
_static = import_module("03_physical_dac.02_nonlinearity")
_clock = import_module("03_physical_dac.03_clock_jitter")
_output_dynamics = import_module("03_physical_dac.04_zero_order_hold")
_dac_noise = import_module("03_physical_dac.05_dac_noise")
_analog_output = import_module("03_physical_dac.06_dac_analog_output")

quantize_dac = _quantization.quantize_dac
apply_dac_nonlinearity = _static.apply_dac_nonlinearity
add_clock_jitter = _clock.add_clock_jitter
apply_zero_order_hold = _output_dynamics.apply_zero_order_hold
add_dac_noise = _dac_noise.add_dac_noise
convert_dac_output = _analog_output.convert_dac_output
