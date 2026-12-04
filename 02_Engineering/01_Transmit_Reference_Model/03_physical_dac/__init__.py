"""
03 Physical DAC model: from FPGA codes to the analog DAC output.

Files in physical order, every function takes datasheet parameters:
    01 quantization   02 static errors (HD2/HD3, offset, gain)   03 clock (jitter, phase noise)
    04 output dynamics (ZOH, glitches, settling)   05 DAC noise   06 analog output (A / V at the pins)
    07 power supply (AVDD DC check, ripple via PSRR)

The blocks are connected in 06_pipeline/03_physical_dac_pipeline.py.
"""

from importlib import import_module

_quantization = import_module("03_physical_dac.01_dac_quantization")
_static = import_module("03_physical_dac.02_static_errors")
_clock = import_module("03_physical_dac.03_clock")
_output_dynamics = import_module("03_physical_dac.04_output_dynamics")
_dac_noise = import_module("03_physical_dac.05_dac_noise")
_analog_output = import_module("03_physical_dac.06_dac_analog_output")
_power_supply = import_module("03_physical_dac.07_power_supply")

quantize_dac = _quantization.quantize_dac
compute_full_scale = _quantization.compute_full_scale
apply_dac_nonlinearity = _static.apply_dac_nonlinearity
apply_offset_gain_error = _static.apply_offset_gain_error
add_clock_jitter = _clock.add_clock_jitter
add_clock_phase_noise = _clock.add_clock_phase_noise
apply_zero_order_hold = _output_dynamics.apply_zero_order_hold
add_dac_glitches = _output_dynamics.add_dac_glitches
apply_settling = _output_dynamics.apply_settling
add_dac_noise = _dac_noise.add_dac_noise
convert_dac_output = _analog_output.convert_dac_output
apply_supply_ripple = _power_supply.apply_supply_ripple
supply_filter_response = _power_supply.supply_filter_response
