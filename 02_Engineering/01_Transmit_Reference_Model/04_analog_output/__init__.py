"""04 Analog output: from the DAC pins to the voltage on the load."""

from importlib import import_module

_reconstruction_filter = import_module("04_analog_output.01_reconstruction_filter")
_output_stage = import_module("04_analog_output.02_output_stage")
_analog_noise = import_module("04_analog_output.03_analog_noise")
_amplifier_limits = import_module("04_analog_output.04_amplifier_limits")
_coax_cable = import_module("04_analog_output.05_coax_cable")
_transformer = import_module("04_analog_output.06_transformer")

apply_reconstruction_filter = _reconstruction_filter.apply_reconstruction_filter
apply_lc_ladder_filter = _reconstruction_filter.apply_lc_ladder_filter
lc_ladder_response = _reconstruction_filter.lc_ladder_response
apply_output_stage = _output_stage.apply_output_stage

add_analog_noise = _analog_noise.add_analog_noise
add_awgn = _analog_noise.add_awgn
apply_amplifier_limits = _amplifier_limits.apply_amplifier_limits
apply_coax_cable = _coax_cable.apply_coax_cable
cable_response = _coax_cable.cable_response
apply_transformer = _transformer.apply_transformer
transformer_response = _transformer.transformer_response
