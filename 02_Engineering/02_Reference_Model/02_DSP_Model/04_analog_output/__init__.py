"""
04 Analog output model: from the DAC pins to the load.

    01 reconstruction filter   board LC ladder (5th order, 4 part-value variants) + ideal prototypes; 02 output stage (buffer, gain, clipping, Zout / Zload)
    03 analog noise (amplifier e_n, i_n, resistor noise; AWGN for theory)
    04 amplifier limits (bandwidth, slew rate, output current; optional)
    05 coaxial cable (lossy transmission line between back-termination and load)
    06 transformer (differential -> single-ended, SWB1010: gain, 5 kHz high-pass, 100 MHz low-pass)
The blocks are connected in 06_pipeline/04_analog_output_pipeline.py.
"""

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
