"""
04 Analog output model: from the DAC pins to the load.

    01 reconstruction filter   02 output stage (buffer, gain, clipping, Zout / Zload)
    03 analog noise (amplifier e_n, i_n, resistor noise; AWGN for theory)
The blocks are connected in 06_pipeline/04_analog_output_pipeline.py.
"""

from importlib import import_module

_reconstruction_filter = import_module("04_analog_output.01_reconstruction_filter")
_output_stage = import_module("04_analog_output.02_output_stage")
_analog_noise = import_module("04_analog_output.03_analog_noise")

apply_reconstruction_filter = _reconstruction_filter.apply_reconstruction_filter
apply_output_stage = _output_stage.apply_output_stage

add_analog_noise = _analog_noise.add_analog_noise
add_awgn = _analog_noise.add_awgn
