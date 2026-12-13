"""01 Ideal reference: the 16-QAM transmitter in floating point, one file per theory section 2.2-2.9 (2.8 has two: coefficients and FIR)
(files start with a digit, so they are imported here)."""

from importlib import import_module

prbs15_lfsr = import_module("01_ideal_reference.01_prbs15_lfsr").prbs15_lfsr
transport_packet_framing = import_module(
    "01_ideal_reference.02_transport_packet_framing").transport_packet_framing
byte_to_symbol_differential = import_module(
    "01_ideal_reference.03_byte_to_symbol_differential").byte_to_symbol_differential
qam_constellation_mapping = import_module(
    "01_ideal_reference.04_qam_constellation_mapping").qam_constellation_mapping
symbol_normalization = import_module("01_ideal_reference.05_symbol_normalization").symbol_normalization
zero_insertion_upsampling = import_module(
    "01_ideal_reference.06_zero_insertion_upsampling").zero_insertion_upsampling
_rrc = import_module("01_ideal_reference.07_rrc_pulse_shaping")
design_rrc = _rrc.design_rrc
apply_fir = _rrc.apply_fir
quadrature_if_modulation = import_module(
    "01_ideal_reference.08_quadrature_if_modulation").quadrature_if_modulation
