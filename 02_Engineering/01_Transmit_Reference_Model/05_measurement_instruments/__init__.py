"""
05 Virtual measurement instruments: they only measure and never change
the signal, like the instruments in the laboratory.

    01 spectrum analyzer   02 vector signal analyzer (EVM)   03 RF metrics   04 oscilloscope
The measurements are run in pipeline/05_measurement_pipeline.py.
"""

from importlib import import_module

_spectrum = import_module("05_measurement_instruments.01_spectrum_analyzer")
_vsa = import_module("05_measurement_instruments.02_vector_signal_analyzer")
_rf = import_module("05_measurement_instruments.03_rf_metrics")
_scope = import_module("05_measurement_instruments.04_oscilloscope")

compute_spectrum = _spectrum.compute_spectrum
compute_psd = _spectrum.compute_psd
demodulate_if = _vsa.demodulate_if
compute_evm = _vsa.compute_evm
band_power_db = _rf.band_power_db
dbfs_to_dbm = _rf.dbfs_to_dbm
compute_aclr = _rf.compute_aclr
compute_harmonics = _rf.compute_harmonics
compute_spurious = _rf.compute_spurious
capture_oscilloscope = _scope.capture_oscilloscope
compute_waveform_metrics = _scope.compute_waveform_metrics
