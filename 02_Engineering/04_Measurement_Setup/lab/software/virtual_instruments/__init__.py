"""Virtual lab instruments: they only measure, never change the signal."""

from importlib import import_module

_spectrum = import_module("virtual_instruments.01_spectrum_analyzer")
_vsa = import_module("virtual_instruments.02_vector_signal_analyzer")
_rf = import_module("virtual_instruments.03_rf_metrics")

compute_spectrum = _spectrum.compute_spectrum
compute_psd = _spectrum.compute_psd
demodulate_if = _vsa.demodulate_if
compute_evm = _vsa.compute_evm
band_power_db = _rf.band_power_db
dbfs_to_dbm = _rf.dbfs_to_dbm
compute_aclr = _rf.compute_aclr
compute_harmonics = _rf.compute_harmonics
compute_spurious = _rf.compute_spurious
