"""Virtual lab instruments: they only measure, never change the signal."""

from importlib import import_module

_spectrum = import_module("virtual_instruments.01_spectrum_analyzer")
_vsa = import_module("virtual_instruments.02_vector_signal_analyzer")
_rf = import_module("virtual_instruments.03_rf_metrics")
_waveform = import_module("virtual_instruments.04_waveform_metrics")

compute_spectrum = _spectrum.compute_spectrum
compute_psd = _spectrum.compute_psd
demodulate_if = _vsa.demodulate_if
compute_evm = _vsa.compute_evm
compute_mer = _vsa.compute_mer
error_components = _vsa.error_components
iq_impairments = _vsa.iq_impairments
estimate_cfo = _vsa.estimate_cfo
timing_offset = _vsa.timing_offset
eye_traces = _vsa.eye_traces
eye_opening = _vsa.eye_opening
band_power_db = _rf.band_power_db
dbfs_to_dbm = _rf.dbfs_to_dbm
compute_aclr = _rf.compute_aclr
compute_harmonics = _rf.compute_harmonics
compute_spurious = _rf.compute_spurious
occupied_bandwidth = _rf.occupied_bandwidth
waveform_stats = _waveform.waveform_stats
clipping_ratio = _waveform.clipping_ratio
align_periodic = _waveform.align_periodic
shifted_periodic = _waveform.shifted_periodic
waveform_rmse = _waveform.waveform_rmse
sine_fit = _waveform.sine_fit
sine_fit_4p = _waveform.sine_fit_4p
