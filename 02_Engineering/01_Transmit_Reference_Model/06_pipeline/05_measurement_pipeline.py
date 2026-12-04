"""
05 Measurement pipeline: what the laboratory instruments report.

    transmitter output
      -> 01 spectrum analyzer         PSD in dBFS/Hz (RBW)
      -> 02 vector signal analyzer    sync, symbols, EVM
      -> 03 RF metrics                channel power (dBm), ACLR, harmonics, spurious / SFDR
      -> 04 oscilloscope              bandwidth, sample rate, 8-bit ADC, noise; Vpp, Vrms
"""

from importlib import import_module

import numpy as np

_instruments = import_module("05_measurement_instruments")
design_rrc = import_module("01_ideal_reference").design_rrc
compute_psd = _instruments.compute_psd
demodulate_if = _instruments.demodulate_if
compute_evm = _instruments.compute_evm
dbfs_to_dbm = _instruments.dbfs_to_dbm
compute_aclr = _instruments.compute_aclr
compute_harmonics = _instruments.compute_harmonics
compute_spurious = _instruments.compute_spurious
capture_oscilloscope = _instruments.capture_oscilloscope
compute_waveform_metrics = _instruments.compute_waveform_metrics


# Measure a transmitter output like the lab instruments do
def run_measurement_pipeline(
    samples: np.ndarray,
    reference_symbols: np.ndarray,
    sampling_rate: float,
    intermediate_frequency: float,
    symbol_rate: float,
    rrc_rolloff: float,
    rrc_span: int,
    rbw: float,
    reference_level: float,
    channel_bandwidth: float,
    channel_spacing: float,
    harmonic_orders: list,
    spurious_start: float,
    load_impedance: float | None,
    scope_bandwidth: float | None,
    scope_sampling_rate: float,
    scope_vertical_range: float,
    scope_adc_bits: int,
    scope_noise_rms: float,
    scope_record_length: int | None,
    seed: int | None
) -> dict:
    # 1. Spectrum analyzer: PSD in dBFS/Hz
    frequencies, psd_dbfs_hz = compute_psd(samples, sampling_rate, rbw, reference_level)

    # 2. VSA measurement filter (RRC) at the sample rate of the input
    samples_per_symbol = int(round(sampling_rate / symbol_rate))
    if not np.isclose(samples_per_symbol * symbol_rate, sampling_rate):
        raise ValueError("Sampling rate must be an integer multiple of the symbol rate.")
    rrc_coefficients = design_rrc(rrc_rolloff, rrc_span, samples_per_symbol)

    # 3. Vector signal analyzer: sync, symbols, EVM
    symbols, sync = demodulate_if(
        samples, rrc_coefficients, sampling_rate,
        intermediate_frequency, samples_per_symbol, reference_symbols,
    )
    evm_percent = compute_evm(symbols, reference_symbols)

    # 4. RF metrics from the analyzer PSD
    aclr = compute_aclr(frequencies, psd_dbfs_hz, intermediate_frequency,
                        channel_bandwidth, channel_spacing)
    rf = {
        "channel_power_dbfs": aclr["channel_power"],
        "channel_power_dbm": None,
        "psd_dbm_hz": None,
        "aclr_lower": aclr["aclr_lower"],
        "aclr_upper": aclr["aclr_upper"],
        "harmonics": compute_harmonics(frequencies, psd_dbfs_hz, intermediate_frequency,
                                       channel_bandwidth, harmonic_orders),
        "spurious": compute_spurious(frequencies, psd_dbfs_hz, intermediate_frequency,
                                     channel_bandwidth, spurious_start),
    }
    if load_impedance is not None:
        rf["channel_power_dbm"] = float(dbfs_to_dbm(aclr["channel_power"], reference_level, load_impedance))
        rf["psd_dbm_hz"] = dbfs_to_dbm(psd_dbfs_hz, reference_level, load_impedance)

    # 5. Oscilloscope capture and automatic measurements
    scope = None
    if scope_bandwidth is not None:
        scope = capture_oscilloscope(samples, sampling_rate, scope_bandwidth, scope_sampling_rate,
                                     scope_vertical_range, scope_adc_bits, scope_noise_rms,
                                     scope_record_length, seed)
        scope["metrics"] = compute_waveform_metrics(scope["voltage"])

    return {
        "frequencies": frequencies,
        "psd_dbfs_hz": psd_dbfs_hz,
        "symbols": symbols,
        "sync": sync,
        "evm_percent": evm_percent,
        "rf": rf,
        "scope": scope,
    }
