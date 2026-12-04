"""Measurement pipeline: spectrum analyzer, vector signal analyzer and RF metrics on a transmitter output."""

from importlib import import_module

import numpy as np

_instruments = import_module("virtual_instruments")
design_rrc = import_module("01_ideal_reference").design_rrc
compute_psd = _instruments.compute_psd
demodulate_if = _instruments.demodulate_if
compute_evm = _instruments.compute_evm
dbfs_to_dbm = _instruments.dbfs_to_dbm
compute_aclr = _instruments.compute_aclr
compute_harmonics = _instruments.compute_harmonics
compute_spurious = _instruments.compute_spurious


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
    load_impedance: float | None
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

    return {
        "frequencies": frequencies,
        "psd_dbfs_hz": psd_dbfs_hz,
        "symbols": symbols,
        "sync": sync,
        "evm_percent": evm_percent,
        "rf": rf,
    }
