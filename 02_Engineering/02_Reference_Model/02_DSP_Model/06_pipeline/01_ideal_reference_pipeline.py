"""
01 Ideal reference pipeline: the transmitter in floating point.

    PRBS15 -> differential coding -> EN 300 429 16-QAM -> normalization -> upsampling -> RRC FIR -> ideal IF

It is the mathematical reference that every other model is compared with.
"""

from importlib import import_module

import numpy as np

from params import (
    NUM_BITS,
    FRAME_EN300429,
    QAM_AVG_ENERGY,
    SAMPLES_PER_SYMBOL,
    SAMPLE_RATE,
    IF_FREQUENCY,
    RRC_ROLLOFF,
    RRC_SPAN,
)

_ideal = import_module("01_ideal_reference")
prbs15_generator = _ideal.prbs15_generator
frame_en300429 = _ideal.frame_en300429
differential_encode = _ideal.differential_encode
qam16_en300429_mapping = _ideal.qam16_en300429_mapping
normalize_symbols = _ideal.normalize_symbols
upsample_symbols = _ideal.upsample_symbols
design_rrc = _ideal.design_rrc
apply_fir = _ideal.apply_fir
modulate_to_if = _ideal.modulate_to_if


# Source: [STD] EN 300 429 cl. 7.1, Fig. 2b (framed) or Fig. 3 (plain PRBS) | Req: SYS-001, SYS-003, DEV-001
def source_bits(num_bits, framed):
    """Bit source: EN 300 429 framed stream (01-01b, cut to num_bits) or plain PRBS15 (01-01)."""
    if not framed:
        return prbs15_generator(num_bits)
    return frame_en300429(-(-num_bits // (188 * 8)))[:num_bits]


# Source: [STD] EN 300 429 cl. 7-9 chain (01-01 ... 01-07) | Req: SYS-001 ... SYS-006
def run_ideal_reference_pipeline():
    """
    Run the ideal floating-point transmitter (01-01 ... 01-07) with params.

    PRBS15 -> differential coding -> EN 300 429 16-QAM -> normalize -> zero insertion -> RRC FIR -> IF.
    Measurements are not part of the chain; 05 computes them from the result.

    Returns
    -------
    dict
        Every intermediate signal, keyed by name, in processing order:
        bits, encoded_bits, symbols, normalized_symbols, upsampled_symbols,
        rrc_coefficients, pulse_shaped_symbols, if_samples.
    """

    # 1. Bit source: EN 300 429 framed PRBS15 stream (or plain PRBS15)
    bits = source_bits(NUM_BITS, FRAME_EN300429)

    # 2. Differential coding of the 2 MSBs and EN 300 429 16-QAM mapping
    encoded_bits = differential_encode(bits)
    map_i, map_q = qam16_en300429_mapping(encoded_bits)
    symbols = np.asarray(map_i) + 1j * np.asarray(map_q)

    # 3. Symbol energy normalization
    normalized_symbols = normalize_symbols(
        symbols,
        QAM_AVG_ENERGY
    )

    # 4. Zero-insertion upsampling
    upsampled_symbols = upsample_symbols(
        normalized_symbols,
        SAMPLES_PER_SYMBOL
    )

    # 5. RRC filter design
    rrc_coefficients = design_rrc(
        RRC_ROLLOFF,
        RRC_SPAN,
        SAMPLES_PER_SYMBOL
    )

    # 6. FIR pulse shaping
    pulse_shaped_symbols = apply_fir(
        upsampled_symbols,
        rrc_coefficients
    )

    # 7. Quadrature IF modulation
    if_samples = modulate_to_if(
        pulse_shaped_symbols,
        SAMPLE_RATE,
        IF_FREQUENCY
    )

    return {
        "bits": bits,
        "encoded_bits": encoded_bits,
        "symbols": symbols,
        "normalized_symbols": normalized_symbols,
        "upsampled_symbols": upsampled_symbols,
        "rrc_coefficients": rrc_coefficients,
        "pulse_shaped_symbols": pulse_shaped_symbols,
        "if_samples": if_samples,
    }
