"""01 Ideal reference pipeline, in the order of the theory 2.2-2.9:
PRBS15 -> framing -> byte-to-symbol + differential coding -> mapping -> normalization -> upsampling -> RRC FIR -> IF."""

from importlib import import_module

from params import (
    NUM_GROUPS,
    QAM_ORDER,
    SAMPLES_PER_SYMBOL,
    SAMPLE_RATE,
    IF_FREQUENCY,
    RRC_ROLLOFF,
    RRC_SPAN,
    BASEBAND_BANDWIDTH,
)

_ideal = import_module("01_ideal_reference")
transport_packet_framing = _ideal.transport_packet_framing
byte_to_symbol_differential = _ideal.byte_to_symbol_differential
qam_constellation_mapping = _ideal.qam_constellation_mapping
symbol_normalization = _ideal.symbol_normalization
zero_insertion_upsampling = _ideal.zero_insertion_upsampling
design_rrc = _ideal.design_rrc
apply_fir = _ideal.apply_fir
quadrature_if_modulation = _ideal.quadrature_if_modulation


# Run the ideal floating-point transmitter (sections 2.2-2.9) with params
def run_ideal_reference_pipeline():
    # 2.2 + 2.3 PRBS15 test data in EN 300 429 packet groups
    data_bytes = transport_packet_framing(NUM_GROUPS)

    # Data bits of the stream, MSB first (for bit error counts in the receiver)
    bits = []
    for byte in data_bytes:
        for position in range(7, -1, -1):
            bits.append((byte >> position) & 1)

    # 2.4 Byte-to-symbol conversion and differential encoding
    encoded_symbols = byte_to_symbol_differential(data_bytes)

    # 2.5 Constellation mapping
    symbols = qam_constellation_mapping(encoded_symbols)

    # 2.6 Symbol normalization
    normalized_symbols = symbol_normalization(symbols, QAM_ORDER)

    # 2.7 Zero-insertion upsampling
    upsampled_symbols = zero_insertion_upsampling(normalized_symbols, SAMPLES_PER_SYMBOL)

    # 2.8 RRC coefficients and pulse shaping with the FIR
    rrc_coefficients = design_rrc(
        RRC_ROLLOFF,
        RRC_SPAN,
        SAMPLES_PER_SYMBOL
    )
    pulse_shaped_symbols = apply_fir(
        upsampled_symbols,
        rrc_coefficients
    )

    # 2.9 Quadrature modulation to the IF
    if_samples = quadrature_if_modulation(
        pulse_shaped_symbols,
        SAMPLE_RATE,
        IF_FREQUENCY,
        BASEBAND_BANDWIDTH
    )

    return {
        "data_bytes": data_bytes,
        "bits": bits,
        "encoded_symbols": encoded_symbols,
        "symbols": symbols,
        "normalized_symbols": normalized_symbols,
        "upsampled_symbols": upsampled_symbols,
        "rrc_coefficients": rrc_coefficients,
        "pulse_shaped_symbols": pulse_shaped_symbols,
        "if_samples": if_samples,
    }
