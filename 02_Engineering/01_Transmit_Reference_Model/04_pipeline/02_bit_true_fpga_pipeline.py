"""02 Bit-true FPGA pipeline: the same chain in integers; the DAC codes are the golden reference for the HDL testbench."""

from importlib import import_module

import numpy as np

from params import (
    NUM_GROUPS,
    QAM_ORDER,
    QAM_AVG_ENERGY,
    SAMPLES_PER_SYMBOL,
    SAMPLE_RATE,
    IF_FREQUENCY,
    RRC_ROLLOFF,
    RRC_SPAN,
    FPGA_COEF_BITS,
    FPGA_FIR_OUT_BITS,
    FPGA_NCO_PHASE_BITS,
    FPGA_NCO_LUT_ADDR_BITS,
    FPGA_NCO_AMP_BITS,
    FPGA_GAIN_BITS,
    FPGA_ROUNDING,
    DAC_BITS,
    DAC_BACKOFF_DB,
)

# Same framing, differential coding, EN 300 429 mapping and RRC as the reference (integer logic in the FPGA)
_ideal = import_module("01_ideal_reference")
transport_packet_framing = _ideal.transport_packet_framing
byte_to_symbol_differential = _ideal.byte_to_symbol_differential
qam_constellation_mapping = _ideal.qam_constellation_mapping
symbol_normalization = _ideal.symbol_normalization
design_rrc = _ideal.design_rrc

_fpga = import_module("02_bit_true_fpga")
quantize_coefficients = _fpga.quantize_coefficients
required_bits = _fpga.required_bits
shift_right = _fpga.shift_right
saturate = _fpga.saturate
generate_nco = _fpga.generate_nco


# Run the bit-true FPGA transmitter: fixed-width integers, exactly as in HDL
def run_bit_true_fpga_pipeline():
    sps = SAMPLES_PER_SYMBOL

    # 1. Packet groups, differential coding and EN 300 429 mapping: levels +-1, +-3 are already integers
    data_bytes = transport_packet_framing(NUM_GROUPS)
    points = qam_constellation_mapping(byte_to_symbol_differential(data_bytes))
    symbols_i = points.real.astype(np.int64)
    symbols_q = points.imag.astype(np.int64)
    symbol_bits = required_bits(int(np.max(np.abs(np.concatenate([symbols_i, symbols_q])))))

    # 2. Zero insertion (upsampling) on integers
    upsampled_i = np.zeros(symbols_i.size * sps, dtype=np.int64)
    upsampled_q = np.zeros(symbols_q.size * sps, dtype=np.int64)
    upsampled_i[::sps] = symbols_i
    upsampled_q[::sps] = symbols_q

    # 3. RRC coefficients as FPGA_COEF_BITS integers
    rrc = design_rrc(RRC_ROLLOFF, RRC_SPAN, sps)
    rrc_int, coef_scale = quantize_coefficients(rrc, FPGA_COEF_BITS)

    # 4. FIR with a full-precision accumulator (exact integer convolution).
    #    Polyphase: each output uses one tap per symbol, so the worst case
    #    is 3 * the largest sum of |h| over one phase.
    acc_i = np.convolve(upsampled_i, rrc_int)
    acc_q = np.convolve(upsampled_q, rrc_int)
    largest_phase_sum = 0
    for phase in range(sps):
        phase_sum = int(np.sum(np.abs(rrc_int[phase::sps])))
        largest_phase_sum = max(largest_phase_sum, phase_sum)
    worst_case = 3 * largest_phase_sum
    accumulator_bits = required_bits(worst_case)

    # 5. Drop LSBs to the FIR output width (worst case never overflows)
    fir_shift = max(0, accumulator_bits - FPGA_FIR_OUT_BITS)
    fir_i, clipped_i = saturate(shift_right(acc_i, fir_shift, FPGA_ROUNDING), FPGA_FIR_OUT_BITS)
    fir_q, clipped_q = saturate(shift_right(acc_q, fir_shift, FPGA_ROUNDING), FPGA_FIR_OUT_BITS)

    # 6. DDS carrier
    nco_cos, nco_sin, nco_frequency = generate_nco(
        fir_i.size, SAMPLE_RATE, IF_FREQUENCY,
        FPGA_NCO_PHASE_BITS, FPGA_NCO_LUT_ADDR_BITS, FPGA_NCO_AMP_BITS,
    )

    # 7. Quadrature modulation in full precision
    mixed = fir_i * nco_cos - fir_q * nco_sin
    mixed_bits = required_bits(int(np.max(np.abs(mixed))))

    # 8. Output gain: peak at DAC_BACKOFF_DB below full scale 2^(N-1).
    #    gain = gain_int / 2^gain_shift, gain_int fits FPGA_GAIN_BITS (unsigned part)
    target_peak = 2 ** (DAC_BITS - 1) * 10 ** (-DAC_BACKOFF_DB / 20)
    gain = target_peak / np.max(np.abs(mixed))
    gain_shift = int(np.floor(np.log2((2 ** (FPGA_GAIN_BITS - 1) - 1) / gain)))
    if gain_shift < 0:
        raise ValueError("Output gain does not fit FPGA_GAIN_BITS; increase the width.")
    gain_int = int(round(gain * 2 ** gain_shift))

    dac_codes, clipped_out = saturate(
        shift_right(mixed * gain_int, gain_shift, FPGA_ROUNDING), DAC_BITS
    )

    # 9. Same units as the ideal model: 1 integer step of "mixed" equals
    #    2^fir_shift / (coef_scale * sqrt(10) * max cos code) ideal units
    max_cos = 2 ** (FPGA_NCO_AMP_BITS - 1) - 1
    mixed_unit = 2 ** fir_shift / (coef_scale * np.sqrt(QAM_AVG_ENERGY) * max_cos)
    dac_lsb = mixed_unit * 2 ** gain_shift / gain_int
    if_samples = dac_codes * dac_lsb
    full_scale = 2 ** (DAC_BITS - 1) * dac_lsb

    symbols = symbols_i + 1j * symbols_q

    return {
        "data_bytes": data_bytes,
        "symbols_int_i": symbols_i,
        "symbols_int_q": symbols_q,
        "rrc_coefficients_int": rrc_int,
        "fir_i": fir_i,
        "fir_q": fir_q,
        "nco_cos": nco_cos,
        "nco_sin": nco_sin,
        "dac_codes": dac_codes,
        "if_samples": if_samples,
        "full_scale": float(full_scale),
        "symbols": symbols,
        "normalized_symbols": symbol_normalization(symbols.astype(complex), QAM_ORDER),
        "rrc_coefficients": rrc,
        "fixed_point": {
            "symbol_bits": symbol_bits,
            "coef_bits": FPGA_COEF_BITS,
            "coef_max_error_lsb": float(np.max(np.abs(rrc * coef_scale - rrc_int))),
            "accumulator_bits": accumulator_bits,
            "fir_shift": fir_shift,
            "fir_out_bits": FPGA_FIR_OUT_BITS,
            "nco_frequency": nco_frequency,
            "nco_frequency_error": nco_frequency - IF_FREQUENCY,
            "mixed_bits": mixed_bits,
            "gain_int": gain_int,
            "gain_shift": gain_shift,
            "dac_bits": DAC_BITS,
            "rounding": FPGA_ROUNDING,
            "clipped_samples": clipped_i + clipped_q + clipped_out,
        },
    }
