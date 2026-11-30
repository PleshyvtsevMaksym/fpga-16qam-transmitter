"""
02 Bit-true FPGA pipeline: the transmitter as the FPGA computes it.

    integer symbols -> fixed-point FIR -> rounding / saturation
    -> DDS/NCO -> I*cos - Q*sin -> output gain -> DAC codes

Every value is an integer of the width set in params (section 4). The
DAC codes are the golden reference for the HDL testbench.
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

# Same PRBS, differential coding, EN 300 429 mapping and RRC design as the reference (integer logic in the FPGA)
_ideal = import_module("01_ideal_reference")
prbs15_generator = _ideal.prbs15_generator
source_bits = import_module("06_pipeline.01_ideal_reference_pipeline").source_bits   # same bit source as 01
differential_encode = _ideal.differential_encode
qam16_en300429_mapping = _ideal.qam16_en300429_mapping
normalize_symbols = _ideal.normalize_symbols
design_rrc = _ideal.design_rrc

_fpga = import_module("02_bit_true_fpga")
quantize_coefficients = _fpga.quantize_coefficients
required_bits = _fpga.required_bits
shift_right = _fpga.shift_right
saturate = _fpga.saturate
generate_nco = _fpga.generate_nco


# Source: [DESIGN] bit-true HDL model of the FPGA | Req: DSP-001, FPGA-001 ... FPGA-004
def run_bit_true_fpga_pipeline():
    """
    Run the bit-true FPGA transmitter: fixed-width integers, exactly as in HDL.

    Same chain as the ideal model, every value with its width from params (4).
    The DAC codes are the golden reference for the HDL testbench:
        bits -> differential coding -> EN 300 429 levels +-1, +-3 -> zero insertion -> FIR (FPGA_COEF_BITS)
        -> round / saturate to FPGA_FIR_OUT_BITS -> DDS cos/sin -> I*cos - Q*sin
        -> constant gain to DAC_BITS codes with DAC_BACKOFF_DB back-off
    The division by sqrt(10) has no block: it is absorbed in the output gain.

    Returns
    -------
    dict
        Integer signals: bits, symbols_int_i, symbols_int_q,
        rrc_coefficients_int, fir_i, fir_q, nco_cos, nco_sin, dac_codes.
        For the hardware model and the analyzer, in the units of the ideal
        model: if_samples (= dac_codes * LSB), full_scale, symbols,
        normalized_symbols, rrc_coefficients (ideal, for the analyzer).
        "fixed_point": word widths, shifts and checks for the report.
    """

    sps = SAMPLES_PER_SYMBOL

    # 1. Bits (EN 300 429 framed stream, as 01), differential coding and EN 300 429 mapping: levels +-1, +-3 are already integers
    bits = source_bits(NUM_BITS, FRAME_EN300429)
    map_i, map_q = qam16_en300429_mapping(differential_encode(bits))
    symbols_i = np.asarray(map_i).astype(np.int64)
    symbols_q = np.asarray(map_q).astype(np.int64)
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
    worst_case = 3 * max(int(np.sum(np.abs(rrc_int[p::sps]))) for p in range(sps))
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
        "bits": bits,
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
        "normalized_symbols": normalize_symbols(symbols.astype(complex), QAM_AVG_ENERGY),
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
