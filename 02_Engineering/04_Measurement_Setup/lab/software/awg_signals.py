"""Signals for the waveform generator: a short loop of the transmit model that repeats without a jump."""

from importlib import import_module

import numpy as np

import params

_ideal = import_module("01_ideal_reference")
_fpga = import_module("02_bit_true_fpga")
transmit_model = import_module("main")

# The generator holds one loop of 8192 points (TGF4000 manual p. 128). Measured 2026-12-04: a loop of
# 8150 points gave EVM 13 %, a loop of exactly 8192 points 1.6 %, so the loop is always 8192 points:
# 128 symbols * 64 samples, 64 MSa/s. 5 IF periods per symbol, so the carrier closes too.
# The FPGA runs at 50 MSa/s (params.SAMPLE_RATE); 8192 points at 50 MSa/s hold no whole number of symbols.
LOOP_SYMBOLS = 128
LOOP_SAMPLES_PER_SYMBOL = 64
LOOP_SAMPLE_RATE = LOOP_SAMPLES_PER_SYMBOL * params.SYMBOL_RATE
COPIES = 3          # the chain runs on 3 copies of the loop; the middle copy is the steady, repeating loop


# First symbols of the model data: PRBS (no framing) -> bytes -> differential coding -> EN 300 429 mapping (levels +-1, +-3)
def loop_symbols(num_symbols: int) -> np.ndarray:
    bits = _ideal.prbs15_lfsr(num_symbols * params.BITS_PER_SYMBOL)
    data_bytes = []
    for index in range(0, len(bits), 8):
        byte = 0
        for bit in bits[index:index + 8]:
            byte = (byte << 1) | bit
        data_bytes.append(byte)
    return _ideal.qam_constellation_mapping(_ideal.byte_to_symbol_differential(data_bytes))


# Middle copy of a filtered signal of COPIES loops; the FIR delay is (taps - 1) / 2 samples
def middle_copy(signal: np.ndarray, loop_length: int, delay: int) -> np.ndarray:
    start = loop_length + delay
    return signal[start:start + loop_length]


# Level 1: ideal reference loop (floating point), IF samples at LOOP_SAMPLE_RATE
def ideal_loop(num_symbols: int = LOOP_SYMBOLS) -> dict:
    sps = LOOP_SAMPLES_PER_SYMBOL

    # 1. Symbols, three copies in a row
    symbols = loop_symbols(num_symbols)
    normalized = _ideal.symbol_normalization(symbols, params.QAM_ORDER)
    repeated = np.tile(normalized, COPIES)

    # 2. Upsampling and RRC pulse shaping with the model functions
    upsampled = _ideal.zero_insertion_upsampling(repeated, sps)
    rrc = _ideal.design_rrc(params.RRC_ROLLOFF, params.RRC_SPAN, sps)
    shaped = _ideal.apply_fir(upsampled, rrc)

    # 3. Steady middle loop, then IF modulation (whole IF periods per loop)
    baseband = middle_copy(shaped, num_symbols * sps, (len(rrc) - 1) // 2)
    if_samples = _ideal.quadrature_if_modulation(baseband, LOOP_SAMPLE_RATE, params.IF_FREQUENCY,
                                                 params.BASEBAND_BANDWIDTH)

    return {"if_samples": if_samples, "normalized_symbols": normalized, "sample_rate": LOOP_SAMPLE_RATE}


# Level 2: bit-true FPGA loop, the same integer steps and word lengths as 04_pipeline/02_bit_true_fpga_pipeline.py,
# at LOOP_SAMPLE_RATE instead of the FPGA 50 MSa/s (exact HDL samples are checked in RTL simulation, not here)
# deferred: the pipeline makes its own PRBS of params.NUM_BITS, so its steps are repeated here for the short loop
def bit_true_loop(num_symbols: int = LOOP_SYMBOLS) -> dict:
    sps = LOOP_SAMPLES_PER_SYMBOL
    loop_length = num_symbols * sps

    # 1. Integer symbols, three copies, zero insertion
    symbols = loop_symbols(num_symbols)
    repeated = np.tile(symbols, COPIES)
    upsampled_i = np.zeros(repeated.size * sps, dtype=np.int64)
    upsampled_q = np.zeros(repeated.size * sps, dtype=np.int64)
    upsampled_i[::sps] = repeated.real.astype(np.int64)
    upsampled_q[::sps] = repeated.imag.astype(np.int64)

    # 2. RRC with integer coefficients, full-precision FIR, middle loop
    rrc = _ideal.design_rrc(params.RRC_ROLLOFF, params.RRC_SPAN, sps)
    rrc_int, coef_scale = _fpga.quantize_coefficients(rrc, params.FPGA_COEF_BITS)
    delay = (len(rrc_int) - 1) // 2
    acc_i = middle_copy(np.convolve(upsampled_i, rrc_int), loop_length, delay)
    acc_q = middle_copy(np.convolve(upsampled_q, rrc_int), loop_length, delay)

    # 3. FIR output width: the same shift as the pipeline (worst case of 3 * largest phase sum)
    largest_phase_sum = 0
    for phase in range(sps):
        largest_phase_sum = max(largest_phase_sum, int(np.sum(np.abs(rrc_int[phase::sps]))))
    accumulator_bits = _fpga.required_bits(3 * largest_phase_sum)
    fir_shift = max(0, accumulator_bits - params.FPGA_FIR_OUT_BITS)
    fir_i, _ = _fpga.saturate(_fpga.shift_right(acc_i, fir_shift, params.FPGA_ROUNDING), params.FPGA_FIR_OUT_BITS)
    fir_q, _ = _fpga.saturate(_fpga.shift_right(acc_q, fir_shift, params.FPGA_ROUNDING), params.FPGA_FIR_OUT_BITS)

    # 4. NCO and quadrature modulation
    nco_cos, nco_sin, _ = _fpga.generate_nco(
        loop_length, LOOP_SAMPLE_RATE, params.IF_FREQUENCY,
        params.FPGA_NCO_PHASE_BITS, params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS,
    )
    mixed = fir_i * nco_cos - fir_q * nco_sin

    # 5. Output gain to the DAC codes
    target_peak = 2 ** (params.DAC_BITS - 1) * 10 ** (-params.DAC_BACKOFF_DB / 20)
    gain = target_peak / np.max(np.abs(mixed))
    gain_shift = int(np.floor(np.log2((2 ** (params.FPGA_GAIN_BITS - 1) - 1) / gain)))
    gain_int = int(round(gain * 2 ** gain_shift))
    dac_codes, _ = _fpga.saturate(_fpga.shift_right(mixed * gain_int, gain_shift, params.FPGA_ROUNDING),
                                  params.DAC_BITS)

    # 6. Same units as the ideal model
    max_cos = 2 ** (params.FPGA_NCO_AMP_BITS - 1) - 1
    mixed_unit = 2 ** fir_shift / (coef_scale * np.sqrt(params.QAM_AVG_ENERGY) * max_cos)
    dac_lsb = mixed_unit * 2 ** gain_shift / gain_int

    return {
        "if_samples": dac_codes * dac_lsb,
        "dac_codes": dac_codes,
        "full_scale": float(2 ** (params.DAC_BITS - 1) * dac_lsb),
        "normalized_symbols": _ideal.symbol_normalization(symbols, params.QAM_ORDER),
        "sample_rate": LOOP_SAMPLE_RATE,
    }


# Level 3: bit-true loop through the PCB chain of the model, at LOOP_SAMPLE_RATE.
# The analog grid is the sample grid (oversampling 1): the generator's own output hold and output filter
# take the place of the ZOH and the board LC filter. The LC filter and the transformer high corner (100 MHz)
# lie above this grid's 32 MHz Nyquist limit, so they are left out; quantization, nonlinearity, clock
# jitter, DAC noise and the transformer low corner stay in.
def physical_loop(num_symbols: int = LOOP_SYMBOLS) -> dict:
    fpga = bit_true_loop(num_symbols)
    loop_length = len(fpga["if_samples"])

    # 1. Model settings (params), changed for the loop grid
    repeated = {"if_samples": np.tile(fpga["if_samples"], COPIES), "full_scale": fpga["full_scale"]}
    settings = transmit_model.pcb_chain_settings(repeated)
    settings["analog_oversampling"] = 1
    settings["transformer_high_corner_hz"] = None
    settings["filter_lc"] = None

    # 2. Three copies through the PCB chain (as main.run_pcb_chain, at the loop rate)
    pcb = transmit_model.run_pcb_chain_pipeline(repeated["if_samples"], LOOP_SAMPLE_RATE, **settings)

    # 3. Middle copy: the analog filters have settled
    output = pcb["output"][loop_length:2 * loop_length]

    return {
        "if_samples": output,
        "full_scale": pcb["full_scale"],
        "normalized_symbols": fpga["normalized_symbols"],
        "sample_rate": pcb["analog_sampling_rate"],
    }
