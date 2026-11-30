"""
Report section 02 — bit-true FPGA: fixed-point arithmetic, quantized RRC FIR, DDS/NCO,
FPGA output codes and the precision summary, each followed by its parameter studies.
"""

from importlib import import_module

import numpy as np

import params

_ideal = import_module("01_ideal_reference")
_fpga = import_module("02_bit_true_fpga")
_old = import_module("07_graph_report.03_report_figures")
_eng = import_module("07_graph_report.05_sweep_engine")
_page = import_module("07_graph_report.02_report_page")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant

FS, FC, SPS = params.SAMPLE_RATE, params.IF_FREQUENCY, params.SAMPLES_PER_SYMBOL

# High-precision FPGA configuration: every stage far below the one under study
HIGH = {"FPGA_COEF_BITS": 24, "FPGA_FIR_OUT_BITS": 18, "FPGA_NCO_LUT_ADDR_BITS": 18,
        "FPGA_NCO_AMP_BITS": 18, "FPGA_GAIN_BITS": 24, "DAC_BITS": 16}
STAGES = [("Coefficients", {"FPGA_COEF_BITS": params.FPGA_COEF_BITS}),
          ("FIR output", {"FPGA_FIR_OUT_BITS": params.FPGA_FIR_OUT_BITS}),
          ("DDS LUT address", {"FPGA_NCO_LUT_ADDR_BITS": params.FPGA_NCO_LUT_ADDR_BITS}),
          ("DDS amplitude", {"FPGA_NCO_AMP_BITS": params.FPGA_NCO_AMP_BITS}),
          ("Output codes", {"DAC_BITS": params.DAC_BITS, "FPGA_GAIN_BITS": params.FPGA_GAIN_BITS})]


def _fir_ideal_units(d):
    """FIR output (I) of the bit-true model in ideal units, and the ideal shaped I."""
    f = d["fpga"]
    _, scale = _fpga.quantize_coefficients(d["r"]["rrc_coefficients"], params.FPGA_COEF_BITS)
    shift = f["fixed_point"]["fir_shift"]
    fixed = f["fir_i"] * 2.0 ** shift / (scale * np.sqrt(params.QAM_AVG_ENERGY))
    ideal = d["r"]["pulse_shaped_symbols"].real
    return fixed, ideal[:fixed.size], 2.0 ** shift / (scale * np.sqrt(params.QAM_AVG_ENERGY))


def _accumulator(d):
    rrc_int, scale = _fpga.quantize_coefficients(d["r"]["rrc_coefficients"], params.FPGA_COEF_BITS)
    up = np.zeros(d["fpga"]["symbols_int_i"].size * SPS, dtype=np.int64)
    up[::SPS] = d["fpga"]["symbols_int_i"]
    return np.convolve(up, rrc_int), scale


def _snr_fpga(e, constants):
    """SNR (dB) of the bit-true IF against the ideal IF for patched FPGA constants."""
    src = e.source("fpga", constants)
    ref = e.source("ideal")["if_samples"]
    return _eng.snr_db(ref, src["if_samples"][:ref.size])


# ------------------------------------------------------------------ fixed-point arithmetic

def page_fixed_point_basics(d, page):
    fixed, ideal, lsb = _fir_ideal_units(d)
    err = fixed - ideal
    fp = d["fpga"]["fixed_point"]
    n = np.arange(d["start"], d["start"] + 300)
    stages = [("Symbols", fp["symbol_bits"], np.max(np.abs(d["fpga"]["symbols_int_i"]))),
              ("Coefficients", params.FPGA_COEF_BITS, np.max(np.abs(d["fpga"]["rrc_coefficients_int"]))),
              ("Accumulator", fp["accumulator_bits"], np.max(np.abs(_accumulator(d)[0]))),
              ("FIR output", params.FPGA_FIR_OUT_BITS, np.max(np.abs(d["fpga"]["fir_i"]))),
              ("DDS cos", params.FPGA_NCO_AMP_BITS, np.max(np.abs(d["fpga"]["nco_cos"]))),
              ("Mixer", fp["mixed_bits"], None),
              ("DAC codes", params.DAC_BITS, np.max(np.abs(d["fpga"]["dac_codes"])))]
    fig, ax = page(relevant("fpga"), {
        "FIR shift": f"{fp['fir_shift']} bit", "Accumulator": f"{fp['accumulator_bits']} bit",
        "FIR LSB (ideal units)": f"{lsb:.3e}",
        "Error RMS": f"{np.std(err) / lsb:.3f} LSB (ideal 0.289)",
        "Error mean": f"{np.mean(err) / lsb:+.4f} LSB",
        "FIR SNR (I)": f"{_eng.snr_db(ideal, fixed):.1f} dB {T.in_band(FS / 2)}",
        "Clipped samples": f"{fp['clipped_samples']}",
    }, "Floating-point versus bit-true FIR output (I branch, ideal units), its quantization error, the "
       "error histogram in LSB and the word width used at every arithmetic stage. FPGA word widths set "
       "the LSB of each stage and therefore the rounding-noise level.", (2, 2))
    t = n / FS * 1e6
    ax[0].plot(t, ideal[n], color=T.IDEAL, linewidth=1.2, label="floating point")
    ax[0].plot(t, fixed[n], "--", color=T.BLUE, label="bit-true")
    ax[0].set(xlabel="Time (us)", ylabel="Amplitude", title="FIR output I")
    ax[1].plot(t, err[n] / lsb, color=T.PURPLE, linewidth=0.7)
    ax[1].set(xlabel="Time (us)", ylabel="Error (LSB)", title="Quantization error")
    ax[2].hist(err / lsb, bins=60, color=T.GREEN, density=True)
    ax[2].axhline(1.0, color=T.IDEAL, linestyle=":", label="uniform +-0.5 LSB")
    ax[2].set(xlabel="Error (LSB)", ylabel="Density", title="Error histogram")
    names = [s[0] for s in stages]
    width = [s[1] for s in stages]
    used = [np.nan if s[2] is None else _fpga.required_bits(int(s[2])) for s in stages]
    y = np.arange(len(names))
    ax[3].barh(y - 0.2, width, height=0.4, color=T.SKY, label="word width")
    ax[3].barh(y + 0.2, used, height=0.4, color=T.BLUE, label="bits used by peak")
    ax[3].set_yticks(y, names)
    ax[3].set(xlabel="Bits", title="Numerical range per stage")
    for a in ax:
        T.legend(a, loc="best")
    return fig


def page_rounding_saturation(d, page):
    acc, _ = _accumulator(d)
    shift = d["fpga"]["fixed_point"]["fir_shift"]
    exact = acc / 2.0 ** shift
    errors = {mode: _fpga.shift_right(acc, shift, mode) - exact for mode in ("round", "truncate")}
    x = np.linspace(-1.5, 1.5, 601) * 2 ** (params.FPGA_FIR_OUT_BITS - 1)
    sat, _ = _fpga.saturate(np.round(x).astype(np.int64), params.FPGA_FIR_OUT_BITS)
    gains = np.array([0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0])
    fir = d["fpga"]["fir_i"]
    clipped = [_fpga.saturate(np.round(fir * g).astype(np.int64), params.FPGA_FIR_OUT_BITS)[1] for g in gains]
    fig, ax = page({**relevant("fpga"), "Scaling sweep": "0.5 ... 4 x FIR output"}, {
        "Round mean": f"{np.mean(errors['round']):+.4f} LSB",
        "Round RMS": f"{np.std(errors['round']):.4f} LSB",
        "Truncate mean": f"{np.mean(errors['truncate']):+.4f} LSB",
        "Truncate RMS": f"{np.sqrt(np.mean(errors['truncate'] ** 2)):.4f} LSB",
        "FIR peak use": f"{np.max(np.abs(fir)) / 2 ** (params.FPGA_FIR_OUT_BITS - 1):.3f} of FS",
        "Clip-free scaling": f"< {2 ** (params.FPGA_FIR_OUT_BITS - 1) / np.max(np.abs(fir)):.3f} x",
    }, "Error of dropping the FIR accumulator LSBs with rounding and with truncation, the saturation "
       "characteristic of the FIR output word and the number of saturated samples when the FIR output "
       "is scaled. The rounding mode sets the error bias; the word width and scaling set the clipping point.",
        (2, 2))
    for k, (mode, color) in enumerate((("round", T.BLUE), ("truncate", T.ORANGE))):
        ax[k].hist(errors[mode], bins=60, color=color, density=True)
        ax[k].axvline(np.mean(errors[mode]), color=T.IDEAL, linestyle="--", label=f"mean {np.mean(errors[mode]):+.3f}")
        ax[k].set(xlabel="Error (LSB)", ylabel="Density", title=f"Drop {shift} LSBs: {mode}")
        T.legend(ax[k])
    full = 2 ** (params.FPGA_FIR_OUT_BITS - 1)
    ax[2].plot(x / full, sat / full, color=T.BLUE)
    ax[2].plot(x / full, x / full, ":", color=T.GREY, label="ideal")
    ax[2].set(xlabel="Input / FS", ylabel="Output / FS", title=f"Saturation, {params.FPGA_FIR_OUT_BITS} bit")
    T.legend(ax[2])
    T.plot_sweep(ax[3], gains, np.array(clipped, float), baseline=1.0, xlabel="Scaling of the FIR output",
                 ylabel="Saturated samples", title="Scaling vs saturation", color=T.VERMILION)
    T.legend(ax[3])
    return fig


def page_word_width_study(d, page):
    e = d["engine"]
    widths = cfg.FIR_OUT_BITS
    out = {}
    for mode in ("round", "truncate"):
        snr, evm, load = [], [], []
        for w in widths:
            c = {"FPGA_FIR_OUT_BITS": w, "FPGA_ROUNDING": mode}
            snr.append(_snr_fpga(e, c))
            m = e.point("fpga", constants=c, at="fpga")
            evm.append(np.nan if m is None else m["evm"])
            ml = e.point("fpga", constants=c, at="load") if mode == params.FPGA_ROUNDING else None
            load.append(np.nan if ml is None else ml["evm"])
        out[mode] = (np.array(snr), np.array(evm), np.array(load))
    w0 = params.FPGA_FIR_OUT_BITS
    fig, ax = page({"FIR output width": f"{widths[0]} ... {widths[-1]} bit", "Rounding": "round vs truncate",
                    "Other widths": "baseline", "SNR": f"bit-true IF vs ideal IF, {T.in_band(FS / 2)}", "Load": "full chain"},
                   {**T.sweep_values("SNR round", widths, out["round"][0], "dB", w0),
                    **T.sweep_values("SNR trunc.", widths, out["truncate"][0], "dB", w0),
                    **T.sweep_values("EVM load", widths, out[params.FPGA_ROUNDING][2], "%", w0, T.EVM_TARGET)},
                   "FIR output word-width sweep with rounding and with truncation, other FPGA widths at baseline. "
                   "The width sets the rounding-noise floor; the mode sets its bias. EVM is shown at the FPGA output "
                   "and at the output load.", (1, 3))
    for mode, color in (("round", T.BLUE), ("truncate", T.ORANGE)):
        T.plot_sweep(ax[0], widths, out[mode][0], color=color, label=mode, baseline=w0,
                     xlabel="FIR output (bit)", ylabel="SNR (dB)", title="FPGA IF SNR vs ideal")
        T.plot_sweep(ax[1], widths, out[mode][1], color=color, label=mode, baseline=w0,
                     xlabel="FIR output (bit)", ylabel="EVM (%)", title="EVM at the FPGA output")
    T.plot_sweep(ax[2], widths, out[params.FPGA_ROUNDING][2], color=T.VERMILION, baseline=w0,
                 xlabel="FIR output (bit)", ylabel="EVM (%)", title=f"EVM at the load ({params.FPGA_ROUNDING})",
                 target=T.EVM_TARGET, target_label=T.EVM_LABEL)
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ fixed-point RRC FIR

def page_fir_coefficients(d, page):
    h = d["r"]["rrc_coefficients"]
    h_int, scale = _fpga.quantize_coefficients(h, params.FPGA_COEF_BITS)
    hq = h_int / scale
    fixed, ideal, _ = _fir_ideal_units(d)
    err = fixed - ideal
    n = np.arange(d["start"], d["start"] + 300)
    f, p_err = T.psd(err, FS, np.max(np.abs(ideal)))
    _, p_sig = T.psd(ideal, FS, np.max(np.abs(ideal)))
    fig, ax = page(relevant("rrc", "fpga"), {
        "Coef. scale": f"{scale:.1f} / unit",
        "Max coef. error": f"{np.max(np.abs(h * scale - h_int)):.3f} LSB",
        "Coef. SNR": f"{_eng.snr_db(h, hq):.1f} dB",
        "FIR output SNR": f"{_eng.snr_db(ideal, fixed):.1f} dB {T.in_band(FS / 2)}",
        "Error floor": f"{np.median(p_err):.1f} dBFS/Hz",
    }, "Ideal and quantized RRC coefficients, the coefficient error in LSB, the floating-point and bit-true "
       "FIR output and the spectrum of the FIR error (0 dBFS = peak of the ideal I signal). FPGA_COEF_BITS "
       "sets the coefficient error; FPGA_FIR_OUT_BITS the output rounding.", (2, 2))
    k = np.arange(h.size) - h.size // 2
    ax[0].plot(k / SPS, h, color=T.IDEAL, linewidth=1.2, label="ideal")
    ax[0].plot(k / SPS, hq, "--", color=T.BLUE, label=f"{params.FPGA_COEF_BITS} bit")
    ax[0].set(xlabel="Tap (symbol periods)", ylabel="h", title="Coefficients")
    ax[1].plot(k / SPS, h * scale - h_int, ".", color=T.PURPLE, markersize=2)
    ax[1].set(xlabel="Tap (symbol periods)", ylabel="Error (LSB)", title="Coefficient error")
    t = n / FS * 1e6
    ax[2].plot(t, ideal[n], color=T.IDEAL, linewidth=1.2, label="floating point")
    ax[2].plot(t, fixed[n], "--", color=T.BLUE, label="bit-true")
    ax[2].set(xlabel="Time (us)", ylabel="Amplitude", title="FIR output I")
    ax[3].plot(f, p_sig, color=T.IDEAL, linewidth=0.6, label="signal")
    ax[3].plot(f, p_err, color=T.PURPLE, linewidth=0.6, label="FIR error")
    T.psd_axes(ax[3], "FIR error spectrum (baseband)", np.median(p_err) - 30, np.max(p_sig) + 10, (0, FS / 2e6))
    for a in ax:
        T.legend(a)
    return fig


def page_coef_bits_study(d, page):
    e = d["engine"]
    bits = cfg.COEF_BITS
    h = d["r"]["rrc_coefficients"]
    snr, evm, load, isi, stop = [], [], [], [], []
    for b in bits:
        c = {"FPGA_COEF_BITS": b}
        snr.append(_snr_fpga(e, c))
        m = e.point("fpga", constants=c, at="fpga")
        evm.append(np.nan if m is None else m["evm"])
        ml = e.point("fpga", constants=c, at="load")
        load.append(np.nan if ml is None else ml["evm"])
        h_int, scale = _fpga.quantize_coefficients(h, b)
        isi.append(T.residual_isi(h_int / scale, h, SPS)[1])
        H = np.abs(np.fft.rfft(h_int / scale, 1 << 18))
        fr = np.fft.rfftfreq(1 << 18, 1 / FS)
        stop.append(20 * np.log10(np.max(H[fr > 1.1 * (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE / 2]) / H[0]))
    taps_per_output = int(np.ceil(h.size / SPS))
    dsp = [2 * taps_per_output * int(np.ceil(b / 18)) for b in bits]
    b0 = params.FPGA_COEF_BITS
    fig, ax = page({"Coefficient bits": f"{bits[0]} ... {bits[-1]}", "Other widths": "baseline",
                    "ISI": "quantized TX RRC * ideal matched RRC", "Load": "full chain",
                    "Resource": "ESTIMATED proxy, no synthesis"},
                   {**T.sweep_values("SNR", bits, snr, "dB", b0),
                    **T.sweep_values("EVM load", bits, load, "%", b0, T.EVM_TARGET),
                    **T.sweep_values("RMS ISI", bits, isi, "dB", b0),
                    "Proxy @ base": f"{dsp[bits.index(b0)] if b0 in bits else '-'} DSP48E1 (ESTIMATED)"},
                   "Coefficient word-width sweep, other FPGA widths at baseline. The coefficient width sets the "
                   "quantization of the RRC taps: stopband floor, residual ISI and FIR output SNR, carried to the "
                   "load EVM. Multiplier count is an ESTIMATED proxy (polyphase, 25 x 18 DSP48E1 ports), not synthesis.",
                   (2, 3))
    T.plot_sweep(ax[0], bits, snr, baseline=b0, xlabel="Coefficient bits", ylabel="SNR (dB)",
                 title="FPGA IF SNR vs ideal")
    T.plot_sweep(ax[1], bits, evm, baseline=b0, xlabel="Coefficient bits", ylabel="EVM (%)",
                 title="EVM at the FPGA output", label="FPGA output")
    T.plot_sweep(ax[2], bits, load, baseline=b0, xlabel="Coefficient bits", ylabel="EVM (%)",
                 title="EVM at the load", color=T.VERMILION, target=T.EVM_TARGET,
                 target_label=T.EVM_LABEL)
    T.plot_sweep(ax[3], bits, isi, baseline=b0, xlabel="Coefficient bits", ylabel="RMS ISI (dB)",
                 title="Residual ISI", color=T.PURPLE)
    T.plot_sweep(ax[4], bits, stop, baseline=b0, xlabel="Coefficient bits", ylabel="dB",
                 title="RRC stopband peak", color=T.GREEN)
    T.plot_sweep(ax[5], bits, dsp, baseline=b0, xlabel="Coefficient bits", ylabel="DSP48E1 (ESTIMATED)",
                 title="Multiplier proxy (I + Q)", color=T.ORANGE)
    ax[5].axhline(params.FPGA_DSP48_SLICES, color=T.VERMILION, linestyle=":",
                  label=f"available {params.FPGA_DSP48_SLICES}")
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ DDS / NCO

def _sfdr_tone(cosine):
    w = np.blackman(cosine.size)
    s = 20 * np.log10(np.abs(np.fft.rfft(cosine * w)) + 1e-12)
    k = int(np.argmax(s))
    mask = np.ones(s.size, bool)
    mask[max(0, k - 8):k + 9] = False
    mask[:8] = False
    return float(s[k] - s[mask].max()), s - s[k], int(np.argmax(np.where(mask, s, -np.inf)))


# Single-tone test frequency: not a sub-multiple of Fs, so truncation spurs spread like a real DDS
TONE = FC + 1234.5


def page_dds_basics(d, page):
    P, A, B = params.FPGA_NCO_PHASE_BITS, params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS
    n = np.arange(400)
    cos, sin, f_act = _fpga.generate_nco(n.size, FS, FC, P, A, B)
    inc = int(round(FC / FS * 2 ** P))
    phase = (n * inc) % 2 ** P
    address_phase = (phase >> (P - A)) << (P - A)
    phase_error = (phase - address_phase) / 2 ** P * 2 * np.pi
    amp = 2 ** (B - 1) - 1
    ideal = np.cos(2 * np.pi * f_act / FS * n)
    fig, ax = page(relevant("dds", "tx"), {
        "Phase increment": f"{inc}", "f resolution": f"{FS / 2 ** P:.4g} Hz",
        "Actual f": f"{f_act:.6f} Hz", "f error": f"{f_act - FC:+.3e} Hz",
        "Phase error max": f"{phase_error.max():.3e} rad",
        "Amplitude error": f"{np.std(cos / amp - ideal) * amp:.3f} LSB RMS",
    }, "DDS phase accumulator (top), ideal and LUT cosine, phase-truncation error (dropped P - A "
       "accumulator bits) and amplitude error. P sets the frequency step Fs / 2^P, A the phase "
       "resolution of the table, B the amplitude quantization.", (2, 2))
    ax[0].plot(n[:100], phase[:100] / 2 ** P, color=T.BLUE)
    ax[0].set(xlabel="Sample", ylabel="Phase / 2^P", title="Phase accumulator")
    ax[1].plot(n[:60], ideal[:60], color=T.IDEAL, linewidth=1.2, label="ideal cos")
    ax[1].plot(n[:60], cos[:60] / amp, "o", color=T.BLUE, markersize=2.5, label="DDS cos")
    ax[1].set(xlabel="Sample", ylabel="Amplitude", title="Waveform")
    ax[2].plot(n, phase_error, ".", color=T.PURPLE, markersize=2)
    ax[2].set(xlabel="Sample", ylabel="rad", title="Phase-truncation error")
    ax[3].plot(n, (cos / amp - ideal) * amp, color=T.GREEN, linewidth=0.7)
    ax[3].set(xlabel="Sample", ylabel="LSB", title="Amplitude error (DDS - ideal)")
    for a in ax:
        T.legend(a)
    return fig


def page_dds_spectrum(d, page):
    P, A, B = params.FPGA_NCO_PHASE_BITS, params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS
    n = 1 << 16
    cos, _, f_act = _fpga.generate_nco(n, FS, TONE, P, A, B)
    sfdr, spec, spur = _sfdr_tone(cos.astype(float))
    f = np.fft.rfftfreq(n, 1 / FS) / 1e6
    cos_b, _, _ = _fpga.generate_nco(n, FS, FC, P, A, B)
    sfdr_b, _, _ = _sfdr_tone(cos_b.astype(float))
    fig, ax = page({**relevant("dds"), "Test tone": f"{TONE:.1f} Hz (single tone)",
                    "FFT": f"{n} points, Blackman", "Sample rate": f"{FS / 1e6:g} MSa/s"}, {
        "CW SFDR": f"{sfdr:.1f} dBc", "Worst spur": f"{f[spur]:.3f} MHz",
        "SFDR at fc exactly": f"{sfdr_b:.1f} dBc (Fs/fc = {FS / FC:g})",
        "Analytic A limit": f"{6.02 * A - 3.92:.1f} dBc",
    }, "Single-tone spectrum of the DDS cosine (classical CW SFDR, carrier = 0 dBc). The tone is slightly "
       "off fc so that phase-truncation spurs are not hidden by an exact Fs/fc ratio. A (LUT address) sets "
       "the truncation spurs, B the amplitude-quantization floor.", (1, 1))
    ax[0].plot(f, spec, color=T.BLUE, linewidth=0.5)
    ax[0].plot(f[spur], spec[spur], "v", color=T.VERMILION, label=f"worst spur {spec[spur]:.1f} dBc")
    T.psd_axes(ax[0], "DDS cosine spectrum (single tone)", -160, 5, (0, FS / 2e6), unit="dBc")
    ax[0].set_ylabel("Level (dBc)")
    T.legend(ax[0])
    return fig


def page_dds_sweeps(d, page):
    n = 1 << 16
    P0, A0, B0 = params.FPGA_NCO_PHASE_BITS, params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS
    Ps, As, Bs = cfg.DDS_PHASE_BITS, cfg.DDS_LUT_BITS, cfg.DDS_AMP_BITS
    ferr = [abs(_fpga.generate_nco(16, FS, FC, p, min(A0, p), B0)[2] - FC) for p in Ps]
    sfdr = [_sfdr_tone(_fpga.generate_nco(n, FS, TONE, P0, a, B0)[0].astype(float))[0] for a in As]
    snr = []
    for b in Bs:
        c, _, fa = _fpga.generate_nco(n, FS, FC, P0, 18, b)
        ref = (2 ** (b - 1) - 1) * np.cos(2 * np.pi * fa / FS * np.arange(n))
        snr.append(10 * np.log10(np.mean(ref ** 2) / np.mean((c - ref) ** 2)))
    mem = [2 ** a * B0 / 1024 for a in As]
    fig, ax = page({"P sweep": f"{Ps[0]} ... {Ps[-1]} bit", "A sweep": f"{As[0]} ... {As[-1]} bit",
                    "B sweep": f"{Bs[0]} ... {Bs[-1]} bit", "Baseline P/A/B": f"{P0}/{A0}/{B0}",
                    "Tone": "single tone (CW)", "LUT memory": "full-wave cos table, ESTIMATED"},
                   {**T.sweep_values("f error", Ps, ferr, "Hz", P0),
                    **T.sweep_values("SFDR", As, sfdr, "dBc", A0),
                    **T.sweep_values("SNR", Bs, snr, "dB", B0),
                    "LUT @ base": f"{2 ** A0 * B0 / 1024:.0f} kbit ({2 ** A0 * B0 / 36864:.2f} BRAM36)"},
                   "Single-tone DDS sweeps of the accumulator width P, LUT address A and amplitude width B, "
                   "others at baseline. P sets the frequency resolution, A the phase-truncation spurs, B the "
                   "amplitude-quantization noise; LUT memory 2^A x B bits is an estimate, not synthesis.", (2, 2))
    T.plot_sweep(ax[0], Ps, np.maximum(ferr, 1e-9), baseline=P0, logy=True, xlabel="P (bit)",
                 ylabel="|f error| (Hz)", title="Frequency error")
    T.plot_sweep(ax[1], As, sfdr, baseline=A0, xlabel="A (bit)", ylabel="CW SFDR (dBc)",
                 title="Phase-truncation spurs", color=T.VERMILION, label="simulated")
    ax[1].plot(As, 6.02 * np.array(As) - 3.92, ":", color=T.IDEAL, label="6.02 A - 3.92 (analytic)")
    T.plot_sweep(ax[2], Bs, snr, baseline=B0, xlabel="B (bit)", ylabel="SNR (dB)",
                 title="Amplitude quantization", color=T.GREEN, label="simulated (A = 18)")
    ax[2].plot(Bs, 6.02 * np.array(Bs) - 1.25, ":", color=T.IDEAL, label="6.02 B - 1.25 (analytic)")
    T.plot_sweep(ax[3], As, mem, baseline=A0, logy=True, xlabel="A (bit)", ylabel="kbit (ESTIMATED)",
                 title="LUT size", color=T.PURPLE)
    ax[3].axhline(36, color=T.VERMILION, linestyle=":", label="1 BRAM36")
    for a in ax:
        T.legend(a)
    return fig


def page_dds_evm(d, page):
    e = d["engine"]
    As, Bs = cfg.DDS_LUT_BITS, cfg.DDS_AMP_BITS
    A0, B0 = params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS
    res = {}
    for name, values in (("FPGA_NCO_LUT_ADDR_BITS", As), ("FPGA_NCO_AMP_BITS", Bs)):
        res[name] = ([_snr_fpga(e, {name: v}) for v in values],
                     _eng.series([e.point("fpga", constants={name: v}, at="load") for v in values], "evm"))
    fig, ax = page({"A sweep": f"{As[0]} ... {As[-1]} bit", "B sweep": f"{Bs[0]} ... {Bs[-1]} bit",
                    "Other widths": "baseline", "Load": "full chain"},
                   {**T.sweep_values("SNR(A)", As, res["FPGA_NCO_LUT_ADDR_BITS"][0], "dB", A0),
                    **T.sweep_values("EVM(A)", As, res["FPGA_NCO_LUT_ADDR_BITS"][1], "%", A0),
                    **T.sweep_values("SNR(B)", Bs, res["FPGA_NCO_AMP_BITS"][0], "dB", B0),
                    **T.sweep_values("EVM(B)", Bs, res["FPGA_NCO_AMP_BITS"][1], "%", B0)},
                   "DDS LUT address width and amplitude width swept through the complete transmitter. They set "
                   "the carrier purity in the FPGA (SNR of the bit-true IF) and its contribution to the EVM at the load.",
                   (1, 2))
    for k, (name, values, base, label) in enumerate((("FPGA_NCO_LUT_ADDR_BITS", As, A0, "LUT address A (bit)"),
                                                     ("FPGA_NCO_AMP_BITS", Bs, B0, "Amplitude B (bit)"))):
        T.plot_sweep(ax[k], values, res[name][0], baseline=base, xlabel=label, ylabel="FPGA IF SNR (dB)",
                     title=label.split(" (")[0], label="SNR vs ideal")
        T.twin(ax[k], values, res[name][1], "EVM at the load (%)", "EVM at load", color=T.VERMILION, loc="center right")
        T.legend(ax[k], loc="lower right")
    return fig


# ------------------------------------------------------------------ FPGA output codes

def page_code_histogram(d, page):
    codes = d["fpga"]["dac_codes"]
    full = 2 ** (params.DAC_BITS - 1)
    peak = np.max(np.abs(codes))
    rms = np.sqrt(np.mean(codes.astype(float) ** 2))
    fig, ax = page(relevant("fpga"), {
        "Code range": f"{codes.min()} ... {codes.max()}",
        "Full scale": f"-{full} ... {full - 1}",
        "Peak use": f"{100 * peak / full:.2f} % ({20 * np.log10(peak / full):+.2f} dBFS)",
        "RMS level": f"{20 * np.log10(rms / full * np.sqrt(2)):.2f} dBFS (sine ref.)",
        "Codes used": f"{np.unique(codes).size} of {2 * full}",
        "Clipped": f"{d['fpga']['fixed_point']['clipped_samples']}",
    }, "Histogram of the DAC input codes from the FPGA and the cumulative use of the code range. "
       "The output gain and DAC_BACKOFF_DB place the signal peak relative to the DAC full scale.", (1, 2))
    ax[0].hist(codes, bins=200, color=T.BLUE)
    for x in (-full, full - 1):
        ax[0].axvline(x, color=T.VERMILION, linestyle=":")
    ax[0].set(yscale="log", xlabel="Code", ylabel="Count", title="DAC code histogram")
    s = np.sort(np.abs(codes)) / full
    ax[1].plot(s, 1 - np.arange(s.size) / s.size, color=T.BLUE)
    ax[1].set(yscale="log", xlabel="|code| / full scale", ylabel="P(|code| > x)",
              title="Full-scale utilization (CCDF)", xlim=(0, 1.05))
    return fig


def page_gain_study(d, page):
    e = d["engine"]
    backoffs = cfg.FPGA_BACKOFF_DB
    clipped, snr, evm, load = [], [], [], []
    for b in backoffs:
        c = {"DAC_BACKOFF_DB": b}
        src = e.source("fpga", c)
        clipped.append(src["fixed_point"]["clipped_samples"])
        snr.append(_snr_fpga(e, c))
        m = e.point("fpga", constants=c, at="fpga")
        evm.append(np.nan if m is None else m["evm"])
        ml = e.point("fpga", constants=c, at="load")
        load.append(np.nan if ml is None else ml["evm"])
    b0 = params.DAC_BACKOFF_DB
    fig, ax = page({"Back-off sweep": f"{backoffs[0]} ... {backoffs[-1]} dB (< 0 = overdrive)",
                    "DAC codes": f"{params.DAC_BITS} bit", "Gain word": f"{params.FPGA_GAIN_BITS} bit",
                    "Load": "full chain"},
                   {**T.sweep_values("Clipped", backoffs, clipped, "", b0),
                    **T.sweep_values("SNR", backoffs, snr, "dB", b0),
                    **T.sweep_values("EVM load", backoffs, load, "%", b0, T.EVM_TARGET)},
                   "FPGA output-gain sweep expressed as peak back-off from DAC full scale. The gain trades "
                   "quantization noise (low level) against saturation of the DAC codes (negative back-off).",
                   (1, 3))
    T.plot_sweep(ax[0], backoffs, np.array(clipped, float), baseline=b0, xlabel="Back-off (dB)",
                 ylabel="Saturated samples", title="Clipping", color=T.VERMILION)
    T.plot_sweep(ax[1], backoffs, snr, baseline=b0, xlabel="Back-off (dB)", ylabel="SNR (dB)",
                 title="FPGA IF SNR vs ideal")
    T.plot_sweep(ax[2], backoffs, evm, baseline=b0, xlabel="Back-off (dB)", ylabel="EVM (%)",
                 title="EVM", label="FPGA output")
    ax[2].plot(backoffs, load, "s--", color=T.VERMILION, markersize=3, label="at the load")
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ precision summary

def page_precision_summary(d, page):
    e = d["engine"]
    names = [name for name, _ in STAGES]
    single, cumulative = [], []
    active = dict(HIGH)
    for name, c in STAGES:
        single.append((_snr_fpga(e, {**HIGH, **c}), e.point("fpga", constants={**HIGH, **c}, at="fpga")))
        active.update(c)
        cumulative.append((_snr_fpga(e, dict(active)), e.point("fpga", constants=dict(active), at="fpga")))
    high_snr = _snr_fpga(e, HIGH)
    base_snr = _snr_fpga(e, {})
    fig, ax = page({"Stage under test": "baseline width", "Other stages": "coef 24, FIR 18, A 18, B 18, codes 16 bit",
                    "Metric": f"bit-true IF vs ideal IF, SNR {T.in_band(FS / 2)}; VSA at Fs"},
                   {"All high precision": f"{high_snr:.1f} dB",
                    **{f"Only {n}": f"{s:.1f} dB" for n, (s, _) in zip(names, single)},
                    "Baseline FPGA": f"{base_snr:.1f} dB"},
                   "Error contribution of each fixed-point stage alone (all other stages at high precision) and "
                   "accumulated in signal order. Each stage's word width sets its own error; the cumulative curve "
                   "shows the measured combination, not a sum.", (1, 2))
    y = np.arange(len(names))
    ax[0].barh(y, [s for s, _ in single], color=T.BLUE)
    ax[0].axvline(base_snr, color=T.VERMILION, linestyle=":", label=f"baseline FPGA {base_snr:.1f} dB")
    short = ["Coef.", "FIR out", "DDS A", "DDS B", "Codes"]
    ax[0].set_yticks(y, short)
    ax[0].set(xlabel="SNR vs ideal (dB)", title="Single stage at baseline width")
    T.legend(ax[0], loc="lower right")
    cum_snr = [s for s, _ in cumulative]
    cum_evm = _eng.series([m for _, m in cumulative], "evm")
    ax[1].plot(range(len(names)), cum_snr, "o-", color=T.BLUE, label="SNR")
    ax[1].set_xticks(range(len(names)), [f"+ {n}" for n in short], rotation=25, ha="right")
    ax[1].set(ylabel="SNR vs ideal (dB)", title="Cumulative, in signal order")
    T.twin(ax[1], range(len(names)), cum_evm, "EVM (%)", "EVM (FPGA output)", color=T.VERMILION, loc="upper right")
    T.legend(ax[1], loc="lower left")
    return fig


PAGES = [
    ("Fixed-Point Arithmetic", "Float vs bit-true, error and stage ranges", page_fixed_point_basics),
    ("Fixed-Point Arithmetic", "Rounding, truncation and saturation", page_rounding_saturation),
    ("Fixed-Point Arithmetic", "FIR output width and rounding sweep (end to end)", page_word_width_study),
    ("Fixed-Point RRC FIR", "Coefficients, FIR output and error spectrum", page_fir_coefficients),
    ("Fixed-Point RRC FIR", "Coefficient bits sweep (end to end)", page_coef_bits_study),
    ("DDS / NCO", "Accumulator, waveform and phase error", page_dds_basics),
    ("DDS / NCO", "Single-tone spectrum and CW SFDR", page_dds_spectrum),
    ("DDS / NCO", "P / A / B and LUT size sweeps", page_dds_sweeps),
    ("DDS / NCO", "DDS precision vs EVM (end to end)", page_dds_evm),
    ("FPGA Output", "DAC codes vs ideal", T.legacy(_old.page_fpga_waveform, "fpga")),
    ("FPGA Output", "Fixed-point error waveform", T.legacy(_old.page_fpga_error, "fpga")),
    ("FPGA Output", "Output PSD vs ideal", T.legacy(_old.page_fpga_spectrum, "fpga", "analyzer")),
    ("FPGA Output", "Error PSD", T.legacy(_old.page_fpga_error_spectrum, "fpga", "analyzer")),
    ("FPGA Output", "Code histogram and full-scale use", page_code_histogram),
    ("FPGA Output", "Output gain vs clipping and EVM (end to end)", page_gain_study),
    ("FPGA Precision Summary", "Per-stage and cumulative error", page_precision_summary),
]


# ================================================================== phase 2: FPGA feasibility (ESTIMATED)

RES = cfg.FPGA_RESOURCES


def fir_macs(sps, span, architecture):
    """Multiplies per output sample of one FIR branch."""
    taps = span * sps + 1
    if architecture == "direct":
        return taps
    if architecture == "symmetric":
        return (taps + 1) // 2
    return span + 1                                   # polyphase interpolator: one phase per output


def dsp_estimate(fs, f_clk, sps=None, span=None, architecture="polyphase"):
    """DSP48 slices of the transmitter (2 FIR branches + mixer + gain), time-shared at f_clk."""
    sps = params.SAMPLES_PER_SYMBOL if sps is None else sps
    span = params.RRC_SPAN if span is None else span
    macs_per_s = (2 * fir_macs(sps, span, architecture) + 2 + 1) * fs
    return int(np.ceil(macs_per_s / f_clk))


def bram_estimate(lut_addr_bits=None, amp_bits=None, coef_bits=None, sps=None, span=None):
    a = params.FPGA_NCO_LUT_ADDR_BITS if lut_addr_bits is None else lut_addr_bits
    b = params.FPGA_NCO_AMP_BITS if amp_bits is None else amp_bits
    c = params.FPGA_COEF_BITS if coef_bits is None else coef_bits
    sps = params.SAMPLES_PER_SYMBOL if sps is None else sps
    span = params.RRC_SPAN if span is None else span
    dds = 2 ** a * b / 36864                          # full-wave table, dual port gives cos and sin
    coef = (span * sps + 1) * c / 36864
    return int(np.ceil(dds)) + int(np.ceil(coef)), dds, coef


def page_fpga_resources(d, page):
    spss = np.array([4, 8, 16, 25, 50, 100, 200])
    f_clk = params.FPGA_CLOCK_HZ
    arch = ["direct", "symmetric", "polyphase"]
    dsp = {a: [dsp_estimate(FS_, f_clk, int(s), architecture=a) for s in spss] for a in arch}
    addr = np.arange(8, 19)
    bram = [bram_estimate(lut_addr_bits=int(x))[0] for x in addr]
    base_dsp = dsp_estimate(FS_, f_clk)
    base_bram, dds_b, coef_b = bram_estimate()
    pins = params.FPGA_DAC_INTERFACE_PINS
    util = {"DSP48E1": 100 * base_dsp / RES["DSP48E1"], "BRAM36": 100 * base_bram / RES["BRAM36"],
            "IO (Pmod)": 100 * pins / RES["IO (Pmod)"], "LUT (est. 2 k)": 100 * 2000 / RES["LUT"]}
    fig, ax = page({**relevant("fpga"), "Clock": f"{f_clk / 1e6:g} MHz = Fs (one sample per clock)",
                    "Level": "ESTIMATED (formula count, no Vivado synthesis yet)",
                    "Device": f"{params.FPGA_PART}: {RES['DSP48E1']} DSP48E1, {RES['BRAM36']} BRAM36"},
                   {"FIR MAC/output (polyphase)": f"{fir_macs(params.SAMPLES_PER_SYMBOL, params.RRC_SPAN, 'polyphase')} per branch",
                    "FIR MAC/output (direct)": f"{fir_macs(params.SAMPLES_PER_SYMBOL, params.RRC_SPAN, 'direct')} per branch",
                    "DSP48 baseline": f"{base_dsp} ({util['DSP48E1']:.1f} %) [ESTIMATED]",
                    "BRAM36 baseline": f"{base_bram} (DDS {dds_b:.2f}, coef {coef_b:.2f}) [ESTIMATED]",
                    "Pmod pins": f"{pins} of {RES['IO (Pmod)']}",
                    "Direct FIR at sps 100": f"{dsp['direct'][list(spss).index(100)]} DSP48 -> does not fit"},
                   "FPGA resource estimate of the transmitter (ESTIMATED from operation counts, to be replaced by "
                   "Vivado utilization): DSP48 slices for the two RRC FIR branches, mixer and gain for three FIR "
                   "architectures versus samples per symbol, block RAM versus DDS table size, and the baseline use.", (2, 2))
    for a, c in zip(arch, (T.VERMILION, T.ORANGE, T.BLUE)):
        ax[0].plot(spss, dsp[a], "o-", color=c, markersize=3.5, label=a)
    ax[0].axhline(RES["DSP48E1"], color=T.GREY, linestyle="--", label="available (240)")
    ax[0].axvline(params.SAMPLES_PER_SYMBOL, color=T.GREY, linestyle=":")
    ax[0].set(xscale="log", yscale="log", xlabel="Samples per symbol", ylabel="DSP48E1",
              title=f"DSP48 at f_clk = {f_clk / 1e6:g} MHz")
    T.legend(ax[0], loc="upper left")
    ax[1].plot(addr, bram, "o-", color=T.GREEN, markersize=3.5, label="DDS + coefficients")
    ax[1].axhline(RES["BRAM36"], color=T.GREY, linestyle="--", label="available (135)")
    ax[1].axvline(params.FPGA_NCO_LUT_ADDR_BITS, color=T.GREY, linestyle=":")
    ax[1].set(yscale="log", xlabel="DDS LUT address bits A", ylabel="BRAM36", title="Block RAM vs DDS table")
    T.legend(ax[1], loc="upper left")
    fss = np.array([25, 50, 100, 150, 200, 250]) * 1e6
    for fc_, c in zip(cfg.FPGA_CLOCK_OPTIONS_HZ, (T.BLUE, T.GREEN, T.PURPLE)):
        ax[2].plot(fss / 1e6, [dsp_estimate(fs, fc_, int(round(fs / RS))) for fs in fss], "o-", color=c,
                   markersize=3.5, label=f"f_clk {fc_ / 1e6:g} MHz")
    ax[2].set(xlabel="Fs (MSa/s), Rs fixed", ylabel="DSP48E1", title="Polyphase DSP48 vs Fs")
    T.legend(ax[2], loc="upper left")
    ax[3].barh(range(len(util)), list(util.values()), color=T.BLUE)
    ax[3].set_yticks(range(len(util)), list(util.keys()))
    ax[3].set(xlabel="Utilization (%)", title="Baseline utilization [ESTIMATED]", xlim=(0, 100))
    return fig


def io_window_ns(fs, timing=None):
    """Data-valid window at the DAC pins per clock period (ns), ESTIMATED."""
    t = cfg.IO_TIMING_NS if timing is None else timing
    period = 1e9 / fs
    return period - (t["skew"] + t["pmod_rc_rise"])


def page_fpga_timing(d, page):
    fss = np.linspace(25e6, 300e6, 56)
    f_dsp = 257e6
    par = {fc_: [int(np.ceil(fs / fc_)) for fs in fss] for fc_ in cfg.FPGA_CLOCK_OPTIONS_HZ}
    prof = cfg.DAC_PROFILES
    fig, ax = page({"Clock options": ", ".join(f"{v / 1e6:g} MHz" for v in cfg.FPGA_CLOCK_OPTIONS_HZ),
                    "I/O estimate": f"skew {cfg.IO_TIMING_NS['skew']} ns, Pmod rise {cfg.IO_TIMING_NS['pmod_rc_rise']} ns",
                    "Level": "UNVERIFIED (no Vivado timing report, no board measurement)",
                    "DAC setup / hold": "from datasheets (UNKNOWN where not given)"},
                   {"DSP48 Fmax (-1)": f"{f_dsp / 1e6:g} MHz [DATASHEET]",
                    "Baseline Fs / clock": f"{FS_ / 1e6:g} / {params.FPGA_CLOCK_HZ / 1e6:g} MHz ({params.FPGA_CLOCK_HZ / FS_:g} clocks/sample)",
                    "Window @ baseline": f"{io_window_ns(FS_):.1f} ns of {1e9 / FS_:.0f} ns [ESTIMATED]",
                    **{f"{n} t_s + t_h": ("UNKNOWN" if p["setup_hold_ns"] is None else f"{sum(p['setup_hold_ns']):.1f} ns")
                       for n, p in prof.items()},
                    "Max Fs (window >= t_s+t_h)": f"{1e3 / (cfg.IO_TIMING_NS['skew'] + cfg.IO_TIMING_NS['pmod_rc_rise'] + 2.5):.0f} MSa/s [ESTIMATED]"},
                   "Timing and throughput (UNVERIFIED). Left: samples per clock the datapath must process in parallel "
                   "for a given Fs and fabric clock. Right: data-valid window at the DAC input versus Fs (clock period "
                   "minus skew and the Pmod edge time) against the setup + hold the DAC needs.", (1, 2))
    for (fc_, p), c in zip(par.items(), (T.BLUE, T.GREEN, T.PURPLE)):
        ax[0].step(fss / 1e6, p, where="post", color=c, label=f"f_clk {fc_ / 1e6:g} MHz")
    ax[0].axvline(FS_ / 1e6, color=T.GREY, linestyle="--", label="baseline Fs")
    ax[0].set(xlabel="Fs (MSa/s)", ylabel="Samples per clock", title="Required datapath parallelism")
    T.legend(ax[0], loc="upper left")
    ax[1].plot(fss / 1e6, [io_window_ns(fs) for fs in fss], color=T.BLUE, label="data-valid window")
    for (n, p), c in zip(prof.items(), (T.ORANGE, T.GREEN, T.PURPLE, T.VERMILION)):
        if p["setup_hold_ns"] is not None:
            ax[1].axhline(sum(p["setup_hold_ns"]), color=c, linestyle=":", label=f"{n} t_s + t_h")
    ax[1].axvline(FS_ / 1e6, color=T.GREY, linestyle="--")
    ax[1].set(xlabel="Fs (MSa/s)", ylabel="ns", title="Interface timing margin [ESTIMATED]", ylim=(-5, 40))
    T.legend(ax[1], loc="upper right")
    return fig


def page_interface_matrix(d, page):
    prof = cfg.DAC_PROFILES
    cols = ["Data + clk pins", "Fits 2 Pmods (16)", "Fits 4 Pmods (32)", f"Fs {FS_ / 1e6:g} <= Fs_max", "3.3 V CMOS input",
            "Setup/hold known", f"Timing @ {FS_ / 1e6:g} MSa/s"]
    win = io_window_ns(FS_)
    # 1 = OK, 0 = no, 0.5 = UNVERIFIED / UNKNOWN
    rows, text = [], []
    for n, p in prof.items():
        pins = p["data_pins"] + p["ports"]
        sh = p["setup_hold_ns"]
        timing = 0.5 if sh is None else (0.5 if win > sum(sh) else 0)
        r = [1, int(pins <= 16), int(pins <= 32), int(FS_ <= p["fs_max"]), 1, 0.5 if sh is None else 1, timing]
        t = [str(pins), "yes" if pins <= 16 else "no", "yes" if pins <= 32 else "no",
             f"{p['fs_max'] / 1e6:g} MSa/s", "yes [DS]", "UNKNOWN" if sh is None else f"{sh[0]}/{sh[1]} ns",
             "UNVERIFIED" if timing == 0.5 else "no"]
        rows.append(r)
        text.append(t)
    z = np.array(rows, float)
    fig, ax = page({"Board": f"{params.FPGA_BOARD}, {params.FPGA_PMOD_PORTS} Pmod ports x 8 I/O, {params.FPGA_IO_STANDARD}",
                    "Baseline": f"{FS_ / 1e6:g} MSa/s, {params.DAC_BITS} bit",
                    "Colours": "green OK, yellow UNVERIFIED / UNKNOWN, red not feasible",
                    "Sources": "DAC datasheets (03_References/02_Datasheets/02_PCB_Analog/01_DAC)"},
                   {"Data-valid window": f"{win:.1f} ns @ {FS_ / 1e6:g} MSa/s [ESTIMATED]",
                    "Pins needed (single DAC)": f"{params.FPGA_DAC_INTERFACE_PINS} (12 data + clk)",
                    "Dual DACs": "24 data pins: 3-4 Pmods or interleaved"},
                   "FPGA-DAC interface feasibility matrix for the four DAC candidates: pin count against the Pmod "
                   "headers, update rate, logic level, and whether the setup/hold time fits the estimated data-valid "
                   "window at 100 MSa/s. Timing stays UNVERIFIED until a board measurement or Vivado I/O timing exists.",
                   (1, 1))
    from matplotlib.colors import ListedColormap
    ax[0].imshow(z, cmap=ListedColormap(["#e8a39a", "#f2dc8c", "#a8d5a2"]), vmin=0, vmax=1, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax[0].text(j, i, text[i][j], ha="center", va="center", fontsize=7.5)
    ax[0].set_xticks(range(len(cols)), cols, rotation=15, ha="right", fontsize=7)
    ax[0].set_yticks(range(len(prof)), list(prof))
    ax[0].grid(False)
    ax[0].set_title("Interface feasibility")
    return fig


FS_ = params.SAMPLE_RATE
RS = params.SYMBOL_RATE

PAGES += [
    ("FPGA Feasibility", "Resource estimate: DSP48, BRAM, I/O (ESTIMATED)", page_fpga_resources),
    ("FPGA Feasibility", "Timing and throughput (UNVERIFIED)", page_fpga_timing),
    ("FPGA Feasibility", "FPGA-DAC interface feasibility matrix", page_interface_matrix),
]
