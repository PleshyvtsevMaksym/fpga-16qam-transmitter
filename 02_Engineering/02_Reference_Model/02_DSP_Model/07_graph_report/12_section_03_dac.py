"""
Report section 03 — physical DAC: quantization, nonlinearity, offset/gain, clock jitter,
phase noise, zero-order hold, glitches, settling, output noise, electrical output and the
complete DAC comparison, each followed by its parameter studies.

Isolated studies feed the ideal floating-point IF (no FPGA quantization, no double counting)
into a DAC with only the studied impairment on; end-to-end curves use the bit-true FPGA and
every other parameter at baseline, measured at the output load.
"""

from importlib import import_module

import numpy as np

import params

_dac = import_module("03_physical_dac")
_old = import_module("07_graph_report.03_report_figures")
_eng = import_module("07_graph_report.05_sweep_engine")
_page = import_module("07_graph_report.02_report_page")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant

FS, FC, RS = params.SAMPLE_RATE, params.IF_FREQUENCY, params.SYMBOL_RATE
M = params.ANALOG_OVERSAMPLING
FS_A = M * FS
BW = params.RF_CHANNEL_BW_HZ
IDEAL = _eng.DAC_IDEAL
EVM_T = T.EVM_TARGET


def iso(**settings):
    """Ideal DAC plus the named impairment settings."""
    return {**IDEAL, **settings}


def _mask(shift_db=0.0):
    if params.CLOCK_PHASE_NOISE_DBC_HZ is None:
        return None
    return [v + shift_db for v in params.CLOCK_PHASE_NOISE_DBC_HZ]


def _mask_jitter(levels, f_low, f_high, clock=FS):
    """RMS timing jitter (s) of an L(f) mask integrated from f_low to f_high (log interpolation)."""
    offsets = np.asarray(params.CLOCK_PHASE_NOISE_OFFSETS_HZ, dtype=float)
    f = np.logspace(np.log10(f_low), np.log10(f_high), 3000)
    level = np.interp(np.log10(f), np.log10(offsets), levels)
    s_phi = 2 * 10 ** (level / 10)
    return float(np.sqrt(np.sum((s_phi[1:] + s_phi[:-1]) / 2 * np.diff(f))) / (2 * np.pi * clock))


def _band_dbfs(f_mhz, p, lo, hi):
    band = (f_mhz >= lo / 1e6) & (f_mhz <= hi / 1e6)
    df = (f_mhz[1] - f_mhz[0]) * 1e6
    return float(10 * np.log10(np.sum(10 ** (p[band] / 10)) * df + 1e-300))


def _ser(results, key):
    return _eng.series(results, key)


# ------------------------------------------------------------------ 01 quantization

def page_quant_basics(d, page):
    e = d["engine"]
    dac, _ = e.hardware("ideal", **iso(dac_bits=params.DAC_BITS))
    x = e.source("ideal")["if_samples"]
    q = dac["quantized"]
    fsc = dac["full_scale"]
    lsb = 2 * fsc / 2 ** params.DAC_BITS
    err = q - x
    f, p_err = T.psd(err, FS, fsc)
    theory = 10 * np.log10((lsb ** 2 / 12) / (FS / 2) / (fsc ** 2 / 2))
    ramp = np.linspace(-6 * lsb, 6 * lsb, 400)
    fig, ax = page(relevant("dac"), {
        "LSB": f"{lsb:.4e} (= 2 FS / 2^N)",
        "Error RMS": f"{np.std(err) / lsb:.4f} LSB (0.2887)",
        "SQNR": f"{_eng.snr_db(x, q):.2f} dB {T.in_band(FS / 2)}",
        "Noise floor": f"{np.median(p_err):.1f} dBFS/Hz",
        "Theory floor": f"{theory:.1f} dBFS/Hz",
        "Input": "ideal IF (no FPGA codes)",
    }, "Quantization staircase near zero, the quantization error of the ideal IF, its histogram in LSB "
       "and the error PSD against the uniform-noise level (LSB^2/12 over Fs/2). DAC_BITS sets the LSB and "
       "therefore the quantization noise floor.", (2, 2))
    ax[0].plot(ramp / lsb, _dac.quantize_dac(ramp, params.DAC_BITS, fsc) / lsb, color=T.BLUE, label="quantized")
    ax[0].plot(ramp / lsb, ramp / lsb, ":", color=T.GREY, label="ideal")
    ax[0].set(xlabel="Input (LSB)", ylabel="Output (LSB)", title="Staircase")
    n = np.arange(d["start"], d["start"] + 300)
    ax[1].plot(n / FS * 1e6, err[n] / lsb, color=T.PURPLE, linewidth=0.7)
    ax[1].set(xlabel="Time (us)", ylabel="Error (LSB)", title="Quantization error")
    ax[2].hist(err / lsb, bins=60, density=True, color=T.GREEN)
    ax[2].axhline(1, color=T.IDEAL, linestyle=":", label="uniform")
    ax[2].set(xlabel="Error (LSB)", ylabel="Density", title="Error histogram")
    ax[3].plot(f, p_err, color=T.PURPLE, linewidth=0.6, label="error PSD")
    ax[3].axhline(theory, color=T.IDEAL, linestyle="--", label="LSB^2/12 over Fs/2")
    T.psd_axes(ax[3], "Quantization noise PSD", theory - 20, theory + 20, (0, FS / 2e6))
    for a in ax:
        T.legend(a)
    return fig


def page_quant_bits(d, page):
    e = d["engine"]
    bits = cfg.DAC_BITS
    snr, evm_s, floor, load = [], [], [], []
    x = e.source("ideal")["if_samples"]
    for b in bits:
        dac, _ = e.hardware("ideal", **iso(dac_bits=b))
        snr.append(_eng.snr_db(x, dac["quantized"]))
        m = e.point("ideal", at="static", **iso(dac_bits=b))
        evm_s.append(m["evm"])
        f, p = T.psd(dac["quantized"] - x, FS, dac["full_scale"])
        floor.append(float(np.median(p)))
        ml = e.point("fpga", at="load", dac_bits=b)
        load.append(np.nan if ml is None else ml["evm"])
    papr = 10 * np.log10(np.max(x ** 2) / np.mean(x ** 2))
    b_arr = np.array(bits)
    theory_snr = 6.02 * b_arr + 1.76 - (papr - 3.01)
    theory_floor = -6.02 * b_arr - 1.76 - 10 * np.log10(FS / 2)
    b0 = params.DAC_BITS
    fig, ax = page({"DAC bits": f"{bits[0]} ... {bits[-1]}", "Back-off": f"{params.DAC_BACKOFF_DB:g} dB",
                    "Isolated": "ideal IF, other DAC effects off", "Load": "bit-true FPGA, full chain",
                    "Signal PAPR": f"{papr:.2f} dB"},
                   {**T.sweep_values("SQNR", bits, snr, "dB", b0),
                    **T.sweep_values("EVM (DAC)", bits, evm_s, "%", b0),
                    **T.sweep_values("EVM load", bits, load, "%", b0, EVM_T),
                    **T.sweep_values("Floor", bits, floor, "dBFS/Hz", b0)},
                   "DAC resolution sweep. Isolated curves use the ideal IF and only quantization (no FPGA code "
                   "rounding counted twice); the load curve uses the bit-true FPGA whose codes have DAC_BITS width. "
                   "The resolution sets the quantization noise floor, SQNR and EVM.", (2, 2))
    T.plot_sweep(ax[0], bits, snr, baseline=b0, xlabel="DAC bits", ylabel="SQNR (dB)", title="SQNR (isolated)",
                 label="simulated")
    ax[0].plot(bits, theory_snr, ":", color=T.IDEAL, label="6.02N + 1.76 - (PAPR - 3.01)")
    T.plot_sweep(ax[1], bits, floor, baseline=b0, xlabel="DAC bits", ylabel="dBFS/Hz",
                 title="Noise floor (isolated)", color=T.PURPLE, label="simulated")
    ax[1].plot(bits, theory_floor, ":", color=T.IDEAL, label="LSB^2/12 over Fs/2")
    T.plot_sweep(ax[2], bits, evm_s, baseline=b0, xlabel="DAC bits", ylabel="EVM (%)",
                 title="EVM at the DAC (isolated)", color=T.GREEN)
    T.plot_sweep(ax[3], bits, load, baseline=b0, xlabel="DAC bits", ylabel="EVM (%)",
                 title="EVM at the load (end to end)", color=T.VERMILION, target=EVM_T,
                 target_label=T.EVM_LABEL)
    for a in ax:
        T.legend(a)
    return fig


def page_quant_backoff(d, page):
    e = d["engine"]
    backoffs = cfg.DAC_BACKOFF_DB
    x = e.source("ideal")["if_samples"]
    clipped, power, snr, evm = [], [], [], []
    for bo in backoffs:
        fsc = _dac.compute_full_scale(x, bo)
        clipped.append(100 * float(np.max(np.abs(x))) / fsc)
        m = e.point("ideal", at="static", **iso(dac_bits=params.DAC_BITS, dac_backoff_db=bo))
        power.append(m["channel_dbfs"])
        dac, _ = e.hardware("ideal", **iso(dac_bits=params.DAC_BITS, dac_backoff_db=bo))
        snr.append(_eng.snr_db(x, dac["quantized"]))
        evm.append(m["evm"])
    b0 = params.DAC_BACKOFF_DB
    fig, ax = page({"Back-off": f"{backoffs[0]} ... {backoffs[-1]} dB (>= 0)",
                    "DAC bits": f"{params.DAC_BITS}", "Isolated": "ideal IF, quantization only"},
                   {**T.sweep_values("Peak/FS", backoffs, clipped, "%", b0),
                    **T.sweep_values("Channel", backoffs, power, "dBFS", b0),
                    **T.sweep_values("SNR", backoffs, snr, "dB", b0),
                    **T.sweep_values("EVM", backoffs, evm, "%", b0)},
                   "DAC back-off sweep: signal peak placed below the DAC full scale. The model accepts only "
                   "back-off >= 0, so clipping cannot occur; every dB of back-off lowers the signal power against "
                   "the fixed quantization noise (about 1 dB SNR per dB).", (2, 2))
    T.plot_sweep(ax[0], backoffs, np.array(clipped, float), baseline=b0, xlabel="Back-off (dB)",
                 ylabel="Peak / full scale (%)", title="Used code range", color=T.VERMILION)
    T.plot_sweep(ax[1], backoffs, power, baseline=b0, xlabel="Back-off (dB)", ylabel="dBFS",
                 title="Channel power", color=T.BLUE)
    T.plot_sweep(ax[2], backoffs, snr, baseline=b0, xlabel="Back-off (dB)", ylabel="SNR (dB)",
                 title="SNR vs ideal IF", color=T.GREEN)
    T.plot_sweep(ax[3], backoffs, evm, baseline=b0, xlabel="Back-off (dB)", ylabel="EVM (%)",
                 title="EVM", color=T.PURPLE)
    for a in ax:
        T.legend(a)
    return fig


def page_quant_heatmap(d, page):
    e = d["engine"]
    bits, backoffs = cfg.HEATMAP_DAC_BITS, cfg.HEATMAP_BACKOFF_DB
    z = _ser(_eng.sweep_2d(backoffs, bits, lambda bo, b: e.point(
        "ideal", at="static", **iso(dac_bits=b, dac_backoff_db=bo))), "evm")
    base = (bits.index(params.DAC_BITS), backoffs.index(params.DAC_BACKOFF_DB)) \
        if params.DAC_BITS in bits and params.DAC_BACKOFF_DB in backoffs else None
    fig, ax = page({"DAC bits": f"{bits[0]} ... {bits[-1]}", "Back-off": f"{backoffs[0]} ... {backoffs[-1]} dB",
                    "Isolated": "ideal IF, quantization only", "VSA": "at Fs"},
                   {"Baseline": "-" if base is None else f"{z[base]:.3f} %", "Min": f"{np.nanmin(z):.3f} %",
                    "Max": f"{np.nanmax(z):.3f} %"},
                   "EVM for every DAC resolution and back-off pair (quantization only). Resolution sets the "
                   "noise floor, back-off lowers the signal level against it (no clipping: back-off >= 0).", (1, 1))
    T.heatmap(ax[0], z, [f"{b:g}" for b in backoffs], [str(b) for b in bits], title="EVM (%); red box = baseline",
              xlabel="Back-off (dB)", ylabel="DAC bits", unit="%", baseline=base, fig=fig, fmt_cell="{:.2f}",
              reverse=True)
    return fig


# ------------------------------------------------------------------ 02 nonlinearity

def page_nonlinearity_basics(d, page):
    fsc = d["full_scale"]
    u = np.linspace(-1, 1, 801) * fsc
    y = _dac.apply_dac_nonlinearity(u, fsc, params.DAC_HD2_DBC, params.DAC_HD3_DBC,
                                    params.DAC_HD_TEST_LEVEL_DBFS)
    res = (y - u) / fsc
    e = d["engine"]
    dac, _ = e.hardware("ideal", **iso(dac_hd2_dbc=params.DAC_HD2_DBC, dac_hd3_dbc=params.DAC_HD3_DBC))
    x = e.source("ideal")["if_samples"]
    f, p_lin = T.psd(x, FS, dac["full_scale"])
    _, p_nl = T.psd(dac["static"], FS, dac["full_scale"])
    m = e.point("ideal", at="static", **iso(dac_hd2_dbc=params.DAC_HD2_DBC, dac_hd3_dbc=params.DAC_HD3_DBC))
    fig, ax = page(relevant("dac"), {
        "Residual peak": f"{np.max(np.abs(res)) * 100:.4f} % FS",
        "HD2 (modulated)": T.fmt(m["hd2"], "dBc", 4),
        "HD3 (modulated)": T.fmt(m["hd3"], "dBc", 4),
        "HD2 / HD3 spec": f"{params.DAC_HD2_DBC} / {params.DAC_HD3_DBC} dBc (sine)",
        "EVM (isolated)": T.evm_text(m['evm']),
    }, "Static DAC transfer curve with the HD2/HD3 nonlinearity, its residual from a straight line, and "
       "the spectrum before/after with the harmonic bands 2fc and 3fc. HD2/HD3 set the square and cube "
       "terms of the transfer curve.", (2, 2))
    ax[0].plot(u / fsc, y / fsc, color=T.BLUE)
    ax[0].plot(u / fsc, u / fsc, ":", color=T.GREY)
    ax[0].set(xlabel="Input / FS", ylabel="Output / FS", title="Transfer curve")
    ax[1].plot(u / fsc, res * 100, color=T.PURPLE)
    ax[1].set(xlabel="Input / FS", ylabel="Residual (% FS)", title="Nonlinear residual")
    ax[2].plot(f, p_nl, color=T.BLUE, linewidth=0.6, label="with HD2/HD3")
    ax[2].plot(f, p_lin, color=T.IDEAL, linewidth=0.5, label="linear")
    T.psd_axes(ax[2], "Spectrum 0 ... Fs/2", -200, np.max(p_nl) + 10, (0, FS / 2e6))
    for k in (2, 3):
        for a in ax[2:]:
            a.axvspan((k * FC - k * BW / 2) / 1e6, (k * FC + k * BW / 2) / 1e6, color=T.ORANGE, alpha=0.25)
    ax[3].plot(f, p_nl, color=T.BLUE, linewidth=0.6, label="with HD2/HD3")
    ax[3].plot(f, p_lin, color=T.IDEAL, linewidth=0.5, label="linear")
    T.psd_axes(ax[3], "Harmonic bands (shaded k fc +- k BW/2)", -200, np.max(p_nl) + 10, (8, 18))
    for a in ax:
        T.legend(a, loc="upper right")
    return fig


def page_nonlinearity_sweeps(d, page):
    e = d["engine"]
    hd = cfg.HD_SWEEP_DBC
    r2 = [e.point("ideal", at="static", **iso(dac_hd2_dbc=v)) for v in hd]
    r3 = [e.point("ideal", at="static", **iso(dac_hd3_dbc=v)) for v in hd]
    l3 = [e.point("fpga", at="load", dac_hd3_dbc=v) for v in hd]
    backs = [0, 3, 6, 9, 12]
    rb = [e.point("ideal", at="static", **iso(dac_hd2_dbc=params.DAC_HD2_DBC, dac_hd3_dbc=params.DAC_HD3_DBC,
                                              dac_backoff_db=b)) for b in backs]
    fig, ax = page({"HD sweep": f"{hd[0]} ... {hd[-1]} dBc (spec, sine at test level)",
                    "HD test level": f"{params.DAC_HD_TEST_LEVEL_DBFS:g} dBFS",
                    "Isolated": "ideal IF, only the swept term", "Load": "full chain (HD3 sweep)",
                    "Back-off sweep": "0 ... 12 dB, baseline HD2/HD3"},
                   {**T.sweep_values("HD2 meas.", hd, _ser(r2, "hd2"), "dBc", params.DAC_HD2_DBC),
                    **T.sweep_values("HD3 meas.", hd, _ser(r3, "hd3"), "dBc", params.DAC_HD3_DBC),
                    **T.sweep_values("EVM load(HD3)", hd, _ser(l3, "evm"), "%", params.DAC_HD3_DBC, EVM_T),
                    **T.sweep_values("Spur load(HD3)", hd, _ser(l3, "spur_dbc"), "dBc", params.DAC_HD3_DBC)},
                   "HD2 and HD3 datasheet values swept one at a time (modulated-signal harmonic power measured in "
                   "k * BW around k * fc), EVM, emissions at the load and distortion versus back-off. The datasheet "
                   "values are single-tone; the modulated harmonic power differs from them by the signal statistics.",
                   (2, 2))
    T.plot_sweep(ax[0], hd, _ser(r2, "hd2"), xlabel="Spec (dBc)", ylabel="Measured (dBc)",
                 title="Harmonic power (isolated)", label="HD2", baseline=params.DAC_HD2_DBC)
    ax[0].plot(hd, _ser(r3, "hd3"), "s-", color=T.ORANGE, markersize=3, label="HD3")
    ax[0].plot(hd, hd, ":", color=T.GREY, label="y = x (sine spec)")
    T.plot_sweep(ax[1], hd, _ser(r2, "evm"), xlabel="Spec (dBc)", ylabel="EVM (%)", title="EVM (isolated)",
                 label="HD2 swept")
    ax[1].plot(hd, _ser(r3, "evm"), "s-", color=T.ORANGE, markersize=3, label="HD3 swept")
    T.tidy_y(ax[1], np.r_[_ser(r2, "evm"), _ser(r3, "evm")])
    T.plot_sweep(ax[2], hd, _ser(l3, "evm"), xlabel="HD3 spec (dBc)", ylabel="EVM (%)",
                 title="HD3 end to end", color=T.VERMILION, label="EVM at load", baseline=params.DAC_HD3_DBC)
    T.twin(ax[2], hd, _ser(l3, "spur_dbc"), "Worst spurious (dBc)", "worst spur (load)", color=T.GREEN,
           loc="center left")
    T.plot_sweep(ax[3], backs, _ser(rb, "hd2"), xlabel="Back-off (dB)", ylabel="Measured (dBc)",
                 title="Distortion vs back-off (isolated)", label="HD2", baseline=params.DAC_BACKOFF_DB)
    ax[3].plot(backs, _ser(rb, "hd3"), "s-", color=T.ORANGE, markersize=3, label="HD3")
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


# ------------------------------------------------------------------ 03 offset / gain

def _uncorrected(m, ref_symbols, base_sync):
    """EVM without the VSA adaptive gain/phase correction (fixed reference correction only)."""
    g = m["sync"]["gain"] / base_sync["gain"]
    phi = np.deg2rad(m["sync"]["phase_deg"] - base_sync["phase_deg"])
    raw = m["symbols"] * g * np.exp(1j * phi)
    return float(100 * np.sqrt(np.mean(np.abs(raw - ref_symbols) ** 2) / np.mean(np.abs(ref_symbols) ** 2)))


def page_offset_gain(d, page):
    e = d["engine"]
    ref = e.source("ideal")["normalized_symbols"]
    base = e.point("ideal", at="static", measure={"keep_symbols": True}, **IDEAL)
    off, gain = cfg.OFFSET_SWEEP_PCT, cfg.GAIN_SWEEP_PCT
    r_off = [e.point("ideal", at="static", measure={"keep_symbols": True},
                     **iso(dac_offset_error_pct_fsr=v)) for v in off]
    r_gain = [e.point("ideal", at="static", measure={"keep_symbols": True},
                      **iso(dac_gain_error_pct_fsr=v)) for v in gain]
    fsc = d["full_scale"]
    dc = [100 * m["dc"] / (2 * fsc) for m in r_off]
    amp = [100 * (m["vrms"] / base["vrms"] - 1) for m in r_gain]
    unc = [_uncorrected(m, ref, base["sync"]) for m in r_gain]
    unc_off = [_uncorrected(m, ref, base["sync"]) for m in r_off]
    fig, ax = page({"Offset sweep": f"{off[0]} ... {off[-1]} % FSR", "Gain sweep": f"{gain[0]} ... {gain[-1]} % FSR",
                    "Baseline": f"{params.DAC_OFFSET_ERROR_PCT_FSR} / {params.DAC_GAIN_ERROR_PCT_FSR} % FSR",
                    "Isolated": "ideal IF, only the swept error", "Uncorrected EVM": "VSA gain/phase fixed to ideal DAC"},
                   {**T.sweep_values("DC", off, dc, "% FSR", params.DAC_OFFSET_ERROR_PCT_FSR),
                    **T.sweep_values("Amplitude", gain, amp, "%", params.DAC_GAIN_ERROR_PCT_FSR),
                    **T.sweep_values("EVM corr.", gain, _ser(r_gain, "evm"), "%", params.DAC_GAIN_ERROR_PCT_FSR),
                    **T.sweep_values("EVM uncorr.", gain, unc, "%", params.DAC_GAIN_ERROR_PCT_FSR)},
                   "Offset and gain error swept separately: measured DC component, output amplitude change, and EVM "
                   "with (corrected) and without (uncorrected) the VSA gain/phase correction. Offset shifts the "
                   "transfer curve, gain error scales it.", (2, 2))
    T.plot_sweep(ax[0], off, dc, baseline=params.DAC_OFFSET_ERROR_PCT_FSR, xlabel="Offset error (% FSR)",
                 ylabel="Measured DC (% FSR)", title="Offset -> DC component", label="measured")
    ax[0].plot(off, off, ":", color=T.GREY, label="y = x")
    T.plot_sweep(ax[1], gain, amp, baseline=params.DAC_GAIN_ERROR_PCT_FSR, xlabel="Gain error (% FSR)",
                 ylabel="RMS change (%)", title="Gain error -> amplitude", color=T.GREEN)
    T.plot_sweep(ax[2], gain, _ser(r_gain, "evm"), baseline=params.DAC_GAIN_ERROR_PCT_FSR,
                 xlabel="Gain error (% FSR)", ylabel="EVM (%)", title="Gain error: EVM", label="corrected")
    ax[2].plot(gain, unc, "s--", color=T.VERMILION, markersize=3, label="uncorrected")
    T.tidy_y(ax[2], np.r_[_ser(r_gain, "evm"), np.asarray(unc, float)])
    T.plot_sweep(ax[3], off, _ser(r_off, "evm"), baseline=params.DAC_OFFSET_ERROR_PCT_FSR,
                 xlabel="Offset error (% FSR)", ylabel="EVM (%)", title="Offset: EVM", label="corrected")
    ax[3].plot(off, unc_off, "s--", color=T.VERMILION, markersize=3, label="uncorrected")
    T.tidy_y(ax[3], np.r_[_ser(r_off, "evm"), np.asarray(unc_off, float)])
    for a in ax:
        T.legend(a)
    return fig


def page_offset_gain_basics(d, page):
    e = d["engine"]
    fsc = d["full_scale"]
    u = np.linspace(-1, 1, 201) * fsc
    y = _dac.apply_offset_gain_error(u, fsc, params.DAC_OFFSET_ERROR_PCT_FSR, params.DAC_GAIN_ERROR_PCT_FSR)
    dac, _ = e.hardware("ideal", **iso(dac_offset_error_pct_fsr=params.DAC_OFFSET_ERROR_PCT_FSR,
                                       dac_gain_error_pct_fsr=params.DAC_GAIN_ERROR_PCT_FSR))
    x = e.source("ideal")["if_samples"]
    f, p = T.psd(dac["static"], FS, dac["full_scale"])
    _, p0 = T.psd(x, FS, dac["full_scale"])
    levels = np.linspace(0.1, 1, 10)
    out = [np.ptp(_dac.apply_offset_gain_error(a * u, fsc, params.DAC_OFFSET_ERROR_PCT_FSR,
                                               params.DAC_GAIN_ERROR_PCT_FSR)) / np.ptp(a * u) for a in levels]
    fig, ax = page(relevant("dac"), {
        "DC offset": f"{np.mean(dac['static'] - x) / fsc * 100:.4f} % FS",
        "Gain": f"{np.std(dac['static']) / np.std(x):.5f}",
        "DC line": f"{p[0]:.1f} dBFS/Hz",
    }, "Transfer curve error with the baseline offset and gain error, the DC line in the spectrum and the "
       "output/input amplitude ratio versus level. Offset adds a constant, gain error scales every level.",
        (1, 3))
    ax[0].plot(u / fsc, (y - u) / fsc * 100, color=T.BLUE)
    ax[0].set(xlabel="Input / FS", ylabel="Output - input (% FS)", title="Transfer error")
    ax[1].plot(f, p, color=T.BLUE, linewidth=0.6, label="with offset/gain")
    ax[1].plot(f, p0, color=T.IDEAL, linewidth=0.5, label="ideal")
    T.psd_axes(ax[1], "Spectrum near DC", -200, np.max(p) + 10, (0, 8))
    ax[2].plot(levels, out, "o-", color=T.GREEN, markersize=3)
    ax[2].set(xlabel="Input amplitude / FS", ylabel="Output / input", title="Gain vs amplitude")
    T.tidy_y(ax[2], out)
    T.legend(ax[1])
    return fig


# ------------------------------------------------------------------ 04 clock jitter

def _jitter_theory(x, sigma, evm0):
    p_err = sigma ** 2 * FS ** 2 * np.mean(np.diff(x) ** 2)
    es_n0 = np.mean(x ** 2) / (p_err / (FS / 2) * RS)
    return 100 * np.sqrt((evm0 / 100) ** 2 + 1 / es_n0), 10 * np.log10(np.mean(x ** 2) / p_err)


def page_jitter_basics(d, page):
    e = d["engine"]
    sigma = cfg.JITTER_STUDY_S
    dac, _ = e.hardware("ideal", **iso(clock_jitter_rms=sigma))
    s, c = dac["static"], dac["clocked"]
    err = c - s
    step = np.diff(s, prepend=0.0)
    ok = np.abs(step) > 1e-3 * np.max(np.abs(step))
    dt = -err[ok] / (step[ok] * FS)
    f, p = T.psd(err, FS, dac["full_scale"])
    n = np.arange(d["start"], d["start"] + 300)
    fig, ax = page({"Study jitter": f"{sigma * 1e12:g} ps RMS (baseline: {T.fmt(params.CLOCK_JITTER_RMS, 's')})",
                    "Isolated": "ideal IF, white jitter only", "Model": "e[n] = -(x[n]-x[n-1]) dt[n] Fs"},
                   {"Recovered dt RMS": f"{np.std(dt) * 1e12:.3f} ps",
                    "SNR (jitter)": f"{_eng.snr_db(s, c):.1f} dB {T.in_band(FS / 2)}",
                    "Sine formula": f"{-20 * np.log10(2 * np.pi * FC * sigma):.1f} dB at fc",
                    "Error floor": f"{np.median(p):.1f} dBFS/Hz"},
                   "Clock jitter study at a fixed RMS jitter: error waveform, error against the sample-to-sample step "
                   "(slope = timing error), recovered timing-error histogram and the jitter-error PSD. Jitter moves "
                   "the update instants; the error grows with the signal slope.", (2, 2))
    ax[0].plot(n / FS * 1e6, err[n], color=T.PURPLE, linewidth=0.7)
    ax[0].set(xlabel="Time (us)", ylabel="Error (FS)", title="Jitter error")
    ax[1].plot(step[:20000] * FS, err[:20000], ".", markersize=1, color=T.BLUE)
    ax[1].set(xlabel="Step x[n]-x[n-1] times Fs (1/s)", ylabel="Error (FS)", title="Error vs slope")
    ax[2].hist(dt * 1e12, bins=80, density=True, color=T.GREEN, label="recovered dt")
    g = np.linspace(-4, 4, 200) * sigma
    ax[2].plot(g * 1e12, np.exp(-g ** 2 / (2 * sigma ** 2)) / (sigma * 1e12 * np.sqrt(2 * np.pi)), color=T.IDEAL,
               label="Gaussian, set sigma")
    ax[2].set(xlabel="Timing error (ps)", ylabel="Density", title="Timing error", xlim=(-5 * sigma * 1e12, 5 * sigma * 1e12))
    ax[3].plot(f, p, color=T.PURPLE, linewidth=0.6)
    T.psd_axes(ax[3], "Jitter error PSD", np.median(p) - 20, np.max(p) + 10, (0, FS / 2e6))
    for a in ax:
        T.legend(a)
    return fig


def page_jitter_sweeps(d, page):
    e = d["engine"]
    sig = cfg.JITTER_SWEEP_S
    x = e.source("ideal")["if_samples"]
    evm0 = e.point("ideal", at="clocked", **IDEAL)["evm"]
    r = [e.point("ideal", at="clocked", **iso(clock_jitter_rms=float(s))) for s in sig]
    snr = [_eng.snr_db(e.hardware("ideal", **iso(clock_jitter_rms=float(s)))[0]["static"],
                       e.hardware("ideal", **iso(clock_jitter_rms=float(s)))[0]["clocked"]) for s in sig]
    th_evm, th_snr = zip(*[_jitter_theory(x, s, evm0) for s in sig])
    load = [e.point("fpga", at="load", clock_jitter_rms=float(s), clock_phase_noise_offsets_hz=None,
                    clock_phase_noise_dbc_hz=None) for s in sig]
    fifs = cfg.JITTER_IF_SWEEP_HZ
    s_if = 100e-12
    snr_if = []
    for fif in fifs:
        src = e.source("ideal", {"IF_FREQUENCY": float(fif)})
        dac, _ = e.hardware(src, **iso(clock_jitter_rms=s_if))
        snr_if.append(_eng.snr_db(dac["static"], dac["clocked"]))
    ps = sig * 1e12
    fig, ax = page({"Jitter sweep": f"{ps[0]:g} ... {ps[-1]:g} ps RMS", "Isolated": "ideal IF, white jitter only",
                    "Load": "full chain, L(f) mask off (no double counting)",
                    "IF sweep": f"{fifs[0] / 1e6:g} ... {fifs[-1] / 1e6:g} MHz at {s_if * 1e12:g} ps",
                    "Analytic": "model error power; sine formula -20 log(2 pi f sigma)"},
                   {**T.sweep_values("EVM (DAC)", ps, _ser(r, "evm"), "%"),
                    **T.sweep_values("EVM load", ps, _ser(load, "evm"), "%", None, EVM_T),
                    **T.sweep_values("SNR", ps, snr, "dB")},
                   "RMS clock-jitter sweep: EVM and SNR of the DAC output against analytic overlays, EVM at the load, "
                   "and SNR versus IF at fixed jitter. Jitter sets the timing error of every update; its error power "
                   "grows with the signal frequency.", (2, 2))
    T.plot_sweep(ax[0], ps, _ser(r, "evm"), logx=True, xlabel="Jitter (ps RMS)", ylabel="EVM (%)",
                 title="EVM at the DAC (isolated)", label="simulated")
    ax[0].plot(ps, th_evm, ":", color=T.IDEAL, label="analytic (white error)")
    T.plot_sweep(ax[1], ps, snr, logx=True, xlabel="Jitter (ps RMS)", ylabel="SNR (dB)", title="SNR (isolated)",
                 color=T.GREEN, label="simulated")
    ax[1].plot(ps, th_snr, ":", color=T.IDEAL, label="analytic (model)")
    ax[1].plot(ps, -20 * np.log10(2 * np.pi * FC * sig), "--", color=T.GREY, label="sine at fc")
    T.plot_sweep(ax[2], ps, _ser(load, "evm"), logx=True, xlabel="Jitter (ps RMS)", ylabel="EVM (%)",
                 title="EVM at the load (end to end)", color=T.VERMILION, target=EVM_T,
                 target_label=T.EVM_LABEL)
    fm = fifs / 1e6
    T.plot_sweep(ax[3], fm, snr_if, baseline=FC / 1e6, xlabel="IF (MHz)", ylabel="SNR (dB)",
                 title=f"SNR vs IF at {s_if * 1e12:g} ps", color=T.PURPLE, label="simulated")
    ax[3].plot(fm, -20 * np.log10(2 * np.pi * fifs * s_if), ":", color=T.IDEAL, label="sine formula")
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 05 phase noise

def page_phase_noise_basics(d, page):
    e = d["engine"]
    levels = params.CLOCK_PHASE_NOISE_DBC_HZ
    offsets = np.asarray(params.CLOCK_PHASE_NOISE_OFFSETS_HZ, float)
    if levels is None:
        fig, _ = page(relevant("clock"), {"L(f) mask": "off"}, "Phase-noise mask is switched off (params 5.5).", None)
        return fig
    f = np.logspace(np.log10(offsets[0]), np.log10(FS / 2), 400)
    lvl = np.interp(np.log10(f), np.log10(offsets), levels)
    lows = np.logspace(2, 6, 9)
    jit = [_mask_jitter(levels, lo, FS / 2) * 1e15 for lo in lows]
    pn = iso(clock_phase_noise_offsets_hz=params.CLOCK_PHASE_NOISE_OFFSETS_HZ, clock_phase_noise_dbc_hz=levels)
    dac, _ = e.hardware("ideal", **pn)
    rbw = 1e3
    fz, pc = T.psd(dac["clocked"], FS, dac["full_scale"], rbw)
    _, ps = T.psd(dac["static"], FS, dac["full_scale"], rbw)
    fig, ax = page({**relevant("clock"), "Zoom RBW": "1 kHz (instrument setting for skirts)",
                    "Isolated": "ideal IF, L(f) mask only"},
                   {"Jitter 100 Hz..Fs/2": f"{_mask_jitter(levels, 100, FS / 2) * 1e15:.1f} fs",
                    "Jitter 10 kHz..Fs/2": f"{_mask_jitter(levels, 1e4, FS / 2) * 1e15:.1f} fs",
                    "SNR (phase noise)": f"{_eng.snr_db(dac['static'], dac['clocked']):.1f} dB {T.in_band(FS / 2)}",
                    "Clock": f"{FS / 1e6:g} MHz"},
                   "Oscillator L(f) mask, phase PSD S_phi = 2 * 10^(L/10), integrated RMS jitter versus the lower "
                   "integration limit, and the signal spectrum with and without phase noise (1 kHz RBW). The mask "
                   "sets the random timing error of the DAC clock.", (2, 2))
    ax[0].semilogx(f, lvl, color=T.BLUE, label="L(f)")
    ax[0].semilogx(offsets, levels, "o", color=T.VERMILION, markersize=3, label="mask points")
    ax[0].set(xlabel="Offset (Hz)", ylabel="dBc/Hz", title="L(f) mask (log interpolation)")
    ax[1].semilogx(f, 10 * np.log10(2) + lvl, color=T.PURPLE)
    ax[1].set(xlabel="Offset (Hz)", ylabel="dB rad^2/Hz", title="Phase PSD S_phi")
    ax[2].semilogx(lows, jit, "o-", color=T.GREEN, markersize=3)
    ax[2].set(xlabel="Lower integration limit (Hz)", ylabel="RMS jitter (fs)", title="Integrated jitter to Fs/2")
    ax[3].plot(fz, pc, color=T.BLUE, linewidth=0.6, label="with phase noise")
    ax[3].plot(fz, ps, color=T.IDEAL, linewidth=0.5, label="ideal clock")
    T.psd_axes(ax[3], "Close-in spectrum (1 kHz RBW)", -170, np.max(pc) + 10, (2, 8))
    for a in ax:
        T.legend(a)
    return fig


def page_phase_noise_sweeps(d, page):
    e = d["engine"]
    if params.CLOCK_PHASE_NOISE_DBC_HZ is None:
        fig, _ = page(relevant("clock"), {"L(f) mask": "off"}, "Phase-noise mask is switched off.", None)
        return fig
    shifts = cfg.PHASE_NOISE_SHIFT_DB
    offs = params.CLOCK_PHASE_NOISE_OFFSETS_HZ
    r = [e.point("ideal", at="clocked", **iso(clock_phase_noise_offsets_hz=offs, clock_phase_noise_dbc_hz=_mask(s)))
         for s in shifts]
    load = [e.point("fpga", at="load", clock_phase_noise_dbc_hz=_mask(s)) for s in shifts]
    jit = [_mask_jitter(_mask(s), 100, FS / 2) * 1e15 for s in shifts]
    o = np.asarray(offs, float)
    edges = list(o) + [FS / 2]
    contrib = [_mask_jitter(params.CLOCK_PHASE_NOISE_DBC_HZ, edges[i], edges[i + 1]) * 1e15 for i in range(len(o))]
    fig, ax = page({"Mask shift": f"{shifts[0]:+d} ... {shifts[-1]:+d} dB (whole mask)",
                    "Isolated": "ideal IF, mask only", "Load": "full chain, white jitter off",
                    "ACLR": "fixed channel; skirts enter the adjacent channel"},
                   {**T.sweep_values("EVM (DAC)", shifts, _ser(r, "evm"), "%", 0),
                    **T.sweep_values("EVM load", shifts, _ser(load, "evm"), "%", 0, EVM_T),
                    **T.sweep_values("ACLR load", shifts, _ser(load, "aclr"), "dB", 0, T.ACLR_TARGET),
                    **T.sweep_values("Jitter", shifts, jit, "fs", 0)},
                   "Whole L(f) mask moved up or down: EVM at the DAC and at the load, ACLR (spectral skirts), and the "
                   "integrated jitter contributed by each offset region of the baseline mask. The mask level sets "
                   "the clock timing noise.", (2, 2))
    T.plot_sweep(ax[0], shifts, _ser(r, "evm"), baseline=0, xlabel="Mask shift (dB)", ylabel="EVM (%)",
                 title="EVM", label="DAC (isolated)")
    ax[0].plot(shifts, _ser(load, "evm"), "s--", color=T.VERMILION, markersize=3, label="load")
    T.plot_sweep(ax[1], shifts, _ser(load, "aclr"), baseline=0, xlabel="Mask shift (dB)", ylabel="ACLR (dB)",
                 title="Skirts: ACLR at the load", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[2], shifts, jit, baseline=0, xlabel="Mask shift (dB)", ylabel="fs RMS",
                 title="Integrated jitter 100 Hz..Fs/2", color=T.PURPLE, logy=True)
    labels = [f"{T.mhz(edges[i]) if edges[i] >= 1e6 else f'{edges[i]:g} Hz'}" for i in range(len(o))]
    ax[3].bar(range(len(o)), contrib, color=T.BLUE)
    ax[3].set_xticks(range(len(o)), labels, rotation=30, fontsize=6.5)
    ax[3].set(ylabel="fs RMS", title="Jitter per offset region (from start)")
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 06 zero-order hold

def page_zoh_sinc(d, page):
    e = d["engine"]
    dac, _ = e.hardware("ideal", **IDEAL)
    f, p = T.psd(dac["held"], FS_A, dac["full_scale"])
    fr = np.linspace(0, FS_A / 2, 4000)
    sinc = 20 * np.log10(np.abs(np.sinc(fr / FS)) + 1e-12)
    m = e.point("ideal", at="dac", **IDEAL)
    ch = m["channel_dbfs"]
    theory_img = 20 * np.log10(np.sinc((FS - FC) / FS) / np.sinc(FC / FS))
    fig, ax = page(relevant("dynamics", "tx"), {
        "Sinc at fc": f"{20 * np.log10(np.sinc(FC / FS)):.3f} dB",
        "Image Fs-fc meas.": T.fmt(m["image_dbc"], "dBc", 4),
        "Image Fs-fc theory": f"{theory_img:.2f} dBc",
        "Image Fs+fc meas.": T.fmt(m["image2_dbc"], "dBc", 4),
        "Image Fs+fc theory": f"{20 * np.log10(abs(np.sinc((FS + FC) / FS)) / np.sinc(FC / FS)):.2f} dBc",
    }, "Zero-order-hold response |sinc(f/Fs)| and the PSD of the held ideal IF on the analog grid with the "
       "images at k Fs +- fc. The DAC clock Fs sets the image positions and the sinc envelope.", (1, 2))
    ax[0].plot(fr / 1e6, sinc, color=T.BLUE)
    for k in range(1, int(FS_A / 2 / FS) + 1):
        for sgn in (-1, 1):
            ax[0].axvline((k * FS + sgn * FC) / 1e6, color=T.ORANGE, linestyle=":", linewidth=0.7)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", title="ZOH |sinc(f/Fs)| (dotted: k Fs +- fc)", ylim=(-60, 3))
    ax[1].plot(f, p, color=T.BLUE, linewidth=0.5, label="held signal")
    ax[1].plot(fr / 1e6, sinc + np.max(p), color=T.VERMILION, linewidth=0.8, label="sinc envelope (peak ref.)")
    T.psd_axes(ax[1], "PSD of the held signal", -200, np.max(p) + 10, (0, FS_A / 2e6))
    T.legend(ax[1])
    return fig


def page_zoh_convergence(d, page):
    e = d["engine"]
    ms = cfg.OVERSAMPLING_SWEEP
    res = [e.point("fpga", at="load", analog_oversampling=m) for m in ms]
    iso_img = [e.point("ideal", at="dac", **iso(analog_oversampling=m)) for m in ms]
    theory_img = 20 * np.log10(np.sinc((FS - FC) / FS) / np.sinc(FC / FS))
    fig, ax = page({"Oversampling M": ", ".join(map(str, ms)), "Analog grid": "M * Fs",
                    "Load": "full chain, all baseline effects", "Image": "Fs - fc (needs M >= 2)"},
                   {**T.sweep_values("EVM load", ms, _ser(res, "evm"), "%", M),
                    **T.sweep_values("Image (ideal)", ms, _ser(iso_img, "image_dbc"), "dBc", M),
                    "Image theory": f"{theory_img:.2f} dBc",
                    "Resolution @ base": f"{1e9 / FS_A:.3g} ns"},
                   "Analog-grid oversampling M swept with all physical parameters fixed: convergence of EVM, ACLR and "
                   "image level and the time resolution of the analog waveform. M is a simulation setting, not "
                   "hardware; results that change with M are not converged.", (2, 2))
    T.plot_sweep(ax[0], ms, _ser(res, "evm"), baseline=M, logx=True, xlabel="M", ylabel="EVM (%)",
                 title="EVM at the load")
    T.plot_sweep(ax[1], ms, _ser(res, "aclr"), baseline=M, logx=True, xlabel="M", ylabel="ACLR (dB)",
                 title="ACLR at the load", color=T.GREEN)
    T.plot_sweep(ax[2], ms, _ser(iso_img, "image_dbc"), baseline=M, logx=True, xlabel="M", ylabel="dBc",
                 title="Image Fs - fc (ideal DAC)", color=T.ORANGE, label="simulated")
    ax[2].axhline(theory_img, color=T.IDEAL, linestyle=":", label="sinc theory")
    T.plot_sweep(ax[3], ms, 1e9 / (np.array(ms) * FS), baseline=M, logx=True, xlabel="M", ylabel="ns",
                 title="Analog time step", color=T.PURPLE)
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 06 glitches

def page_glitch_basics(d, page):
    e = d["engine"]
    g = iso(dac_bits=params.DAC_BITS, dac_glitch_impulse_vs=params.DAC_GLITCH_IMPULSE_VS)
    dac, _ = e.hardware("ideal", **g)
    fsc = dac["full_scale"]
    q = dac["quantized"]
    lsb = 2 * fsc / 2 ** params.DAC_BITS
    codes = np.clip(np.rint(q / lsb).astype(np.int64), -2 ** (params.DAC_BITS - 1), 2 ** (params.DAC_BITS - 1) - 1) \
        + 2 ** (params.DAC_BITS - 1)
    prev = np.concatenate(([2 ** (params.DAC_BITS - 1)], codes[:-1]))
    toggles = np.array([bin(int(v)).count("1") for v in np.bitwise_xor(prev, codes)])
    glitch = dac["glitched"] - dac["held"]
    n = np.arange(d["start"], d["start"] + 30)
    na = np.arange(n[0] * M, (n[-1] + 1) * M)
    f, p = T.psd(glitch, FS_A, fsc)
    volts = params.DAC_FULL_SCALE_VOLTAGE / fsc
    fig, ax = page({**relevant("dynamics"), "Isolated": "ideal IF, quantization + glitches only",
                    "Glitch shape": "rectangular, area ~ toggled bits (ASSUMPTION)"},
                   {"Mean toggles": f"{toggles.mean():.2f} bits",
                    "Max toggles": f"{toggles.max()} bits",
                    "Glitch peak": f"{np.max(np.abs(glitch)) * volts * 1e3:.3f} mV",
                    "Glitch RMS": f"{np.std(glitch) * volts * 1e6:.2f} uV",
                    "Glitch power": f"{_band_dbfs(f, p, 0, FS_A / 2):.1f} dBFS"},
                   "Digital code transitions, number of toggled bits per transition, the glitch waveform on the "
                   "analog grid and the glitch-only spectrum. The glitch impulse and duration set the area and "
                   "width of the pulse added at every code change (behavioral model).", (2, 2))
    ax[0].step(n / FS * 1e6, codes[n], where="post", color=T.BLUE)
    ax[0].set(xlabel="Time (us)", ylabel="Code (offset binary)", title="Code transitions")
    ax[1].hist(toggles, bins=np.arange(params.DAC_BITS + 2) - 0.5, color=T.GREEN)
    ax[1].set(yscale="log", xlabel="Toggled bits", ylabel="Transitions", title="Toggled-bit count")
    ax[2].plot(na / FS_A * 1e6, glitch[na] * volts * 1e3, color=T.PURPLE)
    ax[2].set(xlabel="Time (us)", ylabel="mV", title="Glitch waveform")
    ax[3].plot(f, p, color=T.PURPLE, linewidth=0.5)
    T.psd_axes(ax[3], "Glitch-only PSD", np.median(p) - 30, np.max(p) + 10, (0, FS_A / 2e6))
    return fig


def page_glitch_sweeps(d, page):
    e = d["engine"]
    imps = cfg.GLITCH_SWEEP_VS
    r = [e.point("ideal", at="dac", **iso(dac_bits=params.DAC_BITS, dac_glitch_impulse_vs=float(v))) for v in imps]
    load = [e.point("fpga", at="load", dac_glitch_impulse_vs=float(v)) for v in imps]
    durs = cfg.GLITCH_DURATION_SWEEP_S
    lengths = np.maximum(1, np.round(durs * FS_A))
    area = params.DAC_GLITCH_IMPULSE_VS          # V*s for a full-scale (all bits) transition
    peak = area / (lengths / FS_A) * 1e3
    pv = imps * 1e12
    fig, ax = page({"Impulse sweep": f"{pv[0]:g} ... {pv[-1]:g} pV*s", "Duration sweep": f"{durs[0] * 1e9:g} ... {durs[-1] * 1e9:g} ns",
                    "Isolated": "ideal IF, quantization + glitches", "Load": "full chain",
                    "Shape": "rectangular pulse (ASSUMPTION)", "Grid": f"{1e9 / FS_A:g} ns steps"},
                   {**T.sweep_values("EVM (DAC)", pv, _ser(r, "evm"), "%", params.DAC_GLITCH_IMPULSE_VS * 1e12),
                    **T.sweep_values("EVM load", pv, _ser(load, "evm"), "%", params.DAC_GLITCH_IMPULSE_VS * 1e12, EVM_T),
                    **T.sweep_values("Spur load", pv, _ser(load, "spur_dbc"), "dBc", params.DAC_GLITCH_IMPULSE_VS * 1e12)},
                   "Glitch impulse and duration sweeps. The impulse (area) sets the error energy: EVM and spurious "
                   "emissions; the duration sets the pulse height for the same area and how far its spectrum extends.",
                   (2, 2))
    T.plot_sweep(ax[0], pv, _ser(r, "evm"), logx=True, baseline=params.DAC_GLITCH_IMPULSE_VS * 1e12,
                 xlabel="Glitch impulse (pV*s)", ylabel="EVM (%)", title="EVM", label="DAC (isolated)")
    ax[0].plot(pv, _ser(load, "evm"), "s--", color=T.VERMILION, markersize=3, label="load")
    T.plot_sweep(ax[1], pv, _ser(load, "spur_dbc"), logx=True, baseline=params.DAC_GLITCH_IMPULSE_VS * 1e12,
                 xlabel="Glitch impulse (pV*s)", ylabel="dBc", title="Worst spurious at the load", color=T.GREEN,
                 label="load")
    T.plot_sweep(ax[2], durs * 1e9, peak, baseline=params.DAC_GLITCH_DURATION_S * 1e9, xlabel="Duration (ns)",
                 ylabel="mV", title="Full-transition pulse height", color=T.PURPLE, logy=True)
    for dur, color in zip([durs[0], params.DAC_GLITCH_DURATION_S, durs[-1]], (T.BLUE, T.ORANGE, T.GREEN)):
        dac, _ = e.hardware("ideal", **iso(dac_bits=params.DAC_BITS,
                                           dac_glitch_impulse_vs=params.DAC_GLITCH_IMPULSE_VS,
                                           dac_glitch_duration_s=float(dur)))
        f, p = T.psd(dac["glitched"] - dac["held"], FS_A, dac["full_scale"], 100e3)
        ax[3].plot(f, p, color=color, linewidth=0.6, label=f"{dur * 1e9:g} ns")
    T.psd_axes(ax[3], "Glitch-only PSD vs duration (100 kHz RBW)", None, None, (0, FS_A / 2e6))
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 06 settling

def page_settling_basics(d, page):
    ts, acc = params.DAC_SETTLING_TIME_S, params.DAC_SETTLING_ACCURACY
    if ts is None:
        fig, _ = page(relevant("dynamics"), {"Settling": "off"}, "Settling model switched off.", None)
        return fig
    tau = ts / np.log(1 / acc)
    step = np.ones(400)
    y = _dac.apply_settling(step, FS_A, ts, acc)
    t = np.arange(step.size) / FS_A * 1e9
    f, H, _ = T.frequency_response(lambda x: _dac.apply_settling(x, FS_A, ts, acc), FS_A)
    f3 = 1 / (2 * np.pi * tau)
    e = d["engine"]
    dac, _ = e.hardware("ideal", **iso(dac_settling_time_s=ts))
    n = np.arange(d["start"] * M, (d["start"] + 6) * M)
    fig, ax = page(relevant("dynamics"), {
        "Time constant": f"{tau * 1e9:.3f} ns", "f(-3 dB)": f"{f3 / 1e6:.2f} MHz",
        "Phase at fc": f"{-np.degrees(np.arctan(2 * np.pi * FC * tau)):.2f} deg",
        "|H| at fc": f"{20 * np.log10(np.abs(np.interp(FC, f, np.abs(H)))):.3f} dB",
        "|H| at Fs-fc": f"{20 * np.log10(np.interp(FS - FC, f, np.abs(H))):.2f} dB",
    }, "Held staircase against the settled output, the unit step response, the settling error on a log "
       "scale with the accuracy line, and the frequency response measured with an impulse through the model. "
       "The settling time and accuracy set the single-pole time constant.", (2, 2))
    ax[0].plot(n / FS_A * 1e9, dac["held"][n], color=T.IDEAL, linewidth=0.8, label="held (ideal)")
    ax[0].plot(n / FS_A * 1e9, dac["output"][n], color=T.BLUE, label="settled")
    ax[0].set(xlabel="Time (ns)", ylabel="Amplitude", title="Ideal vs settled")
    ax[1].plot(t, y, color=T.BLUE)
    ax[1].axvline(ts * 1e9, color=T.VERMILION, linestyle=":", label=f"t_s = {ts * 1e9:g} ns")
    ax[1].set(xlabel="Time (ns)", ylabel="Output", title="Step response", xlim=(0, 4 * ts * 1e9))
    ax[2].semilogy(t, np.abs(1 - y) + 1e-12, color=T.PURPLE)
    ax[2].axhline(acc, color=T.VERMILION, linestyle=":", label=f"accuracy {acc:g}")
    ax[2].set(xlabel="Time (ns)", ylabel="|1 - y|", title="Settling error", xlim=(0, 4 * ts * 1e9), ylim=(1e-6, 2))
    ax[3].semilogx(f[1:] / 1e6, 20 * np.log10(np.abs(H[1:])), color=T.GREEN, label="model (impulse)")
    ax[3].semilogx(f[1:] / 1e6, -10 * np.log10(1 + (f[1:] / f3) ** 2), ":", color=T.IDEAL, label="single pole")
    ax[3].set(xlabel="Frequency (MHz)", ylabel="dB", title="Frequency response", ylim=(-30, 2))
    for a in ax:
        T.legend(a)
    return fig


def page_settling_sweeps(d, page):
    e = d["engine"]
    ts_values = cfg.SETTLING_SWEEP_S
    acc = params.DAC_SETTLING_ACCURACY
    r = [e.point("ideal", at="dac", **iso(dac_settling_time_s=float(t))) for t in ts_values]
    ref = e.point("ideal", at="dac", **IDEAL)
    load = [e.point("fpga", at="load", dac_settling_time_s=float(t)) for t in ts_values]
    tau = ts_values / np.log(1 / acc)
    f3 = 1 / (2 * np.pi * tau) / 1e6
    phase_th = -np.degrees(np.arctan(2 * np.pi * FC * tau))
    phase_meas = [m["sync"]["phase_deg"] - ref["sync"]["phase_deg"] for m in r]
    img = [ref["image_dbc"] - m["image_dbc"] for m in r]
    tn = ts_values * 1e9
    t0 = None if params.DAC_SETTLING_TIME_S is None else params.DAC_SETTLING_TIME_S * 1e9
    fig, ax = page({"Settling sweep": f"{tn[0]:g} ... {tn[-1]:g} ns", "Accuracy": f"{acc:g}",
                    "Isolated": "ideal IF, settling only", "Load": "full chain",
                    "Phase": "VSA phase vs ideal DAC (delay not removed)"},
                   {**T.sweep_values("EVM (DAC)", tn, _ser(r, "evm"), "%", t0),
                    **T.sweep_values("EVM load", tn, _ser(load, "evm"), "%", t0, EVM_T),
                    **T.sweep_values("f-3dB", tn, f3, "MHz", t0),
                    **T.sweep_values("Extra image att.", tn, img, "dB", t0)},
                   "Settling-time sweep: EVM, effective -3 dB bandwidth, phase shift at fc and additional attenuation "
                   "of the first image. The settling time sets the time constant of the DAC output response.", (2, 2))
    T.plot_sweep(ax[0], tn, _ser(r, "evm"), baseline=t0, xlabel="Settling time (ns)", ylabel="EVM (%)",
                 title="EVM", label="DAC (isolated)")
    ax[0].plot(tn, _ser(load, "evm"), "s--", color=T.VERMILION, markersize=3, label="load")
    T.plot_sweep(ax[1], tn, f3, baseline=t0, xlabel="Settling time (ns)", ylabel="MHz", title="Effective bandwidth",
                 color=T.GREEN, logy=True)
    ax[1].axhline(FC / 1e6, color=T.ORANGE, linestyle=":", label="fc")
    T.plot_sweep(ax[2], tn, phase_meas, baseline=t0, xlabel="Settling time (ns)", ylabel="deg",
                 title="Phase shift at fc", color=T.PURPLE, label="measured (VSA)")
    ax[2].plot(tn, phase_th, ":", color=T.IDEAL, label="-atan(2 pi fc tau)")
    T.plot_sweep(ax[3], tn, img, baseline=t0, xlabel="Settling time (ns)", ylabel="dB",
                 title="Extra attenuation of Fs - fc image", color=T.BLUE)
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 07 DAC noise

def page_noise_psd(d, page):
    e = d["engine"]
    values = {}
    fig, ax = page({"NSD examples": ", ".join(map(str, cfg.NSD_PSD_EXAMPLES)) + " dBFS/Hz",
                    "Isolated": "ideal IF, DAC noise only", "Grid": f"{FS_A / 1e6:g} MSa/s"}, None,
                   "DAC output PSD for several noise spectral densities (all other DAC effects off). The NSD sets "
                   "the white noise floor relative to a full-scale sine.", (1, 1))
    for nsd, color in zip(cfg.NSD_PSD_EXAMPLES, T.CYCLE):
        dac, _ = e.hardware("ideal", **iso(dac_nsd_dbfs_hz=float(nsd)))
        f, p = T.psd(dac["output"], FS_A, dac["full_scale"])
        floor = float(np.median(p[(f > 150) & (f < 350)]))
        ax[0].plot(f, p, color=color, linewidth=0.5, label=f"NSD {nsd} dBFS/Hz")
        values[f"Floor @ {nsd}"] = f"{floor:.1f} dBFS/Hz"
    T.psd_axes(ax[0], "DAC output PSD", -200, -50, (0, FS_A / 2e6))
    T.legend(ax[0], loc="upper right")
    _page.write_values(fig, values)
    return fig


def page_noise_sweep(d, page):
    e = d["engine"]
    nsd = cfg.NSD_SWEEP_DBFS_HZ
    x = e.source("ideal")["if_samples"]
    in_ch, snr_ch = [], []
    for v in nsd:
        dac, _ = e.hardware("ideal", **iso(dac_nsd_dbfs_hz=float(v)))
        held = dac["held"]
        f, p = T.psd(dac["output"] - held, FS_A, dac["full_scale"])
        in_ch.append(_band_dbfs(f, p, FC - BW / 2, FC + BW / 2))
        _, ps = T.psd(held, FS_A, dac["full_scale"])
        snr_ch.append(_band_dbfs(f, ps, FC - BW / 2, FC + BW / 2) - in_ch[-1])
    theory_ch = nsd + 10 * np.log10(BW)
    fig, ax = page({"NSD sweep": f"{nsd[0]} ... {nsd[-1]} dBFS/Hz", "Load": "full chain (all baseline effects)",
                    "Theory": "N0 = P_FS 10^(NSD/10), Es/N0 = P_s/(N0 Rs)", "Channel": f"{BW / 1e6:.3g} MHz"},
                   {**T.sweep_values("EVM load", d["sweep_x"], d["sweep_measured"], "%", params.DAC_NSD_DBFS_HZ, EVM_T),
                    **T.sweep_values("In-channel", nsd, in_ch, "dBFS", params.DAC_NSD_DBFS_HZ),
                    **T.sweep_values("SNR channel", nsd, snr_ch, "dB", params.DAC_NSD_DBFS_HZ)},
                   "DAC noise-density sweep: EVM at the load (simulated and theoretical), integrated in-channel noise "
                   "and in-channel SNR of the DAC output. The NSD sets the white noise floor of the converter.", (1, 3))
    T.plot_sweep(ax[0], d["sweep_x"], d["sweep_measured"], baseline=params.DAC_NSD_DBFS_HZ, xlabel="NSD (dBFS/Hz)",
                 ylabel="EVM (%)", title="EVM at the load", color=T.VERMILION, label="simulated",
                 target=EVM_T, target_label=T.EVM_LABEL)
    ax[0].plot(d["sweep_x"], d["sweep_theory"], ":", color=T.IDEAL, label="theory")
    T.plot_sweep(ax[1], nsd, in_ch, baseline=params.DAC_NSD_DBFS_HZ, xlabel="NSD (dBFS/Hz)", ylabel="dBFS",
                 title="In-channel noise power", color=T.PURPLE, label="simulated")
    ax[1].plot(nsd, theory_ch, ":", color=T.IDEAL, label="NSD + 10 log BW")
    T.plot_sweep(ax[2], nsd, snr_ch, baseline=params.DAC_NSD_DBFS_HZ, xlabel="NSD (dBFS/Hz)", ylabel="dB",
                 title="In-channel SNR (isolated)", color=T.GREEN)
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 08 electrical output

def page_current_modes(d, page):
    out = d["dac"]["output"]
    fsc = d["full_scale"]
    n = np.arange(d["start"] * M, d["start"] * M + 400)
    t = n / FS_A * 1e6
    ifs = params.DAC_FULL_SCALE_CURRENT_A or 20e-3
    rt = params.DAC_IV_TRANSIMPEDANCE_OHM or 25.0
    modes = {}
    for mode in ("bipolar", "unipolar", "differential"):
        modes[mode] = _dac.convert_dac_output(out[n], fsc, "current", None, None, mode, ifs, None, None)
    iv = _dac.convert_dac_output(out[n], fsc, "current", None, None, "differential", ifs, rt, params.DAC_IV_BIAS_V or 0.0)
    fig, ax = page({"I_FS": f"{ifs * 1e3:g} mA", "R_T (I/V)": f"{rt:g} ohm", "Baseline mode": f"{params.DAC_CURRENT_MODE}",
                    "Input": "baseline DAC output (model units)"},
                   {"Bipolar peak": f"{np.max(np.abs(modes['bipolar']['signal'])) * 1e3:.3f} mA",
                    "Unipolar DC": f"{modes['unipolar']['dc_level'] * 1e3:.2f} mA",
                    "IOUTA mean": f"{np.mean(modes['differential']['current_a']) * 1e3:.2f} mA",
                    "Diff. peak": f"{np.max(np.abs(modes['differential']['signal'])) * 1e3:.3f} mA",
                    "V after I/V peak": f"{np.max(np.abs(iv['signal'])) * 1e3:.2f} mV"},
                   "The same DAC output expressed as bipolar current, unipolar current (one pin), differential pin "
                   "currents IOUTA/IOUTB with their difference, and the voltage after the I/V resistors. The output "
                   "mode, I_FS and R_T set the physical levels at the DAC pins.", (2, 2))
    ax[0].plot(t, modes["bipolar"]["signal"] * 1e3, color=T.BLUE)
    ax[0].set(ylabel="mA", title="Bipolar current")
    ax[1].plot(t, modes["unipolar"]["signal"] * 1e3, color=T.GREEN)
    ax[1].set(ylabel="mA", title="Unipolar current (IOUTA)")
    ax[2].plot(t, modes["differential"]["current_a"] * 1e3, color=T.BLUE, label="IOUTA")
    ax[2].plot(t, modes["differential"]["current_b"] * 1e3, color=T.ORANGE, label="IOUTB")
    ax[2].plot(t, modes["differential"]["signal"] * 1e3, color=T.IDEAL, linewidth=0.8, label="IOUTA - IOUTB")
    ax[2].set(xlabel="Time (us)", ylabel="mA", title="Differential pins")
    ax[3].plot(t, iv["signal"] * 1e3, color=T.PURPLE)
    ax[3].set(xlabel="Time (us)", ylabel="mV", title=f"Voltage after I/V ({rt:g} ohm per pin)")
    T.legend(ax[2], loc="upper right", ncol=3)
    return fig


def page_electrical_sweeps(d, page):
    e = d["engine"]
    ifs = cfg.FULL_SCALE_CURRENT_A
    rts = cfg.TRANSIMPEDANCE_OHM
    bias = cfg.IV_BIAS_V
    r_i = [e.point("fpga", at="load", dac_full_scale_current_a=float(v)) for v in ifs]
    r_r = [e.point("fpga", at="load", dac_iv_transimpedance_ohm=float(v)) for v in rts]
    r_b = [e.point("fpga", at="load", dac_iv_bias_v=float(v)) for v in bias]
    fig, ax = page({"I_FS": f"{ifs[0] * 1e3:g} ... {ifs[-1] * 1e3:g} mA", "R_T": f"{rts[0]} ... {rts[-1]} ohm",
                    "Bias": f"{bias[0]} ... {bias[-1]} V", **relevant("electrical", "stage"),
                    "Measured at": "output load"},
                   {**T.sweep_values("P(I_FS)", ifs * 1e3, _ser(r_i, "power_dbm"), "dBm",
                                     (params.DAC_FULL_SCALE_CURRENT_A or 0) * 1e3),
                    **T.sweep_values("Vrms(R_T)", rts, _ser(r_r, lambda m: m["vrms"] * 1e3), "mV",
                                     params.DAC_IV_TRANSIMPEDANCE_OHM),
                    **T.sweep_values("Vpeak(I_FS)", ifs * 1e3, _ser(r_i, lambda m: m["vpeak"] * 1e3), "mV",
                                     (params.DAC_FULL_SCALE_CURRENT_A or 0) * 1e3),
                    **T.sweep_values("DC(bias)", bias, _ser(r_b, lambda m: m["dc"] * 1e3), "mV", params.DAC_IV_BIAS_V),
                    **T.sweep_values("EVM(I_FS)", ifs * 1e3, _ser(r_i, "evm"), "%",
                                     (params.DAC_FULL_SCALE_CURRENT_A or 0) * 1e3)},
                   "Full-scale current, I/V resistance and I/V bias swept through the complete analog chain. I_FS and "
                   "R_T set the signal voltage (and power into the load); the bias sets the DC level seen downstream.",
                   (1, 3))
    T.plot_sweep(ax[0], ifs * 1e3, _ser(r_i, "power_dbm"), baseline=(params.DAC_FULL_SCALE_CURRENT_A or 0) * 1e3,
                 xlabel="I_FS (mA)", ylabel="Channel power (dBm)", title="I_FS -> power at load", label="power")
    T.plot_sweep(ax[1], rts, _ser(r_r, lambda m: m["vrms"] * 1e3), baseline=params.DAC_IV_TRANSIMPEDANCE_OHM,
                 xlabel="R_T (ohm)", ylabel="Vrms at load (mV)", title="I/V resistance -> amplitude", color=T.GREEN)
    T.plot_sweep(ax[2], bias, _ser(r_b, lambda m: m["dc"] * 1e3), baseline=params.DAC_IV_BIAS_V,
                 xlabel="I/V bias (V)", ylabel="DC at load (mV)", title="Bias -> DC component", color=T.PURPLE)
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


# ------------------------------------------------------------------ complete DAC comparison

IMPAIRMENTS = [
    ("Quantization", dict(dac_bits=params.DAC_BITS)),
    ("HD2/HD3", dict(dac_hd2_dbc=params.DAC_HD2_DBC, dac_hd3_dbc=params.DAC_HD3_DBC)),
    ("Offset/gain", dict(dac_offset_error_pct_fsr=params.DAC_OFFSET_ERROR_PCT_FSR,
                         dac_gain_error_pct_fsr=params.DAC_GAIN_ERROR_PCT_FSR)),
    ("Jitter", dict(clock_jitter_rms=params.CLOCK_JITTER_RMS, dac_jitter_rms=params.DAC_JITTER_RMS)),
    ("Phase noise", dict(clock_phase_noise_offsets_hz=params.CLOCK_PHASE_NOISE_OFFSETS_HZ,
                         clock_phase_noise_dbc_hz=params.CLOCK_PHASE_NOISE_DBC_HZ)),
    ("Glitches", dict(dac_bits=params.DAC_BITS, dac_glitch_impulse_vs=params.DAC_GLITCH_IMPULSE_VS)),
    ("Settling", dict(dac_settling_time_s=params.DAC_SETTLING_TIME_S)),
    ("Noise (NSD)", dict(dac_nsd_dbfs_hz=params.DAC_NSD_DBFS_HZ)),
]


def _excess(evm, floor):
    return float(np.sqrt(max(evm ** 2 - floor ** 2, 0.0)))


def _relative_evm(m, ref):
    """RMS difference of two received symbol sets relative to the reference RMS, %."""
    if m is None or ref is None:
        return np.nan
    s, r = np.asarray(m["symbols"]), np.asarray(ref["symbols"])
    n = min(s.size, r.size)
    return float(100 * np.sqrt(np.mean(np.abs(s[:n] - r[:n]) ** 2) / np.mean(np.abs(r[:n]) ** 2)))


def page_dac_contributions(d, page):
    e = d["engine"]
    keep = {"keep_symbols": True}
    floor = e.point("ideal", at="dac", measure=keep, **IDEAL)
    single = [e.point("ideal", at="dac", measure=keep, **iso(**s)) for _, s in IMPAIRMENTS]
    cumulative, active = [], dict(IDEAL)
    for _, s in IMPAIRMENTS:
        active.update(s)
        cumulative.append(e.point("ideal", at="dac", measure=keep, **dict(active)))
    names = [n for n, _ in IMPAIRMENTS]
    rel_single = np.array([_relative_evm(m, floor) for m in single])
    rel_cum = np.array([_relative_evm(m, floor) for m in cumulative])
    rss = float(np.sqrt(np.nansum(np.square(rel_single))))
    fig, ax = page({"Input": "ideal IF (no FPGA quantization)", "Reference plane": "DAC output (model units)",
                    "Single": "only this effect at baseline", "Cumulative": "effects added in DAC order",
                    "DAC-only EVM": "symbols vs ideal-DAC symbols (RRC ISI removed)"},
                   {"EVM floor (ideal DAC)": f"{floor['evm']:.3f} %",
                    **{n: (f"{v:.4f} % ({-20 * np.log10(v / 100):.1f} dB)" if v > 0 else "0 (off)")
                       for n, v in zip(names, rel_single)},
                    "All (cumulative)": f"{rel_cum[-1]:.4f} %",
                    "RSS of singles": f"{rss:.4f} %",
                    "Total EVM, all on": T.evm_text(cumulative[-1]['evm'])},
                   "DAC-only EVM of each impairment alone and accumulated in physical order: received symbols "
                   f"compared with the symbols of the ideal DAC, so its floor ({floor['evm']:.3f} %) cancels. The "
                   "cumulative curve is measured; the RSS of the single values is shown for comparison.", (1, 2))
    y = np.arange(len(names))
    shown = np.where(rel_single > 0, rel_single, np.nan)
    ax[0].barh(y, shown, color=T.BLUE)
    ax[0].set_yticks(y, names)
    ax[0].set_xscale("log")
    ax[0].set(xlabel="DAC-only EVM (%)", title="Single effect")
    for k, v in enumerate(rel_single):
        if not v > 0:
            ax[0].text(ax[0].get_xlim()[0], k, "  off", va="center", fontsize=7, color=T.GREY)
    ax[1].plot(range(len(names)), rel_cum, "o-", color=T.VERMILION, label="cumulative (measured)")
    ax[1].axhline(rss, color=T.GREY, linestyle=":", label="RSS of singles")
    ax[1].set_yscale("log")
    ax[1].set_xticks(range(len(names)), [f"+{n}" for n in names], rotation=30, ha="right", fontsize=6.5)
    ax[1].set(ylabel="DAC-only EVM (%)", title="Cumulative in DAC order")
    T.legend(ax[1])
    return fig


def page_dac_spectral_effects(d, page):
    e = d["engine"]
    ideal_dac, _ = e.hardware("ideal", **IDEAL)
    held = ideal_dac["output"]
    fig, ax = page({"Input": "ideal IF", "Shown": "PSD of (DAC output - ideal held signal)",
                    "RBW": "100 kHz"}, None,
                   "Error spectrum added by each DAC impairment alone (output minus the ideal held signal). Each "
                   "parameter group shapes a different part of the spectrum: harmonics, close-in skirts, wideband floor.",
                   (1, 1))
    values = {}
    for (name, s), color in zip(IMPAIRMENTS, T.CYCLE):
        if all(v is None for v in s.values()):
            values[name] = "off"
            continue
        dac, _ = e.hardware("ideal", **iso(**s))
        f, p = T.psd(dac["output"] - held, FS_A, dac["full_scale"], 100e3)
        values[name] = f"{_band_dbfs(f, p, 0, FS_A / 2):.1f} dBFS total"
        ax[0].plot(f, p, color=color, linewidth=0.6, label=name)
    T.psd_axes(ax[0], "Error PSD per impairment", -220, -60, (0, FS_A / 2e6))
    T.legend(ax[0], loc="upper right", ncol=2)
    _page.write_values(fig, values)
    return fig


PAGES = [
    ("DAC Quantization", "Transfer and error (baseline)", T.legacy(_old.page_dac_transfer, "dac")),
    ("DAC Quantization", "Quantized spectrum (baseline)", T.legacy(_old.page_dac_quantized_spectrum, "dac", "analyzer")),
    ("DAC Quantization", "Staircase, error and noise PSD", page_quant_basics),
    ("DAC Quantization", "Resolution sweep (end to end)", page_quant_bits),
    ("DAC Quantization", "Back-off: code range, power, SNR", page_quant_backoff),
    ("DAC Quantization", "Heatmap bits x back-off -> EVM", page_quant_heatmap),
    ("DAC Nonlinearity", "Static spectrum (baseline)", T.legacy(_old.page_dac_static_spectrum, "dac", "analyzer")),
    ("DAC Nonlinearity", "Transfer curve, residual, harmonic bands", page_nonlinearity_basics),
    ("DAC Nonlinearity", "HD2 / HD3 sweeps (end to end)", page_nonlinearity_sweeps),
    ("DAC Offset / Gain", "Transfer error, DC and amplitude", page_offset_gain_basics),
    ("DAC Offset / Gain", "Offset / gain sweeps, corrected vs uncorrected EVM", page_offset_gain),
    ("Clock Jitter / Phase Noise", "Clock error spectrum (baseline)", T.legacy(_old.page_dac_clock, "clock", "analyzer")),
    ("Clock Jitter", "Timing error, slope and error spectrum", page_jitter_basics),
    ("Clock Jitter", "Jitter sweeps with analytic overlay (end to end)", page_jitter_sweeps),
    ("Phase Noise", "L(f), integrated jitter, close-in skirts", page_phase_noise_basics),
    ("Phase Noise", "Mask level sweep (end to end)", page_phase_noise_sweeps),
    ("Zero-Order Hold", "Held staircase (baseline)", T.legacy(_old.page_dac_zoh, "dynamics")),
    ("Zero-Order Hold", "Sinc response and images", page_zoh_sinc),
    ("Zero-Order Hold", "Oversampling convergence", page_zoh_convergence),
    ("DAC Glitches", "Glitch waveform (baseline)", T.legacy(_old.page_dac_glitch, "dynamics")),
    ("DAC Glitches", "Transitions, toggles, glitch spectrum", page_glitch_basics),
    ("DAC Glitches", "Impulse and duration sweeps (end to end)", page_glitch_sweeps),
    ("DAC Settling", "Settled waveform (baseline)", T.legacy(_old.page_dac_settling, "dynamics")),
    ("DAC Settling", "Step, error and frequency response", page_settling_basics),
    ("DAC Settling", "Settling-time sweeps (end to end)", page_settling_sweeps),
    ("DAC Noise", "PSD for several NSD", page_noise_psd),
    ("DAC Noise", "NSD sweep: EVM, in-channel noise (end to end)", page_noise_sweep),
    ("DAC Electrical Output", "Pins and I/V (baseline)", T.legacy(_old.page_dac_electrical, "electrical")),
    ("DAC Electrical Output", "Current modes and I/V voltage", page_current_modes),
    ("DAC Electrical Output", "I_FS, R_T and bias sweeps (end to end)", page_electrical_sweeps),
    ("DAC Comparison", "Ideal vs physical DAC waveform", T.legacy(_old.page_dac_analog_waveform, "dac", "dynamics")),
    ("DAC Comparison", "Ideal vs physical DAC spectrum", T.legacy(_old.page_dac_output_spectrum, "dac", "dynamics")),
    ("DAC Comparison", "Single and cumulative EVM contribution", page_dac_contributions),
    ("DAC Comparison", "Error spectrum per impairment", page_dac_spectral_effects),
]


# ================================================================== phase 2: single-tone (CW) mode and limits

_TONES = {}


def _tone(e, frequency, level=None, **overrides):
    """(source, dac, analog) for a coherent CW tone through the chain (cached source)."""
    lv = params.DAC_HD_TEST_LEVEL_DBFS if level is None else level
    key = (float(frequency), float(lv), overrides.get("dac_bits", params.DAC_BITS))
    if key not in _TONES:
        _TONES[key] = _eng.tone_source(frequency, lv, dac_bits=overrides.get("dac_bits"))
    src = _TONES[key]
    dac, analog = e.hardware(src, **overrides)
    return src, dac, analog


def _tone_metrics(e, frequency, level=None, at="dac", **overrides):
    src, dac, an = _tone(e, frequency, level, **overrides)
    x = dac["output"] if at == "dac" else an["output"]
    return _eng.tone_metrics(x, FS_A, src["frequency"], FS / 2, fold_rate=FS)


def page_tone_frequency(d, page):
    e = d["engine"]
    tones = cfg.TONE_SWEEP_HZ
    dac = [_tone_metrics(e, f, at="dac") for f in tones]
    load = [_tone_metrics(e, f, at="load") for f in tones]
    fm = tones / 1e6
    g = lambda rr, k: np.array([r[k] for r in rr])
    hd = lambda rr, k: np.array([np.nan if r["hd"][k] is None else r["hd"][k] for r in rr])
    dac_p = params.DAC_PROFILES[params.DAC_PROFILE]
    fig, ax = page({"Tones": f"{fm[0]:g} ... {fm[-1]:g} MHz, {params.DAC_HD_TEST_LEVEL_DBFS:g} dBFS coherent",
                    "Planes": "DAC output (solid), CABLE_OUTPUT (dashed)", **relevant("dac"),
                    "Frequency dependence": "HD2/HD3 constant in the model -> NOT MODELED vs f"},
                   {**T.sweep_values("SFDR DAC", fm, g(dac, "sfdr"), "dB", FC / 1e6),
                    **T.sweep_values("SNR DAC", fm, g(dac, "snr"), "dB", FC / 1e6),
                    **T.sweep_values("SINAD DAC", fm, g(dac, "sinad"), "dB", FC / 1e6),
                    **T.sweep_values("THD DAC", fm, g(dac, "thd"), "dBc", FC / 1e6),
                    **T.sweep_values("SFDR load", fm, g(load, "sfdr"), "dB", FC / 1e6),
                    f"{params.DAC_PROFILE} datasheet SFDR": f"{dac_p['sfdr_dbc']:g} dBc at 5.02 MHz (2 MHz window)"},
                   "DAC single-tone mode across the first Nyquist zone: SFDR, SNR, SINAD, THD, the harmonic levels and "
                   "the noise floor at the DAC output and at the cable end. The model's HD2/HD3 do not change with "
                   "frequency (NOT MODELED); real DACs lose SFDR at high fout (datasheet point: star).",
                   (2, 2))
    ax[0].plot(fm, g(dac, "sfdr"), "o-", color=T.BLUE, markersize=3.5, label="SFDR DAC out")
    ax[0].plot(fm, g(load, "sfdr"), "s--", color=T.BLUE, markersize=3, label="SFDR load")
    ax[0].plot(fm, -g(dac, "thd"), "o-", color=T.ORANGE, markersize=3.5, label="-THD DAC out")
    ax[0].plot([5.02], [dac_p["sfdr_dbc"]], "*", color=T.VERMILION, markersize=8, label=f"{params.DAC_PROFILE} datasheet")
    ax[0].set(xlabel="Tone (MHz)", ylabel="dB", title="SFDR and THD")
    ax[1].plot(fm, g(dac, "snr"), "o-", color=T.GREEN, markersize=3.5, label="SNR DAC out")
    ax[1].plot(fm, g(dac, "sinad"), "o-", color=T.PURPLE, markersize=3.5, label="SINAD DAC out")
    ax[1].plot(fm, g(load, "sinad"), "s--", color=T.PURPLE, markersize=3, label="SINAD load")
    ax[1].axhline(6.02 * params.DAC_BITS + 1.76, color=T.GREY, linestyle=":", label="ideal N-bit SNR")
    ax[1].set(xlabel="Tone (MHz)", ylabel="dB", title="SNR and SINAD")
    for k, (lab, c) in enumerate((("HD2", T.BLUE), ("HD3", T.ORANGE), ("HD4", T.GREEN), ("HD5", T.PURPLE))):
        ax[2].plot(fm, hd(dac, k), "o-", color=c, markersize=3, label=lab)
    ax[2].axhline(params.DAC_HD2_DBC or np.nan, color=T.BLUE, linestyle=":", linewidth=0.8)
    ax[2].axhline(params.DAC_HD3_DBC or np.nan, color=T.ORANGE, linestyle=":", linewidth=0.8)
    ax[2].set(xlabel="Tone (MHz)", ylabel="dBc", title="Harmonics at the DAC output (folded about Fs)")
    ax[3].plot(fm, g(dac, "floor_dbc_hz"), "o-", color=T.BLUE, markersize=3.5, label="DAC out")
    ax[3].plot(fm, g(load, "floor_dbc_hz"), "s--", color=T.VERMILION, markersize=3, label="load")
    ax[3].set(xlabel="Tone (MHz)", ylabel="dBc/Hz", title="Noise floor relative to the tone")
    for a in ax:
        T.legend(a, loc="lower left")
    return fig


def page_enob(d, page):
    e = d["engine"]
    bits = cfg.ENOB_BITS_SWEEP
    ideal = [_tone_metrics(e, FC, at="dac", **iso(dac_bits=b)) for b in bits]
    base = [_tone_metrics(e, FC, at="dac", dac_bits=b) for b in bits]
    levels = np.array(cfg.TONE_LEVEL_SWEEP_DBFS, float)
    lev = [_tone_metrics(e, FC, level=lv, at="dac") for lv in levels]
    g = lambda rr, k: np.array([r[k] for r in rr])
    snr_l = g(lev, "snr")
    dr = float(levels[0] - (levels[0] - snr_l[0])) if np.isfinite(snr_l[0]) else np.nan
    fig, ax = page({"DAC bits": f"{bits[0]} ... {bits[-1]}", "Levels": f"{levels[0]:g} ... {levels[-1]:g} dBFS",
                    "Tone": f"{FC / 1e6:g} MHz (baseline IF), coherent", "Plane": "DAC output, 0 ... Fs/2",
                    **relevant("dac")},
                   {**T.sweep_values("ENOB ideal", bits, g(ideal, "enob"), "bit", params.DAC_BITS),
                    **T.sweep_values("ENOB baseline", bits, g(base, "enob"), "bit", params.DAC_BITS),
                    **T.sweep_values("SNR(level)", levels, snr_l, "dB", 0.0),
                    **T.sweep_values("SFDR(level)", levels, g(lev, "sfdr"), "dB", 0.0),
                    "Noise floor (0 dBFS)": f"{lev[-1]['floor_dbc_hz']:.1f} dBc/Hz",
                    "Ideal SNR N bit": "6.02 N + 1.76 dB, in Fs/2"},
                   "Effective number of bits and dynamic range. Left: ENOB of an ideal N-bit DAC and of the baseline "
                   "DAC (all impairments) versus resolution: above about 12 bit the impairments, not the quantization, "
                   "limit the DAC. Middle/right: SNR and SFDR versus tone level (dynamic range).", (1, 3))
    ax[0].plot(bits, g(ideal, "enob"), "o-", color=T.IDEAL, markersize=3.5, label="ideal DAC")
    ax[0].plot(bits, g(base, "enob"), "s-", color=T.BLUE, markersize=3.5, label="baseline impairments")
    ax[0].plot(bits, bits, ":", color=T.GREY, label="ENOB = N")
    ax[0].axvline(params.DAC_BITS, color=T.GREY, linestyle="--")
    ax[0].set(xlabel="DAC bits N", ylabel="ENOB (bit)", title="ENOB vs resolution")
    T.plot_sweep(ax[1], levels, snr_l, baseline=0.0, xlabel="Tone level (dBFS)", ylabel="dB", title="SNR vs level",
                 color=T.GREEN, label="SNR")
    ax[1].plot(levels, snr_l[-1] + levels, ":", color=T.GREY, label="slope 1 dB/dB")
    T.plot_sweep(ax[2], levels, g(lev, "sfdr"), baseline=0.0, xlabel="Tone level (dBFS)", ylabel="dB",
                 title="SFDR vs level", color=T.PURPLE, label="SFDR (dBc)")
    for a in ax:
        T.legend(a, loc="upper left")
    _ = dr
    return fig


def page_frequency_response(d, page):
    f = np.linspace(1e5, 50e6, 500)
    sinc = 20 * np.log10(np.abs(np.sinc(f / FS)))
    tau = (params.DAC_SETTLING_TIME_S / np.log(1 / params.DAC_SETTLING_ACCURACY)
           if params.DAC_SETTLING_TIME_S else 0.0)
    settle = -10 * np.log10(1 + (2 * np.pi * f * tau) ** 2)
    sec4 = import_module("07_graph_report.13_section_04_analog")
    ff, h, _ = sec4.response(**sec4._filter())
    filt = 20 * np.log10(np.abs(np.interp(f, ff, np.abs(h))))
    _, cr = sec4._response(params.CABLE_LENGTH_M or 1e-9, f=f)
    cable = 20 * np.log10(np.abs(cr["load"]) / (cr["load"][0].real if cr["load"][0] != 0 else 1))
    total = sinc + settle + filt + cable
    e = d["engine"]
    tones = cfg.TONE_SWEEP_HZ[cfg.TONE_SWEEP_HZ <= 30e6]
    meas = []
    for ft in tones:
        src, dac, an = _tone(e, ft, **iso())
        x = an["output"] - np.mean(an["output"])
        amp = np.sqrt(2 * np.mean(x[x.size // 4:] ** 2)) / an["full_scale"]
        meas.append(20 * np.log10(amp / 10 ** (params.DAC_HD_TEST_LEVEL_DBFS / 20)))
    fig, ax = page({"Blocks": "ZOH sinc, settling pole, recon. filter, cable (load / DC)", **relevant("filter", "cable"),
                    "Settling pole": f"tau = t_s / ln(1/acc) = {tau * 1e9:.2f} ns",
                    "Check": "CW tones through the model (ideal DAC) at the cable end"},
                   {"Sinc @ fc": f"{np.interp(FC, f, sinc):.3f} dB", "Settling @ fc": f"{np.interp(FC, f, settle):.3f} dB",
                    "Filter @ fc": f"{np.interp(FC, f, filt):.3f} dB", "Cable @ fc": f"{np.interp(FC, f, cable):.3f} dB",
                    "Total @ fc": f"{np.interp(FC, f, total):.3f} dB",
                    "Tilt in channel": f"{np.interp(FC + BW / 2, f, total) - np.interp(FC - BW / 2, f, total):.3f} dB",
                    "Model check max error": f"{np.max(np.abs(np.array(meas) - np.interp(tones, f, total))):.2f} dB"},
                   "Frequency-dependent amplitude of the whole chain to the cable end: each block (ZOH sinc, DAC "
                   "settling as a single pole, reconstruction filter, cable relative to its DC divider) and their sum, "
                   "checked against CW tones sent through the model. The slope across the channel is the linear "
                   "distortion the VSA cannot remove with one gain/phase factor.", (1, 2))
    for y, lab, c in ((sinc, "ZOH sinc", T.BLUE), (settle, "settling pole", T.GREEN), (filt, "recon. filter", T.ORANGE),
                      (cable, "cable", T.PURPLE), (total, "total", T.IDEAL)):
        ax[0].plot(f / 1e6, y, color=c, label=lab, linewidth=1.4 if lab == "total" else 0.9)
    ax[0].plot(tones / 1e6, meas, "o", color=T.VERMILION, markersize=4, label="CW tones (model)")
    ax[0].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.3)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", title="Amplitude response per block", ylim=(-40, 2))
    T.legend(ax[0], loc="lower left")
    z = (f > FC - 3 * BW) & (f < FC + 3 * BW)
    for y, lab, c in ((sinc, "ZOH sinc", T.BLUE), (settle, "settling", T.GREEN), (filt, "filter", T.ORANGE),
                      (cable, "cable", T.PURPLE), (total, "total", T.IDEAL)):
        ax[1].plot(f[z] / 1e6, y[z] - np.interp(FC, f, y), color=c, label=lab)
    ax[1].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.3)
    ax[1].set(xlabel="Frequency (MHz)", ylabel="dB re fc", title="Slope across the channel")
    T.legend(ax[1], loc="lower left")
    return fig


def page_electrical_limits(d, page):
    e = d["engine"]
    rts = np.array(cfg.RT_LIMIT_SWEEP_OHM, float)
    ifs = params.DAC_FULL_SCALE_CURRENT_A or 0.02
    bias = params.DAC_IV_BIAS_V or 0.0
    v_pin = ifs * rts + bias                       # pin current 0 ... I_FS through R_T
    lo, hi = cfg.COMPLIANCE_V
    p_rt = (ifs / 2) ** 2 * rts * 1e3              # mean power per resistor, mW (approx.)
    res = [e.point("fpga", at="load", dac_iv_transimpedance_ohm=float(r)) for r in rts]
    an = d["engine"].hardware("fpga")[1]
    amp_peak = float(np.max(np.abs(an["amplifier"])))
    load_peak = float(np.max(np.abs(an["output"])))
    rt_max = (hi - bias) / ifs
    head = {"Pin vs compliance": 20 * np.log10(hi / (ifs * params.DAC_IV_TRANSIMPEDANCE_OHM + bias)),
            "Amp vs rail": 20 * np.log10((params.OUTPUT_VOLTAGE_MAX_V or np.inf) / amp_peak),
            "Load vs scope range": 20 * np.log10(params.SCOPE_VERTICAL_RANGE_V / 2 / load_peak)}
    fig, ax = page({"R_T sweep": f"{rts[0]:g} ... {rts[-1]:g} ohm", "I_FS / bias": f"{ifs * 1e3:g} mA / {bias:g} V",
                    "Compliance": f"{lo} ... {hi} V (datasheet, all candidates)",
                    "Model": "compliance is a CHECK only: NOT MODELED as distortion"},
                   {"Max R_T (compliance)": f"{rt_max:.1f} ohm", "Pin peak @ base": f"{ifs * params.DAC_IV_TRANSIMPEDANCE_OHM + bias:.3f} V",
                    **{k: f"{v:.1f} dB headroom" for k, v in head.items()},
                    **T.sweep_values("P(R_T)", rts, _ser(res, "power_dbm"), "dBm", params.DAC_IV_TRANSIMPEDANCE_OHM)},
                   "Electrical limits of the DAC output: the pin voltage I_FS * R_T must stay inside the output "
                   "compliance (the model does not distort beyond it, so this is a design check), the resistor power, "
                   "the output power it buys, and the headroom of every voltage in the chain to its limit.", (2, 2))
    ax[0].plot(rts, v_pin, "o-", color=T.BLUE, markersize=3.5, label="pin peak")
    ax[0].axhspan(hi, max(v_pin.max(), hi) * 1.1, color=T.VERMILION, alpha=0.15, label="beyond compliance")
    ax[0].axvline(params.DAC_IV_TRANSIMPEDANCE_OHM, color=T.GREY, linestyle="--", label="baseline")
    ax[0].set(xlabel="R_T (ohm)", ylabel="V", title="Pin voltage vs compliance")
    T.legend(ax[0], loc="upper left")
    T.plot_sweep(ax[1], rts, p_rt, baseline=params.DAC_IV_TRANSIMPEDANCE_OHM, xlabel="R_T (ohm)",
                 ylabel="mW", title="Mean power per R_T", color=T.ORANGE)
    T.legend(ax[1], loc="upper left")
    T.plot_sweep(ax[2], rts, _ser(res, "power_dbm"), baseline=params.DAC_IV_TRANSIMPEDANCE_OHM, xlabel="R_T (ohm)",
                 ylabel="dBm", title="Power at the cable end", color=T.GREEN)
    ax[2].axvspan(rt_max, rts.max(), color=T.VERMILION, alpha=0.15, label="compliance violated")
    T.legend(ax[2], loc="upper left")
    ax[3].barh(range(len(head)), list(head.values()), color=[T.BLUE, T.GREEN, T.PURPLE])
    ax[3].set_yticks(range(len(head)), list(head.keys()), fontsize=7)
    ax[3].axvline(0, color=T.VERMILION)
    ax[3].set(xlabel="Headroom (dB)", title="Headroom per limit (baseline)")
    b = ax[3].get_position()
    ax[3].set_position([b.x0 + 0.06, b.y0, b.width - 0.06, b.height])
    return fig


PAGES += [
    ("Single-Tone Mode", "SNR, SINAD, THD, SFDR, harmonics vs tone frequency", page_tone_frequency),
    ("Single-Tone Mode", "ENOB and dynamic range", page_enob),
    ("Frequency Response", "Amplitude and slope per block to the cable end", page_frequency_response),
    ("Electrical Limits", "Compliance, resistor power, headroom", page_electrical_limits),
]
