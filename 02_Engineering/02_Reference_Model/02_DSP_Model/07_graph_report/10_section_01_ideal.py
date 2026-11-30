"""
Report section 01 — ideal reference: PRBS15, EN 300 429 16-QAM, normalization, upsampling,
RRC pulse shaping and IF modulation, each followed by its parameter studies.

Every page function takes (d, page): d = 04_build_report.collect_data(), page = factory
page(parameters, values, caption, grid) -> (fig, axes). Header text comes from PAGES.
"""

from importlib import import_module

import numpy as np

import params

_ideal = import_module("01_ideal_reference")
_inst = import_module("05_measurement_instruments")
_old = import_module("07_graph_report.03_report_figures")
_eng = import_module("07_graph_report.05_sweep_engine")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant

PERIOD = 2 ** 15 - 1
SPS = params.SAMPLES_PER_SYMBOL
RS, FS, FC = params.SYMBOL_RATE, params.SAMPLE_RATE, params.IF_FREQUENCY


def _bits(d):
    return np.asarray(d["r"]["bits"], dtype=int)


def _lfsr_states(num_bits, seed=0x00A9):
    """Register value after every step (same recursion as prbs15_generator, for display only)."""
    register, states = seed, np.empty(num_bits, dtype=int)
    for n in range(num_bits):
        feedback = ((register >> 13) ^ (register >> 14)) & 1
        register = ((register << 1) & 0x7FFF) | feedback
        states[n] = register
    return states


def _run_lengths(bits):
    change = np.flatnonzero(np.diff(bits)) + 1
    edges = np.concatenate(([0], change, [bits.size]))
    return np.diff(edges)


# ------------------------------------------------------------------ PRBS15

def page_prbs_sequence(d, page):
    bits = _bits(d)
    states = _lfsr_states(200)
    runs = _run_lengths(bits)
    ones = int(bits.sum())
    fig, ax = page({"Generator": "1 + x^14 + x^15 (EN 300 429 cl. 7.1)", "Seed": "0x00A9 = 100101010000000",
                    "Output": "feedback bit, not inverted", "Bits generated": f"{bits.size}",
                    "Period": f"2^15 - 1 = {PERIOD}"}, {
        "Bits": f"{bits.size}", "Ones / zeros": f"{ones} / {bits.size - ones}",
        "Balance (1s - 0s)": f"{2 * ones - bits.size:+d}",
        "Ones fraction": f"{ones / bits.size:.5f}",
        "Longest run": f"{runs.max()} bits",
        "Mean run": f"{runs.mean():.3f} bits (ideal 2)",
        "Runs": f"{runs.size}",
    }, "PRBS15 bit source: first bits, 15-bit LFSR register value after each step, bit "
       "distribution and run-length histogram of the generated record. The generator polynomial "
       "and seed fix the sequence; the record length sets how much of the 32767-bit period is used.",
        (2, 2))
    ax[0].step(np.arange(64), bits[:64], where="post", color=T.BLUE)
    ax[0].set(xlabel="Bit index", ylabel="Bit", title="First 64 bits", ylim=(-0.2, 1.3))
    ax[1].plot(states, ".", markersize=3, color=T.PURPLE)
    ax[1].set(xlabel="Step", ylabel="Register value", title="LFSR state (first 200 steps)",
              ylim=(0, 2 ** 15))
    ax[2].bar(["0", "1"], [bits.size - ones, ones], color=[T.SKY, T.BLUE])
    ax[2].axhline(bits.size / 2, color=T.IDEAL, linestyle=":", linewidth=0.9, label="N / 2")
    ax[2].set(ylabel="Count", title="Bit distribution")
    T.legend(ax[2], loc="lower center")
    k = np.arange(1, runs.max() + 1)
    counts = np.array([np.sum(runs == i) for i in k])
    ax[3].bar(k, counts, color=T.GREEN, label="measured")
    ax[3].plot(k, runs.size * 0.5 ** k, "o:", color=T.IDEAL, markersize=3,
               label="runs * 2^-k (ideal random)")
    ax[3].set(yscale="log", xlabel="Run length (bits)", ylabel="Number of runs",
              title="Run-length histogram")
    T.legend(ax[3])
    return fig


def page_prbs_correlation(d, page):
    period = 2 * np.asarray(_ideal.prbs15_generator(PERIOD), dtype=float) - 1
    spectrum = np.fft.fft(period)
    circular = np.real(np.fft.ifft(spectrum * np.conj(spectrum))) / PERIOD
    bits = 2 * _bits(d).astype(float) - 1
    n = bits.size
    linear = np.correlate(bits[:4096], bits[:4096], "full")[4095:] / 4096
    psd = np.abs(spectrum) ** 2 / PERIOD
    lag = np.arange(-64, 65)
    fig, ax = page({"Sequence": "PRBS15, +-1 (NRZ)", "Period": f"{PERIOD} bits",
                    "Record used": f"{n} bits"}, {
        "Periodic peak": f"{circular[0]:.4f}",
        "Periodic off-peak": f"{circular[1]:.6f}",
        "Ideal off-peak": f"{-1 / PERIOD:.6f} (-1/N)",
        "Aperiodic max": f"{np.max(np.abs(linear[1:])):.4f} (4096 bits)",
        "Spectral lines": f"{PERIOD - 1} equal",
        "Line flatness": f"{np.ptp(10 * np.log10(psd[1:])):.2e} dB",
    }, "Periodic autocorrelation of one full PRBS15 period (+-1 values) and the power spectrum of "
       "that period. The LFSR polynomial makes the sequence a maximum-length sequence: two-valued "
       "autocorrelation and equal spectral lines except DC.", (1, 2))
    ax[0].plot(lag, np.roll(circular, 64)[:129], "o-", color=T.BLUE, markersize=2.5, linewidth=0.7)
    ax[0].set(xlabel="Lag (bits)", ylabel="R(k)", title="Periodic autocorrelation (one period)")
    k = np.arange(1, PERIOD // 2)
    ax[1].plot(k / PERIOD, 10 * np.log10(psd[k]), color=T.BLUE, linewidth=0.6)
    ax[1].set(xlabel="Frequency (cycles / bit)", ylabel="Power (dB)", title="Line spectrum of one period",
              ylim=(-5, 5))
    return fig


def page_prbs_study(d, page):
    seeds = cfg.PRBS_SEEDS
    balance, periods = [], []
    for seed in seeds:
        bits = np.asarray(_ideal.prbs15_generator(params.NUM_BITS, seed))
        balance.append(bits.mean())
    lengths = cfg.PRBS_RECORD_BITS
    long_bits = np.asarray(_ideal.prbs15_generator(max(lengths)))
    fraction, symbol_spread = [], []
    for length in lengths:
        b = long_bits[:length]
        fraction.append(b.mean())
        sym = b[:length // 4 * 4].reshape(-1, 4) @ np.array([8, 4, 2, 1])
        counts = np.bincount(sym, minlength=16)
        symbol_spread.append(100 * (counts.max() - counts.min()) / counts.mean())
    fig, ax = page({"Seed sweep": ", ".join(f"0x{s:04X}" for s in seeds),
                    "Record sweep": f"{lengths[0]} ... {lengths[-1]} bits",
                    "Baseline": f"seed 0x00A9 (EN 300 429), {params.NUM_BITS} bits"}, {
        "Ones frac. range": f"{min(balance):.4f} ... {max(balance):.4f}",
        "Full period ones": f"{np.mean(long_bits[:PERIOD]):.6f}",
        "Ideal full period": f"{2 ** 14 / PERIOD:.6f}",
        "Spread @ baseline": f"{np.interp(params.NUM_BITS, lengths, symbol_spread):.1f} %",
    }, "Ones fraction for several LFSR seeds (same record length), and ones fraction and 16-QAM "
       "symbol-count spread versus record length. Seed and NUM_SYMBOLS are the only configurable "
       "PRBS parameters: the seed shifts the start inside the period, the length sets which part is used.",
        (1, 2))
    ax[0].bar([f"0x{s:04X}" for s in seeds], balance, color=T.BLUE)
    ax[0].axhline(0.5, color=T.IDEAL, linestyle=":", linewidth=0.9)
    ax[0].set(ylabel="Ones fraction", title=f"Seed ({params.NUM_BITS} bits)", ylim=(0.49, 0.51))
    ax[0].tick_params(axis="x", labelrotation=30)
    T.plot_sweep(ax[1], lengths, fraction, color=T.BLUE, label="ones fraction", logx=True,
                 baseline=params.NUM_BITS, xlabel="Record length (bits)", ylabel="Ones fraction",
                 title="Record length")
    twin = ax[1].twinx()
    twin.plot(lengths, symbol_spread, "s--", color=T.ORANGE, markersize=3, label="symbol spread (%)")
    twin.set_ylabel("Symbol count spread (max-min)/mean (%)")
    twin.grid(False)
    T.legend(ax[1], loc="upper center")
    twin.legend(fontsize=6.5, loc="upper right")
    return fig


# ------------------------------------------------------------------ EN 300 429 16-QAM

def page_qam_statistics(d, page):
    r = d["r"]
    sym = r["symbols"]
    levels = np.array([-3, -1, 1, 3])
    codes = np.array([np.argmin(np.abs(levels - s.real)) * 4 + np.argmin(np.abs(levels - s.imag)) for s in sym])
    counts = np.bincount(codes, minlength=16)
    energy = np.mean(np.abs(sym) ** 2)
    fig, ax = page({"Mapping": "EN 300 429 Fig. 7, Ik Qk b1 b0; MSBs differential (cl. 8)", "Levels": "-3, -1, +1, +3",
                    "Symbols": f"{sym.size}"}, {
        "Count min / max": f"{counts.min()} / {counts.max()}",
        "Expected": f"{sym.size / 16:.0f} per symbol",
        "Es (raw)": f"{energy:.4f} (theory 10)",
        "I levels mean": f"{np.mean(sym.real):+.4f}",
        "Q levels mean": f"{np.mean(sym.imag):+.4f}",
        "Min distance": "2 (raw) = 0.6325 (Es = 1)",
    }, "Quadrant rotation chosen by the differentially coded MSBs, occurrence of the 16 symbols and of the four "
       "amplitude levels per axis in the transmitted record. The mapping table fixes the "
       "alphabet; the PRBS record sets how evenly the symbols are used.", (2, 2))
    msb = np.asarray(r["bits"]).reshape(-1, 4)[:, :2]
    rotation = [np.sum((msb[:, 0] == a) & (msb[:, 1] == b)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    ax[0].bar(["00: 0", "10: +90", "11: +180", "01: +270"], rotation, color=T.PURPLE)
    ax[0].axhline(sym.size / 4, color=T.IDEAL, linestyle=":", linewidth=0.9)
    ax[0].set(xlabel="A_k B_k: quadrant rotation (deg)", ylabel="Count", title="Differential MSBs (cl. 8)")
    ax[1].bar(range(16), counts, color=T.BLUE)
    ax[1].axhline(sym.size / 16, color=T.IDEAL, linestyle=":", linewidth=0.9, label="N / 16")
    ax[1].set(xlabel="Symbol index (I level x 4 + Q level)", ylabel="Count", title="Symbol occurrence")
    T.legend(ax[1], loc="lower right")
    for part, color, offset, name in ((np.real, T.BLUE, -0.2, "I"), (np.imag, T.ORANGE, 0.2, "Q")):
        c = [np.sum(part(sym) == level) for level in levels]
        ax[2].bar(levels + offset, c, width=0.4, color=color, label=name)
    ax[2].set(xlabel="Level", ylabel="Count", title="Per-axis level distribution")
    T.legend(ax[2], loc="lower right")
    points = np.unique(r["normalized_symbols"])
    ax[3].scatter(points.real, points.imag, color=T.BLUE, s=20, zorder=3)
    dmin = 2 / np.sqrt(10)
    for p in points:
        for q in points:
            if 0 < abs(p - q) < dmin * 1.01 and (p.real < q.real or p.imag < q.imag):
                ax[3].plot([p.real, q.real], [p.imag, q.imag], color=T.GREY, linewidth=0.6)
    ax[3].annotate(f"d_min = {dmin:.4f}", xy=(0, 0), ha="center", fontsize=7)
    ax[3].set(xlabel="I", ylabel="Q", title="Nearest-neighbour distances (Es = 1)",
              xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal")
    return fig


# ------------------------------------------------------------------ normalization

def page_normalization(d, page):
    r = d["r"]
    raw, norm = r["symbols"], r["normalized_symbols"]
    factor = 1 / np.sqrt(params.QAM_AVG_ENERGY)
    energy = np.abs(norm) ** 2
    fig, ax = page({"QAM_AVG_ENERGY": f"{params.QAM_AVG_ENERGY:g}", "Target Es": "1"}, {
        "Factor": f"1/sqrt({params.QAM_AVG_ENERGY:g}) = {factor:.5f}",
        "Theoretical Es": f"{params.QAM_AVG_ENERGY:g} (raw) -> 1",
        "Sequence Es": f"{np.mean(energy):.5f}",
        "Peak energy": f"{energy.max():.3f}",
        "PAPR (symbols)": f"{10 * np.log10(energy.max() / energy.mean()):.3f} dB",
        "Energy rings": "0.2, 1.0, 1.8",
    }, "Symbols before and after division by sqrt(QAM_AVG_ENERGY), distribution of symbol energy "
       "and the linear scaling law. The normalization constant sets the average symbol energy to 1 "
       "so that EVM and powers have a fixed reference.", (2, 2))
    up = np.unique(raw)
    ax[0].scatter(up.real, up.imag, color=T.GREY, s=18)
    ax[0].set(title="Before (raw levels)", xlabel="I", ylabel="Q", aspect="equal", xlim=(-4, 4), ylim=(-4, 4))
    un = np.unique(norm)
    ax[1].scatter(un.real, un.imag, color=T.BLUE, s=18)
    ax[1].set(title="After (Es = 1)", xlabel="I", ylabel="Q", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    values, counts = np.unique(np.round(energy, 6), return_counts=True)
    ax[2].bar([f"{v:.1f}" for v in values], counts, color=T.GREEN)
    ax[2].axvline(-0.5, color=T.GREY)
    ax[2].set(xlabel="|s|^2", ylabel="Count", title=f"Symbol energy (mean {np.mean(energy):.4f})")
    a = np.linspace(-3, 3, 7)
    ax[3].plot(a, a * factor, "o-", color=T.BLUE, markersize=3)
    ax[3].set(xlabel="Raw level", ylabel="Normalized level", title=f"Scaling (slope {factor:.4f})")
    return fig


# ------------------------------------------------------------------ upsampling

def page_upsampling(d, page):
    r = d["r"]
    k = np.arange(20, 28)
    n = np.arange(k[0] * SPS, (k[-1] + 1) * SPS)
    up = r["upsampled_symbols"]
    f_sym, p_sym = np.fft.rfftfreq(4096, 1 / RS), np.abs(np.fft.rfft(r["normalized_symbols"].real[:4096])) ** 2
    seg = up.real[:4096 * SPS]
    spec = np.abs(np.fft.rfft(seg)) ** 2
    f_up = np.fft.rfftfreq(seg.size, 1 / FS)
    fig, ax = page(relevant("tx", "rrc"), {
        "Samples/symbol": f"{SPS}",
        "Length before": f"{r['normalized_symbols'].size} symbols",
        "Length after": f"{up.size} samples",
        "Non-zero fraction": f"{np.mean(up != 0):.4f} (1/{SPS})",
        "Spectral images": f"every {RS / 1e6:g} MHz",
    }, "Symbol stream (I) at the symbol rate and after zero insertion at Fs, and the spectrum of "
       "the zero-inserted stream. SAMPLES_PER_SYMBOL = Fs / Rs sets the grid; zero insertion repeats "
       "the symbol spectrum every Rs, which the RRC filter removes.", (2, 1))
    ax[0].stem(n / FS * 1e6, up.real[n], basefmt=" ", linefmt=T.GREY, markerfmt=" ")
    ax[0].plot(k / RS * 1e6, r["normalized_symbols"].real[k], "o", color=T.BLUE, label="symbols (I)")
    ax[0].set(xlabel="Time (us)", ylabel="Amplitude", title="Zero-inserted I stream")
    T.legend(ax[0], loc="upper right")
    smooth = np.convolve(spec, np.ones(64) / 64, "same")
    ax[1].plot(f_up / 1e6, 10 * np.log10(smooth / smooth.max() + 1e-12), color=T.BLUE, linewidth=0.7)
    ax[1].set(xlabel="Frequency (MHz)", ylabel="Relative power (dB)", xlim=(0, 5 * RS / 1e6),
              ylim=(-30, 3), title="Spectrum after zero insertion (periodic in Rs)")
    return fig


def page_sps_sweep(d, page):
    e = d["engine"]
    values = cfg.SPS_SWEEP
    taps, margin, evm, evm_load = [], [], [], []
    for sps in values:
        fs = sps * RS
        c = _eng.rate_constants(sample_rate=fs)
        taps.append(params.RRC_SPAN * sps + 1)
        margin.append((fs / 2 - FC - (1 + params.RRC_ROLLOFF) * RS / 2) / 1e6)
        valid = margin[-1] > 0
        m = e.point("ideal", constants=c, at="fpga") if valid else None
        evm.append(np.nan if m is None else m["evm"])
        ml = e.point("fpga", constants=c, at="load") if valid and fs >= 20e6 else None
        evm_load.append(np.nan if ml is None else ml["evm"])
    fig, ax = page({"Sps sweep": ", ".join(map(str, values)), "Symbol rate": f"{RS / 1e6:g} MBd (fixed)",
                    "Fs": "sps * Rs", "IF": f"{FC / 1e6:g} MHz", "RRC": f"a = {params.RRC_ROLLOFF}, span {params.RRC_SPAN}",
                    "Load EVM": "full chain, Fs >= 20 MSa/s"},
                   {**T.sweep_values("EVM ideal", values, evm, "%", SPS),
                    **T.sweep_values("EVM load", values, evm_load, "%", SPS),
                    "Min valid sps": f"{min(v for v, m in zip(values, margin) if m > 0)}"},
                   "Samples-per-symbol sweep at fixed symbol rate (Fs = sps * Rs). The sps sets the FIR "
                   "length, the margin between the IF band edge and Fs/2, and the DAC image positions; "
                   "invalid points (IF band above Fs/2) are marked x.", (2, 2))
    T.plot_sweep(ax[0], values, taps, logx=True, baseline=SPS, xlabel="Samples per symbol",
                 ylabel="RRC taps", title="FIR length", color=T.PURPLE)
    T.plot_sweep(ax[1], values, margin, logx=True, baseline=SPS, xlabel="Samples per symbol",
                 ylabel="Fs/2 - (fc + BW/2) (MHz)", title="Nyquist margin of the IF band", color=T.GREEN)
    ax[1].axhline(0, color=T.VERMILION, linestyle=":", linewidth=1)
    T.plot_sweep(ax[2], values, evm, logx=True, baseline=SPS, xlabel="Samples per symbol",
                 ylabel="EVM (%)", title="EVM, ideal IF (VSA at Fs)")
    T.plot_sweep(ax[3], values, evm_load, logx=True, baseline=SPS, xlabel="Samples per symbol",
                 ylabel="EVM (%)", title="EVM at the load (FPGA + DAC + analog)", color=T.VERMILION,
                 target=T.EVM_TARGET, target_label=T.EVM_LABEL)
    for a in ax:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ RRC

def _rrc(alpha, span, sps=SPS):
    return _ideal.design_rrc(alpha, span, sps)


def _magnitude_db(h, fs=FS, n=1 << 18):
    H = np.abs(np.fft.rfft(h, n))
    return np.fft.rfftfreq(n, 1 / fs), 20 * np.log10(np.maximum(H / H[0], 1e-12))


def _stopband(h, alpha):
    f, db = _magnitude_db(h)
    return float(np.max(db[f > 1.1 * (1 + alpha) * RS / 2]))


def page_rrc_matched(d, page):
    h = d["r"]["rrc_coefficients"]
    rc = np.convolve(h, h[::-1])
    c = int(np.argmax(rc))
    t = (np.arange(rc.size) - c) / SPS
    taps = rc[c % SPS::SPS] / rc[c]
    idx = np.arange(taps.size) - c // SPS
    side = np.delete(taps, c // SPS)
    worst, rms = T.residual_isi(h, h, SPS)
    fig, ax = page(relevant("rrc"), {
        "Peak (RRC*RRC)": f"{rc[c]:.6f}", "Worst ISI": f"{worst:.1f} dB",
        "RMS ISI (sum)": f"{rms:.1f} dB", "Implied EVM floor": f"{100 * 10 ** (rms / 20):.3f} %",
        "Taps": f"{h.size}",
    }, "Transmit RRC convolved with the matched receive RRC (raised cosine) and its samples at "
       "symbol instants. Span truncation leaves non-zero residual ISI at the other symbol "
       "instants, which sets the EVM floor of the ideal chain.", (1, 2))
    ax[0].plot(t, rc / rc[c], color=T.BLUE)
    ax[0].plot(idx, taps, "o", color=T.VERMILION, markersize=3)
    ax[0].set(xlabel="Time (symbol periods)", ylabel="Normalized", title="RRC * matched RRC",
              xlim=(-params.RRC_SPAN, params.RRC_SPAN))
    mask = idx != 0
    ax[1].bar(idx[mask], 20 * np.log10(np.abs(taps[mask]) + 1e-12) + 120, color=T.ORANGE, bottom=-120)
    ax[1].set(xlabel="Symbol offset", ylabel="|ISI| (dB rel. peak)", title="Residual ISI per symbol",
              ylim=(-120, 0))
    return fig


def page_rrc_rolloff_shapes(d, page):
    alphas = cfg.RRC_ROLLOFFS
    fig, ax = page({"Roll-off sweep": f"{alphas[0]} ... {alphas[-1]}", "Baseline": f"{params.RRC_ROLLOFF}",
                    "Span (fixed)": f"{params.RRC_SPAN} symbols", "Samples/symbol": f"{SPS}"},
                   None, "RRC impulse and magnitude responses for several roll-off factors at fixed span. "
                   "The roll-off sets the excess bandwidth (1 + a) Rs and how fast the pulse tails decay.",
                   (1, 2))
    values = {}
    for a, color in zip(alphas, T.CYCLE):
        h = _rrc(a, params.RRC_SPAN)
        t = (np.arange(h.size) - h.size // 2) / SPS
        width = 1.6 if a == params.RRC_ROLLOFF else 0.9
        ax[0].plot(t, h / h.max(), color=color, linewidth=width, label=f"a = {a}")
        f, db = _magnitude_db(h)
        ax[1].plot(f / 1e6, db, color=color, linewidth=width, label=f"a = {a}")
        values[f"Stopband a={a}"] = f"{_stopband(h, a):.1f} dB"
    ax[0].set(xlabel="Time (symbol periods)", ylabel="h / h[0]", title="Impulse response")
    ax[1].set(xlabel="Frequency (MHz)", ylabel="|H(f)| (dB)", title="Magnitude response",
              xlim=(0, 1.5 * RS / 1e6), ylim=(-90, 5))
    T.legend(ax[1], loc="lower left")
    import_module("07_graph_report.02_report_page").write_values(fig, values)
    return fig


def page_rrc_span_shapes(d, page):
    spans = cfg.RRC_SPANS
    fig, ax = page({"Span sweep": f"{spans[0]} ... {spans[-1]} symbols", "Baseline": f"{params.RRC_SPAN}",
                    "Roll-off (fixed)": f"{params.RRC_ROLLOFF}", "Samples/symbol": f"{SPS}"},
                   None, "RRC impulse and magnitude responses for several spans at fixed roll-off. "
                   "The span truncates the pulse tails: a longer filter lowers the stopband and the "
                   "residual ISI at the cost of taps and delay.", (1, 2))
    values = {}
    for span, color in zip(spans, T.CYCLE):
        h = _rrc(params.RRC_ROLLOFF, span)
        t = (np.arange(h.size) - h.size // 2) / SPS
        width = 1.6 if span == params.RRC_SPAN else 0.9
        ax[0].plot(t, h / h.max(), color=color, linewidth=width, label=f"span {span}")
        f, db = _magnitude_db(h)
        ax[1].plot(f / 1e6, db, color=color, linewidth=width, label=f"span {span}")
        values[f"Stopband span {span}"] = f"{_stopband(h, params.RRC_ROLLOFF):.1f} dB"
    ax[0].set(xlabel="Time (symbol periods)", ylabel="h / h[0]", title="Impulse response", xlim=(-12, 12))
    ax[1].set(xlabel="Frequency (MHz)", ylabel="|H(f)| (dB)", title="Magnitude response",
              xlim=(0, 1.5 * RS / 1e6), ylim=(-110, 5))
    T.legend(ax[1], loc="lower left")
    import_module("07_graph_report.02_report_page").write_values(fig, values)
    return fig


def page_rrc_span_study(d, page):
    spans = cfg.RRC_SPANS
    stop, worst, rms, taps, delay = [], [], [], [], []
    for span in spans:
        h = _rrc(params.RRC_ROLLOFF, span)
        stop.append(_stopband(h, params.RRC_ROLLOFF))
        w, r = T.residual_isi(h, h, SPS)
        worst.append(w)
        rms.append(r)
        taps.append(h.size)
        delay.append((h.size - 1) / 2 / FS * 1e6)
    fig, ax = page({"Span sweep": f"{spans[0]} ... {spans[-1]} symbols", "Roll-off": f"{params.RRC_ROLLOFF}",
                    "Samples/symbol": f"{SPS}", "Baseline span": f"{params.RRC_SPAN}"},
                   {**T.sweep_values("Stopband", spans, stop, "dB", params.RRC_SPAN),
                    **T.sweep_values("RMS ISI", spans, rms, "dB", params.RRC_SPAN),
                    "Taps @ base": f"{params.RRC_SPAN * SPS + 1}",
                    "Delay @ base": f"{params.RRC_SPAN / 2 / RS * 1e6:g} us (TX only)"},
                   "Filter-span sweep of the RRC alone (transmit + matched receive pair for ISI). The span "
                   "sets the stopband level, the residual ISI, the FIR length (FPGA multipliers) and the "
                   "group delay.", (2, 2))
    T.plot_sweep(ax[0], spans, stop, baseline=params.RRC_SPAN, xlabel="Span (symbols)",
                 ylabel="Stopband peak (dB)", title="Stopband attenuation", color=T.BLUE)
    T.plot_sweep(ax[1], spans, worst, baseline=params.RRC_SPAN, xlabel="Span (symbols)",
                 ylabel="ISI (dB)", title="Residual ISI (RRC * RRC)", color=T.VERMILION, label="worst")
    ax[1].plot(spans, rms, "s--", color=T.ORANGE, markersize=3, label="RMS (sum)")
    T.plot_sweep(ax[2], spans, taps, baseline=params.RRC_SPAN, xlabel="Span (symbols)",
                 ylabel="Taps", title=f"FIR taps (sps = {SPS})", color=T.PURPLE)
    T.plot_sweep(ax[3], spans, delay, baseline=params.RRC_SPAN, xlabel="Span (symbols)",
                 ylabel="Group delay (us)", title="TX filter group delay", color=T.GREEN)
    for a in ax:
        T.legend(a)
    return fig


def _rrc_points(e, name, values):
    """Ideal-chain metrics (VSA at Fs) and full-chain load metrics for an RRC constant sweep."""
    ideal = [e.point("ideal", constants={name: v}, at="fpga") for v in values]
    load = [e.point("fpga", constants={name: v}, at="load") for v in values]
    return ideal, load


def page_rrc_rolloff_study(d, page):
    e = d["engine"]
    alphas = cfg.RRC_ROLLOFFS
    ideal, load = _rrc_points(e, "RRC_ROLLOFF", alphas)
    isi = [T.residual_isi(_rrc(a, params.RRC_SPAN), _rrc(a, params.RRC_SPAN), SPS)[1] for a in alphas]
    a0 = params.RRC_ROLLOFF
    fig, ax = page({"Roll-off sweep": f"{alphas[0]} ... {alphas[-1]}", "Span": f"{params.RRC_SPAN}",
                    "VSA filter": "matched to TX roll-off",
                    "ACLR channel": f"{params.RF_CHANNEL_BW_HZ / 1e6:.3g} MHz BW, {params.RF_CHANNEL_SPACING_HZ / 1e6:.3g} MHz spacing (fixed)",
                    "Load": "full chain to the output load"},
                   {**T.sweep_values("EVM ideal", alphas, _eng.series(ideal, "evm"), "%", a0),
                    **T.sweep_values("EVM load", alphas, _eng.series(load, "evm"), "%", a0, T.EVM_TARGET),
                    **T.sweep_values("ACLR load", alphas, _eng.series(load, "aclr"), "dB", a0, T.ACLR_TARGET)},
                   "Roll-off sweep through the ideal reference and the complete transmitter (FPGA, DAC, analog "
                   "output). The roll-off sets occupied bandwidth (1 + a) Rs, tail decay (ISI) and adjacent-channel "
                   "leakage; ACLR uses one fixed channel definition for all roll-offs.", (2, 2))
    T.plot_sweep(ax[0], alphas, _eng.series(ideal, "evm"), baseline=a0, label="ideal IF (Fs)",
                 xlabel="Roll-off a", ylabel="EVM (%)", title="EVM")
    ax[0].plot(alphas, _eng.series(load, "evm"), "s--", color=T.VERMILION, markersize=3, label="at the load")
    T.plot_sweep(ax[1], alphas, _eng.series(ideal, "aclr"), baseline=a0, label="ideal IF",
                 xlabel="Roll-off a", ylabel="ACLR worst side (dB)", title="ACLR (fixed channel)")
    ax[1].plot(alphas, _eng.series(load, "aclr"), "s--", color=T.VERMILION, markersize=3, label="at the load")
    T.mark_target(ax[1], T.ACLR_TARGET, f"{T.ACLR_TARGET:g} dB adopted target")
    obw = (1 + np.array(alphas)) * RS / 1e6
    T.plot_sweep(ax[2], alphas, obw, baseline=a0, xlabel="Roll-off a", ylabel="(1 + a) Rs (MHz)",
                 title="Occupied bandwidth", color=T.GREEN)
    ax[2].axhline(params.RF_CHANNEL_BW_HZ / 1e6, color=T.VERMILION, linestyle=":", label="ACLR channel BW")
    T.plot_sweep(ax[3], alphas, isi, baseline=a0, xlabel="Roll-off a", ylabel="RMS ISI (dB)",
                 title="Residual ISI (RRC * RRC)", color=T.PURPLE)
    for a in ax:
        T.legend(a)
    return fig


def page_rrc_span_end_to_end(d, page):
    e = d["engine"]
    spans = cfg.RRC_SPANS
    ideal, load = _rrc_points(e, "RRC_SPAN", spans)
    s0 = params.RRC_SPAN
    fig, ax = page({"Span sweep": f"{spans[0]} ... {spans[-1]} symbols", "Roll-off": f"{params.RRC_ROLLOFF}",
                    "VSA filter": "matched to TX span", "ACLR channel": "fixed (params 7)",
                    "Load": "full chain to the output load"},
                   {**T.sweep_values("EVM ideal", spans, _eng.series(ideal, "evm"), "%", s0),
                    **T.sweep_values("EVM load", spans, _eng.series(load, "evm"), "%", s0, T.EVM_TARGET),
                    **T.sweep_values("ACLR load", spans, _eng.series(load, "aclr"), "dB", s0, T.ACLR_TARGET)},
                   "Filter-span sweep through the ideal reference and the complete transmitter. The span "
                   "sets the truncation of the RRC: residual ISI (EVM floor) and stopband leakage (ACLR).",
                   (1, 2))
    T.plot_sweep(ax[0], spans, _eng.series(ideal, "evm"), baseline=s0, label="ideal IF (Fs)",
                 xlabel="Span (symbols)", ylabel="EVM (%)", title="EVM")
    ax[0].plot(spans, _eng.series(load, "evm"), "s--", color=T.VERMILION, markersize=3, label="at the load")
    T.plot_sweep(ax[1], spans, _eng.series(ideal, "aclr"), baseline=s0, label="ideal IF",
                 xlabel="Span (symbols)", ylabel="ACLR worst side (dB)", title="ACLR (fixed channel)")
    ax[1].plot(spans, _eng.series(load, "aclr"), "s--", color=T.VERMILION, markersize=3, label="at the load")
    T.mark_target(ax[1], T.ACLR_TARGET, f"{T.ACLR_TARGET:g} dB adopted target")
    for a in ax:
        T.legend(a)
    return fig


def _rrc_heatmap(d, page, key, unit, title, caption, reverse=False):
    e = d["engine"]
    alphas, spans = cfg.RRC_ROLLOFFS, cfg.RRC_SPANS
    if key == "isi":
        z = np.array([[T.residual_isi(_rrc(a, s), _rrc(a, s), SPS)[1] for a in alphas] for s in spans])
    else:
        z = _eng.series(_eng.sweep_2d(alphas, spans, lambda a, s: e.point(
            "ideal", constants={"RRC_ROLLOFF": a, "RRC_SPAN": s}, at="fpga")), key)
    base = (spans.index(params.RRC_SPAN), alphas.index(params.RRC_ROLLOFF))
    fig, ax = page({"Roll-off": f"{alphas[0]} ... {alphas[-1]}", "Span": f"{spans[0]} ... {spans[-1]} symbols",
                    "Chain": "ideal reference, VSA at Fs" if key != "isi" else "RRC * matched RRC",
                    "ACLR channel": "fixed (params 7)"},
                   {"Baseline": f"{z[base]:.3g} {unit}", "Min": f"{np.nanmin(z):.3g} {unit}",
                    "Max": f"{np.nanmax(z):.3g} {unit}", "Cells": f"{np.isfinite(z).sum()} valid"},
                   caption, (1, 1))
    T.heatmap(ax[0], z, [str(a) for a in alphas], [str(s) for s in spans], title=title,
              xlabel="Roll-off a", ylabel="Span (symbols)", unit=unit, baseline=base,
              fig=fig, fmt_cell="{:.2f}" if key == "evm" else "{:.1f}", reverse=reverse)
    return fig


def page_rrc_heat_evm(d, page):
    return _rrc_heatmap(d, page, "evm", "%", "EVM (%) of the ideal chain; red box = baseline",
                        "Two-dimensional sweep of RRC roll-off and span, ideal floating-point chain. "
                        "Together they set the residual ISI of the matched pair, i.e. the EVM floor.",
                        reverse=True)


def page_rrc_heat_aclr(d, page):
    return _rrc_heatmap(d, page, "aclr", "dB", "ACLR worst side (dB), fixed channel; red box = baseline",
                        "Two-dimensional sweep of RRC roll-off and span with one fixed ACLR channel "
                        "definition. Roll-off sets the spectral width, span the stopband leakage.")


def page_rrc_heat_isi(d, page):
    return _rrc_heatmap(d, page, "isi", "dB", "RMS residual ISI (dB); red box = baseline",
                        "Residual inter-symbol interference of the transmit RRC and matched receive RRC "
                        "for every roll-off and span. Both set how fast the pulse tails decay before truncation.",
                        reverse=True)


# ------------------------------------------------------------------ IF modulation

def page_if_time(d, page):
    r = d["r"]
    n = np.arange(d["start"], d["start"] + 400)
    t = n / FS * 1e6
    bb = r["pulse_shaped_symbols"][n]
    x = r["if_samples"]
    fig, ax = page(relevant("tx"), {
        "Carrier": f"{FC / 1e6:g} MHz", "Samples / cycle": f"{FS / FC:g}",
        "IF peak": f"{np.max(np.abs(x)):.4f}", "IF RMS": f"{np.sqrt(np.mean(x ** 2)):.4f}",
        "IF PAPR": f"{10 * np.log10(np.max(x ** 2) / np.mean(x ** 2)):.2f} dB",
        "Envelope peak": f"{np.max(np.abs(r['pulse_shaped_symbols'])):.4f}",
    }, "Baseband I and Q, the cosine and sine carriers and the real IF signal "
       "x = I cos(2 pi fc t) - Q sin(2 pi fc t) with its envelope |I + jQ|. The IF frequency "
       "sets the carrier; the envelope is set by the shaped symbols.", (3, 1))
    ax[0].plot(t, bb.real, color=T.BLUE, label="I")
    ax[0].plot(t, bb.imag, color=T.ORANGE, label="Q")
    ax[0].set(ylabel="Amplitude", title="Baseband I / Q")
    ax[1].plot(t[:100], np.cos(2 * np.pi * FC * n[:100] / FS), color=T.BLUE, label="cos")
    ax[1].plot(t[:100], -np.sin(2 * np.pi * FC * n[:100] / FS), color=T.ORANGE, label="-sin")
    ax[1].set(ylabel="Carrier", title="Carriers (first 1 us)")
    ax[2].plot(t, x[n], color=T.GREEN, label="IF")
    ax[2].plot(t, np.abs(bb), color=T.IDEAL, linewidth=0.8, label="+- envelope")
    ax[2].plot(t, -np.abs(bb), color=T.IDEAL, linewidth=0.8)
    ax[2].set(xlabel="Time (us)", ylabel="Amplitude", title="IF waveform and envelope")
    for a in ax:
        T.legend(a, loc="upper right", ncol=2)
    return fig


def page_if_study(d, page):
    e = d["engine"]
    f = np.asarray(cfg.IF_SWEEP_HZ)
    bw = (1 + params.RRC_ROLLOFF) * RS
    sinc = 20 * np.log10(np.abs(np.sinc(f / FS)))
    tilt = 20 * np.log10(np.abs(np.sinc((f + bw / 2) / FS) / np.sinc((f - bw / 2) / FS)))
    margin = (FS / 2 - f - bw / 2) / 1e6
    load = []
    for fc in f:
        ok = f_ok = (fc - bw / 2 > 0) and (fc + bw / 2 < FS / 2)
        m = e.point("fpga", constants={"IF_FREQUENCY": float(fc)}, at="load") if ok else None
        load.append(m)
    evm = _eng.series(load, "evm")
    image = -_eng.series(load, "image_dbc")
    fig, ax = page({"IF sweep": f"{f[0] / 1e6:g} ... {f[-1] / 1e6:g} MHz", "Sample rate": f"{FS / 1e6:g} MSa/s (fixed)",
                    "Channel": f"(1 + a) Rs = {bw / 1e6:.3g} MHz", "Baseline IF": f"{FC / 1e6:g} MHz",
                    "Sinc": "ZOH, analytic", "Load": "full chain, filter fixed"},
                   {"Sinc @ base": f"{20 * np.log10(np.sinc(FC / FS)):.3f} dB",
                    "Tilt @ base": f"{20 * np.log10(np.sinc((FC + bw / 2) / FS) / np.sinc((FC - bw / 2) / FS)):.3f} dB",
                    "Nyquist margin": f"{(FS / 2 - FC - bw / 2) / 1e6:.2f} MHz",
                    "Image @ base": f"{(FS - FC) / 1e6:g} MHz",
                    **T.sweep_values("EVM load", f / 1e6, evm, "%", FC / 1e6, T.EVM_TARGET),
                    **T.sweep_values("Image rej.", f / 1e6, image, "dB", FC / 1e6)},
                   "IF-frequency sweep at fixed Fs: ZOH sinc attenuation and in-channel tilt (analytic), margin "
                   "to Fs/2, positions of the first images Fs +- fc, and EVM / image rejection measured at the "
                   "load. The IF places the signal between DC and Fs/2 and moves the images toward the filter passband.",
                   (2, 2))
    fm = f / 1e6
    T.plot_sweep(ax[0], fm, sinc, baseline=FC / 1e6, label="sinc at fc", xlabel="IF (MHz)",
                 ylabel="dB", title="DAC sinc attenuation (analytic)")
    ax[0].plot(fm, tilt, "s--", color=T.ORANGE, markersize=3, label="tilt across channel")
    T.plot_sweep(ax[1], fm, margin, baseline=FC / 1e6, xlabel="IF (MHz)", ylabel="MHz",
                 title="Nyquist margin Fs/2 - (fc + BW/2)", color=T.GREEN)
    ax[1].axhline(0, color=T.VERMILION, linestyle=":")
    for k, color in ((1, T.BLUE), (2, T.PURPLE)):
        ax[2].plot(fm, (k * FS - f) / 1e6, color=color, label=f"{k}Fs - fc")
        ax[2].plot(fm, (k * FS + f) / 1e6, "--", color=color, label=f"{k}Fs + fc")
    ax[2].plot(fm, fm, color=T.IDEAL, label="fc")
    T.mark_baseline(ax[2], FC / 1e6)
    ax[2].set(xlabel="IF (MHz)", ylabel="Frequency (MHz)", title="Signal and image positions")
    T.plot_sweep(ax[3], fm, evm, baseline=FC / 1e6, xlabel="IF (MHz)", ylabel="EVM (%)",
                 title="EVM at the load", color=T.VERMILION, label="EVM")
    T.twin(ax[3], fm, image, "Image rejection (dB)", "image rejection", color=T.GREEN, loc="center right")
    for a in ax:
        T.legend(a, loc="best")
    return fig


def page_fs_study(d, page):
    e = d["engine"]
    rates = [float(v) for v in cfg.FS_SWEEP_HZ]
    bw = (1 + params.RRC_ROLLOFF) * RS
    sps, taps, sinc, image_f, evm, image = [], [], [], [], [], []
    for fs in rates:
        try:
            c = _eng.rate_constants(sample_rate=fs)
        except ValueError:
            sps.append(np.nan); taps.append(np.nan); sinc.append(np.nan); image_f.append(np.nan)
            evm.append(np.nan); image.append(np.nan)
            continue
        sps.append(c["SAMPLES_PER_SYMBOL"])
        taps.append(params.RRC_SPAN * c["SAMPLES_PER_SYMBOL"] + 1)
        sinc.append(20 * np.log10(np.sinc(FC / fs)))
        image_f.append((fs - FC) / 1e6)
        ok = FC + bw / 2 < fs / 2
        m = e.point("fpga", constants=c, at="load") if ok else None
        evm.append(np.nan if m is None else m["evm"])
        image.append(np.nan if m is None or m["image_dbc"] is None else -m["image_dbc"])
    rm = np.array(rates) / 1e6
    f0 = FS / 1e6
    fig, ax = page({"Fs sweep": f"{rm[0]:g} ... {rm[-1]:g} MSa/s", "Symbol rate": f"{RS / 1e6:g} MBd (fixed)",
                    "IF": f"{FC / 1e6:g} MHz (fixed)", "Analog grid": f"M = {params.ANALOG_OVERSAMPLING} * Fs",
                    "Filter": "baseline (fixed)", "Pipelines": "01 and 02 rebuilt for every Fs"},
                   {**T.sweep_values("EVM load", rm, evm, "%", f0, T.EVM_TARGET),
                    **T.sweep_values("Image rej.", rm, image, "dB", f0),
                    "Taps @ base": f"{params.RRC_SPAN * SPS + 1}",
                    "DAC update @ base": f"{FS / 1e6:g} MS/s x {params.DAC_BITS} bit = {FS * params.DAC_BITS / 1e9:.2f} Gbit/s"},
                   "DAC sample-rate sweep with symbol rate and IF fixed; the ideal and bit-true pipelines are "
                   "rebuilt for each Fs. Fs sets the samples per symbol (FIR length), the sinc droop at fc, "
                   "the image positions Fs +- fc and the DAC interface rate.", (2, 2))
    T.plot_sweep(ax[0], rm, taps, baseline=f0, xlabel="Fs (MSa/s)", ylabel="Taps", title="Samples/symbol and FIR taps",
                 color=T.PURPLE, label="RRC taps")
    T.twin(ax[0], rm, sps, "Samples per symbol", "sps", color=T.ORANGE, loc="lower right")
    T.plot_sweep(ax[1], rm, sinc, baseline=f0, xlabel="Fs (MSa/s)", ylabel="dB", title="Sinc attenuation at fc",
                 color=T.BLUE)
    T.plot_sweep(ax[2], rm, image_f, baseline=f0, xlabel="Fs (MSa/s)", ylabel="MHz", title="First image Fs - fc",
                 color=T.GREEN, label="Fs - fc")
    ax[2].axhline(params.RECON_FILTER_CUTOFF_HZ / 1e6, color=T.VERMILION, linestyle=":", label="filter cutoff")
    T.plot_sweep(ax[3], rm, evm, baseline=f0, xlabel="Fs (MSa/s)", ylabel="EVM (%)", title="EVM at the load",
                 color=T.VERMILION, label="EVM")
    T.twin(ax[3], rm, image, "Image rejection (dB)", "image rejection", color=T.GREEN, loc="center right")
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


PAGES = [
    ("PRBS15", "Bit sequence, LFSR state and run lengths", page_prbs_sequence),
    ("PRBS15", "Autocorrelation and line spectrum", page_prbs_correlation),
    ("PRBS15", "Seed and record-length study", page_prbs_study),
    ("16-QAM Mapping", "Constellation with bit labels (EN 300 429)", T.legacy(_old.page_constellation, "tx")),
    ("16-QAM Mapping", "Differential MSBs, symbol statistics, minimum distance", page_qam_statistics),
    ("Normalization", "Before/after, energy and scaling", page_normalization),
    ("Upsampling", "Zero insertion and spectrum", page_upsampling),
    ("Upsampling", "Samples-per-symbol sweep", page_sps_sweep),
    ("RRC Pulse Shaping", "Impulse response", T.legacy(_old.page_rrc_impulse, "rrc")),
    ("RRC Pulse Shaping", "Magnitude response", T.legacy(_old.page_rrc_magnitude, "rrc")),
    ("RRC Pulse Shaping", "Shaped baseband I", T.legacy(_old.page_baseband_i, "rrc")),
    ("RRC Pulse Shaping", "Shaped baseband Q", T.legacy(_old.page_baseband_q, "rrc")),
    ("RRC Pulse Shaping", "Matched filter and residual ISI", page_rrc_matched),
    ("RRC Pulse Shaping", "Pulse shape vs roll-off", page_rrc_rolloff_shapes),
    ("RRC Pulse Shaping", "Pulse shape vs span", page_rrc_span_shapes),
    ("RRC Pulse Shaping", "Span study: stopband, ISI, taps, delay", page_rrc_span_study),
    ("RRC Pulse Shaping", "Roll-off: EVM, ACLR, bandwidth, ISI (end to end)", page_rrc_rolloff_study),
    ("RRC Pulse Shaping", "Span: EVM and ACLR (end to end)", page_rrc_span_end_to_end),
    ("RRC Pulse Shaping", "Heatmap roll-off x span -> EVM", page_rrc_heat_evm),
    ("RRC Pulse Shaping", "Heatmap roll-off x span -> ACLR", page_rrc_heat_aclr),
    ("RRC Pulse Shaping", "Heatmap roll-off x span -> residual ISI", page_rrc_heat_isi),
    ("IF Modulation", "Baseband, carriers, IF and envelope", page_if_time),
    ("IF Modulation", "Baseband vs IF spectrum", T.legacy(_old.page_ideal_if_spectrum, "tx", "analyzer")),
    ("IF Modulation", "IF frequency study", page_if_study),
    ("IF Modulation", "DAC sample-rate study", page_fs_study),
]


# ================================================================== phase 2: rate and operating-point studies

def _rate_point(e, rs, fc=None):
    """Full-chain point at symbol rate rs (Fs fixed) and IF fc; None if the architecture rejects it."""
    try:
        c = _eng.rate_constants(symbol_rate=rs, if_frequency=fc)
    except ValueError:
        return None, "non-integer sps"
    a = params.RRC_ROLLOFF
    bw = (1 + a) * rs
    f_if = FC if fc is None else fc
    if f_if - bw / 2 <= 0 or f_if + bw / 2 >= FS / 2:
        return None, "channel outside 0 ... Fs/2"
    m = e.point("fpga", constants=c, at="load",
                measure={"channel_bandwidth": bw, "channel_spacing": bw / 0.9})
    return m, None


def page_symbol_rate(d, page):
    e = d["engine"]
    rates = list(cfg.SYMBOL_RATE_SWEEP)
    res = [_rate_point(e, r)[0] for r in rates]
    rm = np.array(rates) / 1e6
    sps = FS / np.array(rates)
    bits = 4 * np.array(rates) / 1e6
    fig, ax = page({"Rs sweep": f"{rm[0]:g} ... {rm[-1]:g} MBd", "Fs": f"{FS / 1e6:g} MSa/s (fixed)",
                    "IF": f"{FC / 1e6:g} MHz (fixed)", "Channel": "(1 + a) Rs, spacing / 0.9 (scaled)",
                    "Pipelines": "01 and 02 rebuilt for every Rs", "Plane": "CABLE_OUTPUT"},
                   {**T.sweep_values("EVM", rm, _eng.series(res, "evm"), "%", RS / 1e6, T.EVM_TARGET),
                    **T.sweep_values("ACLR", rm, _eng.series(res, "aclr"), "dB", RS / 1e6, T.ACLR_TARGET),
                    **T.sweep_values("Power", rm, _eng.series(res, "power_dbm"), "dBm", RS / 1e6),
                    "sps": " / ".join(f"{s:g}" for s in sps),
                    "Bit rate": " / ".join(f"{b:g}" for b in bits) + " Mbit/s"},
                   "Symbol-rate sweep at fixed Fs and IF: fewer samples per symbol, a wider channel (closer to the "
                   "filter edge and to DC) and a proportionally higher bit rate (4 bit/symbol). EVM and ACLR measured "
                   "at the cable end with the channel definition scaled to each Rs.", (2, 2))
    T.plot_sweep(ax[0], rm, _eng.series(res, "evm"), baseline=RS / 1e6, xlabel="Symbol rate (MBd)", ylabel="EVM (%)",
                 title="EVM at the cable end", color=T.VERMILION, target=T.EVM_TARGET, target_label=T.EVM_LABEL)
    T.plot_sweep(ax[1], rm, _eng.series(res, "aclr"), baseline=RS / 1e6, xlabel="Symbol rate (MBd)", ylabel="dB",
                 title="ACLR (scaled channel)", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[2], rm, bits, baseline=RS / 1e6, xlabel="Symbol rate (MBd)", ylabel="Mbit/s",
                 title="Bit rate (16-QAM, 4 bit/symbol)", color=T.BLUE, label="bit rate")
    T.twin(ax[2], rm, sps, "Samples per symbol", "sps", color=T.ORANGE)
    T.plot_sweep(ax[3], rm, (FC + (1 + params.RRC_ROLLOFF) * np.array(rates) / 2) / 1e6, baseline=RS / 1e6,
                 xlabel="Symbol rate (MBd)", ylabel="MHz", title="Upper channel edge vs filter cutoff",
                 color=T.PURPLE, label="fc + BW/2")
    if params.RECON_FILTER_CUTOFF_HZ:
        ax[3].axhline(params.RECON_FILTER_CUTOFF_HZ / 1e6, color=T.VERMILION, linestyle=":", label="filter cutoff")
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


def _rs_if_grid(d):
    e = d["engine"]
    rss, ifs = cfg.HEATMAP_RS, cfg.HEATMAP_IF_HZ
    evm = np.full((len(rss), len(ifs)), np.nan)
    aclr = np.full_like(evm, np.nan)
    flag = np.zeros(evm.shape, dtype=bool)
    for i, rs in enumerate(rss):
        for j, fc in enumerate(ifs):
            m, _ = _rate_point(e, rs, float(fc))
            if m is not None:
                evm[i, j] = m["evm"]
                aclr[i, j] = np.nan if m["aclr"] is None else m["aclr"]
            flag[i, j] = (params.RECON_FILTER_CUTOFF_HZ is not None
                          and fc + (1 + params.RRC_ROLLOFF) * rs / 2 > params.RECON_FILTER_CUTOFF_HZ)
    return evm, aclr, flag


def page_rs_if_heatmaps(d, page):
    evm, aclr, flag = _rs_if_grid(d)
    rss, ifs = cfg.HEATMAP_RS, cfg.HEATMAP_IF_HZ
    base = None
    if RS in rss and np.any(np.isclose(ifs, FC)):
        base = (rss.index(RS), int(np.nonzero(np.isclose(ifs, FC))[0][0]))
    ok = np.isfinite(evm) & ~flag
    fig, ax = page({"Rs": f"{rss[0] / 1e6:g} ... {rss[-1] / 1e6:g} MBd", "IF": f"{ifs[0] / 1e6:g} ... {ifs[-1] / 1e6:g} MHz",
                    "Fs / filter": f"{FS / 1e6:g} MSa/s / {params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz (fixed)",
                    "Marks": "n/a = invalid (channel outside 0...Fs/2); * = UNVERIFIED (channel above the fixed filter)"},
                   {"Valid cells": f"{int(np.isfinite(evm).sum())} of {evm.size}",
                    "Verified cells": f"{int(ok.sum())}",
                    f"Cells EVM <= {T.EVM_TARGET:.1f} %": f"{int(np.sum(ok & (evm <= T.EVM_TARGET)))}",
                    f"Cells ACLR >= {T.ACLR_TARGET:g} dB": f"{int(np.sum(ok & (aclr >= T.ACLR_TARGET)))}",
                    "Max verified bit rate": (f"{4 * max(rss[i] for i, j in zip(*np.nonzero(ok & (evm <= T.EVM_TARGET)))) / 1e6:g} Mbit/s"
                                              if np.any(ok & (evm <= T.EVM_TARGET)) else "-")},
                   "Symbol rate x IF at fixed Fs and fixed baseline filter: EVM and ACLR at the cable end. Hatched cells "
                   "are invalid operating points; cells marked * put the channel above the 15 MHz filter, so their "
                   "result describes the filter, not a usable design (UNVERIFIED until the filter is re-designed).", (1, 2))
    for a, z, title, unit, fmtc, rev in ((ax[0], evm, "EVM (%)", "%", "{:.2f}", True),
                                         (ax[1], aclr, "ACLR (dB)", "dB", "{:.0f}", False)):
        T.heatmap(a, z, [f"{f / 1e6:g}" for f in ifs], [f"{r / 1e6:g}" for r in rss], title=title + "; red box = baseline",
                  xlabel="IF (MHz)", ylabel="Symbol rate (MBd)", unit=unit, fmt_cell=fmtc, baseline=base, fig=fig,
                  reverse=rev)
        for i, j in zip(*np.nonzero(flag & np.isfinite(z))):
            a.text(j + 0.38, i + 0.3, "*", ha="right", va="top", fontsize=9, color=T.VERMILION, weight="bold")
    return fig


def page_throughput(d, page):
    fss = cfg.THROUGHPUT_FS_HZ
    a = params.RRC_ROLLOFF
    limits = cfg.HW_LIMITS
    hw_max = min(v for name, v, lvl, note in limits if name != "Nexys A7 oscillator")
    fig, ax = page({"Fs grid": f"{fss[0] / 1e6:g} ... {fss[-1] / 1e6:g} MSa/s", "sps options": str(cfg.THROUGHPUT_SPS),
                    "IF rule": "fc = Fs/4 (centre of the first Nyquist zone)", "Roll-off": f"{a}",
                    "Levels": "MODEL / DATASHEET / ESTIMATED / UNVERIFIED (no Vivado, no lab yet)"},
                   {**{f"{n}": f"{v / 1e6:g} MSa/s [{lvl}]" for n, v, lvl, _ in limits},
                    "Baseline": f"{FS / 1e6:g} MSa/s, {RS / 1e6:g} MBd = {4 * RS / 1e6:g} Mbit/s [MODEL]",
                    "Math limit (sps 4)": f"Rs = Fs/4 -> {4 * FS / 4 / 1e6:g} Mbit/s at {FS / 1e6:g} MSa/s",
                    "Lowest chain limit": f"{hw_max / 1e6:g} MSa/s (Pmod, UNVERIFIED)"},
                   "Operating frequency and throughput. Left: maximum update rate of every element of the chain with "
                   "its verification level (DATASHEET values are not yet confirmed in Vivado or the lab). Right: "
                   "mathematically possible bit rate (4 bit/symbol) vs Fs for several samples per symbol, with the "
                   "hardware-feasible region below the lowest limit.", (1, 2))
    colors = {"DATASHEET": T.BLUE, "ESTIMATED": T.ORANGE, "UNVERIFIED": T.VERMILION, "MODEL": T.GREEN}
    y = np.arange(len(limits))
    ax[0].barh(y, [v / 1e6 for _, v, _, _ in limits], color=[colors[lvl] for _, _, lvl, _ in limits])
    ax[0].set_yticks(y, [n for n, *_ in limits], fontsize=6.5)
    b = ax[0].get_position()
    ax[0].set_position([0.16, b.y0, b.x1 - 0.16, b.height])
    ax[0].axvline(FS / 1e6, color=T.GREY, linestyle="--", label=f"baseline Fs {FS / 1e6:g}")
    for lvl, c in colors.items():
        ax[0].bar(0, 0, color=c, label=lvl)
    ax[0].set(xlabel="Max update rate (MSa/s)", title="Rate limit per element")
    T.legend(ax[0], loc="lower right")
    for s, c in zip(cfg.THROUGHPUT_SPS, T.CYCLE):
        ax[1].plot(fss / 1e6, 4 * fss / s / 1e6, "o-", color=c, markersize=3, label=f"sps {s}")
    ax[1].axvspan(0, hw_max / 1e6, color=T.GREEN, alpha=0.08, label="below lowest limit")
    ax[1].axvline(FS / 1e6, color=T.GREY, linestyle="--")
    ax[1].plot([FS / 1e6], [4 * RS / 1e6], "*", color=T.VERMILION, markersize=10, label="baseline")
    ax[1].set(xlabel="Fs (MSa/s)", ylabel="Bit rate (Mbit/s)", title="Math throughput vs Fs", yscale="log")
    T.legend(ax[1], loc="lower right")
    return fig


PAGES += [
    ("Rates and Limits", "Symbol-rate sweep (Fs fixed, end to end)", page_symbol_rate),
    ("Rates and Limits", "Heatmaps symbol rate x IF (EVM, ACLR)", page_rs_if_heatmaps),
    ("Rates and Limits", "Operating frequency and throughput (verification levels)", page_throughput),
]
