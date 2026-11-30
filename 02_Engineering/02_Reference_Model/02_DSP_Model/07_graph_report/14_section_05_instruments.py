"""
Report section 05 — virtual instruments: spectrum analyzer (bands, stages, RBW, record
length and window), vector signal analyzer (constellations, error vectors, corrections,
VSA filter), RF metrics (channel, ACLR, emissions, single-tone CW, design sweeps) and the
oscilloscope (acquisition and its settings).

All measurements use the instrument functions of 05_measurement_instruments on the load
voltage of the baseline chain unless the page says otherwise.
"""

from importlib import import_module

import numpy as np
from scipy import signal as _sig

import params

_inst = import_module("05_measurement_instruments")
_old = import_module("07_graph_report.03_report_figures")
_eng = import_module("07_graph_report.05_sweep_engine")
_page = import_module("07_graph_report.02_report_page")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant

FS, FC, RS = params.SAMPLE_RATE, params.IF_FREQUENCY, params.SYMBOL_RATE
FS_A = params.ANALOG_OVERSAMPLING * FS
BW = params.RF_CHANNEL_BW_HZ
SPACING = params.RF_CHANNEL_SPACING_HZ
EVM_T = T.EVM_TARGET


def _ser(results, key):
    return _eng.series(results, key)


def _shade_bands(ax, x_scale=1e6):
    ax.axvspan((FC - BW / 2) / x_scale, (FC + BW / 2) / x_scale, color=T.SKY, alpha=0.3, label="channel")
    for s in (-1, 1):
        c = FC + s * SPACING
        ax.axvspan((c - BW / 2) / x_scale, (c + BW / 2) / x_scale, color=T.ORANGE, alpha=0.2,
                   label="adjacent" if s < 0 else None)


# ------------------------------------------------------------------ 01 spectrum analyzer

def page_sa_bands(d, page):
    e = d["engine"]
    m = e.point("fpga", at="load", measure={"keep_psd": True})
    f, p = m["f"] / 1e6, m["psd"]
    fig, ax = page({**relevant("analyzer", "rf"), "Plane": "output load", "Channel / spacing":
                    f"{BW / 1e6:.3g} / {SPACING / 1e6:.3g} MHz"},
                   {"Channel power": f"{m['channel_dbfs']:.2f} dBFS", "Power": T.fmt(m["power_dbm"], "dBm"),
                    "ACLR lower / upper": f"{T.fmt(m['aclr_lower'])} / {T.fmt(m['aclr_upper'], 'dB')}",
                    "HD2 / HD3": f"{T.fmt(m['hd2'])} / {T.fmt(m['hd3'], 'dBc')}",
                    "Image Fs-fc": T.fmt(m["image_dbc"], "dBc"),
                    "Worst spur": f"{T.fmt(m['spur_dbc'], 'dBc')} at {m['spur_hz'] / 1e6:.2f} MHz",
                    "Floor (median)": T.fmt(m["floor_dbfs_hz"], "dBFS/Hz")},
                   "Spectrum analyzer on the load: full span to Fs_a/2 with the measurement bands, and a zoom on "
                   "the channel with its adjacent channels. The same PSD feeds channel power, ACLR, harmonics, "
                   "spurs and the noise floor (median between the channel and the first image).", (1, 2))
    ax[0].plot(f, p, color=T.BLUE, linewidth=0.6)
    for k, lab in ((2, "HD2"), (3, "HD3")):
        ax[0].axvspan((k * FC - k * BW / 2) / 1e6, (k * FC + k * BW / 2) / 1e6, color=T.GREY, alpha=0.25)
        ax[0].text(k * FC / 1e6, -60, lab, ha="center", fontsize=6.5)
    for c in (FS - FC, FS + FC):
        ax[0].axvspan((c - BW / 2) / 1e6, (c + BW / 2) / 1e6, color=T.PURPLE, alpha=0.25)
    ax[0].text((FS - FC) / 1e6, -60, "images", ha="center", fontsize=6.5)
    if m["floor_dbfs_hz"] is not None:
        ax[0].axhline(m["floor_dbfs_hz"], color=T.VERMILION, linestyle=":", linewidth=0.9, label="floor (median)")
    _shade_bands(ax[0])
    T.psd_axes(ax[0], "Full span 0 ... Fs_a/2", -200, -50, (0, FS_A / 2e6))
    T.legend(ax[0], loc="upper right")
    z = (f >= (FC - 2.5 * SPACING) / 1e6) & (f <= (FC + 2.5 * SPACING) / 1e6)
    ax[1].plot(f[z], p[z], color=T.BLUE, linewidth=0.8)
    _shade_bands(ax[1])
    T.psd_axes(ax[1], "Channel and adjacent channels", -170, -50, ((FC - 2.5 * SPACING) / 1e6, (FC + 2.5 * SPACING) / 1e6))
    T.legend(ax[1], loc="upper right")
    return fig


PLANES = [("fpga", "FPGA codes (Fs)"), ("dac", "DAC output (held)"), ("electrical", "DAC pins (I/V)"),
          ("filtered", "Filter output"), ("load", "Output load")]


def page_sa_stages(d, page):
    e = d["engine"]
    res = [(lab, e.point("fpga", at=at, measure={"keep_psd": True})) for at, lab in PLANES]
    fig, ax = page({"Planes": "FPGA, DAC, pins, filter, load", "Scale": "dBFS/Hz of each plane's own full scale",
                    **relevant("analyzer")},
                   {f"{lab}": f"EVM {T.fmt(m and m['evm'], '%')}, floor {T.fmt(m and m['floor_dbfs_hz'])}"
                    for lab, m in res},
                   "The same analyzer at every reference plane of the chain, each in dBFS/Hz of its own full scale "
                   "(so the levels line up): the FPGA output at Fs, the held DAC output with its images, the pins after "
                   "the I/V conversion, the filter output and the load. Last panel: floor and image per plane.", (2, 3))
    for a, (lab, m), color in zip(ax, res, (T.IDEAL, T.BLUE, T.GREEN, T.ORANGE, T.VERMILION)):
        if m is None:
            a.text(0.5, 0.5, "invalid", transform=a.transAxes, ha="center")
            continue
        a.plot(m["f"] / 1e6, m["psd"], color=color, linewidth=0.5)
        T.psd_axes(a, lab, -200, -50, (0, FS_A / 2e6))
    floors = [np.nan if m is None or m["floor_dbfs_hz"] is None else m["floor_dbfs_hz"] for _, m in res]
    images = [np.nan if m is None or m["image_dbc"] is None else m["image_dbc"] for _, m in res]
    x = np.arange(len(res))
    ax[5].bar(x - 0.2, np.array(floors) + 200, 0.4, bottom=-200, color=T.BLUE, label="floor (dBFS/Hz)")
    ax[5].bar(x + 0.2, np.nan_to_num(images, nan=-200) + 200, 0.4, bottom=-200, color=T.PURPLE,
              label="image Fs-fc (dBc)")
    ax[5].set_xticks(x, ["FPGA", "DAC", "Pins", "Filter", "Load"])
    ax[5].set(title="Floor and first image per plane", ylabel="dB", ylim=(-200, 0))
    T.legend(ax[5], loc="upper right")
    return fig


def page_sa_rbw(d, page):
    e = d["engine"]
    rbws = cfg.RBW_SWEEP_HZ
    res = [e.point("fpga", at="load", measure={"rbw": float(r), "keep_psd": True}) for r in rbws]
    r0 = params.SPECTRUM_RBW_HZ
    x = np.array(rbws) / 1e3
    fig, ax = page({"RBW sweep": f"{rbws[0] / 1e3:g} ... {rbws[-1] / 1e3:g} kHz", **relevant("analyzer", "rf"),
                    "Plane": "output load"},
                   {**T.sweep_values("Channel", x, _ser(res, "channel_dbfs"), "dBFS", r0 / 1e3),
                    **T.sweep_values("ACLR", x, _ser(res, "aclr"), "dB", r0 / 1e3),
                    **T.sweep_values("Floor", x, _ser(res, "floor_dbfs_hz"), "dBFS/Hz", r0 / 1e3)},
                   "Analyzer RBW sweep on the same load signal. A density (dBFS/Hz) and the integrated channel power "
                   "do not depend on RBW; a wide RBW smears the channel edge into the adjacent channel (ACLR) and "
                   "fewer averages make the floor noisier.", (2, 2))
    for r, m, color in zip(rbws, res, T.CYCLE):
        if m is None or r not in (rbws[0], r0, rbws[-1]):
            continue
        z = np.abs(m["f"] - FC) <= 2.5 * SPACING
        ax[0].plot(m["f"][z] / 1e6, m["psd"][z], color=color, linewidth=0.7, label=f"RBW {r / 1e3:g} kHz")
    _shade_bands(ax[0])
    T.psd_axes(ax[0], "Channel region for three RBW", -170, -50, ((FC - 2.5 * SPACING) / 1e6, (FC + 2.5 * SPACING) / 1e6))
    T.legend(ax[0], loc="upper right")
    T.plot_sweep(ax[1], x, _ser(res, "channel_dbfs"), baseline=r0 / 1e3, logx=True, xlabel="RBW (kHz)",
                 ylabel="dBFS", title="Channel power", color=T.BLUE)
    T.plot_sweep(ax[2], x, _ser(res, "aclr"), baseline=r0 / 1e3, logx=True, xlabel="RBW (kHz)", ylabel="dB",
                 title="ACLR", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[3], x, _ser(res, "floor_dbfs_hz"), baseline=r0 / 1e3, logx=True, xlabel="RBW (kHz)",
                 ylabel="dBFS/Hz", title="Noise floor (median)", color=T.PURPLE)
    for a in ax[1:]:
        T.legend(a)
    return fig


def _psd_metrics(f, p):
    aclr = _inst.compute_aclr(f, p, FC, BW, SPACING)
    floor_band = (f > FC + 4 * BW) & (f < 0.95 * FS / 2) & (np.abs(f - 2 * FC) > 2 * BW) & (np.abs(f - 3 * FC) > 2 * BW)
    return {"channel": float(aclr["channel_power"]),
            "aclr": float(min(aclr["aclr_lower"], aclr["aclr_upper"])),
            "floor": float(np.median(p[floor_band])), "floor_std": float(np.std(p[floor_band]))}


def page_sa_record_window(d, page):
    a = d["analog"]
    x_full, ref = a["output"], a["full_scale"]
    lengths = [n for n in cfg.RECORD_LENGTH_SWEEP]
    rows = []
    for n in lengths:
        x = x_full if n is None else x_full[:n]
        f, p = _inst.compute_psd(x, FS_A, params.SPECTRUM_RBW_HZ, ref)
        rows.append({**_psd_metrics(f, p), "rbw_eff": 1.5 * FS_A / (2 * (f.size - 1))})
    n_plot = np.array([x_full.size if n is None else n for n in lengths], dtype=float)
    t_ms = n_plot / FS_A * 1e3
    seg = 1 << int(np.ceil(np.log2(1.5 * FS_A / params.SPECTRUM_RBW_HZ)))
    seg = min(seg, x_full.size)
    windows = [("hann", "Hann (model)"), ("boxcar", "Rectangular"), ("blackmanharris", "Blackman-Harris")]
    win_res = []
    for wname, lab in windows:
        f, pxx = _sig.welch(x_full, FS_A, window=wname, nperseg=seg, noverlap=seg // 2, detrend=False)
        p = 10 * np.log10(np.maximum(pxx / (ref ** 2 / 2), 1e-30))
        win_res.append((lab, f, p, _psd_metrics(f, p)))
    fig, ax = page({"Record sweep": f"{n_plot[0]:.0f} ... {n_plot[-1]:.0f} samples at Fs_a",
                    "Windows": "Hann (model), rectangular, Blackman-Harris (reference only, scipy welch)",
                    **relevant("analyzer"), "Plane": "output load"},
                   {**{f"Record {t:.2f} ms": f"RBW {r['rbw_eff'] / 1e3:.0f} kHz, ACLR {r['aclr']:.1f} dB"
                       for t, r in zip(t_ms, rows)},
                    **{f"{lab.split()[0]} ACLR": f"{m['aclr']:.1f} dB" for lab, _, _, m in win_res}},
                   "Record length and window. A record shorter than one RBW segment forces a shorter segment "
                   "(wider effective RBW); a longer record averages more segments and steadies the floor. The window "
                   "sets the leakage: the rectangular window lifts the skirts and lowers ACLR. Only Hann is part of the "
                   "model analyzer; the other windows are shown as a reference.", (2, 2))
    T.plot_sweep(ax[0], n_plot, [r["aclr"] for r in rows], logx=True, xlabel="Record length (samples)",
                 ylabel="dB", title="ACLR vs record length", color=T.GREEN, label="ACLR")
    T.twin(ax[0], n_plot, [r["rbw_eff"] / 1e3 for r in rows], "Effective RBW (kHz)", "eff. RBW", color=T.ORANGE)
    T.plot_sweep(ax[1], n_plot, [r["floor_std"] for r in rows], logx=True, xlabel="Record length (samples)",
                 ylabel="dB", title="Floor spread (std of the PSD in the floor band)", color=T.PURPLE)
    for (lab, f, p, _), color in zip(win_res, (T.BLUE, T.VERMILION, T.GREEN)):
        z = np.abs(f - FC) <= 2.5 * SPACING
        ax[2].plot(f[z] / 1e6, p[z], color=color, linewidth=0.7, label=lab)
    _shade_bands(ax[2])
    T.psd_axes(ax[2], "Channel region per window", -170, -50, ((FC - 2.5 * SPACING) / 1e6, (FC + 2.5 * SPACING) / 1e6))
    ax[3].bar(range(len(win_res)), [m["aclr"] for *_, m in win_res], color=[T.BLUE, T.VERMILION, T.GREEN])
    ax[3].set_xticks(range(len(win_res)), [lab for lab, *_ in win_res])
    ax[3].set(ylabel="ACLR (dB)", title="ACLR per window")
    T.tidy_y(ax[3], [m["aclr"] for *_, m in win_res])
    lo = min(m["aclr"] for *_, m in win_res)
    ax[3].set_ylim(lo - 5, max(m["aclr"] for *_, m in win_res) + 2)
    for a_ in ax[:3]:
        T.legend(a_)
    return fig


# ------------------------------------------------------------------ 02 VSA

def _vsa(d):
    m = d["engine"].point("fpga", at="load", measure={"keep_symbols": True})
    ref = np.asarray(d["engine"].source("fpga")["normalized_symbols"])
    return m, np.asarray(m["symbols"]), ref


def page_vsa_error_stats(d, page):
    m, rx, ref = _vsa(d)
    err = rx - ref
    ev = 100 * np.abs(err) / np.sqrt(np.mean(np.abs(ref) ** 2))
    rings = np.round(np.abs(ref), 3)
    levels = np.unique(rings)
    per_ring = [float(np.sqrt(np.mean(ev[rings == r] ** 2))) for r in levels]
    mer_sym = -20 * np.log10(np.maximum(ev, 1e-6) / 100)
    fig, ax = page({**relevant("vsa"), "Plane": "output load", "Symbols": f"{ref.size}",
                    "Method": T.MER_METHOD},
                   {"EVM (RMS)": T.evm_text(m['evm']),
                    "Peak error vector": f"{ev.max():.2f} %", "95th percentile": f"{np.percentile(ev, 95):.2f} %",
                    **{f"Ring |s| = {r:.3f}": f"{v:.3f} %" for r, v in zip(levels, per_ring)},
                    "I / Q error RMS": f"{100 * np.std(err.real):.3f} / {100 * np.std(err.imag):.3f} %"},
                   "Error vector of every received symbol at the load: magnitude over time, its histogram, RMS EVM "
                   "per constellation ring (amplitude-dependent errors would separate the rings) and the I/Q error "
                   "cloud. MER is the same quantity in dB.", (2, 2))
    ax[0].plot(ev, ".", markersize=1.5, color=T.BLUE)
    ax[0].axhline(m["evm"], color=T.VERMILION, linestyle="--", label="RMS EVM")
    ax[0].set(xlabel="Symbol index", ylabel="|error| (%)", title="Error vector per symbol")
    T.legend(ax[0])
    ax[1].hist(ev, bins=60, color=T.GREEN)
    ax[1].set(xlabel="|error| (%)", ylabel="Symbols", title="Histogram")
    ax[2].bar(range(len(levels)), per_ring, color=T.PURPLE)
    ax[2].set_xticks(range(len(levels)), [f"{r:.3f}" for r in levels])
    ax[2].set(xlabel="Ring |s| (Es = 1)", ylabel="RMS EVM (%)", title="EVM per ring")
    T.tidy_y(ax[2], per_ring)
    ax[2].set_ylim(0, max(per_ring) * 1.15)
    ax[3].plot(100 * err.real, 100 * err.imag, ".", markersize=1, color=T.BLUE, alpha=0.5)
    ax[3].set(xlabel="I error (%)", ylabel="Q error (%)", title="Error cloud")
    ax[3].set_aspect("equal", adjustable="datalim")
    _ = mer_sym
    return fig


def page_vsa_corrections(d, page):
    e = d["engine"]
    m, rx, ref = _vsa(d)
    g = m["sync"]["gain"] * np.exp(1j * np.radians(m["sync"]["phase_deg"]))
    raw = rx * g
    evm_raw = 100 * np.sqrt(np.mean(np.abs(raw / np.sqrt(np.mean(np.abs(raw) ** 2)) - ref) ** 2))
    rolls = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    spans = [4, 6, 8, 12, 16]
    r_roll = [e.point("fpga", at="load", measure={"rolloff": a}) for a in rolls]
    r_span = [e.point("fpga", at="load", measure={"span": s}) for s in spans]
    fig, ax = page({**relevant("vsa"), "VSA roll-off sweep": f"{rolls[0]} ... {rolls[-1]}",
                    "VSA span sweep": f"{spans[0]} ... {spans[-1]} symbols", "Plane": "output load",
                    "Method": T.MER_METHOD},
                   {"Delay": f"{m['sync']['delay_samples']} samples", "Device gain": f"{m['sync']['gain']:.4f}",
                    "Device phase": f"{m['sync']['phase_deg']:.2f} deg", "EVM corrected": T.evm_text(m['evm']),
                    "EVM raw (RMS-scaled)": f"{evm_raw:.2f} %",
                    **T.sweep_values("EVM(VSA a)", rolls, _ser(r_roll, "evm"), "%", params.VSA_RRC_ROLLOFF),
                    **T.sweep_values("EVM(VSA span)", spans, _ser(r_span, "evm"), "%", params.VSA_RRC_SPAN)},
                   "VSA corrections and measurement filter. Left: symbols before (scaled only to unit RMS) and after "
                   "the least-squares gain/phase correction. Right: EVM when the VSA RRC roll-off or span differs from "
                   "the transmitter. A longer VSA span lowers the EVM: the baseline floor is mostly truncation ISI of the "
                   f"{params.RRC_SPAN}-symbol RRC pair, a property of the reference filters, not of the hardware.", (2, 2))
    ax[0].plot(raw.real / np.sqrt(np.mean(np.abs(raw) ** 2)), raw.imag / np.sqrt(np.mean(np.abs(raw) ** 2)), ".",
               markersize=1, color=T.ORANGE)
    ax[0].set(title="Raw (gain and phase not corrected)", xlabel="I", ylabel="Q")
    ax[1].plot(rx.real, rx.imag, ".", markersize=1, color=T.BLUE)
    ax[1].set(title="Corrected", xlabel="I", ylabel="Q")
    for a in ax[:2]:
        a.plot(ref.real, ref.imag, "+", color=T.IDEAL, markersize=6)
        a.set_aspect("equal", adjustable="datalim")
    T.plot_sweep(ax[2], rolls, _ser(r_roll, "evm"), baseline=params.VSA_RRC_ROLLOFF, xlabel="VSA roll-off",
                 ylabel="EVM (%)", title="VSA filter roll-off (TX fixed)", color=T.VERMILION)
    T.plot_sweep(ax[3], spans, _ser(r_span, "evm"), baseline=params.VSA_RRC_SPAN, xlabel="VSA span (symbols)",
                 ylabel="EVM (%)", title="VSA filter span (TX fixed)", color=T.PURPLE)
    for a in ax[2:]:
        T.legend(a)
    return fig


# ------------------------------------------------------------------ 03 RF metrics

_TONES = {}


def tone_at_load(e, level_dbfs=None, frequency=None, **overrides):
    """CW tone through the full baseline chain (or overrides): (source, dac, analog)."""
    lv = params.DAC_HD_TEST_LEVEL_DBFS if level_dbfs is None else level_dbfs
    fr = FC if frequency is None else frequency
    if (lv, fr) not in _TONES:
        _TONES[(lv, fr)] = _eng.tone_source(fr, lv)
    src = _TONES[(lv, fr)]
    dac, analog = e.hardware(src, **overrides)
    return src, dac, analog


def page_single_tone(d, page):
    e = d["engine"]
    src, dac, an = tone_at_load(e)
    f0 = src["frequency"]
    load = _eng.tone_metrics(an["output"], FS_A, f0, FS / 2, fold_rate=FS)
    _, dac_i, an_i = tone_at_load(e, **_eng.DAC_IDEAL)
    ideal = _eng.tone_metrics(an_i["output"], FS_A, f0, FS / 2, fold_rate=FS)
    pins = _eng.tone_metrics(dac["output"], FS_A, f0, FS / 2, fold_rate=FS)
    fig, ax = page({"Tone": f"{f0 / 1e6:.4f} MHz, {params.DAC_HD_TEST_LEVEL_DBFS:g} dBFS, coherent",
                    "Record": f"{src['length']} samples at Fs, Blackman-Harris", "Band": f"0.1 ... {FS / 2e6:g} MHz",
                    **relevant("dac")},
                   {"SFDR load": f"{load['sfdr']:.1f} dB (ideal DAC {ideal['sfdr']:.1f})",
                    "SNR load": f"{load['snr']:.1f} dB in 0.1 ... {FS / 2e6:g} MHz", "SINAD load": f"{load['sinad']:.1f} dB",
                    "THD load": f"{load['thd']:.1f} dBc", "ENOB load": f"{load['enob']:.2f} bit",
                    "HD2 / HD3 load": f"{T.fmt(load['hd'][0])} / {T.fmt(load['hd'][1], 'dBc')}",
                    "Worst spur at": f"{load['spur_hz'] / 1e6:.3f} MHz",
                    "SFDR DAC output": f"{pins['sfdr']:.1f} dB", "SINAD DAC output": f"{pins['sinad']:.1f} dB",
                    "Ideal 12-bit SNR": f"{6.02 * params.DAC_BITS + 1.76:.1f} dB (in Fs/2)"},
                   "DAC single-tone (CW) mode: a coherent full-scale sine replaces the 16-QAM IF and runs through the "
                   "same DAC and analog chain, measured like a converter data sheet (SFDR, SNR, SINAD, THD, ENOB "
                   "within 0 ... Fs/2). The DAC HD2/HD3 data-sheet values are directly visible here.", (1, 2))
    ax[0].plot(ideal["f"] / 1e6, ideal["p_dbc"], color=T.GREY, linewidth=0.5, label="ideal DAC")
    ax[0].plot(load["f"] / 1e6, load["p_dbc"], color=T.BLUE, linewidth=0.6, label="baseline DAC")
    for k, hd in enumerate(load["hd"], start=2):
        if hd is not None:
            ax[0].annotate(f"HD{k}", (k * f0 / 1e6, hd), textcoords="offset points", xytext=(0, 6), ha="center",
                           fontsize=6.5)
    ax[0].set(xlim=(0, FS / 2e6), ylim=(-180, 5), xlabel="Frequency (MHz)", ylabel="dBc", title="Load, 0 ... Fs/2")
    T.legend(ax[0], loc="upper right")
    names = ["SFDR", "SNR", "SINAD", "-THD"]
    vals_load = [load["sfdr"], load["snr"], load["sinad"], -load["thd"]]
    vals_ideal = [ideal["sfdr"], ideal["snr"], ideal["sinad"], -ideal["thd"]]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, vals_ideal, 0.4, color=T.GREY, label="ideal DAC")
    ax[1].bar(x + 0.2, vals_load, 0.4, color=T.BLUE, label="baseline DAC")
    ax[1].set_xticks(x, names)
    ax[1].set(ylabel="dB", title="Dynamic metrics at the load", ylim=(0, max(vals_ideal + vals_load) * 1.12))
    T.legend(ax[1], loc="upper right")
    return fig


def page_rf_sweeps(d, page):
    e = d["engine"]
    rolls = [0.2, 0.35, 0.5]
    r_roll = [e.point("fpga", {"RRC_ROLLOFF": a}, at="load",
                      measure={"channel_bandwidth": (1 + a) * RS, "channel_spacing": (1 + a) * RS / 0.9})
              for a in rolls]
    cut = np.array(cfg.FILTER_CUTOFFS_HZ)
    r_cut = [e.point("fpga", at="load", filter_cutoff_hz=float(c)) for c in cut]
    hd = cfg.HD_SWEEP_DBC
    r_hd = [e.point("fpga", at="load", dac_hd3_dbc=float(v)) for v in hd]
    gains = cfg.GAIN_SWEEP
    r_g = [e.point("fpga", at="load", voltage_gain=float(g)) for g in gains]
    fig, ax = page({"Roll-off": f"{rolls} (channel = (1+a) Rs)", "Filter cutoff": f"{cut[0] / 1e6:g} ... "
                    f"{cut[-1] / 1e6:g} MHz", "HD3": f"{hd[0]} ... {hd[-1]} dBc", "Gain": f"{gains[0]} ... {gains[-1]}",
                    "Plane": "output load"},
                   {**T.sweep_values("ACLR(a)", rolls, _ser(r_roll, "aclr"), "dB", params.RRC_ROLLOFF, T.ACLR_TARGET),
                    **T.sweep_values("ACLR(cut)", cut / 1e6, _ser(r_cut, "aclr"), "dB",
                                     params.RECON_FILTER_CUTOFF_HZ / 1e6, T.ACLR_TARGET),
                    **T.sweep_values("ACLR(HD3)", hd, _ser(r_hd, "aclr"), "dB", params.DAC_HD3_DBC, T.ACLR_TARGET),
                    **T.sweep_values("ACLR(gain)", gains, _ser(r_g, "aclr"), "dB", params.OUTPUT_VOLTAGE_GAIN,
                                     T.ACLR_TARGET)},
                   "RF metrics across design sweeps: ACLR against roll-off, filter cutoff and DAC HD3, and the EVM/ACLR "
                   "plane of all points together (bottom right) with the EVM and ACLR targets: points in the "
                   "lower right box meet both.", (2, 2))
    T.plot_sweep(ax[0], rolls, _ser(r_roll, "aclr"), baseline=params.RRC_ROLLOFF, xlabel="RRC roll-off",
                 ylabel="ACLR (dB)", title="ACLR vs roll-off", color=T.BLUE, target=T.ACLR_TARGET,
                 target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[1], cut / 1e6, _ser(r_cut, "aclr"), baseline=params.RECON_FILTER_CUTOFF_HZ / 1e6,
                 xlabel="Filter cutoff (MHz)", ylabel="ACLR (dB)", title="ACLR vs filter cutoff", color=T.GREEN,
                 target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[2], hd, _ser(r_hd, "aclr"), baseline=params.DAC_HD3_DBC, xlabel="DAC HD3 (dBc)",
                 ylabel="ACLR (dB)", title="ACLR vs DAC HD3", color=T.PURPLE, target=T.ACLR_TARGET,
                 target_label=f"{T.ACLR_TARGET:g} dB target")
    for (lab, rr), color in zip((("roll-off", r_roll), ("filter cutoff", r_cut), ("HD3", r_hd), ("gain", r_g)),
                                (T.BLUE, T.GREEN, T.PURPLE, T.ORANGE)):
        ax[3].plot(_ser(rr, "evm"), _ser(rr, "aclr"), "o", markersize=3.5, color=color, label=lab)
    ax[3].set_xscale("log")
    ax[3].axvline(EVM_T, color=T.VERMILION, linestyle=":", label="targets")
    ax[3].axhline(T.ACLR_TARGET, color=T.VERMILION, linestyle=":")
    ax[3].set(xlabel="EVM at load (%)", ylabel="ACLR (dB)", title="EVM vs ACLR, all sweep points")
    for a in ax:
        T.legend(a, loc="lower left")
    return fig


# ------------------------------------------------------------------ 04 oscilloscope

def _scope(x, **over):
    s = dict(bandwidth=params.SCOPE_BANDWIDTH_HZ, scope_sampling_rate=params.SCOPE_SAMPLE_RATE,
             vertical_range=params.SCOPE_VERTICAL_RANGE_V, adc_bits=params.SCOPE_ADC_BITS,
             noise_rms=params.SCOPE_NOISE_RMS_V, record_length=params.SCOPE_RECORD_LENGTH, seed=params.NOISE_SEED)
    s.update(over)
    try:
        cap = _inst.capture_oscilloscope(x, FS_A, **s)
    except ValueError:
        return None
    return _inst.compute_waveform_metrics(cap["voltage"]), cap


def page_scope_sweeps(d, page):
    x = d["analog"]["output"]
    span = int(params.SCOPE_RECORD_LENGTH * FS_A / params.SCOPE_SAMPLE_RATE) if params.SCOPE_RECORD_LENGTH else x.size
    true = _inst.compute_waveform_metrics(x[:span])

    def errors(results):
        rms = [np.nan if r is None else 100 * (r[0]["vrms"] / true["vrms"] - 1) for r in results]
        vpp = [np.nan if r is None else 100 * (r[0]["vpp"] / true["vpp"] - 1) for r in results]
        return np.array(rms), np.array(vpp)

    sweeps = [
        ("Bandwidth (MHz)", cfg.SCOPE_BW_SWEEP_HZ / 1e6, lambda v: dict(bandwidth=v * 1e6),
         params.SCOPE_BANDWIDTH_HZ / 1e6, False),
        ("Sample rate (MSa/s)", cfg.SCOPE_RATE_SWEEP / 1e6,
         lambda v: dict(scope_sampling_rate=v * 1e6,
                        record_length=int(params.SCOPE_RECORD_LENGTH * v * 1e6 / params.SCOPE_SAMPLE_RATE)),
         params.SCOPE_SAMPLE_RATE / 1e6, True),
        ("ADC bits", np.array(cfg.SCOPE_BITS_SWEEP, float), lambda v: dict(adc_bits=int(v)), params.SCOPE_ADC_BITS, False),
        ("Vertical range (V)", np.array(cfg.SCOPE_RANGE_SWEEP_V, float), lambda v: dict(vertical_range=v),
         params.SCOPE_VERTICAL_RANGE_V, False),
        ("Front-end noise (mV RMS)", cfg.SCOPE_NOISE_SWEEP_V * 1e3, lambda v: dict(noise_rms=v * 1e-3),
         params.SCOPE_NOISE_RMS_V * 1e3, True),
    ]
    fig, ax = page({**relevant("scope"), "True reference": "load voltage over the same time span",
                    "Metrics": "Vrms and Vpp error vs true"}, None,
                   "Oscilloscope settings swept one at a time on the same load voltage: error of the measured Vrms and "
                   "Vpp against the true waveform. Bandwidth below the signal content and a range smaller than the "
                   "peaks (overrange clipping) bias the result; ADC bits and front-end noise add random error.", (2, 3))
    values = {"True Vrms / Vpp": f"{true['vrms'] * 1e3:.2f} / {true['vpp'] * 1e3:.1f} mV"}
    for a, (lab, xs, fn, base, logx) in zip(ax, sweeps):
        rms, vpp = errors([_scope(x, **fn(float(v))) for v in xs])
        T.plot_sweep(a, xs, rms, baseline=base, logx=logx, xlabel=lab, ylabel="Error (%)", title=lab.split(" (")[0],
                     color=T.BLUE, label="Vrms")
        a.plot(xs, vpp, "s--", color=T.ORANGE, markersize=3, label="Vpp")
        T.tidy_y(a, np.r_[rms, vpp])
        T.legend(a)
        values.update(T.sweep_values(f"Vrms err({lab.split(' ')[0]})", xs, rms, "%", base, digits=2))
    base = _scope(x)
    if base is not None:
        cap = base[1]
        t_cap = cap["time"]
        t0 = 0.5 * t_cap[-1]
        sel = (t_cap >= t0) & (t_cap < t0 + 1e-6)
        k0, k1 = int(t0 * FS_A), int((t0 + 1e-6) * FS_A)
        ax[5].plot(np.arange(k0, k1) / FS_A * 1e6, x[k0:k1] * 1e3, color=T.IDEAL, linewidth=0.8, label="true")
        ax[5].plot(t_cap[sel] * 1e6, cap["voltage"][sel] * 1e3, ".", markersize=2.5, color=T.VERMILION,
                   label="acquired")
        ax[5].set(xlabel="Time (us)", ylabel="mV", title="Baseline acquisition, 1 us mid-record")
        T.legend(ax[5], loc="upper right")
    _page.write_values(fig, values)
    return fig


PAGES = [
    ("Spectrum Analyzer", "Full and zoomed PSD, bands, floor", page_sa_bands),
    ("Spectrum Analyzer", "PSD at every reference plane", page_sa_stages),
    ("Spectrum Analyzer", "RBW study", page_sa_rbw),
    ("Spectrum Analyzer", "Record length and window", page_sa_record_window),
    ("VSA", "Measured constellation (baseline)", T.legacy(_old.page_vsa_constellation, "vsa")),
    ("VSA", "Error vector per symbol (baseline)", T.legacy(_old.page_vsa_error, "vsa")),
    ("VSA", "EVM statistics, rings, error cloud", page_vsa_error_stats),
    ("VSA", "Raw vs corrected, VSA filter mismatch", page_vsa_corrections),
    ("RF Metrics", "Channel power and ACLR (baseline)", T.legacy(_old.page_tx_channel, "rf")),
    ("RF Metrics", "Harmonics, images and spurious (baseline)", T.legacy(_old.page_rf_spurious, "rf")),
    ("RF Metrics", "Single-tone CW: SFDR, SNR, SINAD, THD", page_single_tone),
    ("RF Metrics", "Sweeps: ACLR and EVM vs design parameters", page_rf_sweeps),
    ("Oscilloscope", "True vs acquired load voltage (baseline)", T.legacy(_old.page_oscilloscope, "scope")),
    ("Oscilloscope", "BW, rate, bits, range and noise sweeps", page_scope_sweeps),
]
