"""
Report section FINAL — the complete system: end-to-end spectrum and EVM per reference plane,
impairment contributions, the mandatory parameter dependencies (section 12 of the task),
sensitivity, design limits and margins, the lab-data interface, the DAC candidate comparison,
the maximum operating rate with verification levels and the numerical summary.

Everything is measured at the final reference plane CABLE_OUTPUT unless a page says otherwise.
"""

from importlib import import_module

import numpy as np

import params

_eng = import_module("07_graph_report.05_sweep_engine")
_page = import_module("07_graph_report.02_report_page")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant
_s02 = import_module("07_graph_report.11_section_02_fpga")

FS, FC, RS = params.SAMPLE_RATE, params.IF_FREQUENCY, params.SYMBOL_RATE
FS_A = params.ANALOG_OVERSAMPLING * FS
BW = params.RF_CHANNEL_BW_HZ
EVM_T = T.EVM_TARGET
NO_CABLE = dict(cable_length_m=None)
IDEAL_CHAIN = {**_eng.DAC_IDEAL, **_eng.ANALOG_IDEAL, **NO_CABLE}

PLANES = [("ideal", "fpga", "IDEAL_IF"), ("fpga", "fpga", "FPGA_OUTPUT"), ("fpga", "dac", "DAC_OUTPUT"),
          ("fpga", "electrical", "DAC_PINS"), ("fpga", "filtered", "FILTER_OUTPUT"),
          ("fpga", "amplifier", "AMPLIFIER_OUTPUT"), ("fpga", "cable_input", "CABLE_INPUT"),
          ("fpga", "load", "CABLE_OUTPUT")]


def _shift_left(a, x0):
    """Move the left edge of one axes to x0 (figure units) so long bar labels fit."""
    b = a.get_position()
    a.set_position([x0, b.y0, b.x1 - x0, b.height])


def _ser(results, key):
    return _eng.series(results, key)


def _rel(m, ref):
    if m is None or ref is None:
        return np.nan
    s, r = np.asarray(m["symbols"]), np.asarray(ref["symbols"])
    return float(100 * np.sqrt(np.mean(np.abs(s - r) ** 2) / np.mean(np.abs(r) ** 2)))


# ------------------------------------------------------------------ FINAL-01 / 02

def page_spectrum(d, page):
    e = d["engine"]
    show = [("ideal", "fpga", "Ideal IF (Fs)", T.GREY), ("fpga", "fpga", "FPGA output (Fs)", T.GREEN),
            ("fpga", "dac", "DAC output", T.ORANGE), ("fpga", "load", "Cable end", T.BLUE)]
    fig, ax = page({**relevant("tx", "dac", "filter", "cable"), "Normalization": "dBc/Hz re channel power"},
                   None,
                   "End-to-end spectrum: the ideal IF, the bit-true FPGA output, the held DAC output and the cable end, "
                   "each relative to its own channel power so the planes line up. In band they agree; outside the "
                   "channel the FPGA adds its rounding floor, the DAC adds images and its noise, the filter removes the "
                   "images and the cable adds a little loss.", (1, 2))
    values = {}
    for src, at, lab, c in show:
        m = e.point(src, at=at, measure={"keep_psd": True})
        p = m["psd"] - m["channel_dbfs"] + 10 * np.log10(BW)
        ax[0].plot(m["f"] / 1e6, p, color=c, linewidth=0.6, label=lab)
        z = np.abs(m["f"] - FC) < 4 * BW
        ax[1].plot(m["f"][z] / 1e6, p[z], color=c, linewidth=0.8, label=lab)
        values[lab] = f"floor {T.fmt(m['floor_dbfs_hz'] and m['floor_dbfs_hz'] - m['channel_dbfs'], 'dBc/Hz', 4)}"
    T.psd_axes(ax[0], "0 ... Fs_a/2 (Fs planes end at Fs/2)", -160, 0, (0, FS_A / 2e6), unit="dBc/Hz")
    T.psd_axes(ax[1], "Channel region", -140, 0, ((FC - 4 * BW) / 1e6, (FC + 4 * BW) / 1e6), unit="dBc/Hz")
    for a in ax:
        T.legend(a, loc="upper right")
    _page.write_values(fig, values)
    return fig


def page_evm_progression(d, page):
    e = d["engine"]
    res = [(lab, e.point(src, at=at)) for src, at, lab in PLANES]
    evm = [np.nan if m is None else m["evm"] for _, m in res]
    mer = [np.nan if m is None else m["mer_db"] for _, m in res]
    fig, ax = page({"Planes": "ideal IF ... CABLE_OUTPUT", **relevant("vsa"), "VSA": "same definition at every plane"},
                   {**{lab: f"{v:.3f} % / {mm:.2f} dB" for (lab, _), v, mm in zip(res, evm, mer)},
                    "Target": f"EVM <= {EVM_T:g} %"},
                   "EVM and MER at every reference plane from the ideal IF to the cable end, measured with the same VSA. "
                   f"The ideal IF has {evm[0]:.3f} %; from the DAC output on, the DAC sinc droop and the half-sample "
                   f"timing of the VSA set a floor near {evm[2]:.3f} % (audit A-02 of the v0.6 report), and the "
                   "hardware adds only a small excess on top of it (see FINAL-03 for the chain-only contributions).",
                   (1, 2))
    x = np.arange(len(res))
    ax[0].bar(x, evm, color=T.BLUE)
    ax[0].axhline(EVM_T, color=T.VERMILION, linestyle=":", label=T.EVM_LABEL)
    ax[0].set_xticks(x, [lab.replace("_", " ") for lab, _ in res], fontsize=6.5, rotation=35, ha="right")
    ax[0].set(ylabel="EVM (%)", title="EVM per plane", ylim=(0, max(EVM_T, np.nanmax(evm)) * 1.1))
    T.legend(ax[0], loc="upper left")
    ax[1].plot(x, mer, "o-", color=T.GREEN)
    ax[1].set_xticks(x, [lab.replace("_", " ") for lab, _ in res], fontsize=6.5, rotation=35, ha="right")
    ax[1].set(ylabel="MER (dB)", title="MER per plane (zoomed)")
    T.tidy_y(ax[1], mer)
    return fig


# ------------------------------------------------------------------ FINAL-03 contributions

GROUPS = [
    ("FPGA fixed point", None, {}),
    ("DAC quantization", "fpga", dict(dac_bits=params.DAC_BITS)),
    ("DAC HD2/HD3", "fpga", dict(dac_hd2_dbc=params.DAC_HD2_DBC, dac_hd3_dbc=params.DAC_HD3_DBC)),
    ("Offset / gain", "fpga", dict(dac_offset_error_pct_fsr=params.DAC_OFFSET_ERROR_PCT_FSR,
                                   dac_gain_error_pct_fsr=params.DAC_GAIN_ERROR_PCT_FSR)),
    ("Clock jitter", "fpga", dict(clock_jitter_rms=params.CLOCK_JITTER_RMS, dac_jitter_rms=params.DAC_JITTER_RMS)),
    ("Phase noise", "fpga", dict(clock_phase_noise_offsets_hz=params.CLOCK_PHASE_NOISE_OFFSETS_HZ,
                                 clock_phase_noise_dbc_hz=params.CLOCK_PHASE_NOISE_DBC_HZ)),
    ("Glitches", "fpga", dict(dac_glitch_impulse_vs=params.DAC_GLITCH_IMPULSE_VS)),
    ("Settling", "fpga", dict(dac_settling_time_s=params.DAC_SETTLING_TIME_S)),
    ("DAC noise (NSD)", "fpga", dict(dac_nsd_dbfs_hz=params.DAC_NSD_DBFS_HZ)),
    ("Transformer", "fpga", dict(transformer_turns_ratio=params.TRANSFORMER_TURNS_RATIO)),
    ("Recon. filter", "fpga", dict(filter_type=params.RECON_FILTER_TYPE, filter_lc=params.RECON_LC)),
    ("Amplifier noise", "fpga", dict(opamp_voltage_noise_v_rthz=params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ,
                                     opamp_current_noise_a_rthz=params.OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ)),
    ("Cable", "fpga", dict(cable_length_m=params.CABLE_LENGTH_M)),
]


def contributions(e):
    keep = {"keep_symbols": True}
    ref = e.point("ideal", at="load", measure=keep, **IDEAL_CHAIN)
    single, cum = [], []
    active = dict(IDEAL_CHAIN)
    for name, src, ov in GROUPS:
        s_src = "fpga" if src is None else "ideal"
        # glitches exist only on code transitions, so they need the quantizer (removed again in single_evm)
        need = dict(dac_bits=params.DAC_BITS) if "dac_glitch_impulse_vs" in ov else {}
        single.append(e.point(s_src, at="load", measure=keep, **{**IDEAL_CHAIN, **need, **ov}))
        active.update(ov)
        cum.append(e.point("fpga", at="load", measure=keep, **active))
    return ref, single, cum


def single_evm(ref, single):
    """Chain-only EVM of every block alone; the glitch row has the quantizer removed (RSS)."""
    s = np.array([_rel(m, ref) for m in single])
    names = [n for n, _, _ in GROUPS]
    g, q = names.index("Glitches"), names.index("DAC quantization")
    s[g] = np.sqrt(max(s[g] ** 2 - s[q] ** 2, 0.0))
    return s


def page_contributions(d, page):
    e = d["engine"]
    ref, single, cum = contributions(e)
    names = [n for n, _, _ in GROUPS]
    s = single_evm(ref, single)
    c = np.array([_rel(m, ref) for m in cum])
    rss = float(np.sqrt(np.nansum(s ** 2)))
    fig, ax = page({"Reference": "ideal IF through ideal DAC, no filter, no noise, no cable",
                    "Single": "one block on, rest ideal (ideal IF; FPGA row uses the bit-true FPGA)",
                    "Cumulative": "blocks switched on in chain order", "Plane": "CABLE_OUTPUT",
                    "Metric": "chain-only EVM: symbols vs reference symbols (RRC floor cancels)"},
                   {**{n: ("off (param None)" if not v > 0 else f"{v:.4f} %") for n, v in zip(names, s)},
                    "All (cumulative)": f"{c[-1]:.4f} %", "RSS of singles": f"{rss:.4f} %",
                    "Total EVM incl. RRC": T.evm_text(cum[-1]['evm'])},
                   "Contribution of every impairment block to the error at the cable end, alone and accumulated in "
                   "chain order. The comparison against the ideal-chain symbols removes the RRC floor, so the "
                   "numbers show what the hardware itself adds.", (1, 2))
    y = np.arange(len(names))
    ax[0].barh(y, np.where(s > 0, s, np.nan), color=T.BLUE)
    ax[0].set_yticks(y, names, fontsize=7)
    _shift_left(ax[0], 0.14)
    ax[0].set(xscale="log", xlabel="Chain-only EVM (%)", title="Single block")
    ax[0].invert_yaxis()
    ax[1].plot(range(len(names)), c, "o-", color=T.VERMILION, label="cumulative (measured)")
    ax[1].axhline(rss, color=T.GREY, linestyle=":", label="RSS of singles")
    ax[1].set_xticks(range(len(names)), [f"+{n}" for n in names], rotation=35, ha="right", fontsize=6.3)
    ax[1].set(yscale="log", ylabel="Chain-only EVM (%)", title="Cumulative in chain order")
    T.legend(ax[1], loc="lower right")
    return fig


# ------------------------------------------------------------------ FINAL-04 dependencies (task section 12)

def _scaled(a):
    return {"channel_bandwidth": (1 + a) * RS, "channel_spacing": (1 + a) * RS / 0.9}


DEPENDENCIES = [
    # (label, values, unit, baseline, kind, key, x-scale)
    ("RRC_ROLLOFF", [0.2, 0.35, 0.5], "", params.RRC_ROLLOFF, "const", "RRC_ROLLOFF", 1.0),
    ("FPGA_COEF_BITS", [8, 10, 12, 14, 16, 18], "bit", params.FPGA_COEF_BITS, "const", "FPGA_COEF_BITS", 1.0),
    ("DAC_BITS", [8, 10, 12, 14, 16], "bit", params.DAC_BITS, "over", "dac_bits", 1.0),
    ("DAC_HD3_DBC", list(cfg.HD_SWEEP_DBC), "dBc", params.DAC_HD3_DBC, "over", "dac_hd3_dbc", 1.0),
    ("CLOCK_JITTER_RMS", [1e-12, 10e-12, 100e-12, 300e-12, 1e-9], "ps", params.CLOCK_JITTER_RMS, "over",
     "clock_jitter_rms", 1e12),
    ("DAC_SETTLING_TIME_S", list(cfg.SETTLING_SWEEP_S), "ns", params.DAC_SETTLING_TIME_S, "over",
     "dac_settling_time_s", 1e9),
    ("DAC_NSD_DBFS_HZ", list(cfg.NSD_SWEEP_DBFS_HZ), "dBFS/Hz", params.DAC_NSD_DBFS_HZ, "over", "dac_nsd_dbfs_hz", 1.0),
    ("RECON_FILTER_CUTOFF_HZ", list(cfg.FILTER_CUTOFFS_HZ), "MHz", params.RECON_FILTER_CUTOFF_HZ, "over",
     "filter_cutoff_hz", 1e-6),
    ("OUTPUT_VOLTAGE_GAIN", list(cfg.GAIN_SWEEP), "V/V", params.OUTPUT_VOLTAGE_GAIN, "over", "voltage_gain", 1.0),
    ("CABLE_LENGTH_M", list(cfg.CABLE_LENGTH_SWEEP_M), "m", params.CABLE_LENGTH_M, "over", "cable_length_m", 1.0),
]
LOG_X = {"CLOCK_JITTER_RMS", "OUTPUT_VOLTAGE_GAIN", "CABLE_LENGTH_M"}
SHORT = {"RRC_ROLLOFF": "RRC roll-off", "FPGA_COEF_BITS": "FPGA coef. bits", "DAC_BITS": "DAC bits",
         "DAC_HD3_DBC": "DAC HD3", "CLOCK_JITTER_RMS": "Clock jitter", "DAC_SETTLING_TIME_S": "DAC settling",
         "DAC_NSD_DBFS_HZ": "DAC NSD", "RECON_FILTER_CUTOFF_HZ": "Filter cutoff", "OUTPUT_VOLTAGE_GAIN": "Output gain",
         "CABLE_LENGTH_M": "Cable length"}


def dependency_points(e, entry):
    label, values, _, _, kind, key, _ = entry
    out = []
    for v in values:
        v = float(v)
        if kind == "const":
            c = {key: int(v) if key.endswith("BITS") else v}
            m = e.point("fpga", c, at="load", measure=_scaled(v) if key == "RRC_ROLLOFF" else None)
        else:
            m = e.point("fpga", at="load", **{key: int(v) if key == "dac_bits" else v})
        out.append(m)
    return out


def page_dependencies(d, page, metric="evm"):
    e = d["engine"]
    data = [(entry, dependency_points(e, entry)) for entry in DEPENDENCIES]
    name, unit_m, color = ("EVM", "%", T.VERMILION) if metric == "evm" else ("ACLR", "dB", T.GREEN)
    target = EVM_T if metric == "evm" else T.ACLR_TARGET
    values = {}
    for (label, vals, unit, base, _, _, sc), res in data:
        y = _ser(res, metric)
        values[SHORT[label]] = f"{np.nanmin(y):.2f} ... {np.nanmax(y):.2f} {unit_m}"
    fig, ax = page({"Parameters": "the 10 mandatory parameters (task section 12)", "Plane": "CABLE_OUTPUT",
                    "Metric": f"{name} at the cable end", "Rest of the chain": "baseline"},
                   values,
                   f"End-to-end dependency of {name} at the cable end on each mandatory parameter, one at a time with "
                   "the rest of the chain at baseline (dashed line = baseline value, dotted = target). The detailed "
                   "pages of each block show the local, spectral and interaction views.", (2, 5))
    for a, ((label, vals, unit, base, _, _, sc), res) in zip(ax, data):
        x = np.array(vals, float) * sc
        T.plot_sweep(a, x, _ser(res, metric), baseline=None if base is None else base * sc, logx=label in LOG_X,
                     xlabel=unit or "-", ylabel=f"{name} ({unit_m})", title=SHORT[label], color=color)
        y = _ser(res, metric)
        if np.nanmin(y) <= target <= np.nanmax(y):
            a.axhline(target, color=T.GREY, linestyle=":", linewidth=0.8)
        a.title.set_fontsize(8)
        a.tick_params(labelsize=6.5)
        leg = a.get_legend()
        if leg:
            leg.remove()
    return fig


def page_dependencies_aclr(d, page):
    return page_dependencies(d, page, "aclr")


def page_sensitivity(d, page):
    e = d["engine"]
    base = d["engine"].point("fpga", at="load")
    rows = []
    for entry in DEPENDENCIES:
        label, vals, unit, b, _, _, sc = entry
        res = dependency_points(e, entry)
        ev, ac = _ser(res, "evm"), _ser(res, "aclr")
        rows.append((label, np.nanmin(ev) - base["evm"], np.nanmax(ev) - base["evm"],
                     np.nanmin(ac) - base["aclr"], np.nanmax(ac) - base["aclr"]))
    rows.sort(key=lambda r: -(r[2] - r[1]))
    fig, ax = page({"Method": "full swept range of each parameter (FINAL-04), deviation from baseline",
                    "Baseline": f"EVM {base['evm']:.3f} %, ACLR {base['aclr']:.1f} dB", "Plane": "CABLE_OUTPUT"},
                   {SHORT[r[0]]: f"EVM +{r[2]:.2f} %, ACLR {r[3]:+.1f} dB" for r in rows},
                   "Sensitivity ranking: how far EVM and ACLR move over the swept range of each parameter, largest "
                   "first. The parameters at the top decide the design; the ones at the bottom can stay loose.", (1, 2))
    y = np.arange(len(rows))
    ax[0].barh(y, [r[2] for r in rows], left=0, color=T.VERMILION, label="worse")
    ax[0].barh(y, [r[1] for r in rows], left=0, color=T.BLUE, label="better")
    ax[0].set_yticks(y, [SHORT[r[0]] for r in rows], fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set(xscale="symlog", xlabel="EVM change (% points)", title="EVM range over the sweep")
    T.legend(ax[0], loc="lower right")
    ax[1].barh(y, [r[3] for r in rows], color=T.VERMILION, label="worse")
    ax[1].barh(y, [r[4] for r in rows], color=T.GREEN, label="better")
    ax[1].set_yticks(y, [SHORT[r[0]] for r in rows], fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="ACLR change (dB)", title="ACLR range over the sweep")
    T.legend(ax[1], loc="lower right")
    return fig


# ------------------------------------------------------------------ FINAL-05 limits and margins

def margins(d):
    e = d["engine"]
    b = e.point("fpga", at="load")
    an = e.hardware("fpga")[1]
    amp_peak = float(np.max(np.abs(an["amplifier"])))
    ifs = params.DAC_FULL_SCALE_CURRENT_A or 0.02
    pin = ifs * (params.DAC_IV_TRANSIMPEDANCE_OHM or 0) + (params.DAC_IV_BIAS_V or 0)
    dsp = _s02.dsp_estimate(FS, params.FPGA_CLOCK_HZ)
    window = _s02.io_window_ns(FS)
    dac = params.DAC_PROFILES[params.DAC_PROFILE]
    sh = dac["setup_hold_ns"]
    return [
        # (name, value text, margin, margin unit, level)
        (f"EVM <= {EVM_T:.1f} %", f"{b['evm']:.2f} %", 20 * np.log10(EVM_T / b["evm"]), "dB", "MODEL"),
        (f"MER >= {params.MER_TARGET_DB:g} dB", f"{b['mer_db']:.1f} dB", b["mer_db"] - params.MER_TARGET_DB, "dB", "MODEL"),
        (f"ACLR >= {T.ACLR_TARGET:g} dB", f"{b['aclr']:.1f} dB", b["aclr"] - T.ACLR_TARGET, "dB", "MODEL"),
        ("Pin <= compliance 1.25 V", f"{pin:.2f} V", 20 * np.log10(cfg.COMPLIANCE_V[1] / pin), "dB", "DATASHEET"),
        ("Amp peak <= rail", f"{amp_peak:.2f} V", 20 * np.log10((params.OUTPUT_VOLTAGE_MAX_V or np.inf) / amp_peak),
         "dB", "MODEL"),
        ("DSP48 <= 240", f"{dsp}", 100 * (1 - dsp / cfg.FPGA_RESOURCES["DSP48E1"]), "% free", "ESTIMATED"),
        ("Pmod pins <= 32", f"{params.FPGA_DAC_INTERFACE_PINS}",
         100 * (1 - params.FPGA_DAC_INTERFACE_PINS / cfg.FPGA_RESOURCES["IO (Pmod)"]), "% free", "ESTIMATED"),
        ("Data window >= t_s + t_h", f"{window:.1f} ns", window - sum(sh), "ns", "UNVERIFIED"),
        (f"Fs <= {params.DAC_PROFILE} Fs_max", f"{FS / 1e6:g} MSa/s", 100 * (1 - FS / dac["fs_max"]),
         "% free", "DATASHEET"),
    ]


def page_margins(d, page):
    rows = margins(d)
    colors = {"MODEL": T.BLUE, "DATASHEET": T.GREEN, "ESTIMATED": T.ORANGE, "UNVERIFIED": T.VERMILION}
    fig, ax = page({"Plane": "CABLE_OUTPUT (signal metrics)", "Levels": "MODEL, DATASHEET, ESTIMATED, UNVERIFIED",
                    "Lab": "no measurement yet (MEASURED level empty)"},
                   {r[0][:20]: f"{r[1]} | {r[2]:.1f} {r[3]}" for r in rows},
                   "Design limits and margins at baseline: every requirement with its value, the margin to the limit "
                   "(positive = met) and how the number is backed. A bar left of zero would be a violated limit; the "
                   "colour shows the verification level, not the result.", (1, 1))
    y = np.arange(len(rows))
    ax[0].barh(y, [r[2] for r in rows], color=[colors[r[4]] for r in rows])
    for i, r in enumerate(rows):
        ax[0].text(r[2], i, f"  {r[2]:.1f} {r[3]}", va="center", fontsize=7)
    ax[0].axvline(0, color=T.VERMILION, linewidth=1.2)
    ax[0].set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax[0].invert_yaxis()
    for lvl, c in colors.items():
        ax[0].barh([0], [0], color=c, label=lvl)
    ax[0].set(xlabel="Margin (units per row)", title="Margin to each limit")
    _shift_left(ax[0], 0.22)
    T.legend(ax[0], loc="lower right")
    return fig


# ------------------------------------------------------------------ FINAL-06 lab interface

def page_lab_interface(d, page):
    e = d["engine"]
    m = e.point("fpga", at="load", measure={"keep_psd": True, "keep_symbols": True})
    fig, ax = page({"Lab data folder": "05_Measurements/02_Lab_Measurements (empty)",
                    "Expected files": "psd_<date>.csv (f_Hz, dBm_per_Hz); symbols_<date>.csv (I, Q); summary.json",
                    "Plane": "CABLE_OUTPUT = analyzer input, 50 ohm", "Status": "NOT MEASURED"},
                   {"Model channel power": f"{m['power_dbm']:.2f} dBm", "Lab channel power": "NOT MEASURED",
                    "Model EVM": T.evm_text(m['evm']), "Lab EVM": "NOT MEASURED",
                    "Model ACLR": f"{m['aclr']:.1f} dB", "Lab ACLR": "NOT MEASURED",
                    "Model floor": f"{m['floor_dbfs_hz']:.1f} dBFS/Hz", "Lab floor": "NOT MEASURED"},
                   "Model-versus-measurement interface: the model prediction at the analyzer input in absolute units, "
                   "ready to be overlaid with the lab PSD and the VSA symbols once they exist. Same RBW, channel and "
                   "VSA settings as the lab instruments (params section 7).", (1, 2))
    p_dbm = m["psd"] + 10 * np.log10(d["analog"]["full_scale"] ** 2 / 2 / params.LOAD_IMPEDANCE_OHM) + 30
    ax[0].plot(m["f"] / 1e6, p_dbm, color=T.BLUE, linewidth=0.6, label="model")
    ax[0].text(0.5, 0.5, "lab PSD: NOT MEASURED", transform=ax[0].transAxes, ha="center", color=T.GREY, fontsize=10)
    T.psd_axes(ax[0], "PSD at the analyzer input (dBm/Hz)", -170, -60, (0, 50), unit="dBm/Hz")
    T.legend(ax[0], loc="upper right")
    s = np.asarray(m["symbols"])
    ax[1].plot(s.real, s.imag, ".", markersize=1, color=T.BLUE, label="model")
    ax[1].text(0.5, 0.05, "lab symbols: NOT MEASURED", transform=ax[1].transAxes, ha="center", color=T.GREY)
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].set(xlabel="I", ylabel="Q", title="Constellation at the analyzer input")
    T.legend(ax[1], loc="upper right")
    return fig


# ------------------------------------------------------------------ FINAL-07 DAC candidates

def profile_overrides(p):
    """Model settings of one DAC profile; None datasheet values keep the baseline ASSUMPTION."""
    ifs = params.DAC_FULL_SCALE_CURRENT_A or 0.02
    nsd = 20 * np.log10(p["noise_a_rthz"] / (ifs / 2 / np.sqrt(2))) if p["noise_a_rthz"] else p.get("nsd_dbfs_hz")
    ov = dict(dac_bits=p["bits"], dac_hd2_dbc=-p["sfdr_dbc"], dac_hd3_dbc=-p["sfdr_dbc"],
              dac_gain_error_pct_fsr=p["gain_pct"], dac_offset_error_pct_fsr=p["offset_pct"],
              dac_settling_time_s=p["settling_s"])
    if p["glitch_vs"] is not None:
        ov["dac_glitch_impulse_vs"] = p["glitch_vs"]
    if nsd is not None:
        ov["dac_nsd_dbfs_hz"] = float(nsd)
    return ov, nsd


def page_dac_candidates(d, page):
    e = d["engine"]
    sec3 = import_module("07_graph_report.12_section_03_dac")
    prof = cfg.DAC_PROFILES
    rows = []
    for name, p in prof.items():
        ov, nsd = profile_overrides(p)
        feasible = FS <= p["fs_max"]
        board = e.point("fpga", at="load", **ov) if feasible else None
        tone = sec3._tone_metrics(e, FC, at="dac", **ov) if feasible else None
        rows.append((name, p, ov, nsd, board, tone))
    base_board = e.point("fpga", at="load")
    base_tone = sec3._tone_metrics(e, FC, at="dac")
    unk = lambda v, fmt: "UNKNOWN" if v is None else fmt.format(v)
    values = {}
    for name, p, ov, nsd, board, tone in rows:
        values[f"{name} tone"] = ("not feasible" if tone is None else
                                  f"SFDR {tone['sfdr']:.0f} / SINAD {tone['sinad']:.1f}")
        values[f"{name} board"] = ("-" if board is None else
                                   f"EVM {board['evm']:.3f} / {board['aclr']:.1f}")
    values["Baseline tone"] = f"SFDR {base_tone['sfdr']:.0f} / SINAD {base_tone['sinad']:.1f}"
    values["Baseline board"] = f"EVM {base_board['evm']:.3f} / {base_board['aclr']:.1f}"
    values["Units"] = "dB; EVM % / ACLR dB"
    fig, ax = page({"Profiles": ", ".join(prof), "Source": "AD9744 datasheet in 03_References (typical values)",
                    "Derived": "HD2 = HD3 = -SFDR (worst case); NSD = dBm/Hz - full-scale power",
                    "Missing": "UNKNOWN -> baseline ASSUMPTION kept",
                    "Not modeled": "SFDR vs fout, interleaving, dual-port timing"},
                   values,
                   "DAC candidate comparison with each datasheet profile in the model: DAC-only single-tone metrics at "
                   "the DAC output (left) and the complete DAC + board result at the cable end (right), and the key "
                   "datasheet numbers (bottom). Missing datasheet values are marked UNKNOWN and keep the baseline "
                   "ASSUMPTION in the simulation.", (2, 2))
    names = [r[0] for r in rows] + ["baseline"]
    x = np.arange(len(names))
    sfdr = [np.nan if r[5] is None else r[5]["sfdr"] for r in rows] + [base_tone["sfdr"]]
    sinad = [np.nan if r[5] is None else r[5]["sinad"] for r in rows] + [base_tone["sinad"]]
    ax[0].bar(x - 0.2, sfdr, 0.4, color=T.BLUE, label="SFDR (dB)")
    ax[0].bar(x + 0.2, sinad, 0.4, color=T.GREEN, label="SINAD (dB)")
    ax[0].set_xticks(x, names, fontsize=7, rotation=15)
    ax[0].set(title="DAC only (tone at fc, DAC output)", ylabel="dB", ylim=(40, 110))
    T.legend(ax[0], loc="upper left")
    evm = [np.nan if r[4] is None else r[4]["evm"] for r in rows] + [base_board["evm"]]
    aclr = [np.nan if r[4] is None else r[4]["aclr"] for r in rows] + [base_board["aclr"]]
    ax[1].bar(x, evm, color=T.VERMILION, label="EVM (%)")
    ax[1].set_xticks(x, names, fontsize=7, rotation=15)
    ax[1].set(title="DAC + board at the cable end", ylabel="EVM (%)")
    T.tidy_y(ax[1], evm)
    ax[1].set_ylim(min(evm) - 0.01, max(evm) + 0.01)
    T.twin(ax[1], x, aclr, "ACLR (dB)", "ACLR", color=T.GREEN, loc="lower right")
    T.legend(ax[1], loc="upper left")
    ax[2].axis("off")
    ax[3].axis("off")
    lines = [f"{'':9}{'bits':>5}{'Fs_max':>8}{'SFDR':>6}{'SNR':>9}{'t_s':>6}{'glitch':>9}{'NSD':>7}{'P':>6}"
             f"{'pins':>6}"]
    for name, p, ov, nsd, *_ in rows:
        lines.append(f"{name:9}{p['bits']:>5}{p['fs_max'] / 1e6:>8.0f}{p['sfdr_dbc']:>6.0f}"
                     f"{unk(p['snr_db'], '{:.0f}'):>9}{p['settling_s'] * 1e9:>6.0f}"
                     f"{unk(p['glitch_vs'] and p['glitch_vs'] * 1e12, '{:.0f}'):>9}{unk(nsd, '{:.0f}'):>7}{unk(p['power_w'] and p['power_w'] * 1e3, '{:.0f}'):>6}"
                     f"{p['data_pins']:>6}")
    lines += ["", "Units: bit, MSa/s, dBc (near 5 MHz), dB, ns, pV*s, dBFS/Hz (TI: from the output noise current;",
              "ADI: datasheet dBm/Hz - full-scale power), mW, data pins. Typical datasheet values; UNKNOWN = not in the datasheet."]
    ax[2].text(0, 0.95, "\n".join(lines), family="monospace", fontsize=7.2, va="top", transform=ax[2].transAxes)
    ax[2].set_title("Datasheet profiles", loc="left")
    return fig


# ------------------------------------------------------------------ FINAL-08 maximum operating rate

def page_max_rate(d, page):
    sec1 = import_module("07_graph_report.10_section_01_ideal")
    e = d["engine"]
    rates = list(cfg.SYMBOL_RATE_SWEEP)
    ok_rates = []
    for r in rates:
        m, _ = sec1._rate_point(e, r)
        if m is not None and m["evm"] <= EVM_T and (m["aclr"] or 0) >= T.ACLR_TARGET:
            ok_rates.append(r)
    model_rs = max(ok_rates) if ok_rates else np.nan
    pmod = next(v for n, v, lvl, _ in cfg.HW_LIMITS if n.startswith("Pmod"))
    dsp_fs = params.FPGA_CLOCK_HZ * cfg.FPGA_RESOURCES["DSP48E1"] / (2 * (params.RRC_SPAN + 1) + 3)
    limits = [
        ("Model: Rs meeting EVM + ACLR at Fs 100", 4 * model_rs, "MODEL",
         f"Rs <= {model_rs / 1e6:g} MBd (tested up to {max(rates) / 1e6:g})"),
        ("Math: sps >= 4 at Fs 100 MSa/s", 4 * FS / 4, "MODEL", "Rs = Fs/4, needs re-designed filter"),
        ("FPGA DSP48 (polyphase, f_clk 100)", 4 * dsp_fs / 4, "ESTIMATED", "Fs that 240 DSP48 can serve, sps 4"),
        ("Pmod interface", 4 * pmod / 4, "UNVERIFIED", f"Fs <= {pmod / 1e6:g} MSa/s, sps 4"),
        (f"{params.DAC_PROFILE} update rate", params.DAC_PROFILES[params.DAC_PROFILE]["fs_max"], "DATASHEET",
         f"Fs <= {params.DAC_PROFILES[params.DAC_PROFILE]['fs_max'] / 1e6:g} MSa/s, sps 4"),
    ]
    colors = {"MODEL": T.BLUE, "DATASHEET": T.GREEN, "ESTIMATED": T.ORANGE, "UNVERIFIED": T.VERMILION}
    final = min(v for _, v, _, _ in limits)
    fig, ax = page({"Bit rate": "4 bit/symbol (16-QAM)", "Baseline": f"{4 * RS / 1e6:g} Mbit/s at Fs {FS / 1e6:g} MSa/s",
                    "Levels": "MODEL < ESTIMATED < DATASHEET; UNVERIFIED until measured",
                    "Verified in lab": "none yet"},
                   {**{n.split(":")[0].split(" (")[0][:18]: f"{v / 1e6:.0f} Mbit/s [{lvl}]" for n, v, lvl, _ in limits},
                    "Lowest limit": f"{final / 1e6:.0f} Mbit/s",
                    "Verified operating point": f"{4 * RS / 1e6:g} Mbit/s (MODEL only)"},
                   "Maximum operating rate: the bit rate each part of the chain allows, with the level of evidence "
                   "behind it. The system limit is the lowest bar; only the MODEL bars come from this simulation, the "
                   "rest are datasheet values or estimates that need Vivado and lab confirmation.", (1, 1))
    y = np.arange(len(limits))
    ax[0].barh(y, [v / 1e6 for _, v, _, _ in limits], color=[colors[l] for _, _, l, _ in limits])
    for i, (n, v, l, note) in enumerate(limits):
        ax[0].text(v / 1e6, i, f"  {v / 1e6:.0f} Mbit/s  {note}", va="center", fontsize=7)
    ax[0].axvline(4 * RS / 1e6, color=T.GREY, linestyle="--", label="baseline")
    ax[0].set_yticks(y, [n for n, *_ in limits], fontsize=7.5)
    _shift_left(ax[0], 0.25)
    ax[0].invert_yaxis()
    ax[0].set(xscale="log", xlabel="Bit rate (Mbit/s)", title="Rate limit per element", xlim=(1, 3000))
    for lvl, c in colors.items():
        ax[0].barh([0], [0], color=c, label=lvl)
    T.legend(ax[0], loc="upper right")
    return fig


# ------------------------------------------------------------------ EN 300 429 Annex A template (SYS-007/008, DSP-009/010)

FN = RS / 2                               # Nyquist frequency fN = Rs / 2
ANNEX_RIPPLE_DB = 0.4                     # r_m: in-band ripple up to 0.85 fN and window at fN (peak to peak)
ANNEX_REJECTION_DB = 43.0                 # out-of-band rejection from 1.15 fN
ANNEX_GD_S = 0.1 / RS                     # group-delay ripple <= 0.1 Ts up to fN


def _rrc_response(h, offsets):
    """Complex response of FIR taps h at baseband offsets (Hz), sampled at Fs, normalised at DC."""
    from scipy.signal import freqz
    _, resp = freqz(h, worN=2 * np.pi * offsets / FS)
    return resp / resp[0]


def _sinc_droop(f):
    """ZOH droop of the DAC, sin(pi f / Fs) / (pi f / Fs)."""
    return np.sinc(f / FS)


def _analog_response(f, lc=None):
    """Transformer (04-06) x reconstruction filter (board ladder or prototype 04-01) x cable (04-05); divider is flat.

    lc: 04-01 board-ladder keyword dict (values, source_ohm, ...) to use instead of params.RECON_LC.
    """
    h = np.ones_like(f, dtype=complex)
    lc = params.RECON_LC if lc is None else lc
    an = import_module("04_analog_output")
    if params.TRANSFORMER_TURNS_RATIO is not None:
        h = h * an.transformer_response(f, params.TRANSFORMER_TURNS_RATIO, params.TRANSFORMER_INSERTION_LOSS_DB,
                                        params.TRANSFORMER_LOW_CORNER_HZ, params.TRANSFORMER_HIGH_CORNER_HZ)
    if lc is not None:
        h = h * an.lc_ladder_response(f, **lc)
    elif params.RECON_FILTER_TYPE is not None:
        s13 = import_module("07_graph_report.13_section_04_analog")
        fr, hr, _ = s13.response(params.RECON_FILTER_TYPE, params.RECON_FILTER_ORDER, params.RECON_FILTER_CUTOFF_HZ,
                                 params.RECON_FILTER_RIPPLE_DB, params.RECON_FILTER_STOPBAND_DB)
        mag = np.interp(f, fr, np.abs(hr))
        ph = np.interp(f, fr, np.unwrap(np.angle(hr)))
        h = h * mag * np.exp(1j * ph)
    if params.CABLE_LENGTH_M is not None:
        cab = import_module("04_analog_output").cable_response(
            f, params.CABLE_LENGTH_M, params.CABLE_IMPEDANCE_OHM, params.CABLE_VELOCITY_FACTOR,
            params.CABLE_LOSS_DB_100M_SQRT_MHZ, params.CABLE_LOSS_DB_100M_PER_MHZ,
            params.OUTPUT_IMPEDANCE_OHM, params.LOAD_IMPEDANCE_OHM)["load"]
        h = h * cab
    return h


def annex_a_check(offsets, resp):
    """Ripple (pp to 0.85 fN), deviation at fN from -3.01 dB, rejection from 1.15 fN, GD ripple to fN."""
    db = 20 * np.log10(np.abs(resp) + 1e-15)
    pb = offsets <= 0.85 * FN
    gd = T.group_delay(offsets, resp)
    inb = offsets <= FN
    out = {"ripple": float(db[pb].max() - db[pb].min()),
           "at_fn": float(np.interp(FN, offsets, db) + 10 * np.log10(2)),
           "rejection": float(-db[offsets >= 1.15 * FN].max()),
           "gd_ripple": float(gd[inb].max() - gd[inb].min())}
    out["pass"] = (out["ripple"] < ANNEX_RIPPLE_DB and abs(out["at_fn"]) < ANNEX_RIPPLE_DB / 2
                   and out["rejection"] > ANNEX_REJECTION_DB and out["gd_ripple"] <= ANNEX_GD_S)
    return out, db, gd


def annex_a_curves(d):
    """Float RRC, 16-bit FPGA RRC and the whole chain to the BNC (upper and lower side of fc, worst side)."""
    src = d["engine"].source("fpga")
    offsets = np.linspace(0, 3 * FN, 3001)
    h_float = np.asarray(src["rrc_coefficients"], float)
    h_fixed = np.asarray(src["rrc_coefficients_int"], float)
    curves = {"Float RRC": _rrc_response(h_float, offsets), "FPGA RRC (16 bit)": _rrc_response(h_fixed, offsets)}
    base = curves["FPGA RRC (16 bit)"]
    chain = {}
    for side, sign in (("upper", 1), ("lower", -1)):
        f = FC + sign * offsets
        a = _sinc_droop(f) * _analog_response(f)
        chain[side] = base * a / a[0]
    checks = {k: annex_a_check(offsets, v) for k, v in curves.items()}
    side_checks = {s: annex_a_check(offsets, v) for s, v in chain.items()}
    worst = min(side_checks, key=lambda s: (side_checks[s][0]["pass"], side_checks[s][0]["rejection"]))
    curves["Whole chain to BNC"] = chain[worst]
    checks["Whole chain to BNC"] = side_checks[worst]
    return offsets, curves, checks, worst


def page_annex_a(d, page):
    e = d["engine"]
    offsets, curves, checks, worst = annex_a_curves(d)
    m = e.point("fpga", at="load")
    spurs = {"HD2": m["hd2"], "HD3": m["hd3"], "Spur": m["spur_dbc"],
             "Fs-fc": m["image_dbc"], "Fs+fc": m["image2_dbc"]}
    spur_ok = all(v is None or v <= -ANNEX_REJECTION_DB for v in spurs.values())
    ch = np.linspace(-BW / 2, BW / 2, 201)
    droop = 20 * np.log10(_sinc_droop(FC + ch) / _sinc_droop(FC))
    pf = lambda ok: "PASS" if ok else "FAIL"
    values = {}
    for name, (c, _, _) in checks.items():
        values[name] = (f"{pf(c['pass'])}: ripple {c['ripple']:.3f} dB, fN {c['at_fn']:+.3f} dB, "
                        f"rej. {c['rejection']:.1f} dB, GD {c['gd_ripple'] * 1e9:.2f} ns")
    values["Spurs <= -43 dBc"] = f"{pf(spur_ok)}: " + ", ".join(
        f"{k} {T.fmt(v, '', 3)}" for k, v in spurs.items()) + " dBc"
    values["Sinc droop over channel"] = (f"{droop.min():+.3f} ... {droop.max():+.3f} dB re fc "
                                         f"(abs. {20 * np.log10(_sinc_droop(FC)):+.3f} dB at fc), no correction")
    fig, ax = page({"Template": "EN 300 429 Annex A, Fig. A.1", "fN": f"{FN / 1e3:g} kHz (Rs / 2)",
                    "RRC": f"a {params.RRC_ROLLOFF}, span {params.RRC_SPAN}, {params.RRC_SPAN * params.SAMPLES_PER_SYMBOL + 1} taps",
                    "Chain": f"16-bit RRC x DAC sinc (Fs {FS / 1e6:g} MSa/s) x filter x cable, {worst} side of fc",
                    "Limits": f"r_m < 0.4 dB to 0.85 fN and at fN (window -3.01 +- 0.2 dB), > 43 dB from 1.15 fN, "
                              f"GD ripple <= 0.1 Ts = {ANNEX_GD_S * 1e9:.0f} ns to fN"},
                   values,
                   "Annex A of EN 300 429 is the minimum template for the whole Nyquist filter including D/A conversion "
                   "and analog filtering. Top left: amplitude of the float RRC, the 16-bit FPGA RRC and the whole "
                   "linear chain to the BNC (worst side of fc) over the template. Top right: passband zoom with the "
                   "ripple window and the DAC sinc droop. Bottom left: group delay minus its value at DC / fc with the "
                   "100 ns limit. Bottom right: spurs at the load against -43 dBc. The chain curve is linear only "
                   "(glitches, settling and noise are in the EVM pages).", (2, 2))
    colors = {"Float RRC": T.GREY, "FPGA RRC (16 bit)": T.BLUE, "Whole chain to BNC": T.VERMILION}
    x = offsets / FN
    for name, resp in curves.items():
        db = checks[name][1]
        ax[0].plot(x, db, color=colors[name], label=f"{name} ({pf(checks[name][0]['pass'])})", linewidth=1)
        ax[1].plot(x, db, color=colors[name], linewidth=1)
        gd = checks[name][2]
        inb = offsets <= FN
        ax[2].plot(x[inb], (gd[inb] - gd[0]) * 1e9, color=colors[name], label=name, linewidth=1)
    # template
    ax[0].fill_between([1.15, 3], -ANNEX_REJECTION_DB, 5, color=T.VERMILION, alpha=0.08, label="forbidden (> -43 dB)")
    ax[0].plot([0, 0.85], [0.2, 0.2], "k--", linewidth=0.8)
    ax[0].plot([0, 0.85], [-0.2, -0.2], "k--", linewidth=0.8, label="template")
    ax[0].plot([1.15, 1.15, 3], [5, -ANNEX_REJECTION_DB, -ANNEX_REJECTION_DB], "k--", linewidth=0.8)
    ax[0].set(xlabel="Offset from DC / fc (f / fN)", ylabel="Amplitude (dB)", ylim=(-90, 5),
              title="Amplitude vs Annex A template")
    T.legend(ax[0], loc="lower left")
    ax[1].plot(x, 20 * np.log10(_sinc_droop(FC + offsets) / _sinc_droop(FC)), ":", color=T.ORANGE,
               label="DAC sinc droop (upper side)")
    ax[1].plot([0, 0.85], [0.2, 0.2], "k--", linewidth=0.8)
    ax[1].plot([0, 0.85], [-0.2, -0.2], "k--", linewidth=0.8)
    ax[1].errorbar([1.0], [-3.01], yerr=[[0.2], [0.2]], fmt="k_", capsize=4, label="fN window -3.01 +- 0.2 dB")
    ax[1].set(xlim=(0, 1.1), ylim=(-4, 0.6), xlabel="f / fN", ylabel="Amplitude (dB)", title="Passband and fN")
    T.legend(ax[1], loc="lower left")
    ax[2].axhline(ANNEX_GD_S * 1e9, color=T.VERMILION, linestyle="--", label="+0.1 Ts")
    ax[2].axhline(-ANNEX_GD_S * 1e9, color=T.VERMILION, linestyle="--")
    ax[2].set(xlabel="f / fN", ylabel="Group delay change (ns)", title="Group delay up to fN")
    T.legend(ax[2], loc="upper left")
    names = list(spurs)
    vals = [np.nan if spurs[k] is None else spurs[k] for k in names]
    ax[3].bar(range(len(names)), vals, color=[T.GREEN if (v <= -ANNEX_REJECTION_DB) else T.VERMILION for v in vals])
    ax[3].axhline(-ANNEX_REJECTION_DB, color=T.VERMILION, linestyle="--", label="-43 dBc")
    ax[3].set_xticks(range(len(names)), names, fontsize=7)
    ax[3].set(ylabel="dBc", title="Spurs, harmonics, images at the load")
    T.legend(ax[3], loc="lower right")
    return fig


# ------------------------------------------------------------------ quality budget (DSP-002, DSP-011)

def quality_budget(d):
    """Total MER, hardware share (board vs bit-true IF, same VSA) and phase-jitter-only MER."""
    e = d["engine"]
    sec3 = import_module("07_graph_report.12_section_03_dac")
    keep = {"keep_symbols": True}
    total = e.point("fpga", at="load", measure=keep)
    fpga = e.point("fpga", at="fpga", measure=keep)
    ideal_dac = e.point("fpga", at="load", measure=keep, **_eng.DAC_IDEAL)
    jitter = e.point("fpga", at="load", measure=keep, **sec3.iso(clock_jitter_rms=params.CLOCK_JITTER_RMS))
    mer = lambda evm: -20 * np.log10(evm / 100) if evm and evm > 0 else np.inf
    hw = _rel(total, fpga)
    jit = _rel(jitter, ideal_dac)
    return {"total": total, "fpga": fpga, "hw_evm": hw, "hw_mer": mer(hw), "jit_evm": jit, "jit_mer": mer(jit),
            "jit_theory": -20 * np.log10(2 * np.pi * FC * params.CLOCK_JITTER_RMS) if params.CLOCK_JITTER_RMS else np.inf}


def page_quality_budget(d, page):
    q = quality_budget(d)
    rows = [("Total at BNC", q["total"]["mer_db"], params.MER_TARGET_DB),
            ("Bit-true FPGA (IF)", q["fpga"]["mer_db"], params.HW_MER_TARGET_DB),
            ("Hardware share (DAC + analog + cable)", q["hw_mer"], params.HW_MER_TARGET_DB),
            ("Phase jitter only", q["jit_mer"], params.HW_MER_TARGET_DB)]
    pf = lambda v, lim: "PASS" if v >= lim else "FAIL"
    fig, ax = page({"VSA": "same virtual VSA for every row", "Method": T.MER_METHOD,
                    "Hardware share": "symbols at the load vs symbols of the bit-true IF (both through the VSA)",
                    "Jitter": f"{T.fmt(params.CLOCK_JITTER_RMS, 's')} white, ideal DAC otherwise (DSP-011)"},
                   {**{r[0]: f"{pf(r[1], r[2])}: MER {r[1]:.1f} dB (limit {r[2]:g} dB)" for r in rows},
                    "Total EVM": T.evm_text(q["total"]["evm"]),
                    "Hardware EVM": T.evm_text(q["hw_evm"]),
                    "Jitter: sine formula": f"{q['jit_theory']:.1f} dB = -20 log10(2 pi fc sigma)"},
                   "Quality budget per register SYS-012 / DSP-002 / DSP-011. The whole transmitter must reach MER "
                   f"{params.MER_TARGET_DB:g} dB at the BNC; every impairment group alone must stay 10 dB better "
                   f"({params.HW_MER_TARGET_DB:g} dB). The hardware share is the error between the symbols measured "
                   "at the load and those of the bit-true FPGA signal, both through the same VSA, so the RRC/VSA "
                   "reference floor cancels. The phase-jitter row uses the 95 ps DSC1033 value as white jitter.", (1, 1))
    y = np.arange(len(rows))
    ax[0].barh(y, [r[1] - r[2] for r in rows], color=[T.GREEN if r[1] >= r[2] else T.VERMILION for r in rows])
    for i, r in enumerate(rows):
        ax[0].text(max(r[1] - r[2], 0), i, f"  {r[1]:.1f} dB", va="center", fontsize=7)
    ax[0].axvline(0, color=T.VERMILION, linewidth=1.2)
    ax[0].set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax[0].invert_yaxis()
    ax[0].set(xlabel="Margin to the limit (dB)", title="MER per impairment group")
    _shift_left(ax[0], 0.25)
    return fig


# ------------------------------------------------------------------ summary

def page_summary(d, page):
    e = d["engine"]
    b = e.point("fpga", at="load")
    an = e.hardware("fpga")[1]
    ref, single, cum = contributions(e)
    rel = _rel(cum[-1], ref)
    rows = margins(d)
    col1 = "\n".join([
        "BASELINE AT CABLE_OUTPUT",
        f"  EVM            {b['evm']:.3f} %   (target {EVM_T:g} %)",
        f"  MER            {b['mer_db']:.2f} dB",
        f"  Chain-only EVM {rel:.4f} %  (RRC floor removed)",
        f"  Channel power  {b['power_dbm']:.2f} dBm into {params.LOAD_IMPEDANCE_OHM:g} ohm",
        f"  ACLR L / U     {b['aclr_lower']:.1f} / {b['aclr_upper']:.1f} dB",
        f"  HD2 / HD3      {T.fmt(b['hd2'])} / {T.fmt(b['hd3'])} dBc",
        f"  Worst spur     {b['spur_dbc']:.1f} dBc at {b['spur_hz'] / 1e6:.2f} MHz",
        f"  Image Fs-fc    {T.fmt(b['image_dbc'])} dBc",
        f"  Floor          {b['floor_dbfs_hz']:.1f} dBFS/Hz",
        f"  Vrms / Vpeak   {b['vrms'] * 1e3:.1f} / {b['vpeak'] * 1e3:.1f} mV",
        f"  Cable delay    {an['cable_delay_s'] * 1e9:.2f} ns",
        "",
        "CHAIN",
        f"  {params.SYMBOL_RATE / 1e6:g} MBd 16-QAM, {4 * params.SYMBOL_RATE / 1e6:g} Mbit/s, IF {FC / 1e6:g} MHz",
        f"  Fs {FS / 1e6:g} MSa/s, sps {params.SAMPLES_PER_SYMBOL}, RRC a {params.RRC_ROLLOFF} span {params.RRC_SPAN}",
        f"  DAC {params.DAC_BITS} bit, filter {import_module('main').filter_label()}",
        f"  Cable {params.CABLE_LENGTH_M:g} m RG-58 (ASSUMPTION)",
    ])
    col2 = "\n".join(["MARGINS (value, level)"] + [f"  {r[0][:28]:28} {r[2]:7.1f} {r[3]:6} {r[4]}" for r in rows])
    values = {"Noise seed": str(params.NOISE_SEED),
              "Analog noise seed": "-" if params.NOISE_SEED is None else str(params.NOISE_SEED + 100),
              "Monte Carlo seed": f"{cfg.MC_SEED} ({cfg.MC_RUNS} runs)",
              "Hardware runs": str(e.runs),
              "Invalid sweep points": str(len(e.invalid)),
              "Config": "params_snapshot.py",
              "Report config": "report_config_snapshot.py"}
    fig, _ = page({"Content": "baseline numbers, margins, reproducibility", "Plane": "CABLE_OUTPUT"}, values,
                  "Numerical summary of the complete system at baseline. All values come from this run; margin levels "
                  "as in FINAL-06; reproducibility data (seeds, snapshots) on the right.", None)
    fig.text(0.04, 0.83, col1, family="monospace", fontsize=7.4, va="top", linespacing=1.35)
    fig.text(0.40, 0.83, col2, family="monospace", fontsize=7.4, va="top", linespacing=1.35)
    return fig


# ------------------------------------------------------------------ FINAL-09 board reconstruction filter selection

FILTER_GD_LIMIT_S = 100e-9                # group-delay ripple limit in the channel (coordinator brief / Annex A 0.1 Ts)
IMAGE_FREQS = (FS - FC, FS + FC)          # first DAC images (45 / 55 MHz)


def _lc_settings(values, nominal=None):
    """04-01 board-ladder keywords: part values plus the 1008CS datasheet parasitics of the nominal parts."""
    return {**params.recon_lc_settings(nominal or values), "values": values}


def lc_analog_metrics(d, lc):
    """Annex A chain check (RRC x sinc x ladder x cable) and image rejection re fc for one ladder."""
    src = d["engine"].source("fpga")
    offsets = np.linspace(0, 3 * FN, 1501)
    base = _rrc_response(np.asarray(src["rrc_coefficients_int"], float), offsets)
    checks = []
    for sign in (1, -1):
        f = FC + sign * offsets
        a = _sinc_droop(f) * _analog_response(f, lc)
        checks.append(annex_a_check(offsets, base * a / a[0])[0])
    worst = min(checks, key=lambda c: (c["pass"], c["rejection"]))
    ch = np.linspace(FC - BW / 2, FC + BW / 2, 401)
    hch = _sinc_droop(ch) * _analog_response(ch, lc)
    ref = abs(_sinc_droop(np.array([FC])) * _analog_response(np.array([FC]), lc))[0]
    lad = import_module("04_analog_output").lc_ladder_response
    img = _sinc_droop(np.array(IMAGE_FREQS)) * _analog_response(np.array(IMAGE_FREQS), lc)
    img_f = lad(np.array(IMAGE_FREQS), **lc) / lad(np.array([FC]), **lc)[0]
    return {"annex": worst, "img_filter": [float(-20 * np.log10(abs(v))) for v in img_f],
            "ripple_ch": float(20 * np.log10(np.abs(hch).max() / np.abs(hch).min())),
            "gd_ch": float(np.ptp(T.group_delay(ch, hch))),
            "img": [float(20 * np.log10(ref / abs(v))) for v in img]}


def lc_monte_carlo(d, values, runs=None):
    """+-tolerance (uniform) on every C and L: worst image rejection, ripple and GD ripple over the runs."""
    rng = np.random.default_rng(cfg.MC_SEED)
    tol = params.RECON_LC_TOLERANCE
    out = []
    for _ in range(runs or 4 * cfg.MC_RUNS):
        v = {k: None if x is None else x * (1 + tol * rng.uniform(-1, 1)) for k, x in values.items()}
        out.append(lc_analog_metrics(d, _lc_settings(v, values)))
    return {"img_min": min(min(m["img"]) for m in out), "ripple_max": max(m["ripple_ch"] for m in out),
            "gd_max": max(m["gd_ch"] for m in out), "annex_pass": sum(m["annex"]["pass"] for m in out),
            "runs": len(out)}


def lc_variant_study(d):
    """Per board variant: analog metrics (nominal and Monte Carlo) and the full chain at the BNC (cached)."""
    if "lc_study" in d:
        return d["lc_study"]
    e = d["engine"]
    keep = {"keep_symbols": True}
    fpga = e.point("fpga", at="fpga", measure=keep)
    rows = {}
    for name, values in params.RECON_LC_VARIANTS.items():
        lc = _lc_settings(values)
        m = e.point("fpga", at="load", measure=keep, filter_lc=lc)
        hw = _rel(m, fpga)
        rows[name] = {"lc": lc, "nominal": lc_analog_metrics(d, lc), "mc": lc_monte_carlo(d, values), "chain": m,
                      "hw_mer": -20 * np.log10(hw / 100) if hw and hw > 0 else np.inf}
    d["lc_study"] = rows
    return rows


def lc_pass(r):
    """Selection criteria: Annex A chain template in every MC run, ripple with sinc < 0.4 dB, GD ripple <= 100 ns,
    both images (sinc x ladder) >= 43 dB in the worst MC run, MER at the BNC >= target, ACLR >= target."""
    n, mc, c = r["nominal"], r["mc"], r["chain"]
    return {"annex": n["annex"]["pass"] and mc["annex_pass"] == mc["runs"],"ripple": n["ripple_ch"] < ANNEX_RIPPLE_DB and mc["ripple_max"] < ANNEX_RIPPLE_DB,
            "gd": n["gd_ch"] <= FILTER_GD_LIMIT_S and mc["gd_max"] <= FILTER_GD_LIMIT_S,
            "images": min(n["img"]) >= ANNEX_REJECTION_DB and mc["img_min"] >= ANNEX_REJECTION_DB,
            "mer": c["mer_db"] >= params.MER_TARGET_DB and r["hw_mer"] >= params.HW_MER_TARGET_DB,
            "aclr": min(c["aclr_lower"], c["aclr_upper"]) >= params.ACLR_TARGET_DB}


def lc_recommendation(rows):
    """Among the variants that pass everything: the highest MER at the BNC (image margins are all > 20 dB)."""
    ok = [n for n, r in rows.items() if all(lc_pass(r).values())]
    pool = ok or list(rows)
    return max(pool, key=lambda n: rows[n]["chain"]["mer_db"]), bool(ok)


def page_filter_selection(d, page):
    rows = lc_variant_study(d)
    best, clean = lc_recommendation(rows)
    pf = lambda ok: "PASS" if ok else "FAIL"
    values = {}
    for n, r in rows.items():
        ok, nm, mc, c = lc_pass(r), r["nominal"], r["mc"], r["chain"]
        fail = ", ".join(k for k, v in ok.items() if not v)
        values[n] = (f"{pf(all(ok.values()))}{' (' + fail + ')' if fail else ''}: img {nm['img'][0]:.1f}/"
                     f"{nm['img'][1]:.1f} dB (filter only {nm['img_filter'][0]:.1f}/{nm['img_filter'][1]:.1f}, MC min "
                     f"{mc['img_min']:.1f}), ripple {nm['ripple_ch']:.2f} dB, GD {nm['gd_ch'] * 1e9:.1f} ns, "
                     f"MER {c['mer_db']:.1f} dB, ACLR {min(c['aclr_lower'], c['aclr_upper']):.1f} dB")
    values["Highest MER (proposal)"] = best + (" - choice open" if clean else " (no variant passes all)")
    fig, ax = page({"Topology": "R_S 49.8 ohm - C1 - L2//Cp2 - C3 - L4//Cp4 - C5 - BNC - 1 m RG-58 - 50 ohm",
                    "Parts": f"C0G 0603 / 1008CS, +-{params.RECON_LC_TOLERANCE * 100:g} % (Monte Carlo "
                             f"{4 * cfg.MC_RUNS} runs)",
                    "Parasitics": f"1008CS DCR + SRF (datasheet), C ESL "
                                  f"{params.RECON_LC_CAPACITOR_ESL_H * 1e9:g} nH (ASSUMPTION)",
                    "Transformer": "SWB1010 1:1, 5 kHz ... 100 MHz (04-06)",
                    "Limits": f"ripple < {ANNEX_RIPPLE_DB:g} dB incl. sinc, GD <= 100 ns, images >= "
                              f"{ANNEX_REJECTION_DB:g} dB, MER >= {params.MER_TARGET_DB:g} dB, ACLR >= "
                              f"{params.ACLR_TARGET_DB:g} dB"},
                   values,
                   "Board reconstruction filter: the four BOM variants modelled from their real C and L values "
                   "(04-01 board LC ladder, ABCD) and run through the whole chain to the BNC. Image rejection is the sinc "
                   "droop times the ladder at Fs - fc and Fs + fc relative to fc; ripple and group delay are taken "
                   "across the channel fc +- BW/2. The Monte Carlo column uses the worst of the tolerance runs; Annex A must "
                   "pass in every run. Among the passing variants the one with the highest MER at the BNC is chosen.",
                   (1, 2))
    f = np.linspace(1e5, 80e6, 2000)
    for (n, r), c in zip(rows.items(), T.CYCLE):
        h = _sinc_droop(f) * import_module("04_analog_output").lc_ladder_response(f, **r["lc"])
        ax[0].plot(f / 1e6, 20 * np.log10(np.abs(h)), label=n, color=c)
        ch = np.linspace(FC - BW / 2, FC + BW / 2, 401)
        hc = _sinc_droop(ch) * import_module("04_analog_output").lc_ladder_response(ch, **r["lc"])
        ax[1].plot((ch - FC) / 1e6, T.group_delay(ch, hc) * 1e9, label=n, color=c)
    for x in IMAGE_FREQS:
        ax[0].axvline(x / 1e6, color=T.GREY, linestyle=":")
    ax[0].axhline(-ANNEX_REJECTION_DB, color=T.VERMILION, linestyle="--", linewidth=1)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="sinc x ladder (dB)", title="Magnitude (images dotted)", ylim=(-90, 3))
    ax[1].set(xlabel="Offset from fc (MHz)", ylabel="Group delay (ns)", title="Group delay in the channel")
    T.legend(ax[0])
    T.legend(ax[1])
    return fig


# ------------------------------------------------------------------ FINAL-10 DAC board blocks in the model

def board_blocks():
    """(block, parts, what the model uses, status) for every schematic block of the DAC board."""
    i_fs = params.DAC_FULL_SCALE_CURRENT_A
    pin = i_fs * params.DAC_IV_TRANSIMPEDANCE_OHM
    lo, hi = params.DAC_OUTPUT_COMPLIANCE_V
    sup = params.DAC_SUPPLY
    h500 = abs(import_module("03_physical_dac").supply_filter_response(
        np.array([500e3]), sup["ferrite_dcr_ohm"], sup["ferrite_l_h"], sup["ferrite_z100_ohm"], sup["capacitors"])[0])
    avdd = params.SUPPLY_V - params.SUPPLY_AVDD_A * params.SUPPLY_FERRITE_DCR_OHM
    err = 20 * np.log10(params.SUPPLY_PSRR_AVDD_PCT_FSR_V / 100 * 2 * 0.01 * h500)
    lc = params.RECON_LC_VARIANT or "prototype 6.1"
    return [
        ("CABLE_IN", "FH12-34S FFC, 150 mm", "bit-true FPGA data, clock = FPGA clock / 2", "IDEAL (no crosstalk / skew data)"),
        ("POWER J1", "C6/C8, C7/C9: 10 uF + 100 nF per pin", f"{params.SUPPLY_V:g} V DC (ripple defined after J1)",
         "DOCUMENTED"),
        ("POWER AVDD (03-09)", "FB1 BLM18PG221SN1D + C1 10 uF + C2 100 nF",
         f"AVDD {avdd:.3f} V; 10 mV @ 500 kHz -> {h500 * 10:.2f} mV -> {err:.0f} dBFS",
         "MODEL (ripple value open)"),
        ("POWER DVDD", "FB2 + C3 10 uF + C4 100 nF", f"PSRR DVDD {params.SUPPLY_PSRR_DVDD_PCT_FSR_V:g} %FSR/V "
         "(25x below AVDD)", "IDEAL (negligible)"),
        ("DAC U1", "AD9744, R1 1.91 k 0.1 %, C5 100 nF REFIO",
         f"14 bit, I_FS = 32 x {params.DAC_VREF_V:g} V / {params.DAC_RSET_OHM:g} = {i_fs * 1e3:.2f} mA, SFDR, NSD, glitch", "MODEL (datasheet)"),
        ("DAC MODE", "R4 0 ohm to GND (R5 DNP)", params.DAC_INPUT_FORMAT, "INTERFACE (FPGA sends unsigned)"),
        ("I/V", "R2, R3 24.9 ohm 0.1 %", f"pin peak {pin:.3f} V, compliance {lo:g} ... {hi:g} V "
         f"({'OK' if lo <= pin <= hi else 'FAIL'})", "MODEL (BOM)"),
        ("OUTPUT_TRANSFORMER", "SWB1010-PCL 1:1",
         f"04-06: 1:{params.TRANSFORMER_TURNS_RATIO:g}, DCR in R_S {params.OUTPUT_IMPEDANCE_OHM:.2f} ohm, "
         f"{params.TRANSFORMER_LOW_CORNER_HZ / 1e3:g} kHz ... {params.TRANSFORMER_HIGH_CORNER_HZ / 1e6:g} MHz",
         "MODEL (datasheet)"),
        ("FILTER", "C11-C15, L12, L14", f"04-01 LC ladder, variant {lc}", "MODEL (1008CS DCR/SRF datasheet)"),
        ("CABLE_OUT", "B6252HB BNC + 1 m RG-58", f"04-05 line {params.CABLE_LENGTH_M:g} m, Z0 {params.CABLE_IMPEDANCE_OHM:g} ohm",
         "MODEL (loss ASSUMPTION, BNC ideal)"),
    ]


def page_board_blocks(d, page):
    rows = board_blocks()
    b = d["engine"].point("fpga", at="load")
    table = "\n".join([f"{'BLOCK':19} {'PARTS':34} {'IN THE MODEL':66} STATUS"] +
                       [f"{a:19} {p[:34]:34} {m[:66]:66} {st}" for a, p, m, st in rows])
    fig, _ = page({"Source": "schematic DAC_Board.kicad_sch, BOM_DAC_Board.xlsx, datasheets in 03_References",
                   "Open": "filter variant, supply ripple value, FFC"},
                  {"EVM at BNC": T.evm_text(b["evm"]), "Power": f"{b['power_dbm']:.2f} dBm into "
                                                               f"{params.LOAD_IMPEDANCE_OHM:g} ohm",
                   "ACLR L / U": f"{b['aclr_lower']:.1f} / {b['aclr_upper']:.1f} dB"},
                  "Every schematic block of the DAC board (refs as in the schematic) and how the model represents it: MODEL = datasheet / BOM "
                  "values in the chain, IDEAL = in the chain without losses, DOCUMENTED / ESTIMATE = values kept in "
                  "params but no model input (no datasheet number for the source effect).", None)
    fig.text(0.03, 0.80, table, family="monospace", fontsize=5.6, va="top", linespacing=1.7)
    return fig


PAGES = [
    ("Complete System", "End-to-end spectrum per plane", page_spectrum),
    ("Complete System", "EVM / MER progression per reference plane", page_evm_progression),
    ("Complete System", "Impairment contribution: single and cumulative", page_contributions),
    ("Complete System", "Mandatory parameter dependencies: EVM", page_dependencies),
    ("Complete System", "Mandatory parameter dependencies: ACLR", page_dependencies_aclr),
    ("Complete System", "Parameter sensitivity ranking", page_sensitivity),
    ("Complete System", "EN 300 429 Annex A template, group delay, spurs", page_annex_a),
    ("Complete System", "Quality budget: total, hardware share, phase jitter", page_quality_budget),
    ("Complete System", "Board reconstruction filter: 4 variants and selection", page_filter_selection),
    ("Complete System", "DAC board blocks: modelled vs idealised", page_board_blocks),
    ("Complete System", "Design limits and margins", page_margins),
    ("Complete System", "Model vs measurement interface (lab data)", page_lab_interface),
    ("Complete System", "DAC candidate comparison (DAC only vs DAC + board)", page_dac_candidates),
    ("Complete System", "Maximum operating rate with verification levels", page_max_rate),
    ("Complete System", "Numerical summary", page_summary),
]
