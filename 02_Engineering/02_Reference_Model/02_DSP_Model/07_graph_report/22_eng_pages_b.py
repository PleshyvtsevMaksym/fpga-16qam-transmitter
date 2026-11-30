"""
Engineering report v0.6 — pages of sections 04 (analog board), 05 (system), 06 (verification)
and 07 (conclusions), plus the audit findings of the v0.5 review.

Every page function has the signature page_x(d, page) -> Figure (see 21_eng_pages_a).
Numbers come from the current run; the audit texts quote values computed in this run.
"""

from importlib import import_module
from pathlib import Path

import numpy as np

import params

C = import_module("07_graph_report.20_eng_core")
A = import_module("07_graph_report.21_eng_pages_a")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
_eng = import_module("07_graph_report.05_sweep_engine")
_dac = import_module("03_physical_dac")
_an = import_module("04_analog_output")
s15 = C.s15
s11 = C.s11

FS, FC, RS, SPS, BW, FN, FS_A, M = C.FS, C.FC, C.RS, C.SPS, C.BW, C.FN, C.FS_A, C.M
MER_T, ACLR_T, BUDGET_T = A.MER_T, A.ACLR_T, A.BUDGET_T
PASS_C, FAIL_C = A.PASS_C, A.FAIL_C
text_table = A.text_table
REPO_ROOT = Path(params.__file__).resolve().parents[3]


def _dbm_offset(m):
    """dBFS -> dBm at the load plane of one point (channel power in both units)."""
    return m["power_dbm"] - m["channel_dbfs"]


# ================================================================== SECTION 04 analog board

def page_04_board(d, page):
    rows = [list(r) for r in s15.board_blocks()]
    rows.append(["OUTPUT STAGE", "not fitted (passive board)", "04-02 / 04-04 op-amp blocks switched off "
                 "(OUTPUT_BUFFER_ENABLED False)", "N/A (DSP-014)"])
    b = d["base"]
    an = d["analog"]
    fig, _ = page({"Source": "schematic + BOM (read only), datasheets in 03_References",
                   "Statuses": "MODEL = datasheet/BOM values in the chain; IDEAL = in the chain without losses; "
                               "N/A = block not on the board"},
                  {"Channel power": f"{b['power_dbm']:.2f} dBm into {params.LOAD_IMPEDANCE_OHM:g} ohm",
                   "Source impedance": f"{params.OUTPUT_IMPEDANCE_OHM:.2f} ohm (2 x R + 2 x DCR)",
                   "Clipped samples": f"{an['clipped_samples']}",
                   "Cable delay": f"{an['cable_delay_s'] * 1e9:.2f} ns",
                   "Cable loss @ fc": T.fmt(d.get("cable_loss_db"), "dB", 3)},
                  "Coverage of the DAC board by the model: every schematic block with its parts, what the model "
                  "uses for it and how well it is backed. Blocks not on the board (op-amp output stage) are shown "
                  "as N/A and are not evaluated; no number in this report comes from a disabled block.", None)
    fig.text(0.035, 0.84, text_table(rows, [20, 34, 62, 30], ["Block", "Parts", "In the model", "Status"]),
             family="monospace", fontsize=6.0, va="top", linespacing=1.45)
    return fig


def page_04_filter(d, page):
    def wrapped(parameters, values, caption, grid):
        caption = ("Filter selection (all four BOM variants; selection by the user, the proposal below is only the "
                   "highest MER among passing variants). " + caption)
        return page(parameters, values, caption, grid)
    return s15.page_filter_selection(d, wrapped)


def _lc_scaled(k):
    return C._lc_scale(k)["overrides"]["filter_lc"]


def page_04_lc_redesign(d, page):
    st = C.study(d, "lc_scale")
    cab = C.study(d, "cable")
    ks = [r["x"] for r in st.results] if st else []
    ana = {k: s15.lc_analog_metrics(d, _lc_scaled(k)) for k in ks}
    vals = {}
    if st:
        lim = C.study_limits(st, d["eng"]["kinds"])
        vals["LC scale OK range"] = lim["acceptable"]
        vals["LC scale limiting"] = lim["limiting"]
    for k in ks:
        a = ana[k]
        vals[f"k = {k:g}"] = (f"img {min(a['img']):.1f} dB, Annex A {'PASS' if a['annex']['pass'] else 'FAIL'}, "
                              f"ripple {a['ripple_ch']:.2f} dB")
    if cab:
        lim = C.study_limits(cab, d["eng"]["kinds"])
        vals["Cable OK range"] = lim["acceptable"]
    fig, ax = page({"Ladder": f"{params.RECON_LC_VARIANT} (BOM values / k, nominal parasitics)",
                    "Re-design": "k > 1 moves the whole response up by k (cut-off x k)",
                    "Cable": f"RG-58, baseline {params.CABLE_LENGTH_M:g} m, loss fit ASSUMPTION",
                    "Audit A-03": "RECON_FILTER_CUTOFF_HZ has no effect while RECON_LC_VARIANT is set"},
                   vals,
                   "Cut-off study that acts on the real board filter: the selected LC ladder is re-designed by frequency "
                   "scaling (all L and C divided by k) instead of the generic prototype cut-off, which the pipeline "
                   "ignores when a ladder is fitted (audit A-03). Top: sinc x ladder response and Annex A / image "
                   "metrics vs k. Bottom: MER and ACLR at the cable end vs k and vs cable length. "
                   + A.interp(d, ["lc_scale", "cable"]), (2, 2))
    f = np.linspace(1e5, 80e6, 1500)
    for k, c in zip(ks, T.CYCLE * 3):
        h = s15._sinc_droop(f) * _an.lc_ladder_response(f, **_lc_scaled(k))
        ax[0].plot(f / 1e6, 20 * np.log10(np.abs(h) + 1e-30), color=c, linewidth=1.3 if k == 1 else 0.8,
                   label=f"k = {k:g}" + (" (BOM)" if k == 1 else ""))
    for x in s15.IMAGE_FREQS:
        ax[0].axvline(x / 1e6, color=T.GREY, linestyle=":")
    ax[0].axhline(-43, color=FAIL_C, linestyle="--", linewidth=0.9)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="sinc x ladder (dB)", ylim=(-100, 3), title="Re-designed ladder")
    T.legend(ax[0], ncol=2)
    if ks:
        ax[1].plot(ks, [min(ana[k]["img"]) for k in ks], "o-", color=T.BLUE, label="image rejection (worst)")
        ax[1].plot(ks, [ana[k]["annex"]["rejection"] for k in ks], "s--", color=T.ORANGE,
                   label="chain Annex A rejection")
        ax[1].axhline(43, color=FAIL_C, linestyle=":", label="43 dB")
        ax[1].axvline(1, color=T.GREY, linestyle="--")
        ax[1].set(xscale="log", xlabel="k", ylabel="dB", title="Image / Annex A rejection vs k")
        T.legend(ax[1])
    A.study_panel(ax[2], st, "LC re-design: MER / ACLR at the cable end")
    A.study_panel(ax[3], cab, "Cable length: MER / ACLR at the cable end")
    return fig


def page_04_tolerance(d, page):
    mc = d["eng"].get("mc")
    lcmc = d["eng"].get("lc_mc") or {}
    if mc is None:
        fig, _ = page({"Monte Carlo": "disabled (INCLUDE_TOLERANCE_ANALYSIS False)"}, {"Status": "NOT EVALUATED"},
                      "Tolerance analysis switched off in report_config.", None)
        return fig
    st = mc["stats"]
    lo, hi = mc["wilson"]
    vals = {"System runs": f"{mc['runs']} (seed {mc['seed']}, {cfg.SWEEP_NUM_SYMBOLS} symbols)",
            "Pass (all mandatory)": f"{mc['pass']} / {mc['runs']}, 95 % CI {lo * 100:.1f} ... {hi * 100:.1f} %",
            "MER mean / std": f"{st['mer']['mean']:.2f} / {st['mer']['std']:.2f} dB",
            "MER p05 / p50 / p95": f"{st['mer']['p05']:.2f} / {st['mer']['p50']:.2f} / {st['mer']['p95']:.2f} dB",
            "ACLR min / p05": f"{st['aclr']['min']:.1f} / {st['aclr']['p05']:.1f} dB",
            "Power p05 ... p95": f"{st['power']['p05']:.2f} ... {st['power']['p95']:.2f} dBm",
            "Pin peak max": f"{st['pin_v']['max']:.3f} V (compliance {params.DAC_OUTPUT_COMPLIANCE_V[1]:g} V)"}
    for name, r in lcmc.items():
        vals[f"LC {name}"] = (f"img p05 {r['img']['p05']:.1f} dB, ripple p95 {r['ripple']['p95']:.2f} dB, "
                              f"Annex A {r['annex_pass']}/{r['runs']}")
    fig, ax = page({"Parts": "; ".join(f"{n}: {t}" for n, t, _ in C.MC_PARTS[:4]),
                    "More parts": "; ".join(f"{n}: {t}" for n, t, _ in C.MC_PARTS[4:]),
                    "Method": "behavioural Monte Carlo through the complete chain (no SPICE netlist)",
                    "Pass rule": "MER, ACLR, spurs, pin compliance (mandatory)"},
                   vals,
                   "Tolerance analysis of the board. Top: distributions of MER and channel power at the cable end over "
                   "random boards (uniform part tolerances from the datasheets; V_REF min/max of the AD9744). Bottom left: "
                   "MER against the drawn full-scale current. Bottom right: LC-ladder Monte Carlo per filter variant "
                   "(analytic chain response): worst image rejection. The pass fraction carries a 95 % Wilson interval; "
                   "with few runs it is a statistic of this sample, not a production yield.", (2, 2))
    mer = [r["mer"] for r in mc["rows"] if r["mer"] is not None]
    ax[0].hist(mer, bins=15, color=T.BLUE, alpha=0.8)
    ax[0].axvline(mc["nominal"]["mer_db"], color=T.GREY, linestyle="--", label="nominal")
    ax[0].axvline(MER_T, color=FAIL_C, linestyle=":", label=f"{MER_T:g} dB")
    ax[0].set(xlabel="MER (dB)", ylabel="boards", title="MER at the cable end")
    T.legend(ax[0])
    pw = [r["power"] for r in mc["rows"] if r["power"] is not None]
    ax[1].hist(pw, bins=15, color=T.GREEN, alpha=0.8)
    ax[1].axvline(mc["nominal"]["power_dbm"], color=T.GREY, linestyle="--", label="nominal")
    ax[1].set(xlabel="Channel power (dBm)", ylabel="boards", title="Output power")
    T.legend(ax[1])
    ax[2].plot([r["i_fs_ma"] for r in mc["rows"]], [r["mer"] for r in mc["rows"]], "o", markersize=3,
               color=T.BLUE)
    ax[2].axvline(C.IFS_RANGE_A[1] * 1e3, color=FAIL_C, linestyle="--", label="AD9744 20 mA max")
    ax[2].set(xlabel="I_FS (mA)", ylabel="MER (dB)", title="MER vs drawn full-scale current")
    T.legend(ax[2])
    names = list(lcmc)
    if names:
        y = np.arange(len(names))
        ax[3].barh(y, [lcmc[n]["img"]["min"] for n in names], color=T.ORANGE, label="worst run")
        ax[3].barh(y, [lcmc[n]["img"]["p50"] - lcmc[n]["img"]["min"] for n in names],
                   left=[lcmc[n]["img"]["min"] for n in names], color=T.SKY, label="worst ... median")
        ax[3].axvline(43, color=FAIL_C, linestyle=":")
        ax[3].set_yticks(y, names, fontsize=6.5)
        ax[3].set(xlabel="Image rejection (dB)", title="LC Monte Carlo per variant")
        T.legend(ax[3])
    return fig


# ================================================================== SECTION 05 system

def page_05_spectrum(d, page):
    e = d["engine"]
    m = e.point("fpga", at="load", measure={"keep_psd": True})
    off = _dbm_offset(m)
    p_dbm = m["psd"] + off
    rbw = params.SPECTRUM_RBW_HZ
    vals = {"Channel power": f"{m['power_dbm']:.2f} dBm ({m['channel_dbfs']:.2f} dBFS)",
            "dBFS -> dBm": f"{off:+.2f} dB at the load (0 dBFS sine = {off:+.2f} dBm)",
            "Noise floor": f"{T.fmt(m['floor_dbfs_hz'] + off, 'dBm/Hz', 4)} ({T.fmt(m['floor_dbfs_hz'], 'dBFS/Hz', 4)})",
            "Floor in RBW": f"{T.fmt(m['floor_dbfs_hz'] + off + 10 * np.log10(rbw), 'dBm', 4)} per {rbw / 1e3:g} kHz",
            "ACLR L / U": f"{m['aclr_lower']:.1f} / {m['aclr_upper']:.1f} dB (>= {ACLR_T:g})",
            "Images": f"{T.fmt(m['image_dbc'], '', 4)} / {T.fmt(m['image2_dbc'], 'dBc', 4)}",
            "Worst spur": f"{m['spur_dbc']:.1f} dBc at {m['spur_hz'] / 1e6:.2f} MHz"}
    shown = []
    for row in d["eng"]["planes"]:
        if not row["identical_to_previous"]:
            shown.append(row["plane"])
    fig, ax = page({"Plane": "CABLE_OUTPUT (left), planes without duplicates (right)",
                    "Units": "PSD per 1 Hz (RBW-independent); dBm/Hz = dBFS/Hz + (P_dBm - P_dBFS) of the channel",
                    "Analyzer": f"Welch, Hann, RBW {rbw / 1e3:g} kHz", "Channel": f"{BW / 1e6:.3g} MHz at {FC / 1e6:g} MHz"},
                   vals,
                   "Left: absolute spectrum at the analyzer input in dBm/Hz over 0 ... 2.5 Fs with channel, adjacent "
                   "channels and the DAC image positions. A spectrum analyzer shows dBm per RBW = dBm/Hz + 10 log10(RBW) "
                   "(audit A-06). Right: the channel region of every distinct reference plane relative to its own "
                   "channel power (dBc/Hz); planes that are identical to the previous one (linear scaling only) are "
                   "omitted: " + ", ".join(r["plane"] for r in d["eng"]["planes"] if r["identical_to_previous"]) + ".",
                   (1, 2))
    ax[0].plot(m["f"] / 1e6, p_dbm, color=T.BLUE, linewidth=0.6)
    for k, (lo, hi) in enumerate([(FC - BW / 2, FC + BW / 2)]):
        ax[0].axvspan(lo / 1e6, hi / 1e6, color=T.GREEN, alpha=0.15, label="channel")
    sp = params.RF_CHANNEL_SPACING_HZ
    for s_ in (-1, 1):
        ax[0].axvspan((FC + s_ * sp - BW / 2) / 1e6, (FC + s_ * sp + BW / 2) / 1e6, color=T.ORANGE, alpha=0.15,
                      label="adjacent" if s_ < 0 else None)
    for x in (FS - FC, FS + FC, 2 * FS - FC, 2 * FS + FC):
        if x < FS_A / 2:
            ax[0].axvline(x / 1e6, color=T.GREY, linestyle=":", linewidth=0.8)
    shown_f = m["f"] < 2.5 * FS
    T.psd_axes(ax[0], "CABLE_OUTPUT, absolute (dotted: images k Fs +- fc)",
               max(np.nanpercentile(p_dbm[shown_f], 2) - 10, np.nanmax(p_dbm) - 160), np.nanmax(p_dbm) + 5,
               (0, 2.5 * FS / 1e6), unit="dBm/Hz")
    T.legend(ax[0], loc="upper right")
    for src, at, label in s15.PLANES:
        if label not in shown:
            continue
        mm = e.point(src, at=at, measure={"keep_psd": True})
        rel = mm["psd"] - mm["channel_dbfs"] + 10 * np.log10(BW)
        z = np.abs(mm["f"] - FC) < 4 * BW
        ax[1].plot(mm["f"][z] / 1e6, rel[z], color=A.PLANE_COLORS.get(label, T.GREY), linewidth=0.8, label=label)
    T.psd_axes(ax[1], "Channel region per plane (re channel power)", -150, 5,
               ((FC - 4 * BW) / 1e6, (FC + 4 * BW) / 1e6), unit="dBc/Hz")
    T.legend(ax[1], loc="upper right")
    return fig


def page_05_waveform(d, page):
    out = d["tx"]
    fs_a = d["fs_a"]
    meas = d["meas"]
    s = np.asarray(meas["symbols"])
    ref = np.asarray(d["r"]["normalized_symbols"])[:s.size]
    err = s - ref
    b = d["base"]
    scope = meas.get("scope")
    ac = out - np.mean(out)
    vals = {"EVM / MER": T.evm_text(b["evm"]),
            "Error RMS": f"{np.sqrt(np.mean(np.abs(err) ** 2)):.2e} (Es = 1)",
            "Error I / Q std": f"{np.std(err.real):.2e} / {np.std(err.imag):.2e}",
            "Error mean": f"{np.mean(err.real):+.1e} {np.mean(err.imag):+.1e}j",
            "Vrms / Vpp": f"{np.sqrt(np.mean(ac ** 2)) * 1e3:.2f} / {np.ptp(out) * 1e3:.1f} mV",
            "Symbols": f"{s.size}"}
    if scope is not None:
        vals["Scope Vpp / Vrms"] = f"{scope['metrics']['vpp'] * 1e3:.1f} / {scope['metrics']['vrms'] * 1e3:.2f} mV"
    fig, ax = page({"Plane": "CABLE_OUTPUT (50 ohm load)", "VSA": "matched RRC, data-aided gain / phase / integer delay",
                    "Record": f"{params.NUM_SYMBOLS} symbols", "Zoom": "error vectors x 100 around every ideal point"},
                   vals,
                   "Final waveform and constellation at the analyzer input. Left column: voltage across the load (start "
                   "after the filter transient) and the received constellation. Right column: error vectors (received "
                   "minus ideal) magnified 100 times around each ideal point, and their distribution in I and Q. A "
                   "round, centred cloud means noise-like errors; a ring or a shift would point to phase or timing "
                   "effects (DAC sinc droop and the VSA half-sample timing, audit A-02, give a slightly elongated cloud).", (2, 2))
    n0 = d["start"] * M
    n = np.arange(n0, n0 + int(5e-6 * fs_a))
    ax[0].plot(n / fs_a * 1e6, out[n] * 1e3, color=T.BLUE, linewidth=0.7)
    ax[0].set(xlabel="Time (us)", ylabel="Voltage (mV)", title="Load voltage (5 us)")
    ideal_pts = np.unique(np.round(ref, 6))
    ax[2].plot(s.real, s.imag, ".", markersize=3, color=T.BLUE, alpha=0.5, label="received")
    ax[2].plot(ideal_pts.real, ideal_pts.imag, "x", color=FAIL_C, markersize=4, zorder=3, label="ideal")
    T.legend(ax[2], loc="upper right")
    ax[2].set_aspect("equal", adjustable="datalim")
    ax[2].set(xlabel="I", ylabel="Q", title="Constellation (Es = 1)")
    zoom = ref + 100 * err
    ax[1].plot(zoom.real, zoom.imag, ".", markersize=0.6, color=T.PURPLE, alpha=0.4)
    ax[1].plot(ideal_pts.real, ideal_pts.imag, "+", color="black", markersize=6)
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].set(xlabel="I", ylabel="Q", title="Error clouds x 100")
    ax[3].hist(err.real, bins=60, histtype="step", color=T.BLUE, label="I error")
    ax[3].hist(err.imag, bins=60, histtype="step", color=T.ORANGE, label="Q error")
    ax[3].set(xlabel="Error (Es = 1)", ylabel="count", title="Error distribution")
    T.legend(ax[3])
    return fig


def page_05_budget(d, page):
    planes = d["eng"]["planes"]
    bud = d["eng"]["budget"]
    v = vsa_floor_study(d)
    vals = {"Ideal-chain floor": f"{bud['floor']:.4f} % (MER {bud['floor_mer']:.1f} dB), A-02",
            "  DAC sinc droop": f"{v['sinc_part']:.4f} % (physical)",
            "  VSA half-sample": f"{v['timing_part']:.4f} % (analyzer artifact)",
            "RSS exact rows": f"{bud['rss_exact']:.4f} %",
            "RSS all rows": f"{bud['rss']:.4f} % (incl. estimates)",
            "All blocks together": f"{T.fmt(bud['all'], '%', 4)} vs ideal chain (EVM {bud['all_evm']:.4f} %)"}
    for r in bud["rows"]:
        c = r[2]
        vals[r[0]] = ("inactive" if r[3].startswith("inactive") else "NOT SEPARABLE" if not np.isfinite(c)
                      else f"{c:.4f} %" + ("" if r[3].startswith("symbol") else " (est.)"))
    fig, ax = page({"Planes": "IDEAL_IF ... CABLE_OUTPUT, full record", "Reference": "ideal chain = FPGA symbols "
                    "through ideal DAC, no filter, no cable (same VSA)", "Exact": "same VSA delay: symbol difference",
                    "Estimate": "VSA delay changed: sqrt(EVM^2 - floor^2)"},
                   vals,
                   "Left: EVM at each reference plane; planes identical to the previous one are hatched (no new "
                   "impairment). Every analog plane sits on the ideal-chain floor: the DAC sinc droop across the channel "
                   "(real, no equalizer) plus half a sample of the ZOH delay (M - 1)/2 that the integer-timing VSA "
                   "cannot remove (audit A-02, page 06-03). Right: contribution of "
                   "each block alone (dark: exact symbol difference; light: estimate) and the cumulative chain. The RSS "
                   "of the single rows equals the cumulative value only if the impairments are independent; sub-sample "
                   "delays of filter and cable are counted as error by an integer-timing VSA.", (1, 2))
    x = np.arange(len(planes))
    ev = [np.nan if r["m"] is None else r["m"]["evm"] for r in planes]
    bars = ax[0].bar(x, ev, color=[A.PLANE_COLORS.get(r["plane"], T.GREY) for r in planes])
    for bar, r in zip(bars, planes):
        if r["identical_to_previous"]:
            bar.set_hatch("///")
            bar.set_alpha(0.45)
    for k, v in enumerate(ev):
        ax[0].text(k, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
    ax[0].axhline(bud["floor"], color=FAIL_C, linestyle=":", label="ideal-chain floor: DAC sinc + VSA timing (A-02)")
    ax[0].set_xticks(x, [r["plane"] for r in planes], rotation=35, ha="right", fontsize=6.5)
    ax[0].set(ylabel="EVM (%)", title="EVM per reference plane")
    T.legend(ax[0], loc="upper left")
    rows = bud["rows"]
    y = np.arange(len(rows))
    single = [0 if not np.isfinite(r[2]) else r[2] for r in rows]
    colors = [T.BLUE if r[3].startswith("symbol") else T.SKY if r[3].startswith("power") else T.GREY for r in rows]
    ax[1].barh(y - 0.2, single, height=0.38, color=colors, label="single block (dark exact / light est.)")
    cum = [0 if not np.isfinite(r[2]) else r[2] for r in bud["cumulative"]]
    ax[1].barh(y + 0.2, cum, height=0.38, color=T.ORANGE, alpha=0.7, label="cumulative (blocks 1..n)")
    for k, r in enumerate(rows):
        if not np.isfinite(r[2]):
            ax[1].text(0, k - 0.2, " not separable", va="center", fontsize=5.5, color=T.GREY)
    ax[1].set_yticks(y, [r[0] for r in rows], fontsize=6.5)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="EVM contribution (%)", title="Impairment budget at the cable end")
    T.legend(ax[1], loc="lower right")
    return fig


def _grid_page(d, page, keys, title_note, caption):
    sts = [C.study(d, k) for k in keys]
    vals = {}
    for st in sts:
        if st is None or not st.results:
            continue
        lim = C.study_limits(st, d["eng"]["kinds"])
        vals[st.label] = f"OK {lim['acceptable']}"
    fig, ax = page({"Plane": "CABLE_OUTPUT", "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols per point",
                    "Points": "green pass / red fail (mandatory limits), grey dashed = baseline",
                    "Scope": title_note}, vals, caption, (3, 4))
    for a, st in zip(ax, sts):
        A.study_panel(a, st, label_size=5.5)
    for a in ax[len(sts):]:
        a.axis("off")
    A.legend_note(ax[-1])
    return fig


def page_05_dep_digital(d, page):
    keys = ["rrc_rolloff", "rrc_span", "coef_bits", "fir_bits", "dds_a", "dds_b", "jitter", "pn_shift", "if", "rs", "fs"]
    return _grid_page(d, page, keys, "digital design, clock and rates",
                      "Dependencies of the end-to-end quality on the digital and clock parameters: one parameter at a "
                      "time through the complete chain (FPGA -> DAC -> board -> cable -> VSA), MER on the left axis and "
                      "ACLR on the right axis. Rates rebuild pipelines 01 and 02; the channel definition follows (1 + a) "
                      "Rs. A point counts as passing when MER, ACLR, spurs and the extra check of that study meet their "
                      "mandatory limit.")


def page_05_dep_hardware(d, page):
    keys = ["dac_bits", "backoff", "sfdr", "settling", "nsd", "glitch", "ifs", "riv", "cable", "lc_scale"]
    return _grid_page(d, page, keys, "DAC, board and cable",
                      "Dependencies on the DAC and board parameters, same method as the previous page. The I/V study "
                      "changes the source impedance of filter and cable consistently; the I_FS study also checks the "
                      "AD9744 current range and the pin compliance; the LC study re-designs the fitted ladder.")


def sensitivity(d):
    """A full range, B local slope at baseline (nearest tested neighbours), per study (MER, dB)."""
    rows = []
    for st in d["eng"]["studies"]:
        if not st.results:
            continue
        x = np.array([r["x"] for r in st.results])
        mer = C.series(st, "mer_db")
        ok = np.isfinite(mer)
        if ok.sum() < 2:
            continue
        b = next((i for i, r in enumerate(st.results) if np.isclose(r["x"], st.baseline)), None)
        local = np.nan
        if b is not None and np.isfinite(mer[b]):
            nb = [i for i in (b - 1, b + 1) if 0 <= i < len(x) and np.isfinite(mer[i])]
            if nb:
                local = max(abs(mer[i] - mer[b]) for i in nb)
        rows.append({"key": st.key, "label": st.label, "range": float(np.nanmax(mer) - np.nanmin(mer)),
                     "local": float(local), "group": st.group})
    return sorted(rows, key=lambda r: -r["range"])


def mc_correlation(mc):
    """C: rank correlation of MER with each drawn board quantity (system Monte Carlo)."""
    if mc is None:
        return []
    rows = [r for r in mc["rows"] if r["mer"] is not None]
    if len(rows) < 5:
        return []
    mer = np.argsort(np.argsort([r["mer"] for r in rows]))
    out = []
    for key, label in (("i_fs_ma", "I_FS (R_SET, V_REF)"), ("r_iv", "R2, R3"), ("load", "Load")):
        v = np.argsort(np.argsort([r[key] for r in rows]))
        out.append((label, float(np.corrcoef(mer, v)[0, 1])))
    return out


def page_05_sensitivity(d, page):
    rows = sensitivity(d)
    corr = mc_correlation(d["eng"].get("mc"))
    vals = {r["label"]: f"range {r['range']:.1f} dB, local {T.fmt(r['local'], 'dB', 2)}" for r in rows[:12]}
    for label, c in corr:
        vals[f"MC rho {label}"] = f"{c:+.2f}"
    fig, ax = page({"A": "full tested range: max - min MER over the study", "B": "local: largest MER step to the "
                    "nearest tested neighbour of the baseline", "C": "tolerance: Spearman rank correlation of MER "
                    "with each drawn board quantity (system Monte Carlo)", "Plane": "CABLE_OUTPUT"},
                   vals,
                   "Sensitivity in three views. A ranks the parameters by how far MER moves over the whole tested range "
                   "(design-space size, depends on the chosen range). B shows what a small change around the baseline "
                   "does (robustness of the chosen point). C shows which tolerances of the real board actually move "
                   "MER. A large A with a small B means the baseline sits on a flat part of the curve.", (1, 3))
    y = np.arange(len(rows))
    ax[0].barh(y, [r["range"] for r in rows], color=T.BLUE)
    ax[0].set_yticks(y, [r["label"] for r in rows], fontsize=5.5)
    ax[0].invert_yaxis()
    ax[0].set(xscale="symlog", xlabel="MER range (dB)", title="A: full range")
    ax[1].barh(y, [0 if not np.isfinite(r["local"]) else r["local"] for r in rows], color=T.ORANGE)
    ax[1].set_yticks(y, [""] * len(rows))
    ax[1].invert_yaxis()
    ax[1].set(xscale="symlog", xlabel="MER step (dB)", title="B: local at baseline")
    if corr:
        ax[2].barh(range(len(corr)), [c for _, c in corr], color=T.GREEN)
        ax[2].set_yticks(range(len(corr)), [n for n, _ in corr], fontsize=6.5)
        ax[2].set(xlim=(-1, 1), xlabel="rank correlation with MER", title="C: tolerances (MC)")
        ax[2].axvline(0, color=T.GREY)
    else:
        ax[2].text(0.5, 0.5, "NOT EVALUATED", ha="center", transform=ax[2].transAxes)
    s15._shift_left(ax[0], 0.16)
    return fig


# ================================================================== SECTION 06 verification

def page_06_annex(d, page):
    def wrapped(parameters, values, caption, grid):
        caption = caption + (" These are checks of single EN 300 429 clauses with model evidence, not a full "
                             "compliance statement.")
        return page(parameters, values, caption, grid)
    return s15.page_annex_a(d, wrapped)


def page_06_limits(d, page):
    rows = s15.margins(d)
    rates = C.max_rate_table()
    colors = {"MODEL": T.BLUE, "DATASHEET": T.GREEN, "ESTIMATED": T.ORANGE, "UNVERIFIED": T.VERMILION}
    vals = {r[0][:24]: f"{r[1]} | {r[2]:+.1f} {r[3]} ({r[4]})" for r in rows}
    fig, ax = page({"Evidence": "MODEL, DATASHEET, ESTIMATED, UNVERIFIED (no SYNTHESIS, no MEASURED yet)",
                    "Bit rate": "gross = 4 bit x Rs (16-QAM); net after coding not modelled (audit A-07)"},
                   vals,
                   "Design limits at baseline (bars: margin to each limit, colour = evidence level, not result) and the "
                   "maximum symbol rate separated by evidence level (table). Each level is a different kind of limit: "
                   "math, datasheet, estimates of the interface and the FPGA, and the levels that still need a "
                   "synthesis run or a lab measurement.", None)
    a = fig.add_axes([0.25, 0.50, 0.48, 0.33])
    y = np.arange(len(rows))
    a.barh(y, [r[2] for r in rows], color=[colors[r[4]] for r in rows])
    a.axvline(0, color=FAIL_C, linewidth=1.2)
    a.set_yticks(y, [r[0] for r in rows], fontsize=6.5)
    a.invert_yaxis()
    a.set(xlabel="margin (unit per row: dB, % free, ns)", title="Margins at baseline")
    trs = [[n, "-" if rs is None else f"{rs / 1e6:.2f} MBd", "-" if rs is None else f"{4 * rs / 1e6:.1f} Mbit/s",
            lvl, note] for n, rs, lvl, note in rates]
    fig.text(0.04, 0.42, "MAXIMUM SYMBOL RATE BY EVIDENCE LEVEL (gross bit rate = 4 x Rs)\n"
             + text_table(trs, [32, 11, 14, 22, 62], ["Limit", "Rs max", "Gross rate", "Evidence", "Basis"]),
             family="monospace", fontsize=6.3, va="top", linespacing=1.45)
    return fig


def _shifted(x, fs_a, shift, inverse_sinc=False):
    """x delayed by -shift analog samples (FFT), optionally divided by the DAC sinc (analysis only)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / fs_a)
    g = np.exp(2j * np.pi * f * shift / fs_a)
    if inverse_sinc:
        s = np.sinc(f / FS)
        g = g / np.where(np.abs(s) > 0.05, s, 1.0)
    return np.fft.irfft(spec * g, x.size)


def vsa_floor_study(d):
    """
    Floor of the analog planes (audit A-02): ideal IF after the DAC ZOH, measured by the VSA, vs M;
    split into DAC sinc droop and VSA half-sample timing; and the baseline chain shifted by fractions
    of a sample. Report-side analysis only: neither the VSA nor the DAC model is changed.
    """
    if "vsa_floor" in d:
        return d["vsa_floor"]
    e = d["engine"]
    src = e.source("ideal", dict(C.N_SWEEP))
    x = np.asarray(src["if_samples"], float)
    fs_full = src.get("full_scale") or np.max(np.abs(x))
    ref = src["normalized_symbols"]
    rows = []
    for m in (1, 2, 3, 4, 8, 15, 16, 32):
        held = _dac.apply_zero_order_hold(x, m)
        rows.append((m, _eng.measure_signal(held, m * FS, fs_full, ref)["evm"], (m - 1) / 2 % 1))
    held = _dac.apply_zero_order_hold(x, M)
    half = 0.5 if (M - 1) / 2 % 1 else 0.0
    split = {}
    for name, sh, inv in (("as measured", 0.0, False), ("timing aligned", half, False),
                          ("sinc removed", 0.0, True), ("both removed", half, True)):
        split[name] = _eng.measure_signal(_shifted(held, M * FS, sh, inv), M * FS, fs_full, ref)["evm"]
    dac, analog = e.hardware("fpga", dict(C.N_SWEEP))
    fref = e.source("fpga", dict(C.N_SWEEP))["normalized_symbols"]
    out = analog["output"]
    shifts = np.linspace(-0.5, 0.5, 9)
    frac = [_eng.measure_signal(_shifted(out, FS_A, sh), FS_A, analog["full_scale"], fref)["evm"] for sh in shifts]
    base = _eng.measure_signal(out, FS_A, analog["full_scale"], fref)["evm"]
    k = int(np.argmin(frac))
    both = _eng.measure_signal(_shifted(out, FS_A, shifts[k], True), FS_A, analog["full_scale"], fref)["evm"]
    d["vsa_floor"] = {"rows": rows, "split": split, "shifts": shifts, "frac": frac, "base": base,
                      "chain_both": both,
                      "sinc_part": split["timing aligned"],
                      "timing_part": float(np.sqrt(max(split["as measured"] ** 2 - split["timing aligned"] ** 2, 0)))}
    return d["vsa_floor"]


def page_06_instruments(d, page):
    v = vsa_floor_study(d)
    best = int(np.argmin(v["frac"]))
    p = params
    sp = v["split"]
    vals = {"Ideal IF + ZOH (M = %d)" % M: f"{sp['as measured']:.4f} %",
            "  of it DAC sinc droop": f"{v['sinc_part']:.4f} % (physical, linear)",
            "  of it VSA timing": f"{v['timing_part']:.4f} % (half sample, artifact)",
            "  both removed": f"{sp['both removed']:.4f} % (= IDEAL_IF)"}
    vals.update({f"M = {m}": f"{evm:.4f} % (ZOH delay frac. {fr:.1f})" for m, evm, fr in v["rows"]})
    vals["Chain, integer timing"] = f"{v['base']:.4f} % (MER {C.mer_of(v['base']):.1f} dB)"
    vals["Chain, best shift"] = f"{v['frac'][best]:.4f} % at {v['shifts'][best]:+.3f} sample"
    vals["Chain, shift + inv. sinc"] = f"{v['chain_both']:.4f} % (MER {C.mer_of(v['chain_both']):.1f} dB)"
    fig, ax = page({"Spectrum analyzer": f"Welch / Hann, RBW {p.SPECTRUM_RBW_HZ / 1e3:g} kHz, PSD per Hz",
                    "VSA": f"RRC a {p.VSA_RRC_ROLLOFF}, span {p.VSA_RRC_SPAN}, data-aided, integer delay, no equalizer",
                    "Oscilloscope": f"{T.fmt(p.SCOPE_BANDWIDTH_HZ and p.SCOPE_BANDWIDTH_HZ / 1e6, 'MHz')}, "
                                    f"{p.SCOPE_SAMPLE_RATE / 1e6:g} MSa/s, {p.SCOPE_ADC_BITS} bit",
                    "Lab setup": "BNC -> 1 m RG-58 -> 50 ohm analyzer input (CABLE_OUTPUT)"},
                   vals,
                   "Where the EVM floor of the analog planes comes from (audit A-02). Left: ideal IF after the DAC ZOH, "
                   "measured by the VSA, for several analog oversampling factors M; odd M gives a whole-sample ZOH delay, "
                   "even M leaves half a sample that the integer-timing VSA cannot correct. Middle: the floor at the "
                   "baseline M split by removing the half-sample delay and/or the DAC sinc droop in the analysis: the "
                   "droop is a real linear distortion of the DAC (an inverse-sinc pre-filter or a VSA equalizer removes "
                   "it), the timing part is an artifact of the virtual VSA. Right: the full baseline chain shifted by "
                   "fractions of a sample before the same VSA. Model code is unchanged; fixes need approval.", (1, 3))
    ms = [r[0] for r in v["rows"]]
    ax[0].bar(range(len(ms)), [r[1] for r in v["rows"]],
              color=[T.GREEN if r[2] == 0 else T.VERMILION for r in v["rows"]])
    ax[0].set_xticks(range(len(ms)), [str(m) for m in ms])
    ax[0].set(xlabel="Analog oversampling M", ylabel="EVM (%)", title="Ideal IF + ZOH vs M")
    names = list(sp)
    ax[1].bar(range(len(names)), [sp[n] for n in names], color=[T.VERMILION, T.ORANGE, T.SKY, T.GREEN])
    for k, n in enumerate(names):
        ax[1].text(k, sp[n], f"{sp[n]:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax[1].set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=6.5)
    ax[1].set(ylabel="EVM (%)", title=f"Floor split at M = {M}")
    ax[2].plot(v["shifts"], v["frac"], "o-", color=T.BLUE, label="baseline chain, shifted")
    ax[2].axhline(v["base"], color=FAIL_C, linestyle=":", label="integer timing (reported)")
    ax[2].axhline(v["chain_both"], color=T.GREEN, linestyle="--", label="best shift + inverse sinc")
    ax[2].set(xlabel="Shift (analog samples)", ylabel="EVM (%)", title="Baseline chain")
    T.legend(ax[2])
    return fig


def lab_files():
    """Lab data files under LAB_DATA_DIR: {'psd': [...], 'symbols': [...], 'summary': [...]}."""
    root = REPO_ROOT / cfg.LAB_DATA_DIR
    if not root.is_dir():
        return {"psd": [], "symbols": [], "summary": [], "root": root}
    return {"psd": sorted(root.rglob("psd_*.csv")), "symbols": sorted(root.rglob("symbols_*.csv")),
            "summary": sorted(root.rglob("summary*.json")), "root": root}


def page_06_lab(d, page):
    files = lab_files()
    e = d["engine"]
    m = e.point("fpga", at="load", measure={"keep_psd": True, "keep_symbols": True})
    found = bool(files["psd"] or files["symbols"])
    status = "LAB DATA FOUND (overlay)" if found else "NOT MEASURED"
    vals = {"Status": status, "Folder": str(cfg.LAB_DATA_DIR), "Model channel power": f"{m['power_dbm']:.2f} dBm",
            "Model EVM": T.evm_text(m["evm"]), "Model ACLR": f"{m['aclr']:.1f} dB",
            "Model floor": f"{m['floor_dbfs_hz'] + _dbm_offset(m):.1f} dBm/Hz"}
    if not found:
        vals.update({"Lab channel power": "NOT MEASURED", "Lab EVM": "NOT MEASURED", "Lab ACLR": "NOT MEASURED",
                     "Difference": "NOT MEASURED"})
    fig, ax = page({"Expected files": "psd_<date>.csv (f_Hz, dBm_per_Hz); symbols_<date>.csv (I, Q)",
                    "Plane": "CABLE_OUTPUT = analyzer input, 50 ohm", "Status": status},
                   vals,
                   "Model versus measurement. The model prediction at the analyzer input in absolute units, with the lab "
                   "PSD and constellation overlaid when files exist in the lab folder. Without files every lab value is "
                   "NOT MEASURED; no model number is presented as a measurement.", (1, 2))
    ax[0].plot(m["f"] / 1e6, m["psd"] + _dbm_offset(m), color=T.BLUE, linewidth=0.6, label="model")
    for path in files["psd"][:3]:
        try:
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            ax[0].plot(data[:, 0] / 1e6, data[:, 1], linewidth=0.6, label=f"lab {path.stem}")
        except (OSError, ValueError, IndexError) as error:
            vals[f"{path.name}"] = f"unreadable: {error}"
    if not files["psd"]:
        ax[0].text(0.5, 0.5, "lab PSD: NOT MEASURED", transform=ax[0].transAxes, ha="center", color=T.GREY)
    T.psd_axes(ax[0], "PSD at the analyzer input", -175, -60, (0, FS_A / 4e6), unit="dBm/Hz")
    T.legend(ax[0])
    s = np.asarray(m["symbols"])
    ax[1].plot(s.real, s.imag, ".", markersize=0.8, color=T.BLUE, label="model")
    for path in files["symbols"][:1]:
        try:
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            ax[1].plot(data[:, 0], data[:, 1], ".", markersize=0.8, color=T.ORANGE, label=f"lab {path.stem}")
        except (OSError, ValueError, IndexError):
            pass
    if not files["symbols"]:
        ax[1].text(0.5, 0.04, "lab symbols: NOT MEASURED", transform=ax[1].transAxes, ha="center", color=T.GREY)
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].set(xlabel="I", ylabel="Q", title="Constellation")
    T.legend(ax[1])
    return fig


# ================================================================== SECTION 07 conclusions

def parameter_rows(d, groups):
    out = []
    for st in d["eng"]["studies"]:
        if st.group in groups and st.results:
            out.append(C.study_limits(st, d["eng"]["kinds"]))
    return out


def _param_page(d, page, groups, what):
    rows = parameter_rows(d, groups)
    table = text_table([[r["parameter"], r["baseline"], r["tested"], r["acceptable"], r["recommended"],
                         r["limiting"], r["margin"], r["status"]] for r in rows],
                       [20, 11, 17, 30, 22, 34, 18, 11],
                       ["Parameter", "Baseline", "Tested range", "Acceptable (pass)", "Recommended (margin)",
                        "Limiting requirement", "Margin @ base", "Status"])
    fig, _ = page({"Pass": "MER >= 28.2 dB, ACLR >= 38.2 dB, spurs <= -43 dBc + study checks (mandatory)",
                   "Recommended": f"passes with >= {cfg.ENGINEERING_MARGIN_DB:g} dB margin and the DSP-002 budget",
                   "Scope": what},
                  None,
                  "Parameter conclusions from the tested points only. 'Acceptable' lists every interval of passing "
                  "points (several intervals = non-monotonic); 'LIMIT NOT REACHED WITHIN TESTED RANGE' means no tested "
                  "point failed, so the real limit is outside the range. Margin = baseline MER / ACLR minus the limit. "
                  "Status: SELECTED (fixed by standard / datasheet / schematic), PROPOSED, PRELIMINARY (ASSUMPTION "
                  "value), OPEN.", None)
    fig.text(0.03, 0.84, table, family="monospace", fontsize=5.4, va="top", linespacing=1.4)
    return fig


def page_07_params_digital(d, page):
    return _param_page(d, page, ("digital", "clock", "rate"), "digital, clock, rates")


def page_07_params_hardware(d, page):
    return _param_page(d, page, ("dac", "analog"), "DAC, board, cable")


def audit_findings(d):
    """Audit findings of the v0.5 review with this run's numbers (id, title, finding, action, status)."""
    bud = d["eng"]["budget"]
    vfl = vsa_floor_study(d)
    arch = C.resource_architectures()
    par = next(a for a in arch if a["name"].startswith("Polyphase, fully"))
    shr = next(a for a in arch if a["name"].startswith("Polyphase, time"))
    ml = next(a for a in arch if "multiplier" in a["name"])
    return [
        ("A-01", "Outdated RRC-floor caption",
         "Captions in 12 / 15 quoted a fixed '1.58 %' from v0.3; the floor depends on the run.",
         "Captions now print the value of the run.", "FIXED (text only)"),
        ("A-02", "EVM floor of the analog planes / single-impairment analysis",
         f"Ideal chain gives {bud['floor']:.3f} % (MER {bud['floor_mer']:.1f} dB) on every analog plane: DAC sinc "
         f"droop {vfl['sinc_part']:.3f} % (real) + VSA half-sample timing {vfl['timing_part']:.3f} % (ZOH delay "
         f"(M-1)/2 = {(M - 1) / 2:g}, integer-timing VSA). v0.5 single contributions of ~0.2 % were this floor.",
         "Budget: exact symbol differences where the delay matches, estimates flagged. Proposed (need approval): "
         "fractional timing in 05-02; optional inverse-sinc pre-filter in the FPGA.", "OPEN (model unchanged)"),
        ("A-03", "Cut-off sweep had no effect",
         "With RECON_LC_VARIANT set, 04 pipeline uses filter_lc and ignores filter_type / cutoff.",
         "Replaced by LC frequency-scale re-design study (04-03); legacy page only in FULL.", "FIXED (report)"),
        ("A-04", "DSP48 306 vs 155",
         f"Two architectures: fully parallel polyphase {par['dsp']} vs time-shared at f_clk/Fs "
         f"{shr['dsp']}; one rule now (02-04). Multiplier-less FIR: {ml['dsp']}.",
         "02-04 table with all architectures; ESTIMATED until synthesis.", "EXPLAINED"),
        ("A-05", "ACLR target 38.2 vs 45 dB",
         f"Labels said '45 dB target', value is ACLR_TARGET_DB = {params.ACLR_TARGET_DB:g} dB (MER + 10, DSP-008).",
         "Label text now follows the parameter.", "FIXED (text only)"),
        ("A-06", "PSD units", "dBFS/Hz, dBc/Hz and dBm/Hz were mixed without conversion.",
         "05-01 absolute dBm/Hz at the load, conversion and RBW stated.", "FIXED"),
        ("A-07", "Throughput", "Symbol rate, gross bit rate and maximum rate were mixed.",
         "Gross = 4 x Rs stated; max rate per evidence level (06-02).", "FIXED"),
        ("A-08", "'MEASURED VALUES' label", "Model results were labelled as measured.",
         "Value box renamed SIMULATION RESULTS; lab values only from files (06-04).", "FIXED"),
        ("A-09", "AD9744 full-scale current",
         f"R_SET {params.DAC_RSET_OHM:g} ohm with V_REF typ. gives {params.DAC_FULL_SCALE_CURRENT_A * 1e3:.2f} mA, "
         f"above the 20 mA maximum of Table 1.",
         "Board decision (R_SET 1.92 k or larger), not changed here.", "OPEN"),
        ("A-10", "HD level vs datasheet THD",
         f"Model HD2 = HD3 = {params.DAC_HD3_DBC:g} dBc (= -SFDR 2 MHz window); AD9744 THD at 2 MHz is "
         f"{C.DATASHEET_THD_DBC:g} dBc.", "Kept (datasheet-derived); the SFDR study covers -40 ... -100 dBc.",
         "ASSUMPTION"),
        ("A-11", "Single-tone SNR vs datasheet",
         f"Clock jitter {params.CLOCK_JITTER_RMS * 1e12:g} ps RMS (DSC1033 cycle-to-cycle, used as white per-sample "
         f"jitter) limits a {FC / 1e6:g} MHz tone to SNR {-20 * np.log10(2 * np.pi * FC * params.CLOCK_JITTER_RMS):.1f} dB; "
         f"AD9744 Table 2 gives {C.DATASHEET_SNR_DB:g} dB with a clean clock.",
         "Shown on 03-05 / 03-02; the jitter value decides the DAC SNR, not the converter.", "ASSUMPTION (clock)"),
    ]


def decisions(d):
    """Decisions and open issues (status, item, basis)."""
    lc = s15.lc_variant_study(d)
    best, clean = s15.lc_recommendation(lc)
    return [
        ("SELECTED", "16-QAM, a 0.15, Fig. 7 mapping, Rs 1 MBd, Fs 50 MSa/s, IF 5 MHz", "EN 300 429, register SYS/DSP"),
        ("SELECTED", f"DAC {params.DAC_PROFILE} 14 bit, R2 = R3 {params.DAC_IV_TRANSIMPEDANCE_OHM:g} ohm, SWB1010 1:1",
         "user decision 2026-11-28, schematic"),
        ("SELECTED", f"RRC span {params.RRC_SPAN}, coef {params.FPGA_COEF_BITS} bit, FIR out {params.FPGA_FIR_OUT_BITS} "
         f"bit, DDS {params.FPGA_NCO_PHASE_BITS}/{params.FPGA_NCO_LUT_ADDR_BITS}/{params.FPGA_NCO_AMP_BITS}",
         "studies 01 / 02 pass with margin"),
        ("PROPOSED", f"Reconstruction filter: {best} (highest MER among {'passing' if clean else 'all'} variants)",
         "04-02; three variants on the board via 0 ohm, final choice by the user"),
        ("PROPOSED", "Time-shared polyphase FIR (or multiplier-less)", "02-04 ESTIMATED; confirm by synthesis"),
        ("PRELIMINARY", "Phase-noise L(f) mask, cable loss fit, load tolerance", "ASSUMPTION values in params.py"),
        ("OPEN", "AD9744 I_FS 20.1 mA > 20 mA max (A-09)", "board R_SET choice"),
        ("OPEN", "VSA fractional timing; inverse-sinc pre-filter (A-02)", "needs approval (05-02 math / new FPGA block)"),
        ("UNVERIFIED", "FPGA timing closure, Pmod signal integrity, data window", "no Vivado run, no lab"),
        ("NOT MEASURED", "All lab values (MEAS-001 ... 008)", "06-04"),
    ]


def page_07_decisions(d, page):
    dec = decisions(d)
    aud = audit_findings(d)
    fig, _ = page({"Statuses": "SELECTED, PROPOSED, PRELIMINARY, OPEN, UNVERIFIED, NOT MEASURED",
                   "Audit": "findings of the v0.5 report review, numbers from this run"},
                  None,
                  "Decisions and open issues of the design, then the audit findings with what was changed in this "
                  "report version. No model function changed its mathematics; findings that need a model change are "
                  "OPEN and wait for approval.", None)
    fig.text(0.035, 0.84, "DECISIONS AND OPEN ISSUES\n" + text_table([list(r) for r in dec], [13, 80, 60],
                                                                     ["Status", "Item", "Basis"]),
             family="monospace", fontsize=6.0, va="top", linespacing=1.4)
    fig.text(0.035, 0.53, "AUDIT FINDINGS\n" + text_table([list(r) for r in aud], [5, 24, 62, 52, 18],
                                                          ["ID", "Topic", "Finding", "Action", "Status"]),
             family="monospace", fontsize=5.5, va="top", linespacing=1.35)
    return fig
