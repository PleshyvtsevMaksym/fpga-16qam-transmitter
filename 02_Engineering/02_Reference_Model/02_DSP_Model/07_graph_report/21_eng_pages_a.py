"""
Engineering report v0.6 — pages of sections 00 (summary), 01 (digital signal), 02 (FPGA), 03 (DAC).

Every page function has the signature page_x(d, page) -> Figure, like the section modules 10 ... 15.
Numbers and captions come from the current run (20_eng_core); nothing is typed in by hand.
"""

import textwrap
from importlib import import_module

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

import main
import params

C = import_module("07_graph_report.20_eng_core")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
_page = import_module("07_graph_report.02_report_page")
_eng = import_module("07_graph_report.05_sweep_engine")
_inst = import_module("05_measurement_instruments")
_ideal = import_module("01_ideal_reference")
_fpga = import_module("02_bit_true_fpga")
s11 = C.s11
s12 = C.s12
s15 = C.s15

FS, FC, RS, SPS, BW, FN = C.FS, C.FC, C.RS, C.SPS, C.BW, C.FN
FS_A = C.FS_A
MER_T, ACLR_T, BUDGET_T = C.LIMITS["mer_db"], C.LIMITS["aclr_db"], C.LIMITS["budget_mer_db"]
PASS_C, FAIL_C = T.GREEN, T.VERMILION
PLANE_COLORS = {"IDEAL_IF": T.IDEAL, "FPGA_OUTPUT": T.GREEN, "DAC_OUTPUT": T.ORANGE, "DAC_PINS": T.PURPLE,
                "FILTER_OUTPUT": T.SKY, "AMPLIFIER_OUTPUT": T.GREY, "CABLE_INPUT": T.GREY, "CABLE_OUTPUT": T.BLUE}


# ================================================================== shared drawing helpers

def text_table(rows, widths, header=None):
    """Monospace table with wrapped cells: rows of strings, widths in characters per column."""
    out = []
    for row in ([header] if header else []) + rows:
        cells = [textwrap.wrap(str(c), w) or [""] for c, w in zip(row, widths)]
        for k in range(max(len(c) for c in cells)):
            out.append("  ".join(f"{(c[k] if k < len(c) else ''):<{w}}" for c, w in zip(cells, widths)))
        if row is header:
            out.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    return "\n".join(out)


def study_panel(ax, st, title=None, aclr=True, mer_ylim=None, label_size=6.5):
    """
    One study on one axes: MER (left, blue) and ACLR (right, green dashed), points coloured by the
    mandatory pass flag (green pass, red fail, grey x invalid), baseline dashed, limits dotted.
    """
    if st is None or not st.results:
        ax.text(0.5, 0.5, "NOT EVALUATED", ha="center", va="center", transform=ax.transAxes, color=T.GREY)
        ax.set_title(title or "-")
        return
    sc = st.scale
    x = np.array([r["x"] for r in st.results]) * sc
    mer = C.series(st, "mer_db")
    order = np.argsort(x)
    x, mer = x[order], mer[order]
    res = [st.results[i] for i in order]
    ax.plot(x, mer, "-", color=T.BLUE, linewidth=1.1, label="MER")
    for xi, yi, r in zip(x, mer, res):
        if not np.isfinite(yi):
            continue
        ax.plot(xi, yi, "o", markersize=4, color=PASS_C if r["ok"] else FAIL_C, zorder=3)
    bad = ~np.isfinite(mer)
    if np.any(bad) and np.any(~bad):
        ax.plot(x[bad], np.full(bad.sum(), np.nanmin(mer)), "x", color=T.GREY, markersize=6, label="invalid")
    ax.axhline(MER_T, color=FAIL_C, linestyle=":", linewidth=1.0)
    ax.axhline(BUDGET_T, color=T.ORANGE, linestyle=":", linewidth=0.9)
    ax.axvline(st.baseline * sc, color=T.GREY, linestyle="--", linewidth=0.9)
    if st.logx and np.all(x > 0):
        ax.set_xscale("log")
    elif st.logx and np.all(x < 0):
        ax.set_xscale("symlog")
    lo = np.nanmin(np.append(mer, MER_T)) - 3
    hi = np.nanmax(mer) + 3
    ax.set_ylim(mer_ylim or (lo, hi))
    ax.set_ylabel("MER (dB)", color=T.BLUE, fontsize=label_size)
    ax.set_xlabel(f"{st.label} ({st.unit})" if st.unit else st.label, fontsize=label_size)
    ax.set_title(title or st.label, fontsize=7.5)
    ax.tick_params(labelsize=label_size)
    if aclr:
        a = C.series(st, "aclr")[order]
        if np.any(np.isfinite(a)):
            tw = ax.twinx()
            tw.plot(x, a, "s--", color=T.GREEN, markersize=2.5, linewidth=0.9)
            tw.axhline(ACLR_T, color=T.GREEN, linestyle=":", linewidth=0.8)
            tw.set_ylabel("ACLR (dB)", color=T.GREEN, fontsize=label_size)
            tw.tick_params(labelsize=label_size)
            tw.grid(False)
            lo_a, hi_a = np.nanmin(np.append(a, ACLR_T)) - 3, np.nanmax(a) + 3
            tw.set_ylim(lo_a, hi_a)


def legend_note(ax):
    """Small legend of the study-panel symbols."""
    handles = [Line2D([], [], color=T.BLUE, marker="o", markerfacecolor=PASS_C, label="MER, point passes"),
               Line2D([], [], color=T.BLUE, marker="o", markerfacecolor=FAIL_C, linestyle="", label="point fails"),
               Line2D([], [], color=T.GREEN, marker="s", linestyle="--", label="ACLR (right)"),
               Line2D([], [], color=FAIL_C, linestyle=":", label=f"MER {MER_T:g} dB (SYS-012)"),
               Line2D([], [], color=T.ORANGE, linestyle=":", label=f"budget {BUDGET_T:g} dB (DSP-002)"),
               Line2D([], [], color=T.GREEN, linestyle=":", label=f"ACLR {ACLR_T:g} dB (DSP-008)"),
               Line2D([], [], color=T.GREY, linestyle="--", label="baseline")]
    ax.legend(handles=handles, fontsize=6, loc="best")


def limits_values(d, keys):
    """MEASURED-VALUES lines (acceptable range, limiting requirement) of several studies."""
    out = {}
    for key in keys:
        st = C.study(d, key)
        if st is None or not st.results:
            out[key] = "NOT EVALUATED"
            continue
        lim = C.study_limits(st, d["eng"]["kinds"])
        out[st.label] = f"OK {lim['acceptable']}"
    return out


def interp(d, keys):
    """Interpretation sentences of several studies."""
    return " ".join(C.interpretation(C.study(d, k)) for k in keys if C.study(d, k) is not None)


# ================================================================== SECTION 00

def page_00_architecture(d, page):
    p = params
    fig, _ = page({"Report": f"{cfg.REPORT_VERSION} {cfg.REPORT_MODE}", "Record": f"{p.NUM_SYMBOLS} symbols (baseline); "
                   f"sweeps {cfg.SWEEP_NUM_SYMBOLS}", "Seeds": f"noise {p.NOISE_SEED}, MC {cfg.MC_SEED}",
                   "Final plane": "CABLE_OUTPUT = analyzer input, 50 ohm"},
                  None,
                  "Signal chain of the transmitter with its reference planes (top) and the actual configuration of this "
                  "run (below). Digital reference and bit-true FPGA are sample-exact models at Fs; the DAC, the analog "
                  "board, the cable and the instruments run on the analog grid M * Fs. Blocks in grey are switched off "
                  "in params.py (no op-amp on the passive board, DSP-014).", None)
    ax = fig.add_axes([0.04, 0.60, 0.92, 0.23])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    blocks = [
        (("PRBS15 + frame" if hasattr(_ideal, "frame_en300429") else "PRBS15 +") + "\n16-QAM map",
         "01 digital\nreference", T.IDEAL, True),
        ("RRC FIR\n(I, Q)", "01 / 02", T.IDEAL, True),
        ("DDS mixer\nIF 5 MHz", "02 bit-true\nFPGA", T.GREEN, True),
        (f"{p.DAC_PROFILE}\n{p.DAC_BITS} bit DAC", "03 physical\nDAC", T.ORANGE, True),
        ("I/V 2x\n24.9 ohm", "03-08 pins", T.PURPLE, True),
        ("SWB1010\n1:1", "04-06", T.SKY, p.TRANSFORMER_TURNS_RATIO is not None),
        (f"LC ladder\n{p.RECON_LC_VARIANT or 'prototype'}", "04-01", T.SKY, True),
        ("op-amp\nstage", "04-02/04", T.GREY, p.OUTPUT_BUFFER_ENABLED),
        (f"RG-58\n{p.CABLE_LENGTH_M or 0:g} m", "04-05", T.BLUE, p.CABLE_LENGTH_M is not None),
        ("50 ohm\nSA / VSA", "05 virtual\ninstruments", T.BLUE, True),
    ]
    w, gap = 8.2, 1.6
    for k, (name, sub, color, active) in enumerate(blocks):
        x0 = 1 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x0, 12), w, 10, boxstyle="round,pad=0.3", linewidth=1.2,
                                    edgecolor=color if active else T.GREY, facecolor="white" if active else "0.92",
                                    linestyle="-" if active else "--"))
        ax.text(x0 + w / 2, 17, name + ("" if active else "\n(off)"), ha="center", va="center", fontsize=6.6,
                color="black" if active else T.GREY)
        ax.text(x0 + w / 2, 8.5, sub, ha="center", va="top", fontsize=5.8, color="0.35")
        if k < len(blocks) - 1:
            ax.annotate("", xy=(x0 + w + gap - 0.2, 17), xytext=(x0 + w + 0.3, 17),
                        arrowprops=dict(arrowstyle="->", color="0.3", linewidth=0.9))
    planes = [(2, "IDEAL_IF"), (3, "FPGA_OUTPUT"), (4, "DAC_OUTPUT"), (5, "DAC_PINS"), (7, "FILTER_OUTPUT"),
              (8, "CABLE_INPUT"), (9, "CABLE_OUTPUT")]
    for k, name in planes:
        x = 1 + k * (w + gap) - gap / 2
        ax.plot([x, x], [10.5, 26], color=PLANE_COLORS.get(name, T.GREY), linewidth=1.0, linestyle=":")
        ax.text(x, 27, name, rotation=0, ha="center", va="bottom", fontsize=5.4, color=PLANE_COLORS.get(name, T.GREY))
    fpga = d["fpga"]["fixed_point"]
    an = d["analog"]
    col1 = "\n".join([
        "DIGITAL REFERENCE (01)",
        f"Symbol rate       {p.SYMBOL_RATE / 1e6:g} MBd",
        f"Gross bit rate    {4 * p.SYMBOL_RATE / 1e6:g} Mbit/s (4 bit/symbol)",
        f"DAC sample rate   {p.SAMPLE_RATE / 1e6:g} MSa/s",
        f"Samples/symbol    {p.SAMPLES_PER_SYMBOL}",
        f"IF                {p.IF_FREQUENCY / 1e6:g} MHz",
        f"RRC roll-off      {p.RRC_ROLLOFF} (EN 300 429)",
        f"RRC span / taps   {p.RRC_SPAN} sym / {p.RRC_SPAN * p.SAMPLES_PER_SYMBOL + 1}",
        f"Mapping           EN 300 429 Fig. 7, diff. MSBs",
    ])
    col2 = "\n".join([
        "BIT-TRUE FPGA (02)",
        f"Part              {p.FPGA_PART}",
        f"FPGA clock        {p.FPGA_CLOCK_HZ / 1e6:g} MHz (DAC clock / 2)",
        f"Symbols / coef.   {fpga['symbol_bits']} / {p.FPGA_COEF_BITS} bit",
        f"Accumulator       {fpga['accumulator_bits']} bit (full precision)",
        f"FIR output        {p.FPGA_FIR_OUT_BITS} bit, {p.FPGA_ROUNDING}",
        f"DDS P / A / B     {p.FPGA_NCO_PHASE_BITS} / {p.FPGA_NCO_LUT_ADDR_BITS} / {p.FPGA_NCO_AMP_BITS} bit",
        f"Mixer / gain      {fpga['mixed_bits']} / {p.FPGA_GAIN_BITS} bit",
        f"DAC interface     {p.FPGA_DAC_INTERFACE_PINS} lines, {p.DAC_INPUT_FORMAT}",
    ])
    col3 = "\n".join([
        "PHYSICAL DAC (03) / BOARD (04)",
        f"DAC               {p.DAC_PROFILE}, {p.DAC_BITS} bit, back-off {p.DAC_BACKOFF_DB:g} dB",
        f"I_FS / R2 = R3    {p.DAC_FULL_SCALE_CURRENT_A * 1e3:.2f} mA / {p.DAC_IV_TRANSIMPEDANCE_OHM:g} ohm",
        f"Clock jitter      {T.fmt(p.CLOCK_JITTER_RMS and p.CLOCK_JITTER_RMS * 1e12, 'ps')} white + L(f) mask",
        f"HD2 / HD3         {p.DAC_HD2_DBC:g} / {p.DAC_HD3_DBC:g} dBc",
        f"NSD / settling    {p.DAC_NSD_DBFS_HZ:g} dBFS/Hz / {p.DAC_SETTLING_TIME_S * 1e9:g} ns",
        f"Transformer       SWB1010 1:{p.TRANSFORMER_TURNS_RATIO:g}",
        f"Recon. filter     {main.filter_label()}",
        f"Output stage      {'buffer' if p.OUTPUT_BUFFER_ENABLED else 'none (passive, DSP-014)'}",
    ])
    col4 = "\n".join([
        "CABLE, LOAD, INSTRUMENTS (04-05, 05)",
        f"Source impedance  {p.OUTPUT_IMPEDANCE_OHM:.2f} ohm",
        f"Cable             {p.CABLE_LENGTH_M:g} m RG-58, delay {an['cable_delay_s'] * 1e9:.2f} ns",
        f"Load              {p.LOAD_IMPEDANCE_OHM:g} ohm",
        f"Analog grid       M = {p.ANALOG_OVERSAMPLING}, {FS_A / 1e6:g} MSa/s",
        f"Spectrum analyzer RBW {p.SPECTRUM_RBW_HZ / 1e3:g} kHz, Welch / Hann",
        f"VSA               matched RRC a {p.VSA_RRC_ROLLOFF}, data-aided",
        f"Oscilloscope      {T.fmt(p.SCOPE_BANDWIDTH_HZ and p.SCOPE_BANDWIDTH_HZ / 1e6, 'MHz')}, "
        f"{p.SCOPE_SAMPLE_RATE / 1e6:g} MSa/s, {p.SCOPE_ADC_BITS} bit",
        f"Channel / spacing {p.RF_CHANNEL_BW_HZ / 1e6:.3g} / {p.RF_CHANNEL_SPACING_HZ / 1e6:.3g} MHz",
    ])
    for k, col in enumerate((col1, col2, col3, col4)):
        fig.text(0.04 + k * 0.235, 0.56, col, family="monospace", fontsize=6.2, va="top", linespacing=1.45)
    return fig


def _summary_lines(d):
    b = d["base"]
    an = d["analog"]
    q = d["quality"]
    bud = d["eng"]["budget"]
    fp = d["fpga"]["fixed_point"]
    meas = d["meas"]
    scope = meas.get("scope")
    sm = None if scope is None else scope["metrics"]
    out = d["tx"]
    ac = out - np.mean(out)
    peak = np.max(np.abs(ac))
    dsp = s11.dsp_estimate(FS, params.FPGA_CLOCK_HZ)
    bram = s11.bram_estimate()[0]
    floor_dbm_hz = None if b["floor_dbfs_hz"] is None else b["floor_dbfs_hz"] + (b["power_dbm"] - b["channel_dbfs"])
    hw_excess = np.sqrt(max(b["evm"] ** 2 - bud["floor"] ** 2, 0))
    vfl = import_module("07_graph_report.22_eng_pages_b").vsa_floor_study(d)
    return [
        ("QUALITY @ CABLE_OUTPUT", ""),
        ("EVM (mean-norm.)", f"{b['evm']:.3f} %  (target <= {params.EVM_TARGET_PCT:.2f} %)"),
        ("EVM_TR (peak-norm.)", f"{b['evm'] / np.sqrt(1.8):.3f} %  (TR 101 290 C.1, <= {params.EVM_TR_TARGET_PCT:.2f} %)"),
        ("MER", f"{b['mer_db']:.2f} dB  (>= {MER_T:g} dB)"),
        ("Ideal-chain floor", f"{bud['floor']:.3f} % = MER {bud['floor_mer']:.1f} dB (DAC sinc + VSA timing, A-02)"),
        ("EVM above floor", f"{hw_excess:.3f} % (power excess, estimate)"),
        ("Chain-only EVM", f"{bud['all']:.4f} % (all blocks vs ideal chain)"),
        ("No sinc, no timing", f"{vfl['chain_both']:.4f} % = MER {C.mer_of(vfl['chain_both']):.1f} dB (06-03)"),
        ("Hardware share MER", f"{q['hw_mer']:.1f} dB (load vs FPGA symbols)"),
        ("SPECTRUM @ CABLE_OUTPUT", ""),
        ("Channel power", f"{b['power_dbm']:.2f} dBm in {BW / 1e6:.3g} MHz ({b['channel_dbfs']:.2f} dBFS)"),
        ("ACLR lower / upper", f"{b['aclr_lower']:.1f} / {b['aclr_upper']:.1f} dB (>= {ACLR_T:g})"),
        ("Occupied bandwidth", f"(1 + a) Rs = {BW / 1e6:.3g} MHz (definition, SYS-009)"),
        ("Noise floor", f"{T.fmt(b['floor_dbfs_hz'], 'dBFS/Hz', 4)} = {T.fmt(floor_dbm_hz, 'dBm/Hz', 4)}"),
        ("HD2 / HD3", f"{T.fmt(b['hd2'], '', 4)} / {T.fmt(b['hd3'], 'dBc', 4)}"),
        ("Worst spur", f"{b['spur_dbc']:.1f} dBc at {b['spur_hz'] / 1e6:.2f} MHz"),
        ("Images Fs-fc / Fs+fc", f"{T.fmt(b['image_dbc'], '', 4)} / {T.fmt(b['image2_dbc'], 'dBc', 4)}"),
        ("WAVEFORM @ 50 ohm", ""),
        ("RMS / peak", f"{np.sqrt(np.mean(ac ** 2)) * 1e3:.2f} mV / {peak * 1e3:.1f} mV"),
        ("Peak-to-peak", f"{np.ptp(out) * 1e3:.1f} mV; crest {20 * np.log10(peak / np.sqrt(np.mean(ac ** 2))):.1f} dB"),
        ("Scope (05-04)", "-" if sm is None else f"Vpp {sm['vpp'] * 1e3:.1f} mV, Vrms {sm['vrms'] * 1e3:.2f} mV"),
        ("Clipping", f"FPGA {fp['clipped_samples']}, analog {an['clipped_samples']} samples"),
        ("Cable delay", f"{an['cable_delay_s'] * 1e9:.2f} ns ({params.CABLE_LENGTH_M:g} m)"),
        ("FPGA (ESTIMATED)", ""),
        ("DSP48E1", f"{dsp} of {params.FPGA_DSP48_SLICES} (time-shared polyphase, f_clk {params.FPGA_CLOCK_HZ / 1e6:g} MHz)"),
        ("BRAM36", f"{bram} of 135 (coefficient ROM + DDS LUT)"),
        ("FPGA vs ideal", f"MER {q['fpga']['mer_db']:.1f} dB at FPGA_OUTPUT"),
    ]


def page_00_summary(d, page):
    lines = _summary_lines(d)
    fig, _ = page({"Plane": "CABLE_OUTPUT unless stated", "Units": "EVM % of mean symbol power; dBFS = 0 dBFS sine; "
                   "dBm into the 50 ohm load", "Label": "SIMULATION RESULTS (no lab data)"},
                  None,
                  "Numerical summary of this run. All values are model predictions at the stated reference plane; the "
                  "ideal-chain floor (finding A-02) is the DAC sinc droop (physical, no equalizer) plus a half-sample "
                  "timing residue of the virtual VSA (integer-sample timing, an analyzer artifact). FPGA resources are ESTIMATED from operation counts.", None)
    half = (len(lines) + 1) // 2
    for k, chunk in enumerate((lines[:half], lines[half:])):
        txt = "\n".join((f"{n}" if v == "" else f"  {n:<22}{v}") for n, v in chunk)
        fig.text(0.04 + k * 0.47, 0.83, txt, family="monospace", fontsize=7.6, va="top", linespacing=1.55)
    return fig


def page_00_requirements(d, page):
    rows = d["eng"]["requirements"]
    n_pass = sum(r["status"] == "PASS" for r in rows)
    n_fail = sum(r["status"].startswith("FAIL") for r in rows)
    fig, _ = page({"Source": "04_Requirements_Register.xlsx IDs (model-verifiable rows)",
                   "Evidence": "MODEL, DATASHEET, ESTIMATED, ASSUMPTION, UNVERIFIED, SYNTHESIS, MEASURED",
                   "Counts": f"{n_pass} PASS, {n_fail} FAIL, {len(rows) - n_pass - n_fail} not verified"},
                  None,
                  "Requirements and verification overview. PASS/FAIL refers to the evidence named in the last column; "
                  "MODEL is a simulation result, never a measurement. MEASURED is empty until lab data are imported "
                  "(06-04). DAC-003b is a check of the schematic value against the AD9744 current range.", None)
    table = text_table([[r["id"], r["requirement"], r["limit"], r["result"], r["margin"], r["status"], r["evidence"]]
                        for r in rows], [11, 36, 25, 42, 13, 13, 22],
                       ["ID", "Requirement", "Limit", "Result", "Margin", "Status", "Evidence"])
    fig.text(0.035, 0.85, table, family="monospace", fontsize=5.6, va="top", linespacing=1.38)
    return fig


def page_00_run(d, page):
    info = d["run_info"]
    comp = d.get("revision")
    lines = [f"{k:<24}{v}" for k, v in info.items()]
    fig, _ = page({"Traceability": "git commit + working tree, params / report_config snapshots in the run folder"},
                  None,
                  "Run information, invalid sweep points and comparison with the previous run (same report version and "
                  "plane only; differences are not attributed to a block without a controlled comparison).", None)
    fig.text(0.04, 0.84, "RUN INFORMATION\n" + "\n".join(lines), family="monospace", fontsize=6.6, va="top",
             linespacing=1.45)
    if comp is None:
        rev = "REVISION COMPARISON\n  no previous run in this folder (first run) or disabled"
    else:
        rows = [[r["metric"], r["previous"], r["current"], r["difference"]] for r in comp["rows"]]
        rev = "REVISION COMPARISON  (previous: " + comp["previous_run"] + ")\n"
        if not comp["comparable"]:
            rev += "  NOT DIRECTLY COMPARABLE: " + "; ".join(comp["reasons"]) + "\n"
        rev += text_table(rows, [24, 16, 16, 14], ["Metric", "Previous", "Current", "Difference"])
        if comp["config_changes"]:
            rev += "\n\nConfiguration changes:\n" + "\n".join(f"  {c}" for c in comp["config_changes"][:12])
    fig.text(0.50, 0.84, rev, family="monospace", fontsize=6.3, va="top", linespacing=1.4)
    inv = d["engine"].invalid
    txt = "INVALID SWEEP POINTS (skipped, " + str(len(inv)) + ")\n" + "\n".join(
        f"  {w[:46]}: {why[:40]}" for w, why in inv[:10])
    sk = d.get("skipped", [])
    txt += "\n\nSKIPPED (" + str(len(sk)) + ")\n" + ("\n".join(f"  {x[:90]}" for x in sk[:12]) or "  none")
    fig.text(0.04, 0.36, txt, family="monospace", fontsize=6.0, va="top", linespacing=1.4)
    return fig


# ================================================================== SECTION 01

def source_framing():
    """Data source as the model has it: EN 300 429 framing block (01) and FRAME_* params if present, else plain PRBS."""
    ideal = import_module("01_ideal_reference")
    names = [n for n in dir(params) if n.startswith(("FRAME_", "FRAMING_", "PACKET_", "SYNC_"))]
    has_block = hasattr(ideal, "frame_en300429")
    if not has_block and not names:
        return "none: plain PRBS15 bit stream (no 188-byte packets)"
    vals = ", ".join(f"{n}={getattr(params, n)!r}"[:40] for n in names[:4])
    return ("EN 300 429 Fig. 2b frame_en300429" if has_block else "framing params") + (f" ({vals})" if vals else "")


def page_01_signal(d, page):
    r = d["r"]
    s = r["normalized_symbols"]
    points = np.unique(np.round(s * np.sqrt(10)))
    counts = [np.sum(np.isclose(np.round(s * np.sqrt(10)), p_)) for p_ in points]
    bb = r["pulse_shaped_symbols"]
    x = r["if_samples"]
    papr_if = 10 * np.log10(np.max(x ** 2) / np.mean(x ** 2))
    papr_bb = 10 * np.log10(np.max(np.abs(bb) ** 2) / np.mean(np.abs(bb) ** 2))
    prbs = import_module("01_ideal_reference.01_prbs15_generation")
    init = getattr(prbs, "EN300429_INIT", None)
    f_if, p_if = T.psd(x, FS, 1.0)
    occ = _occupied_bw(f_if * 1e6, p_if, FC)
    framing = source_framing()
    fig, ax = page({"PRBS": "1 + X^14 + X^15, EN 300 429 cl. 7.1", "Init": "-" if init is None else f"0x{init:04X}",
                    "Framing": framing,
                    "Mapping": "Fig. 7 / Table 1, diff. coded MSBs", **C._ctx.relevant("tx", "rrc")},
                   {"Symbols": f"{len(s)} ({len(r['bits'])} bits)",
                    "Es (mean |s|^2)": f"{np.mean(np.abs(s) ** 2):.4f}",
                    "Point use min/max": f"{min(counts)} / {max(counts)} of {len(s)}",
                    "Mean symbol": f"{np.mean(s).real:+.4f} {np.mean(s).imag:+.4f}j",
                    "PAPR baseband": f"{papr_bb:.2f} dB",
                    "PAPR IF (real)": f"{papr_if:.2f} dB",
                    "Bandwidth (1+a)Rs": f"{BW / 1e6:.3g} MHz",
                    "99 % power BW": f"{occ / 1e6:.3f} MHz",
                    "Gross bit rate": f"{4 * RS / 1e6:g} Mbit/s"},
                   "Digital signal generation: EN 300 429 16-QAM alphabet with its 4-bit labels (Ik Qk b1 b0), the shaped "
                   "I and Q waveforms, the real IF signal with its envelope, and the spectra before and after the IF "
                   "modulation. PRBS register states, zero insertion and normalisation details are in FULL mode.", (2, 2))
    a = ax[0]
    for p_ in np.unique(s):
        lv = np.rint(p_ * np.sqrt(10))
        bits = _ideal.qam16_en300429_demapping([int(lv.real)], [int(lv.imag)])
        a.plot(p_.real, p_.imag, "o", color=T.BLUE, markersize=5)
        a.annotate("".join(map(str, bits)), (p_.real, p_.imag), textcoords="offset points", xytext=(0, 6),
                   ha="center", fontsize=6.5)
    for v in (-2, 0, 2):
        a.axhline(v / np.sqrt(10), color=T.GREY, linewidth=0.5, linestyle="--")
        a.axvline(v / np.sqrt(10), color=T.GREY, linewidth=0.5, linestyle="--")
    a.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel="I", ylabel="Q", title="Constellation (Es = 1) with bit labels")
    a.set_aspect("equal")
    n0 = len(r["rrc_coefficients"])
    seg = np.arange(n0, n0 + 8 * SPS)
    t = (seg - n0) / FS * 1e6
    ax[1].plot(t, bb.real[seg], color=T.BLUE, label="I")
    ax[1].plot(t, bb.imag[seg], color=T.ORANGE, label="Q")
    k = np.arange(0, 8 * SPS, SPS)
    ax[1].plot(t[k], bb.real[seg][k], "o", color=T.BLUE, markersize=3)
    ax[1].plot(t[k], bb.imag[seg][k], "o", color=T.ORANGE, markersize=3)
    ax[1].set(xlabel="Time (us)", ylabel="Amplitude", title="Shaped baseband, 8 symbols (dots = symbol instants)")
    T.legend(ax[1], loc="upper right")
    ax[2].plot(t, x[seg], color=T.IDEAL, linewidth=0.6, label="IF")
    ax[2].plot(t, np.abs(bb[seg]), color=T.VERMILION, linewidth=1.0, label="envelope |I + jQ|")
    ax[2].set(xlabel="Time (us)", ylabel="Amplitude", title=f"IF signal at {FC / 1e6:g} MHz")
    T.legend(ax[2], loc="upper right")
    f_bb, p_bb = T.psd(bb.real, FS, 1.0)
    ax[3].plot(f_bb, p_bb - np.max(p_bb), color=T.GREY, linewidth=0.7, label="baseband I")
    ax[3].plot(f_if, p_if - np.max(p_if), color=T.BLUE, linewidth=0.7, label="IF")
    T.psd_axes(ax[3], "Spectrum (each re its peak)", -140, 5, (0, 12), unit="dB re peak")
    T.legend(ax[3], loc="upper right")
    return fig


def _occupied_bw(f, p_db, fc):
    """99 % power bandwidth around fc from a one-sided PSD in dB (Hz)."""
    pw = 10 ** (p_db / 10)
    c = np.cumsum(pw)
    c /= c[-1]
    lo = f[np.searchsorted(c, 0.005)]
    hi = f[np.searchsorted(c, 0.995)]
    return float(hi - lo)


def page_01_rrc(d, page):
    h = np.asarray(d["r"]["rrc_coefficients"], float)
    h16 = np.asarray(d["fpga"]["rrc_coefficients_int"], float)
    offsets = np.linspace(0, 3 * FN, 3001)
    resp = s15._rrc_response(h, offsets)
    resp16 = s15._rrc_response(h16, offsets)
    chk, db, gd = s15.annex_a_check(offsets, resp)
    chk16, db16, _ = s15.annex_a_check(offsets, resp16)
    worst, rms = T.residual_isi(h, h, SPS)
    rc = np.convolve(h, h[::-1])
    c = int(np.argmax(rc))
    ideal_floor = d["eng"]["planes"][0]["m"]["evm"]
    fig, ax = page({**C._ctx.relevant("rrc"), "Taps": f"{h.size}", "Coefficients": f"{params.FPGA_COEF_BITS} bit (FPGA)",
                    "Template": "EN 300 429 Annex A (TX response incl. D/A)"},
                   {"Passband ripple": f"{chk['ripple']:.4f} dB pp (to 0.85 fN)",
                    "At fN": f"{chk['at_fn']:+.3f} dB re -3.01 dB",
                    "Rejection float": f"{chk['rejection']:.2f} dB from 1.15 fN",
                    "Rejection 16 bit": f"{chk16['rejection']:.2f} dB (limit 43 dB)",
                    "Group delay": f"{(h.size - 1) / 2 / FS * 1e6:.1f} us (linear phase)",
                    "GD ripple to fN": f"{chk['gd_ripple'] * 1e9:.3f} ns",
                    "Residual ISI worst": f"{worst:.1f} dB (TX*RX)",
                    "Residual ISI RMS": f"{rms:.1f} dB",
                    "ISI-limited EVM": f"{100 * 10 ** (rms / 20):.4f} %",
                    "Ideal EVM floor": f"{ideal_floor:.4f} % (IDEAL_IF, VSA at Fs)"},
                   "RRC transmit filter: impulse response, magnitude against the Annex A template (the template applies "
                   "to the transmit square-root response), the combined transmit x matched receive raised-cosine pulse "
                   "with its residual ISI at the symbol instants, and the passband ripple. The ideal EVM floor is the "
                   "EVM of the ideal IF measured by the VSA.", (2, 2))
    t = (np.arange(h.size) - h.size // 2) / SPS
    ax[0].plot(t, h / h.max(), color=T.BLUE, linewidth=0.8)
    ax[0].set(xlabel="Time (symbols)", ylabel="h / h_max", title=f"Impulse response ({h.size} taps)", xlim=(-10, 10))
    x = offsets / FN
    ax[1].plot(x, db, color=T.GREY, label=f"float ({chk['rejection']:.1f} dB)")
    ax[1].plot(x, db16, color=T.BLUE, label=f"{params.FPGA_COEF_BITS} bit ({chk16['rejection']:.1f} dB)")
    ax[1].plot([1.15, 1.15, 3], [3, -43, -43], "k--", linewidth=0.8, label="Annex A")
    ax[1].set(xlabel="f / fN", ylabel="dB", ylim=(-90, 5), title="Magnitude vs Annex A")
    T.legend(ax[1], loc="lower left")
    tt = (np.arange(rc.size) - c) / SPS
    ax[2].plot(tt, rc / rc[c], color=T.BLUE, linewidth=0.8, label="RRC * matched RRC")
    taps = rc[c % SPS::SPS] / rc[c]
    idx = np.arange(taps.size) - c // SPS
    ax[2].plot(idx, taps, "o", markersize=2.5, color=T.VERMILION, label="symbol instants")
    ax[2].set(xlim=(-8, 8), xlabel="Time (symbols)", ylabel="Normalized", title="Raised-cosine pulse (TX * RX)")
    T.legend(ax[2], loc="upper right")
    pb = offsets <= 1.05 * FN
    ax[3].plot(x[pb], db[pb], color=T.GREY, label="float")
    ax[3].plot(x[pb], db16[pb], "--", color=T.BLUE, label=f"{params.FPGA_COEF_BITS} bit")
    ax[3].errorbar([1.0], [-3.01], yerr=[[0.2], [0.2]], fmt="k_", capsize=3, label="fN window")
    ax[3].set(xlabel="f / fN", ylabel="dB", title="Passband and fN", ylim=(-3.6, 0.3))
    T.legend(ax[3], loc="lower left")
    return fig


def _rrc_grid():
    alphas = [0.10, 0.125, 0.15, 0.20, 0.25, 0.35]
    spans = [16, 32, 64, 96, 128, 152, 192, 256]
    rej = np.array([[C.rrc_rejection(a, s_, params.FPGA_COEF_BITS) for a in alphas] for s_ in spans])
    isi = np.array([[100 * 10 ** (T.residual_isi(C.s10._rrc(a, s_), C.s10._rrc(a, s_), SPS)[1] / 20) for a in alphas]
                    for s_ in spans])
    return alphas, spans, rej, isi


def min_span(alpha=None, coef_bits=None, lo=100, hi=220, step=2):
    """Smallest span (fine grid) whose RRC rejection from (1 + a) fN exceeds 43 dB; None if not found."""
    a = params.RRC_ROLLOFF if alpha is None else alpha
    for s_ in range(lo, hi + 1, step):
        if C.rrc_rejection(a, s_, coef_bits) > 43.0:
            return s_
    return None


def page_01_rrc_grid(d, page):
    if "rrc_grid" not in d:
        d["rrc_grid"] = _rrc_grid()
        d["min_span"] = (min_span(), min_span(coef_bits=params.FPGA_COEF_BITS))
    alphas, spans, rej, isi = d["rrc_grid"]
    ms_f, ms_q = d["min_span"]
    base = (spans.index(params.RRC_SPAN), alphas.index(params.RRC_ROLLOFF)) \
        if params.RRC_SPAN in spans and params.RRC_ROLLOFF in alphas else None
    fig, ax = page({"Roll-off": f"{alphas[0]} ... {alphas[-1]} (EN 300 429 fixes 0.15)",
                    "Span": f"{spans[0]} ... {spans[-1]} symbols", "Coefficients": f"{params.FPGA_COEF_BITS} bit",
                    "Method": "analytic: filter response and TX*RX ISI (no noise, no hardware)"},
                   {"Min span float": f"{ms_f} symbols ({ms_f * SPS + 1} taps)" if ms_f else "not found <= 220",
                    "Min span 16 bit": f"{ms_q} symbols ({ms_q * SPS + 1} taps)" if ms_q else "not found <= 220",
                    "Baseline span": f"{params.RRC_SPAN} ({params.RRC_SPAN * SPS + 1} taps)",
                    "Margin to min": f"{params.RRC_SPAN - ms_q} symbols" if ms_q else "-",
                    "Limiting req.": "SYS-007 / FPGA-003 (> 43 dB from 1.15 fN)",
                    "Passing cells": f"{int(np.sum(rej > 43))} of {rej.size}"},
                   "RRC design space roll-off x span. Left: out-of-band rejection of the 16-bit FPGA filter from "
                   "(1 + a) fN; cells > 43 dB pass EN 300 429 Annex A (green outline). Right: ISI-limited EVM floor of "
                   "TX x matched RX. The Annex A rejection, not the EVM, limits the span: the minimum span on a 2-symbol "
                   "grid is given on the right. Only the a = 0.15 row is allowed by the standard.", (1, 2))
    T.heatmap(ax[0], rej, [str(a) for a in alphas], [str(s_) for s_ in spans], title="Rejection (dB), red box = baseline",
              xlabel="Roll-off a", ylabel="Span (symbols)", unit="dB", baseline=base, fig=fig, fmt_cell="{:.1f}")
    for i in range(len(spans)):
        for j in range(len(alphas)):
            if rej[i, j] > 43:
                ax[0].add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=PASS_C, linewidth=1.2))
    T.heatmap(ax[1], np.log10(isi), [str(a) for a in alphas], [str(s_) for s_ in spans],
              title="log10 ISI-limited EVM (%)", xlabel="Roll-off a", ylabel="Span (symbols)", unit="log10 %",
              baseline=base, fig=fig, fmt_cell="{:.1f}", reverse=True)
    return fig


def page_01_rrc_tradeoff(d, page):
    st, ro = C.study(d, "rrc_span"), C.study(d, "rrc_rolloff")
    spans = np.array([r["x"] for r in st.results]) if st else np.array(C.N_SWEEP and [params.RRC_SPAN])
    fig, ax = page({"Plane": "CABLE_OUTPUT (full chain)", "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols",
                    "DSP48": "time-shared polyphase, f_clk 100 MHz (ESTIMATED)",
                    "Latency": "TX RRC group delay span / (2 Rs)"},
                   {**limits_values(d, ["rrc_span", "rrc_rolloff"]),
                    "Recommended span": C.study_limits(st, d["eng"]["kinds"])["recommended"] if st else "-",
                    "Taps @ base": f"{params.RRC_SPAN * SPS + 1}",
                    "DSP48 @ base": f"{s11.dsp_estimate(FS, params.FPGA_CLOCK_HZ)}",
                    "Latency @ base": f"{params.RRC_SPAN / 2 / RS * 1e6:g} us"},
                   "RRC parameter trade-off through the complete transmitter. Span: MER/ACLR at the cable end, coefficient "
                   "count, DSP48 estimate and latency; points that miss Annex A (FPGA-003) are red even when MER and "
                   "ACLR pass. Roll-off: shown for completeness, the standard fixes 0.15. " + interp(d, ["rrc_span"]),
                   (2, 2))
    study_panel(ax[0], st, "Span: MER / ACLR at the cable end")
    legend_note(ax[0])
    sp = spans if st else np.array([params.RRC_SPAN])
    taps = sp * SPS + 1
    dsp = [s11.dsp_estimate(FS, params.FPGA_CLOCK_HZ, SPS, int(v)) for v in sp]
    rej = [C.rrc_rejection(params.RRC_ROLLOFF, int(v), params.FPGA_COEF_BITS) for v in sp]
    ax[1].plot(sp, rej, "o-", color=T.BLUE, markersize=3)
    ax[1].axhline(43, color=FAIL_C, linestyle=":", label="43 dB Annex A")
    ax[1].axvline(params.RRC_SPAN, color=T.GREY, linestyle="--")
    ax[1].set(xlabel="Span (symbols)", ylabel="Rejection (dB)", title="Annex A rejection, 16-bit RRC")
    T.legend(ax[1], loc="lower right")
    ax[2].plot(sp, dsp, "o-", color=T.ORANGE, markersize=3, label="DSP48 (ESTIMATED)")
    ax[2].axhline(params.FPGA_DSP48_SLICES, color=FAIL_C, linestyle=":", label="240 available")
    ax[2].axvline(params.RRC_SPAN, color=T.GREY, linestyle="--")
    ax[2].set(xlabel="Span (symbols)", ylabel="DSP48E1", title="FPGA cost and latency")
    tw = ax[2].twinx()
    tw.plot(sp, sp / 2 / RS * 1e6, "s--", color=T.PURPLE, markersize=2.5)
    tw.set_ylabel("Latency (us)", color=T.PURPLE)
    tw.grid(False)
    T.legend(ax[2], loc="upper left")
    study_panel(ax[3], ro, "Roll-off (fixed 0.15 by EN 300 429)")
    return fig


def _feasibility_grid():
    """Mathematical feasibility map Rs x IF at the baseline Fs (channel inside 0 ... Fs/2, no image overlap)."""
    rss = np.array([0.25, 0.5, 1, 2, 4, 5, 8, 10]) * 1e6
    ifs = np.array([1, 2, 5, 8, 10, 12.5, 15, 20]) * 1e6
    a = params.RRC_ROLLOFF
    z = np.zeros((len(rss), len(ifs)))
    for i, rs in enumerate(rss):
        for j, fc in enumerate(ifs):
            ok = (fc - (1 + a) * rs / 2 > 0) and (fc + (1 + a) * rs / 2 < FS / 2) and abs(FS / rs - round(FS / rs)) < 1e-9
            droop = 20 * np.log10(np.sinc((fc - (1 + a) * rs / 2) / FS) / np.sinc((fc + (1 + a) * rs / 2) / FS))
            z[i, j] = 0 if not ok else (2 if droop < 0.4 else 1)
    return rss, ifs, z


def page_01_rates(d, page):
    sif, srs, sfs = C.study(d, "if"), C.study(d, "rs"), C.study(d, "fs")
    rss, ifs, z = _feasibility_grid()
    tested = {}
    for st, kind in ((sif, "if"), (srs, "rs")):
        for r in (st.results if st else []):
            key = (RS, r["x"] * 1e6) if kind == "if" else (r["x"] * 1e6, FC)
            tested[key] = r["ok"]
    sinc_fc = 20 * np.log10(np.sinc(FC / FS))
    fig, ax = page({"Fs / IF / Rs": f"{FS / 1e6:g} MSa/s / {FC / 1e6:g} MHz / {RS / 1e6:g} MBd",
                    "Channel": "(1 + a) Rs, scaled with Rs", "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols",
                    "Filter": f"fixed board ladder ({params.RECON_LC_VARIANT})",
                    "Levels": "math feasibility / model-tested / hardware (06-02)"},
                   {**limits_values(d, ["if", "rs", "fs"]),
                    "sinc @ fc": f"{sinc_fc:.3f} dB",
                    "Nyquist margin": f"{(FS / 2 - FC - BW / 2) / 1e6:.2f} MHz above the channel",
                    "Images": f"{(FS - FC) / 1e6:g} / {(FS + FC) / 1e6:g} MHz",
                    "Max tested Rs passing": _max_passing(srs, "MBd"),
                    "Gross bit rate": f"{4 * RS / 1e6:g} Mbit/s (baseline)"},
                   "Operating-point selection. IF, symbol-rate and sample-rate sweeps through the complete chain (MER left, "
                   "ACLR right). Bottom right: mathematical feasibility of Rs x IF at Fs = "
                   f"{FS / 1e6:g} MSa/s (channel inside 0 ... Fs/2, integer sps, sinc droop < 0.4 dB); circles mark points "
                   "the model tested (filled = passes). Hardware limits of Fs are on page 06-02. "
                   + interp(d, ["if", "rs"]), (2, 2))
    study_panel(ax[0], sif, "IF frequency (Fs, Rs fixed)")
    study_panel(ax[1], srs, "Symbol rate (Fs, IF fixed)")
    study_panel(ax[2], sfs, "DAC sample rate (Rs, IF fixed)")
    from matplotlib.colors import ListedColormap
    ax[3].imshow(z, origin="lower", aspect="auto", cmap=ListedColormap(["#e8a39a", "#f2dc8c", "#a8d5a2"]),
                 vmin=0, vmax=2)
    ax[3].set_xticks(range(len(ifs)), [f"{v / 1e6:g}" for v in ifs])
    ax[3].set_yticks(range(len(rss)), [f"{v / 1e6:g}" for v in rss])
    for (rs, fc), ok in tested.items():
        i = np.argmin(np.abs(rss - rs))
        j = np.argmin(np.abs(ifs - fc))
        if np.isclose(rss[i], rs) and np.isclose(ifs[j], fc):
            ax[3].plot(j, i, "o", markersize=7, markerfacecolor=PASS_C if ok else FAIL_C, markeredgecolor="k")
    ax[3].set(xlabel="IF (MHz)", ylabel="Rs (MBd)", title="Math feasibility: red no, yellow droop, green yes")
    ax[3].grid(False)
    return fig


def _max_passing(st, unit):
    if st is None or not st.results:
        return "NOT EVALUATED"
    ok = [r["x"] for r in st.results if r["ok"]]
    if not ok:
        return "none"
    top = max(ok)
    note = " (LIMIT NOT REACHED WITHIN TESTED RANGE)" if np.isclose(top, max(r["x"] for r in st.results)) else ""
    return f"{top:g} {unit} = {4 * top:g} Mbit/s{note}"


# ================================================================== SECTION 02

def _snr_pair(e, constants):
    """SNR (dB) of the bit-true IF against the ideal IF at the sweep record length."""
    c = {**C.N_SWEEP, **constants}
    ref = e.source("ideal", dict(C.N_SWEEP))["if_samples"]
    src = e.source("fpga", c)["if_samples"]
    return _eng.snr_db(ref, src[:ref.size])


def page_02_fixed_point(d, page):
    e = d["engine"]
    fixed, ideal, lsb = s11._fir_ideal_units(d)
    err = fixed - ideal
    fp = d["fpga"]["fixed_point"]
    coef = C.study(d, "coef_bits")
    fir = C.study(d, "fir_bits")
    cb = [int(r["x"]) for r in coef.results] if coef else []
    fb = [int(r["x"]) for r in fir.results] if fir else []
    snr_c = [_snr_pair(e, {"FPGA_COEF_BITS": b}) for b in cb]
    snr_f = [_snr_pair(e, {"FPGA_FIR_OUT_BITS": b}) for b in fb]
    trunc = _snr_pair(e, {"FPGA_ROUNDING": "truncate" if params.FPGA_ROUNDING == "round" else "round"})
    base_snr = _snr_pair(e, {})
    src_t = e.source("fpga", {**C.N_SWEEP, "FPGA_ROUNDING": "truncate"})
    src_r = e.source("fpga", {**C.N_SWEEP, "FPGA_ROUNDING": "round"})
    ref = e.source("ideal", dict(C.N_SWEEP))["if_samples"]
    mean_t = np.mean(src_t["if_samples"][:ref.size] - ref) / np.std(ref)
    mean_r = np.mean(src_r["if_samples"][:ref.size] - ref) / np.std(ref)
    fig, ax = page({**C._ctx.relevant("fpga"), "Plane": "FPGA_OUTPUT (bit-true IF vs ideal IF)",
                    "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols (sweeps)", "Limit": f"DSP-001 MER >= {BUDGET_T:g} dB"},
                   {"Word widths": f"sym {fp['symbol_bits']}, coef {fp['coef_bits']}, acc {fp['accumulator_bits']}, "
                                   f"FIR {fp['fir_out_bits']}, mix {fp['mixed_bits']}, DAC {fp['dac_bits']} bit",
                    "Accumulator": "full precision (no truncation): 3-bit x 16-bit products",
                    "Coef. max error": f"{fp['coef_max_error_lsb']:.3f} LSB",
                    "FIR error RMS": f"{np.std(err) / lsb:.3f} LSB (0.289 = uniform)",
                    "FIR error mean": f"{np.mean(err) / lsb:+.4f} LSB",
                    "Clipped samples": f"{fp['clipped_samples']}",
                    "FPGA SNR (sweep N)": f"{base_snr:.1f} dB {T.in_band(FS / 2)}",
                    "FPGA MER (full N)": f"{d['quality']['fpga']['mer_db']:.1f} dB",
                    "Round vs truncate": f"{base_snr:.1f} / {trunc:.1f} dB SNR",
                    "DC error r / t": f"{mean_r:+.2e} / {mean_t:+.2e} (re RMS)",
                    **limits_values(d, ["coef_bits", "fir_bits"])},
                   "Fixed-point precision of the FPGA datapath. Top left: floating-point vs bit-true FIR output (I) and "
                   "its error in LSB. The coefficient and FIR-output sweeps give the SNR of the bit-true IF against the "
                   "ideal IF (FPGA_OUTPUT, full band) and, on page 05-04, the MER at the cable end. Truncation adds a DC "
                   "bias; rounding keeps the error zero-mean. " + interp(d, ["coef_bits", "fir_bits"]), (2, 2))
    n = np.arange(d["start"], d["start"] + 200)
    ax[0].plot(n / FS * 1e6, ideal[n], color=T.IDEAL, linewidth=1.1, label="floating point")
    ax[0].plot(n / FS * 1e6, fixed[n], "--", color=T.GREEN, linewidth=0.9, label="bit-true")
    tw = ax[0].twinx()
    tw.plot(n / FS * 1e6, err[n] / lsb, color=T.PURPLE, linewidth=0.5, label="error (LSB)")
    tw.set_ylabel("Error (LSB)", color=T.PURPLE)
    tw.grid(False)
    ax[0].set(xlabel="Time (us)", ylabel="FIR output I", title="Float vs bit-true FIR output")
    T.legend(ax[0], loc="upper left")
    for a, bits, snr, base, title in ((ax[1], cb, snr_c, params.FPGA_COEF_BITS, "Coefficient width"),
                                      (ax[2], fb, snr_f, params.FPGA_FIR_OUT_BITS, "FIR output width")):
        a.plot(bits, snr, "o-", color=T.GREEN, markersize=3.5, label="SNR bit-true vs ideal")
        a.plot(bits, 6.02 * np.array(bits) + 1.76 + 10 * np.log10(SPS / 2) - 10, ":", color=T.GREY,
               label="6.02 B + const. (trend)")
        a.axhline(BUDGET_T, color=T.ORANGE, linestyle=":", label=f"DSP-001 {BUDGET_T:g} dB")
        a.axvline(base, color=T.GREY, linestyle="--")
        a.set(xlabel="bit", ylabel="SNR (dB)", title=title)
        T.legend(a, loc="lower right")
    names = ["round (baseline)" if params.FPGA_ROUNDING == "round" else "truncate (baseline)",
             "truncate" if params.FPGA_ROUNDING == "round" else "round"]
    ax[3].bar([0, 1], [base_snr, trunc], color=[T.GREEN, T.ORANGE])
    for k, v in enumerate([base_snr, trunc]):
        ax[3].text(k, v, f"{v:.1f} dB", ha="center", va="bottom", fontsize=7)
    ax[3].set_xticks([0, 1], names)
    ax[3].set(ylabel="SNR (dB)", title="Rounding mode (FIR output)", ylim=(min(base_snr, trunc) - 10, max(base_snr, trunc) + 5))
    return fig


def page_02_dds(d, page):
    n = 1 << 16
    P0, A0, B0 = params.FPGA_NCO_PHASE_BITS, params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS
    Ps, As, Bs = [16, 20, 24, 28, 32, 36], [6, 8, 10, 12, 14, 16], [8, 10, 12, 14, 16, 18]
    ferr = [abs(_fpga.generate_nco(16, FS, FC, p_, min(A0, p_), B0)[2] - FC) for p_ in Ps]
    sfdr = [s11._sfdr_tone(_fpga.generate_nco(n, FS, s11.TONE, P0, a, B0)[0].astype(float))[0] for a in As]
    snr = []
    for b in Bs:
        c, _, fa = _fpga.generate_nco(n, FS, FC, P0, 18, b)
        ref = (2 ** (b - 1) - 1) * np.cos(2 * np.pi * fa / FS * np.arange(n))
        snr.append(10 * np.log10(np.mean(ref ** 2) / np.mean((c - ref) ** 2)))
    sa, sb = C.study(d, "dds_a"), C.study(d, "dds_b")
    fig, ax = page({"DDS P / A / B": f"{P0} / {A0} / {B0} bit", "Fs / fc": f"{FS / 1e6:g} MSa/s / {FC / 1e6:g} MHz",
                    "CW tone": f"{s11.TONE / 1e6:.6f} MHz (non-coherent, shows truncation spurs)",
                    "LUT memory": "2^A x B bit full-wave table (ESTIMATED)"},
                   {"Resolution Fs/2^P": f"{FS / 2 ** P0 * 1e3:.3f} mHz",
                    "Frequency error": f"{d['fpga']['fixed_point']['nco_frequency_error']:.4f} Hz",
                    "CW SFDR @ A": f"{sfdr[As.index(A0)] if A0 in As else np.nan:.1f} dBc (6.02 A - 3.92 = {6.02 * A0 - 3.92:.1f})",
                    "Amplitude SNR @ B": f"{snr[Bs.index(B0)] if B0 in Bs else np.nan:.1f} dB",
                    "LUT @ base": f"{2 ** A0 * B0 / 1024:.0f} kbit = {2 ** A0 * B0 / 36864:.2f} BRAM36",
                    "FPGA-004 (> 43 dBc)": "PASS" if 6.02 * A0 - 3.92 >= 43 else "FAIL",
                    **limits_values(d, ["dds_a", "dds_b"])},
                   "DDS / NCO precision: frequency error vs phase-accumulator width P, CW spurious-free range vs LUT "
                   "address width A (phase truncation), amplitude-quantization SNR vs B, and the end-to-end MER at the "
                   "cable end for A and B. A sets the carrier purity; the LUT size grows as 2^A. "
                   + interp(d, ["dds_a"]), (2, 2))
    T.plot_sweep(ax[0], Ps, np.maximum(ferr, 1e-9), baseline=P0, logy=True, xlabel="P (bit)", ylabel="|f error| (Hz)",
                 title="Frequency error vs P")
    ax[1].plot(As, sfdr, "o-", color=T.VERMILION, markersize=3.5, label="CW SFDR (sim.)")
    ax[1].plot(As, 6.02 * np.array(As) - 3.92, ":", color=T.IDEAL, label="6.02 A - 3.92")
    ax[1].axhline(43, color=FAIL_C, linestyle="--", linewidth=0.8, label="43 dBc (FPGA-004)")
    ax[1].axvline(A0, color=T.GREY, linestyle="--")
    tw = ax[1].twinx()
    tw.plot(As, [2 ** a * B0 / 1024 for a in As], "s--", color=T.PURPLE, markersize=2.5)
    tw.set_yscale("log")
    tw.set_ylabel("LUT kbit (ESTIMATED)", color=T.PURPLE)
    tw.grid(False)
    ax[1].set(xlabel="A (bit)", ylabel="dBc", title="Phase truncation and LUT size")
    T.legend(ax[1], loc="upper left")
    ax[2].plot(Bs, snr, "o-", color=T.GREEN, markersize=3.5, label="sim. (A = 18)")
    ax[2].plot(Bs, 6.02 * np.array(Bs) - 1.25, ":", color=T.IDEAL, label="6.02 B - 1.25")
    ax[2].axvline(B0, color=T.GREY, linestyle="--")
    ax[2].set(xlabel="B (bit)", ylabel="SNR (dB)", title="Amplitude quantization")
    T.legend(ax[2], loc="upper left")
    study_panel(ax[3], sa, "LUT address A: MER / ACLR at the cable end")
    return fig


def page_02_output(d, page):
    e = d["engine"]
    f = d["fpga"]
    codes = np.asarray(f["dac_codes"])
    bits = params.DAC_BITS
    full = 2 ** (bits - 1)
    peak = int(np.max(np.abs(codes)))
    used = 100 * peak / (full - 1)
    unsigned = codes + full                         # straight binary at the DAC pins (MODE = GND)
    ideal = d["r"]["if_samples"]
    scale = f["full_scale"]
    fx = f["if_samples"]
    single = []
    for name, c in s11.STAGES:
        single.append((name, _snr_pair(e, {**s11.HIGH, **c})))
    high = _snr_pair(e, s11.HIGH)
    limiting = min(single, key=lambda t: t[1])
    fig, ax = page({**C._ctx.relevant("fpga"), "DAC input": f"{params.DAC_INPUT_FORMAT} (MODE pin to GND)",
                    "Internal": "two's complement (signed) arithmetic",
                    "Stage budget": "one stage at baseline width, all others high precision (coef 24, FIR 18, A/B 18)"},
                   {"Code range used": f"{codes.min()} ... {codes.max()} of +-{full - 1}",
                    "Full-scale use": f"{used:.1f} % (peak)",
                    "Headroom": f"{20 * np.log10((full - 1) / max(peak, 1)):.2f} dB to clipping",
                    "DAC back-off": f"{params.DAC_BACKOFF_DB:g} dB",
                    "Clipped samples": f"{f['fixed_point']['clipped_samples']}",
                    "Pin codes": f"{unsigned.min()} ... {unsigned.max()} (0 ... {2 * full - 1})",
                    "Mapping": f"code_DAC = code + {full} (MSB inverted)",
                    "High-precision SNR": f"{high:.1f} dB",
                    **{f"Only {n}": f"{s:.1f} dB" for n, s in single},
                    "Limiting stage": f"{limiting[0]} ({limiting[1]:.1f} dB)"},
                   "FPGA output and DAC interface. Internal arithmetic is signed; the AD9744 with MODE to GND expects "
                   "straight binary, so the interface adds 2^(N-1) (inverts the MSB). Bottom right: SNR of each "
                   "fixed-point stage alone against the ideal IF; the lowest bar is the stage that limits the FPGA "
                   "precision.", (2, 2))
    n = np.arange(d["start"], d["start"] + 150)
    ax[0].plot(n / FS * 1e6, ideal[n] / scale * (full - 1), color=T.IDEAL, linewidth=1.1, label="ideal x (2^(N-1)-1)")
    ax[0].step(n / FS * 1e6, codes[n], where="mid", color=T.GREEN, linewidth=0.8, label="DAC codes (signed)")
    ax[0].set(xlabel="Time (us)", ylabel="Code", title="FPGA output codes vs ideal")
    T.legend(ax[0], loc="upper right")
    ax[1].hist(unsigned, bins=128, color=T.BLUE)
    ax[1].axvline(0, color=FAIL_C, linestyle=":")
    ax[1].axvline(2 * full - 1, color=FAIL_C, linestyle=":", label="code limits")
    ax[1].set(xlabel="Straight-binary code at the DAC pins", ylabel="Count", title=f"Code use ({used:.1f} % of FS)")
    T.legend(ax[1], loc="upper right")
    fr, pr = T.psd(ideal, FS, scale)
    ff, pf = T.psd(fx, FS, scale)
    fe, pe = T.psd(fx[:ideal.size] - ideal, FS, scale)
    ax[2].plot(fr, pr, color=T.IDEAL, linewidth=0.6, label="ideal IF")
    ax[2].plot(ff, pf, color=T.GREEN, linewidth=0.6, label="FPGA output")
    ax[2].plot(fe, pe, color=T.PURPLE, linewidth=0.6, label="FPGA error")
    T.psd_axes(ax[2], "PSD at FPGA_OUTPUT (dBFS/Hz)", -200, -50, (0, FS / 2e6))
    T.legend(ax[2], loc="upper right")
    y = np.arange(len(single))
    ax[3].barh(y, [s for _, s in single], color=[FAIL_C if n == limiting[0] else T.BLUE for n, _ in single])
    ax[3].set_yticks(y, [n for n, _ in single], fontsize=7)
    ax[3].axvline(BUDGET_T, color=T.ORANGE, linestyle=":", label=f"DSP-001 {BUDGET_T:g} dB")
    ax[3].set(xlabel="SNR vs ideal (dB)", title="Per-stage precision budget", xlim=(30, max(s for _, s in single) + 10))
    T.legend(ax[3], loc="lower right")
    return fig


def page_02_feasibility(d, page):
    rows = C.resource_architectures()
    _, dds_b, coef_b = s11.bram_estimate()
    bram = s11.bram_estimate()[0]
    win = s11.io_window_ns(FS)
    sh = params.DAC_PROFILES[params.DAC_PROFILE]["setup_hold_ns"]
    fss = np.linspace(20e6, 150e6, 60)
    data_rate = params.DAC_BITS * FS
    fig, ax = page({"Device": f"{params.FPGA_PART}: 240 DSP48E1, 135 BRAM36", "f_clk": f"{params.FPGA_CLOCK_HZ / 1e6:g} MHz",
                    "Counting rule": "1 DSP48 = 1 MAC per clock; I + Q branches + 2 mixer + 1 gain",
                    "Level": "ESTIMATED (no Vivado synthesis; LUT / FF NOT EVALUATED)"},
                   {**{r["name"]: f"{r['dsp']} DSP48 ({r['macs']} MAC/branch)" for r in rows},
                    "BRAM36": f"{bram} (coef {coef_b:.2f} + DDS {dds_b:.2f})",
                    "Data window": f"{win:.1f} ns vs t_S + t_H {sum(sh):g} ns (UNVERIFIED)",
                    "Timing margin": f"{win - sum(sh):+.1f} ns",
                    "Pmod line rate": f"{FS / 1e6:g} MSa/s per line ({FS / 2e6:g} MHz max toggle)",
                    "Interface bits": f"{data_rate / 1e6:g} Mbit/s on {params.DAC_BITS} data lines",
                    "Payload": f"{4 * RS / 1e6:g} Mbit/s gross (4 x Rs)"},
                   "FPGA implementation feasibility (ESTIMATED). One counting rule for every architecture explains the "
                   "two v0.3 numbers (audit A-04): 306 = fully parallel polyphase (one DSP48 per phase tap, no sharing), "
                   "155 = the same filter time-shared over f_clk / Fs = 2 clocks plus mixer and gain. The 16-QAM symbols "
                   "are 3-bit integers, so the FIR can be multiplier-less with identical bit-true output. Interface "
                   "throughput (DAC codes) is not the transmitted data rate.", (1, 2))
    y = np.arange(len(rows))
    ax[0].barh(y, [r["dsp"] for r in rows], color=[T.ORANGE if r["dsp"] <= 240 else FAIL_C for r in rows])
    for i, r in enumerate(rows):
        ax[0].text(r["dsp"], i, f" {r['dsp']}", va="center", fontsize=7)
    ax[0].axvline(240, color=FAIL_C, linestyle=":", label="240 available")
    ax[0].set_yticks(y, [r["name"] for r in rows], fontsize=7)
    ax[0].set(xscale="log", xlabel="DSP48E1 (ESTIMATED)", title="Resources per FIR architecture")
    ax[0].invert_yaxis()
    T.legend(ax[0], loc="lower right")
    C.s15._shift_left(ax[0], 0.17)
    ax[1].plot(fss / 1e6, [s11.io_window_ns(f) for f in fss], color=T.BLUE, label="data-valid window (ESTIMATED)")
    ax[1].axhline(sum(sh), color=FAIL_C, linestyle=":", label=f"t_S + t_H = {sum(sh):g} ns (AD9744)")
    ax[1].axvline(FS / 1e6, color=T.GREY, linestyle="--", label="baseline Fs")
    cross = C.crossing_estimates(fss, np.array([s11.io_window_ns(f) for f in fss]), sum(sh))
    if cross:
        ax[1].axvline(cross[0] / 1e6, color=FAIL_C, linewidth=0.8)
        ax[1].text(cross[0] / 1e6, 20, f" Fs max ~{cross[0] / 1e6:.0f} MSa/s", fontsize=7, color=FAIL_C)
    ax[1].set(xlabel="Fs (MSa/s)", ylabel="ns", title="Interface timing vs sample rate", ylim=(-5, 45))
    T.legend(ax[1], loc="upper right")
    return fig


# ================================================================== SECTION 03

def page_03_static(d, page):
    e = d["engine"]
    bits_list, bo_list = [8, 10, 12, 14], [0.0, 3.0, 6.0, 12.0]
    if "dac_heat" not in d:
        d["dac_heat"] = C._eng.series(C._eng.sweep_2d(bits_list, bo_list, lambda b, o: e.point(
            "fpga", constants=dict(C.N_SWEEP), at="load", dac_bits=int(b), dac_backoff_db=float(o))), "mer_db")
    z = d["dac_heat"]
    sb, so, sh = C.study(d, "dac_bits"), C.study(d, "backoff"), C.study(d, "sfdr")
    base = (bo_list.index(params.DAC_BACKOFF_DB), bits_list.index(params.DAC_BITS)) \
        if params.DAC_BACKOFF_DB in bo_list and params.DAC_BITS in bits_list else None
    pw = C.series(so, "power_dbm") if so else []
    fig, ax = page({**C._ctx.relevant("dac"), "Plane": "CABLE_OUTPUT", "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols",
                    "VSA": "gain / phase corrected (TR 101 290 6.9.2): gain error does not change MER"},
                   {**limits_values(d, ["dac_bits", "backoff", "sfdr"]),
                    "Power @ 0 / 12 dB BO": (f"{pw[0]:.2f} / {pw[-2]:.2f} dBm" if len(pw) > 2 else "-"),
                    "Offset error": f"{params.DAC_OFFSET_ERROR_PCT_FSR} % FSR -> DC only (outside the channel)",
                    "Gain error": f"{params.DAC_GAIN_ERROR_PCT_FSR} % FSR -> output level only (VSA corrects)"},
                   "DAC resolution and static performance at the cable end. Resolution and back-off set the quantization "
                   "noise relative to the signal; back-off also lowers the output power 1:1. HD2 = HD3 = -SFDR as in "
                   "params 5.2. Offset and gain errors do not appear in MER because the VSA corrects gain and phase and "
                   "the offset falls at DC. " + interp(d, ["dac_bits", "sfdr"]), (2, 2))
    study_panel(ax[0], sb, "Resolution")
    legend_note(ax[0])
    study_panel(ax[1], so, "Back-off")
    if so:
        tw = ax[1].twinx()
        tw.spines["right"].set_position(("axes", 1.18))
        tw.plot(np.array([r["x"] for r in so.results]), pw, "^:", color=T.PURPLE, markersize=3)
        tw.set_ylabel("Power (dBm)", color=T.PURPLE, fontsize=6.5)
        tw.tick_params(labelsize=6.5)
        tw.grid(False)
    T.heatmap(ax[2], z, [str(b) for b in bits_list], [f"{o:g}" for o in bo_list], title="MER (dB): bits x back-off",
              xlabel="DAC bits", ylabel="Back-off (dB)", unit="dB", baseline=base, fig=fig, fmt_cell="{:.1f}")
    study_panel(ax[3], sh, "Harmonic level HD2 = HD3")
    return fig


def _contrib(row):
    """Budget row (name, evm, contribution, method, delay) as text; NaN = not separable."""
    if not np.isfinite(row[2]):
        return f"{row[3]}"
    return f"{row[2]:.4f} % ({row[3]})"


def page_03_clock(d, page):
    sj, sp = C.study(d, "jitter"), C.study(d, "pn_shift")
    bud = d["eng"]["budget"]
    rows = {r[0]: r for r in bud["rows"]}
    mask_j = (s12._mask_jitter(params.CLOCK_PHASE_NOISE_DBC_HZ, 100, FS / 2) if params.CLOCK_PHASE_NOISE_DBC_HZ
              else None)
    sig = params.CLOCK_JITTER_RMS or 0
    theory = lambda s_: -20 * np.log10(2 * np.pi * FC * s_) + 10 * np.log10((FS / 2) / RS)
    fig, ax = page({**C._ctx.relevant("clock"), "Source": "DSC1033 95 ps cycle-to-cycle (DS) used as white RMS jitter",
                    "Mask": "ASSUMPTION (no L(f) in the DSC1033 datasheet)", "Plane": "CABLE_OUTPUT"},
                   {"White jitter": f"{sig * 1e12:.0f} ps RMS",
                    "Mask jitter 100 Hz-Fs/2": "-" if mask_j is None else f"{mask_j * 1e12:.2f} ps RMS",
                    "Analytic MER (white)": f"{theory(sig):.1f} dB" if sig else "-",
                    "Jitter alone": _contrib(rows['Clock jitter']),
                    "Mask alone": _contrib(rows['Phase noise']),
                    "Phase-jitter MER": f"{d['quality']['jit_mer']:.1f} dB (DSP-011 >= {BUDGET_T:g})",
                    **limits_values(d, ["jitter", "pn_shift"]),
                    "Double counting": "both white jitter and the mask describe the same oscillator: the model adds "
                                       "them (pessimistic); use one in the final budget"},
                   "Clock quality. White RMS jitter acts on every sample independently (error spread over 0 ... Fs/2, the "
                   "VSA keeps the channel share: MER ~ -20 log(2 pi fc sigma) + 10 log((Fs/2)/Rs)); the L(f) mask is "
                   "correlated phase noise (close-in skirts, partly tracked by the VSA phase correction). Both are on in "
                   "the baseline and describe the same oscillator, so their sum double-counts. "
                   + interp(d, ["jitter", "pn_shift"]), (2, 2))
    study_panel(ax[0], sj, "White clock jitter")
    if sj:
        xs = np.logspace(np.log10(min(r["x"] for r in sj.results)), np.log10(max(r["x"] for r in sj.results)), 50)
        ax[0].plot(xs * 1e12, theory(xs), ":", color=T.IDEAL, label="analytic (white)")
        T.legend(ax[0], loc="lower left")
    study_panel(ax[1], sp, "Phase-noise mask shift")
    if params.CLOCK_PHASE_NOISE_DBC_HZ:
        off = np.asarray(params.CLOCK_PHASE_NOISE_OFFSETS_HZ, float)
        ax[2].semilogx(off, params.CLOCK_PHASE_NOISE_DBC_HZ, "o-", color=T.BLUE, label="L(f) mask (baseline)")
        for sft in (-20, 20):
            ax[2].semilogx(off, np.array(params.CLOCK_PHASE_NOISE_DBC_HZ) + sft, ":", color=T.GREY)
        if sig:
            ax[2].axhline(10 * np.log10((2 * np.pi * FS * sig) ** 2 / (FS / 2)), color=T.VERMILION, linestyle="--",
                          label="white jitter as flat L(f)")
        ax[2].set(xlabel="Offset (Hz)", ylabel="dBc/Hz", title="Phase-noise mask and white-jitter level")
        T.legend(ax[2], loc="upper right")
    names = ["Clock jitter", "Phase noise"]
    vals = [rows[n][2] for n in names] + [d["quality"]["jit_evm"]]
    ax[3].bar([0, 1, 2], [C.mer_of(v) for v in vals], color=[T.BLUE, T.PURPLE, T.ORANGE])
    ax[3].axhline(BUDGET_T, color=T.ORANGE, linestyle=":", label=f"DSP-011 {BUDGET_T:g} dB")
    ax[3].set_xticks([0, 1, 2], ["white jitter\nalone", "L(f) mask\nalone", "jitter only\n(ideal DAC)"], fontsize=7)
    ax[3].set(ylabel="MER (dB)", title="Clock contributions (full record)")
    T.legend(ax[3], loc="lower right")
    return fig


def page_03_dynamics(d, page):
    e = d["engine"]
    ss, sg, sn = C.study(d, "settling"), C.study(d, "glitch"), C.study(d, "nsd")
    ms = [8, 16, 32]
    conv = [e.point("fpga", constants=dict(C.N_SWEEP), at="load", analog_oversampling=m) for m in ms]
    f = np.linspace(1e5, 3 * FS, 3000)
    sinc = 20 * np.log10(np.abs(np.sinc(f / FS)) + 1e-12)
    lc = params.RECON_LC
    filt = (20 * np.log10(np.abs(import_module("04_analog_output").lc_ladder_response(f, **lc)) + 1e-12)
            if lc else np.zeros_like(f))
    img = [(FS - FC), (FS + FC), (2 * FS - FC), (2 * FS + FC)]
    fig, ax = page({**C._ctx.relevant("dynamics"), "Plane": "CABLE_OUTPUT",
                    "Record": f"{cfg.SWEEP_NUM_SYMBOLS} symbols", "Convergence": f"M = {ms}"},
                   {"sinc @ fc": f"{20 * np.log10(np.sinc(FC / FS)):.3f} dB",
                    "Images (sinc)": ", ".join(f"{(x_ / 1e6):g} MHz: {20 * np.log10(abs(np.sinc(x_ / FS)) / np.sinc(FC / FS)):.1f} dB"
                                               for x_ in img[:2]),
                    **{f"M = {m} MER": f"{c['mer_db']:.2f} dB" for m, c in zip(ms, conv) if c},
                    **limits_values(d, ["settling", "glitch", "nsd"])},
                   "DAC dynamics: zero-order-hold sinc with the image positions and the board filter, and the "
                   "settling-time, glitch-impulse and noise-density sweeps through the complete chain. The analog-grid "
                   "oversampling M is a simulation setting: the MER values for M = 8, 16, 32 show the numerical "
                   "convergence (finding A-02: the VSA timing step 1/(M Fs) also changes with M). "
                   + interp(d, ["settling", "nsd"]), (2, 3))
    ax[0].plot(f / 1e6, sinc, color=T.ORANGE, label="ZOH sinc")
    ax[0].plot(f / 1e6, sinc + filt, color=T.BLUE, label="sinc x LC filter")
    for x_ in img:
        ax[0].axvline(x_ / 1e6, color=T.GREY, linestyle=":", linewidth=0.7)
    ax[0].axhline(-43, color=FAIL_C, linestyle="--", linewidth=0.8)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", ylim=(-110, 3), title="ZOH, images, filter")
    T.legend(ax[0], loc="lower left")
    ax[1].plot(ms, [c["mer_db"] if c else np.nan for c in conv], "o-", color=T.BLUE)
    ax[1].axvline(params.ANALOG_OVERSAMPLING, color=T.GREY, linestyle="--")
    ax[1].set(xscale="log", xlabel="M", ylabel="MER (dB)", title="Oversampling convergence")
    ax[1].set_xticks(list(ms), [str(int(v)) for v in ms])
    ax[1].minorticks_off()
    ax[1].set_xticks(ms, [str(m) for m in ms])
    study_panel(ax[2], ss, "Settling time")
    study_panel(ax[3], sg, "Glitch impulse")
    study_panel(ax[4], sn, "Noise spectral density")
    legend_note(ax[5])
    ax[5].axis("off")
    return fig


def page_03_electrical(d, page):
    ifs = np.linspace(2e-3, 40e-3, 39)
    rs = np.linspace(5, 100, 39)
    I, R = np.meshgrid(ifs, rs)
    pin = I * R
    rl = params.LOAD_IMPEDANCE_OHM
    vload = pin * rl / (2 * R + 2 * params.TRANSFORMER_DCR_OHM + rl)
    p_dbm = 10 * np.log10(vload ** 2 / 2 / rl / 1e-3)
    lo, hi = params.DAC_OUTPUT_COMPLIANCE_V
    ok = (pin <= hi) & (I >= C.IFS_RANGE_A[0]) & (I <= C.IFS_RANGE_A[1] * 1.0051)
    i0, r0 = params.DAC_FULL_SCALE_CURRENT_A, params.DAC_IV_TRANSIMPEDANCE_OHM
    p_res = i0 ** 2 * r0
    si, sr = C.study(d, "ifs"), C.study(d, "riv")
    fig, ax = page({**C._ctx.relevant("electrical"), "R_SET / V_REF": f"{params.DAC_RSET_OHM:g} ohm / {params.DAC_VREF_V:g} V",
                    "Compliance": f"{lo:g} ... {hi:g} V (AD9744)", "I_FS range": "2 ... 20 mA (AD9744 Table 1)",
                    "Load": f"{rl:g} ohm via 1:1 transformer"},
                   {"I_FS": f"{i0 * 1e3:.2f} mA = 32 x {params.DAC_VREF_V:g} / {params.DAC_RSET_OHM:g}",
                    "Pin peak": f"{i0 * r0:.3f} V ({20 * np.log10(hi / (i0 * r0)):.1f} dB below {hi:g} V)",
                    "Load peak (FS)": f"{d['analog']['full_scale'] * 1e3:.1f} mV (model) / "
                                      f"{(i0 * r0 * rl / (2 * r0 + 0.64 + rl)) * 1e3:.1f} mV (formula)",
                    "FS sine power": f"{10 * np.log10((i0 * r0 * rl / (2 * r0 + 0.64 + rl)) ** 2 / 2 / rl / 1e-3):.2f} dBm",
                    "R2/R3 dissipation": f"<= {p_res * 1e3:.1f} mW each (I_FS^2 R, bound)",
                    "I_FS vs datasheet max": f"{(i0 / 20e-3 - 1) * 100:+.2f} % (V_REF typ.)",
                    **limits_values(d, ["ifs", "riv"])},
                   "DAC electrical interface. Left: pin peak voltage I_FS x R over the full-scale current and the I/V "
                   "resistors; the green outline is the region inside the AD9744 compliance (+1.25 V) and current range "
                   "(2 ... 20 mA). Right column: output power at the 50 ohm load and the end-to-end MER for the current "
                   "and resistor sweeps (source impedance follows R). " + interp(d, ["ifs", "riv"]), (2, 2))
    im = ax[0].contourf(I * 1e3, R, pin, levels=20, cmap="viridis")
    fig.colorbar(im, ax=ax[0], label="Pin peak (V)", fraction=0.05)
    ax[0].contour(I * 1e3, R, ok.astype(float), levels=[0.5], colors=[PASS_C], linewidths=1.6)
    ax[0].contour(I * 1e3, R, pin, levels=[hi], colors=[FAIL_C], linestyles="--")
    ax[0].plot(i0 * 1e3, r0, "*", color=FAIL_C, markersize=11)
    ax[0].set(xlabel="I_FS (mA)", ylabel="R2 = R3 (ohm)", title="Pin voltage and allowed region")
    im2 = ax[1].contourf(I * 1e3, R, p_dbm, levels=20, cmap="magma")
    fig.colorbar(im2, ax=ax[1], label="FS sine power (dBm)", fraction=0.05)
    ax[1].contour(I * 1e3, R, ok.astype(float), levels=[0.5], colors=[PASS_C], linewidths=1.6)
    ax[1].plot(i0 * 1e3, r0, "*", color=FAIL_C, markersize=11)
    ax[1].set(xlabel="I_FS (mA)", ylabel="R2 = R3 (ohm)", title="Power into 50 ohm (formula)")
    study_panel(ax[2], si, "Full-scale current (model)")
    study_panel(ax[3], sr, "I/V resistors (model)")
    return fig


def page_03_tone(d, page):
    e = d["engine"]
    tones = np.array([1, 2, 5, 10, 15, 20]) * 1e6
    if "tones" not in d:
        d["tones"] = ([s12._tone_metrics(e, f, at="dac") for f in tones], [s12._tone_metrics(e, f, at="load") for f in tones])
    dac, load = d["tones"]
    k5 = int(np.argmin(np.abs(tones - FC)))
    g = lambda rr, key: np.array([r[key] for r in rr])
    td, tl = dac[k5], load[k5]
    b = d["base"]
    fig, ax = page({"Tone": f"{params.DAC_HD_TEST_LEVEL_DBFS:g} dBFS coherent CW, DAC model at baseline",
                    "Planes": "DAC output (DAC only) / CABLE_OUTPUT (complete board)",
                    "Datasheet": "AD9744 Rev. C Table 2 (typ.)", "Window": "Blackman-Harris, band 0 ... Fs/2"},
                   {"SFDR DAC / board": f"{td['sfdr']:.1f} / {tl['sfdr']:.1f} dB",
                    "SNR DAC / board": f"{td['snr']:.1f} / {tl['snr']:.1f} dB {T.in_band(FS / 2)}",
                    "SINAD DAC / board": f"{td['sinad']:.1f} / {tl['sinad']:.1f} dB",
                    "THD DAC / board": f"{td['thd']:.1f} / {tl['thd']:.1f} dBc",
                    "ENOB DAC / board": f"{td['enob']:.2f} / {tl['enob']:.2f} bit",
                    "DS SFDR (2 MHz window)": f"{C.DATASHEET_SFDR_WINDOW_DBC:g} dBc @ 50 MSPS, 5.02 MHz",
                    "DS THD": f"{C.DATASHEET_THD_DBC:g} dBc @ 50 MSPS, 2 MHz",
                    "DS SNR": f"{C.DATASHEET_SNR_DB:g} dB @ 65 MSPS, 5 MHz",
                    "Model vs DS THD": f"{td['thd'] - C.DATASHEET_THD_DBC:+.1f} dB (model more optimistic if < 0)",
                    "16-QAM at board": f"MER {b['mer_db']:.1f} dB, ACLR {b['aclr']:.1f} dB",
                    "Candidates": f"only {params.DAC_PROFILE} configured: selected-component summary"},
                   "Single-tone DAC performance like the datasheet: SFDR, SNR, SINAD, THD and ENOB vs tone frequency at "
                   "the DAC output (DAC only) and at the cable end (complete board), compared with the AD9744 typical "
                   "values. The model uses HD2 = HD3 = -SFDR(2 MHz window) independent of frequency, which is more "
                   "optimistic than the datasheet THD; the modulated 16-QAM result is given for comparison.", (2, 2))
    fm = tones / 1e6
    for key, color in (("sfdr", T.BLUE), ("sinad", T.GREEN)):
        ax[0].plot(fm, g(dac, key), "o-", color=color, markersize=3, label=f"{key.upper()} DAC")
        ax[0].plot(fm, g(load, key), "s--", color=color, markersize=3, label=f"{key.upper()} board")
    ax[0].axhline(C.DATASHEET_SFDR_WINDOW_DBC, color=T.GREY, linestyle=":", label="DS SFDR (window)")
    ax[0].set(xlabel="Tone (MHz)", ylabel="dB", title="SFDR / SINAD vs frequency")
    T.legend(ax[0], loc="lower left")
    ax[1].plot(fm, g(dac, "thd"), "o-", color=T.VERMILION, markersize=3, label="THD DAC (model)")
    ax[1].plot(fm, g(load, "thd"), "s--", color=T.VERMILION, markersize=3, label="THD board (model)")
    ax[1].axhline(C.DATASHEET_THD_DBC, color=T.GREY, linestyle=":", label="DS THD -77 dBc (2 MHz)")
    ax[1].set(xlabel="Tone (MHz)", ylabel="dBc", title="THD vs frequency")
    T.legend(ax[1], loc="upper left")
    ax[2].plot(td["f"] / 1e6, td["p_dbc"], color=T.ORANGE, linewidth=0.5, label="DAC output")
    ax[2].plot(tl["f"] / 1e6, tl["p_dbc"], color=T.BLUE, linewidth=0.5, label="cable end")
    ax[2].set(xlabel="Frequency (MHz)", ylabel="dBc", title=f"Tone {tones[k5] / 1e6:g} MHz spectrum",
              xlim=(0, FS / 1e6), ylim=(-160, 5))
    T.legend(ax[2], loc="upper right")
    ax[3].axis("off")
    p = params.DAC_PROFILES[params.DAC_PROFILE]
    rows = [["Resolution", f"{p['bits']} bit", "DS"], ["Fs max", f"{p['fs_max'] / 1e6:g} MSa/s", "DS"],
            ["Settling 0.1 %", f"{p['settling_s'] * 1e9:g} ns", "DS"], ["Glitch", f"{p['glitch_vs'] * 1e12:g} pV*s", "DS"],
            ["NSD", f"{p['nsd_dbm_hz']:g} dBm/Hz", "DS"], ["INL / DNL", f"{p['inl_lsb']:g} / {p['dnl_lsb']:g} LSB", "DS (not modelled)"],
            ["t_S / t_H", f"{p['setup_hold_ns'][0]} / {p['setup_hold_ns'][1]} ns", "DS"],
            ["I_FS / compliance", "2-20 mA / -1...1.25 V", "DS"], ["HD2 = HD3", f"{-p['sfdr_dbc']:g} dBc", "DERIVED"]]
    ax[3].text(0, 1, f"{params.DAC_PROFILE} selected-component summary\n\n" + text_table(rows, [18, 22, 16]),
               family="monospace", fontsize=6.8, va="top", transform=ax[3].transAxes)
    return fig
