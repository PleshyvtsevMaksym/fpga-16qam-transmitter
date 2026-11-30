"""
One PDF per board filter variant (evidence for the filter choice).

    py -m 07_graph_report --filters      -> results/Filter_Reports/vX.Y/Filter_<variant>.pdf

Every PDF uses the same chain (AD9744 -> 2 x 24.9 ohm -> SWB1010 -> LC ladder ->
BNC -> 1 m RG-58 -> 50 ohm), the same signal and the same limits; only the
filter part values change. Pages: method and parts, filter response, channel
ripple and group delay, EN 300 429 Annex A, tolerance Monte Carlo, whole chain
at the BNC, verdict.
"""

from importlib import import_module
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import params
import visualization

_page = import_module("07_graph_report.02_report_page")
_context = import_module("07_graph_report.01_report_context")
_engine = import_module("07_graph_report.05_sweep_engine")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
s15 = import_module("07_graph_report.15_section_final")
_pipeline = import_module("06_pipeline")
_analog = import_module("04_analog_output")

FS, FC, BW, FN = s15.FS, s15.FC, s15.BW, s15.FN
FS_A = params.ANALOG_OVERSAMPLING * FS
IMAGES = s15.IMAGE_FREQS
MC_RUNS = 4 * cfg.MC_RUNS

# Order code of each part (BOM_DAC_Board.xlsx, sheet Filter_Variants)
BOM_MPN = {
    "Butterworth": dict(C1="GRM1885C1H131JA01D", L2="1008CS-821XJ", C3="GRM1885C1H431JA01D",
                        L4="1008CS-821XJ", C5="GRM1885C1H131JA01D"),
    "Chebyshev 0.1 dB": dict(C1="GRM1885C1H241JA01D", L2="1008CS-681XJ", C3="GRM1885C1H431JA01D",
                             L4="1008CS-681XJ", C5="GRM1885C1H241JA01D"),
    "Bessel": dict(C1="GRM1885C1H560JA01D", L2="1008CS-471XJ", C3="GRM1885C1H561JA01D",
                   L4="1008CS-391XJ", C5="GRM1885C1H820JA01D"),
    "Elliptic 0.1/50": dict(C1="GRM1885C1H221JA01D", L2="1008CS-681XJ", Cp2="GRM1885C1H240JA01D",
                            C3="GRM1885C1H361JA01D", L4="1008CS-561XJ", Cp4="GRM1885C1H680JA01D",
                            C5="GRM1885C1H201JA01D"),
}
BOM_REF = dict(C1="C11", L2="L12", Cp2="C12", C3="C13", L4="L14", Cp4="C14", C5="C15")


def _fmt_part(name, value):
    if value is None:
        return "DNP"
    return f"{value * 1e9:g} nH" if name.startswith("L") else f"{value * 1e12:g} pF"


def _db(x):
    return 20 * np.log10(np.abs(x) + 1e-15)


def monte_carlo(d, values):
    """Per-run analog metrics with every C and L uniform in +-tolerance (seed cfg.MC_SEED)."""
    rng = np.random.default_rng(cfg.MC_SEED)
    tol = params.RECON_LC_TOLERANCE
    runs = []
    for _ in range(MC_RUNS):
        v = {k: None if x is None else x * (1 + tol * rng.uniform(-1, 1)) for k, x in values.items()}
        runs.append(s15.lc_analog_metrics(d, s15._lc_settings(v, values)))
    return runs


def tone_check(lc, f):
    """Gain of the time-domain filter (bilinear, 04-01) for a coherent tone vs the analog formula, dB."""
    n = np.arange(60000)
    x = np.sin(2 * np.pi * f / FS_A * n)
    y = _analog.apply_lc_ladder_filter(x, "V", FS_A, **lc)
    digital = 10 * np.log10(np.mean(y[30000:] ** 2) / np.mean(x[30000:] ** 2))
    analog = _db(_analog.lc_ladder_response(np.array([f]), **lc)[0])
    return float(digital), float(analog)


# ------------------------------------------------------------------ pages

def page_method(d, name, page):
    lc = d["lc"]
    v = lc["values"]
    rows = [f"{'Part':6} {'Ref':5} {'Value':9} {'Order code':22} Tolerance"]
    for k in ("C1", "L2", "Cp2", "C3", "L4", "Cp4", "C5"):
        mpn = BOM_MPN[name].get(k, "DNP")
        tol = "-" if v[k] is None else f"+-{params.RECON_LC_TOLERANCE * 100:g} %"
        rows.append(f"{k:6} {BOM_REF[k]:5} {_fmt_part(k, v[k]):9} {mpn:22} {tol}")
    method = "\n".join([
        "CHAIN (same in all four reports)",
        "  FPGA bit-true IF (16-QAM, EN 300 429 mapping, RRC a 0.15)",
        f"  -> AD9744 14 bit @ {FS / 1e6:g} MSa/s, I_FS = 32 x {params.DAC_VREF_V:g} V / {params.DAC_RSET_OHM:g} ohm"
        f" = {params.DAC_FULL_SCALE_CURRENT_A * 1e3:.2f} mA",
        f"  -> R4 / R5 {params.DAC_IV_TRANSIMPEDANCE_OHM:g} ohm to ACOM -> SWB1010 1:1 (5 kHz ... 100 MHz, DCR in source)",
        f"  -> source R_S = {lc['source_ohm']:.2f} ohm -> LC ladder (this report)",
        f"  -> BNC -> {params.CABLE_LENGTH_M:g} m RG-58 -> R_L = {lc['load_ohm']:g} ohm (VSA / analyzer)",
        "",
        "FILTER MODEL (04-01 board LC ladder)",
        "  Each part is an ABCD matrix, the ladder is their product:",
        "    shunt C:   Y = sC / (1 + s^2 L_ESL C)",
        "    series L:  Z = (sL + r) / (1 + s (Cp + C_self) (sL + r)),  r = DCR, C_self = 1/((2 pi SRF)^2 L)",
        "    V_L / V_S = R_L / (A R_L + B + R_S (C R_L + D))",
        "  Time domain: bilinear transform pre-warped at 50 MHz, causal.",
        "  Inductor loss and self capacitance from the Coilcraft 1008CS datasheet:",
        "    " + ", ".join(f"{k} DCR {lc['inductor_dcr_ohm'][k]:g} ohm SRF {lc['inductor_srf_hz'][k] / 1e6:g} MHz"
                         for k in ("L2", "L4")),
        f"  Capacitor ESL {params.RECON_LC_CAPACITOR_ESL_H * 1e9:g} nH (ASSUMPTION, no GRM datasheet)",
        "",
        "LIMITS",
        f"  Ripple in channel incl. DAC sinc < {s15.ANNEX_RIPPLE_DB:g} dB (Annex A r_m)",
        f"  Group-delay ripple in channel <= {s15.FILTER_GD_LIMIT_S * 1e9:g} ns",
        f"  Images Fs - fc, Fs + fc ({IMAGES[0] / 1e6:g} / {IMAGES[1] / 1e6:g} MHz) >= {s15.ANNEX_REJECTION_DB:g} dB",
        "  EN 300 429 Annex A template on the whole chain, in every tolerance run",
        f"  MER at BNC >= {params.MER_TARGET_DB:g} dB, hardware share >= {params.HW_MER_TARGET_DB:g} dB,"
        f" ACLR >= {params.ACLR_TARGET_DB:g} dB",
    ])
    fig, _ = page({"Variant": name, "Topology": "C1 - L2//Cp2 - C3 - L4//Cp4 - C5",
                   "Source of values": "BOM_DAC_Board.xlsx, sheet Filter_Variants"},
                  {"Parts fitted": str(sum(x is not None for x in v.values())),
                   "R_S / R_L": f"{lc['source_ohm']:.2f} / {lc['load_ohm']:g} ohm"},
                  "How this report was made: the chain, the filter model and the limits are the same for all four "
                  "variants; only the part values in the table change.", None)
    fig.text(0.04, 0.81, method, family="monospace", fontsize=6.6, va="top", linespacing=1.4)
    fig.text(0.04, 0.27, "\n".join(rows), family="monospace", fontsize=6.6, va="top", linespacing=1.4)
    return fig


def page_response(d, name, page):
    lc = d["lc"]
    f = np.linspace(1e4, 120e6, 4000)
    h = _analog.lc_ladder_response(f, **lc)
    hs = s15._sinc_droop(f) * h
    ref = _analog.lc_ladder_response(np.array([FC]), **lc)[0]
    n = d["nominal"]
    f3 = f[np.argmax(np.abs(h) < np.abs(h[0]) / np.sqrt(2))]
    checks = {fr: tone_check(lc, fr) for fr in (FC, IMAGES[0], IMAGES[1])}
    fig, ax = page({"Variant": name, "Plane": "filter input -> BNC (no cable)", "sinc": f"ZOH at Fs {FS / 1e6:g} MSa/s"},
                   {"-3 dB": f"{f3 / 1e6:.2f} MHz",
                    "Gain at fc": f"{_db(ref):.2f} dB",
                    "Filter only 45 / 55": f"{n['img_filter'][0]:.1f} / {n['img_filter'][1]:.1f} dB",
                    "sinc x filter 45/55": f"{n['img'][0]:.1f} / {n['img'][1]:.1f} dB",
                    **{f"Tone {fr / 1e6:g} MHz": f"time {a:.2f} / formula {b:.2f} dB" for fr, (a, b) in checks.items()}},
                   "Magnitude of the ladder alone and together with the DAC sinc droop. Image rejection is read re the "
                   "level at fc. The tone rows compare the time-domain filter used in the chain with the ABCD formula.",
                   (1, 1))
    ax[0].plot(f / 1e6, _db(h / ref), label="ladder", color=T.BLUE)
    ax[0].plot(f / 1e6, _db(hs / (s15._sinc_droop(np.array([FC]))[0] * ref)), label="sinc x ladder", color=T.ORANGE)
    for x in IMAGES:
        ax[0].axvline(x / 1e6, color=T.GREY, linestyle=":")
    ax[0].axhline(-s15.ANNEX_REJECTION_DB, color=T.VERMILION, linestyle="--", linewidth=1, label="-43 dB")
    ax[0].set(xlabel="Frequency (MHz)", ylabel="Level re fc (dB)", ylim=(-100, 5), title="Filter response")
    T.legend(ax[0])
    return fig


def page_channel(d, name, page):
    lc = d["lc"]
    ch = np.linspace(FC - BW / 2, FC + BW / 2, 801)
    h = s15._sinc_droop(ch) * _analog.lc_ladder_response(ch, **lc)
    gd = T.group_delay(ch, h)
    n = d["nominal"]
    fig, ax = page({"Variant": name, "Channel": f"fc {FC / 1e6:g} MHz +- {BW / 2e6:.3f} MHz"},
                   {"Ripple (sinc x ladder)": f"{n['ripple_ch']:.3f} dB (limit {s15.ANNEX_RIPPLE_DB:g})",
                    "GD ripple": f"{n['gd_ch'] * 1e9:.2f} ns (limit {s15.FILTER_GD_LIMIT_S * 1e9:g})",
                    "Mean delay": f"{np.mean(gd) * 1e9:.1f} ns"},
                   "Amplitude and group delay inside the signal channel. Tilt and ripple here become inter-symbol "
                   "interference, because the receiver (VSA) has no equaliser.", (1, 2))
    ax[0].plot((ch - FC) / 1e6, _db(h / h[len(h) // 2]), color=T.BLUE)
    ax[0].set(xlabel="Offset from fc (MHz)", ylabel="dB re fc", title="Amplitude in channel")
    ax[1].plot((ch - FC) / 1e6, gd * 1e9, color=T.ORANGE)
    ax[1].set(xlabel="Offset from fc (MHz)", ylabel="Group delay (ns)", title="Group delay in channel")
    return fig


def page_annex(d, name, page):
    lc = d["lc"]
    src = d["engine"].source("fpga")
    off = np.linspace(0, 3 * FN, 3001)
    base = s15._rrc_response(np.asarray(src["rrc_coefficients_int"], float), off)
    curves = {}
    for side, sign in (("upper", 1), ("lower", -1)):
        f = FC + sign * off
        a = s15._sinc_droop(f) * s15._analog_response(f, lc)
        curves[side] = s15.annex_a_check(off, base * a / a[0])
    c = d["nominal"]["annex"]
    pf = "PASS" if c["pass"] else "FAIL"
    fig, ax = page({"Variant": name, "Chain": "FPGA RRC (16 bit) x sinc x ladder x cable",
                    "Template": "EN 300 429 Annex A"},
                   {"Result (worst side)": pf, "Ripple to 0.85 fN": f"{c['ripple']:.3f} dB",
                    "At fN": f"{c['at_fn']:+.3f} dB re -3.01 dB", "Rejection >= 1.15 fN": f"{c['rejection']:.1f} dB",
                    "GD ripple to fN": f"{c['gd_ripple'] * 1e9:.2f} ns (limit {s15.ANNEX_GD_S * 1e9:.0f} ns)"},
                   "Whole transmit chain against the Annex A template, upper and lower side of fc; the worse side "
                   "is the result. The RRC alone sets the rejection at 1.15 fN; the filter must not spoil it.", (1, 2))
    for (side, (_, db, gd)), col in zip(curves.items(), (T.BLUE, T.ORANGE)):
        ax[0].plot(off / FN, db, label=side, color=col)
        m = off <= FN
        ax[1].plot(off[m] / FN, (gd[m] - gd[0]) * 1e9, label=side, color=col)
    ax[0].plot([0, 0.85], [0.2, 0.2], color=T.VERMILION, linewidth=1)
    ax[0].plot([0, 0.85], [-0.2, -0.2], color=T.VERMILION, linewidth=1)
    ax[0].plot([1.15, 3], [-43, -43], color=T.VERMILION, linewidth=1, label="template")
    ax[0].plot([1, 1], [-3.01 - 0.2, -3.01 + 0.2], color=T.VERMILION, linewidth=2)
    ax[0].set(xlabel="Offset / fN", ylabel="dB", ylim=(-70, 3), title="Magnitude vs template")
    ax[1].set(xlabel="Offset / fN", ylabel="GD - GD(0) (ns)", title="Group delay to fN")
    T.legend(ax[0])
    T.legend(ax[1])
    return fig


def page_monte_carlo(d, name, page):
    runs = d["mc"]
    img = np.array([min(r["img"]) for r in runs])
    rip = np.array([r["ripple_ch"] for r in runs])
    gd = np.array([r["gd_ch"] for r in runs]) * 1e9
    ann = sum(r["annex"]["pass"] for r in runs)
    fig, ax = page({"Variant": name, "Runs": f"{len(runs)}, seed {cfg.MC_SEED}",
                    "Spread": f"every C and L uniform +-{params.RECON_LC_TOLERANCE * 100:g} %"},
                   {"Worse image min / median": f"{img.min():.1f} / {np.median(img):.1f} dB",
                    "Ripple max": f"{rip.max():.3f} dB", "GD ripple max": f"{gd.max():.2f} ns",
                    "Annex A pass": f"{ann} / {len(runs)}"},
                   "Part tolerances: the analog checks repeated with random part values inside the J tolerance. The "
                   "decision uses the worst run, because every built board must pass.", (1, 3))
    for a, data, lim, lab in ((ax[0], img, s15.ANNEX_REJECTION_DB, "Worse image (dB)"),
                              (ax[1], rip, s15.ANNEX_RIPPLE_DB, "Ripple in channel (dB)"),
                              (ax[2], gd, None, "GD ripple (ns)")):
        a.hist(data, bins=20, color=T.BLUE)
        if lim is not None:
            a.axvline(lim, color=T.VERMILION, linestyle="--")
        a.set(xlabel=lab, ylabel="Runs")
    return fig


def page_chain(d, name, page):
    e, m, lc = d["engine"], d["chain"], d["lc"]
    p = e.point("fpga", at="load", measure={"keep_psd": True}, filter_lc=lc)
    sym = np.asarray(m["symbols"])[-3000:]
    fig, ax = page({"Variant": name, "Plane": "CABLE_OUTPUT (50 ohm at the cable end)", "VSA": T.MER_METHOD[:60]},
                   {"EVM": T.evm_text(m["evm"]), "Hardware share MER": f"{d['hw_mer']:.1f} dB",
                    "ACLR L / U": f"{m['aclr_lower']:.1f} / {m['aclr_upper']:.1f} dB",
                    "Power": f"{m['power_dbm']:.2f} dBm", "Image Fs-fc / Fs+fc":
                        f"{T.fmt(m['image_dbc'])} / {T.fmt(m['image2_dbc'])} dBc",
                    "HD2 / HD3": f"{T.fmt(m['hd2'])} / {T.fmt(m['hd3'])} dBc",
                    "Worst spur": f"{T.fmt(m['spur_dbc'])} dBc"},
                   "Whole model chain with this filter: spectrum at the instrument and the constellation after the "
                   "virtual VSA. All other blocks are identical in the four reports.", (1, 2))
    ax[0].plot(np.asarray(p["f"]) / 1e6, p["psd"], color=T.BLUE, linewidth=0.6)
    for x in IMAGES:
        ax[0].axvline(x / 1e6, color=T.GREY, linestyle=":")
    top = float(np.max(p["psd"]))
    ax[0].set(xlim=(0, 120), ylim=(top - 130, top + 5), xlabel="Frequency (MHz)", ylabel="dBFS/Hz",
              title="Spectrum at the load")
    ax[1].plot(sym.real, sym.imag, ".", markersize=1.5, color=T.BLUE)
    ax[1].set(xlabel="I", ylabel="Q", title="Constellation", aspect="equal")
    return fig


def page_verdict(d, name, page):
    ok = s15.lc_pass(d["row"])
    n, mc, c = d["nominal"], d["row"]["mc"], d["chain"]
    lines = [
        ("Annex A template (nominal / all runs)", f"{'PASS' if n['annex']['pass'] else 'FAIL'}; {mc['annex_pass']} of {mc['runs']} runs pass", ok["annex"]),
        ("Ripple in channel < 0.4 dB", f"{n['ripple_ch']:.3f} dB (worst {mc['ripple_max']:.3f})", ok["ripple"]),
        ("GD ripple <= 100 ns", f"{n['gd_ch'] * 1e9:.2f} ns (worst {mc['gd_max'] * 1e9:.2f})", ok["gd"]),
        ("Images >= 43 dB (sinc x filter)", f"{min(n['img']):.1f} dB (worst {mc['img_min']:.1f})", ok["images"]),
        (f"MER >= {params.MER_TARGET_DB:g} dB, HW >= {params.HW_MER_TARGET_DB:g}",
         f"{c['mer_db']:.1f} / {d['hw_mer']:.1f} dB", ok["mer"]),
        (f"ACLR >= {params.ACLR_TARGET_DB:g} dB", f"{min(c['aclr_lower'], c['aclr_upper']):.1f} dB", ok["aclr"]),
    ]
    table = "\n".join([f"{'CRITERION':40} {'RESULT':34} VERDICT"] +
                      [f"{a:40} {b:34} {'PASS' if v else 'FAIL'}" for a, b, v in lines])
    fig, _ = page({"Variant": name}, {"Overall": "PASS" if all(ok.values()) else "FAIL",
                                       "Filter only 45 / 55": f"{n['img_filter'][0]:.1f} / {n['img_filter'][1]:.1f} dB"},
                  "Verdict of this variant against every limit. The choice between passing variants is made by "
                  "comparing the four reports (MER, margins, part count, sensitivity).", None)
    fig.text(0.04, 0.80, table, family="monospace", fontsize=8, va="top", linespacing=1.8)
    return fig


PAGES = [("F-01", "Method, chain and part values", page_method),
         ("F-02", "Filter response and image rejection", page_response),
         ("F-03", "Ripple and group delay in the channel", page_channel),
         ("F-04", "EN 300 429 Annex A, whole chain", page_annex),
         ("F-05", "Tolerance Monte Carlo", page_monte_carlo),
         ("F-06", "Whole chain at the BNC: spectrum, constellation", page_chain),
         ("F-07", "Verdict", page_verdict)]


def build_filter_reports(output_dir: Path, variants=None) -> Path:
    """Write Filter_<variant>.pdf for every board variant into the next version folder; return it."""
    r = _pipeline.run_ideal_reference_pipeline()
    fpga = _pipeline.run_bit_true_fpga_pipeline()
    engine = _engine.SweepEngine(r, fpga)
    base = {"engine": engine}
    study = s15.lc_variant_study(base)
    folder = _context.next_version_dir(output_dir, False)
    stamp = _context.run_stamp(folder.name)
    visualization.apply_plot_style()
    failed = []
    for name in variants or params.RECON_LC_VARIANTS:
        row = study[name]
        d = {**base, "lc": row["lc"], "row": row, "nominal": row["nominal"], "chain": row["chain"],
             "hw_mer": row["hw_mer"], "mc": monte_carlo(base, row["lc"]["values"])}
        safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
        with matplotlib.rc_context({"figure.constrained_layout.use": False}), \
                PdfPages(folder / f"Filter_{safe}.pdf") as pdf:
            for number, title, make in PAGES:
                def page(parameters, values, caption, grid, _n=number, _t=title):
                    return _page.new_page(_n, f"Filter {name}", _t, stamp, parameters, values, caption, grid)
                try:
                    fig = make(d, name, page)
                except Exception as error:
                    failed.append((name, number, repr(error)))
                    fig, _ = page({}, {"ERROR": type(error).__name__}, f"Page generation failed: {error}", None)
                pdf.savefig(fig)
                plt.close(fig)
        print(f"  {name}: {folder / f'Filter_{safe}.pdf'}")
    for f in failed:
        print("  PAGE ERROR", f)
    print(f"Filter reports saved: {folder}  ({len(failed)} page errors)")
    return folder
