"""
Engineering report v0.6 — page plans per mode and the build (PDF + exports).

    ENGINEERING     main report, about 35 pages (default of py main.py)
    SUMMARY         4-5 pages: architecture, numbers, requirements, waveform, decisions
    LAB_VALIDATION  what the lab needs: numbers, requirements, spectrum, waveform, instruments, model vs lab
    FULL            ENGINEERING + the detailed v0.5 research pages as appendix

Output: results/DSP_Engineering_Report/runNNN_<date>/DSP_Engineering_Report_<version>[_<mode>].pdf
"""

import re
import time
from datetime import datetime
from importlib import import_module
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import params
import visualization

cfg = import_module("07_graph_report.report_config")
_ctx = import_module("07_graph_report.01_report_context")
_page = import_module("07_graph_report.02_report_page")
_build = import_module("07_graph_report.04_build_report")
C = import_module("07_graph_report.20_eng_core")
PA = import_module("07_graph_report.21_eng_pages_a")
PB = import_module("07_graph_report.22_eng_pages_b")
X = import_module("07_graph_report.23_eng_export")

REPORT_DIR = _ctx.MODEL_DIR.parent / "results" / "DSP_Engineering_Report"
MODES = ("ENGINEERING", "SUMMARY", "LAB_VALIDATION", "FULL")

SECTIONS = {
    "00": "EXECUTIVE SUMMARY", "01": "DIGITAL SIGNAL DESIGN", "02": "FPGA IMPLEMENTATION",
    "03": "DAC", "04": "ANALOG BOARD", "05": "SYSTEM PERFORMANCE", "06": "VERIFICATION",
    "07": "CONCLUSIONS",
}

# (key, section, module, title, page function)
PAGES = [
    ("arch", "00", "Executive Summary", "Architecture and configuration", PA.page_00_architecture),
    ("summary", "00", "Executive Summary", "Numerical summary", PA.page_00_summary),
    ("req", "00", "Executive Summary", "Requirements and verification status", PA.page_00_requirements),
    ("run", "00", "Executive Summary", "Run information and revision comparison", PA.page_00_run),
    ("signal", "01", "Digital Signal", "16-QAM signal generation", PA.page_01_signal),
    ("rrc", "01", "Digital Signal", "RRC filter design", PA.page_01_rrc),
    ("rrc_grid", "01", "Digital Signal", "RRC optimisation: roll-off x span", PA.page_01_rrc_grid),
    ("rrc_trade", "01", "Digital Signal", "RRC span: quality vs FPGA cost and latency", PA.page_01_rrc_tradeoff),
    ("rates", "01", "Digital Signal", "Operating frequency and sample-rate selection", PA.page_01_rates),
    ("fixed", "02", "FPGA", "Fixed-point datapath", PA.page_02_fixed_point),
    ("dds", "02", "FPGA", "DDS / NCO word widths", PA.page_02_dds),
    ("output", "02", "FPGA", "Output format and DAC interface", PA.page_02_output),
    ("feas", "02", "FPGA", "Implementation feasibility (ESTIMATED)", PA.page_02_feasibility),
    ("static", "03", "DAC", "Resolution, back-off, harmonics", PA.page_03_static),
    ("clock", "03", "DAC", "Clock jitter and phase noise", PA.page_03_clock),
    ("dyn", "03", "DAC", "Output dynamics, images, noise", PA.page_03_dynamics),
    ("elec", "03", "DAC", "Electrical interface I_FS x R_IV", PA.page_03_electrical),
    ("tone", "03", "DAC", "Single-tone metrics vs datasheet", PA.page_03_tone),
    ("board", "04", "Analog Board", "Board blocks and model coverage", PB.page_04_board),
    ("filter", "04", "Analog Board", "Reconstruction filter selection", PB.page_04_filter),
    ("lc", "04", "Analog Board", "Filter re-design (cut-off) and cable", PB.page_04_lc_redesign),
    ("tol", "04", "Analog Board", "Component tolerances (Monte Carlo)", PB.page_04_tolerance),
    ("spec", "05", "System", "End-to-end spectrum (absolute units)", PB.page_05_spectrum),
    ("wave", "05", "System", "Final waveform and constellation", PB.page_05_waveform),
    ("budget", "05", "System", "Reference planes and impairment budget", PB.page_05_budget),
    ("dep_dig", "05", "System", "Dependencies: digital, clock, rates", PB.page_05_dep_digital),
    ("dep_hw", "05", "System", "Dependencies: DAC, board, cable", PB.page_05_dep_hardware),
    ("sens", "05", "System", "Sensitivity: range, local, tolerance", PB.page_05_sensitivity),
    ("annex", "06", "Verification", "EN 300 429 Annex A clauses", PB.page_06_annex),
    ("limits", "06", "Verification", "Design limits and maximum rate", PB.page_06_limits),
    ("inst", "06", "Verification", "Virtual instruments and their limits", PB.page_06_instruments),
    ("lab", "06", "Verification", "Model vs laboratory measurement", PB.page_06_lab),
    ("par_dig", "07", "Conclusions", "Parameter table: digital, clock, rates", PB.page_07_params_digital),
    ("par_hw", "07", "Conclusions", "Parameter table: DAC, board, cable", PB.page_07_params_hardware),
    ("dec", "07", "Conclusions", "Decisions, open issues, audit findings", PB.page_07_decisions),
]

MODE_PAGES = {
    "ENGINEERING": [p[0] for p in PAGES],
    "FULL": [p[0] for p in PAGES],
    "SUMMARY": ["arch", "summary", "req", "wave", "dec"],
    "LAB_VALIDATION": ["arch", "summary", "req", "spec", "wave", "annex", "inst", "lab"],
}

# legacy pages of blocks that are not on the board / not effective with the fitted LC ladder
INACTIVE_LEGACY = [("module", "Output Stage"), ("module", "Analog Noise"), ("title", "Cutoff sweep"),
                   ("title", "Heatmap order x cutoff")]


def _legacy_inactive(module, title):
    if not params.OUTPUT_BUFFER_ENABLED and module in ("Output Stage", "Analog Noise"):
        return True
    if params.RECON_LC_VARIANT is not None and (title.startswith("Cutoff sweep") or
                                                 title.startswith("Heatmap order x cutoff")):
        return True
    return False


def plan(mode=None):
    """
    Page plan of one mode: list of (number, section title, module, title, function, key).

    Numbers are given per section in plan order, so the index always matches the pages.
    """
    mode = (mode or cfg.REPORT_MODE).upper()
    if mode not in MODES:
        raise ValueError(f"Unknown REPORT_MODE {mode}; use one of {MODES}")
    keys = MODE_PAGES[mode]
    out, count = [], {}
    for key, sec, module, title, fn in PAGES:
        if key not in keys:
            continue
        count[sec] = count.get(sec, 0) + 1
        out.append((f"{sec}-{count[sec]:02d}", SECTIONS[sec], module, title, fn, key))
    if mode == "FULL" or cfg.INCLUDE_DEBUG_PLOTS:
        for prefix, name, module_name in _build.SECTION_MODULES.values():
            n = 0
            for module, title, fn in import_module(module_name).PAGES:
                if not cfg.INCLUDE_INACTIVE_BLOCKS and _legacy_inactive(module, title):
                    continue
                n += 1
                out.append((f"A{prefix}-{n:02d}", f"APPENDIX {prefix} {name}", module, title, fn, "legacy"))
    return out


def skipped_legacy():
    """Legacy pages left out because their block is inactive (listed on the run page)."""
    out = []
    if cfg.INCLUDE_INACTIVE_BLOCKS:
        return out
    for _, _, module_name in _build.SECTION_MODULES.values():
        for module, title, _ in import_module(module_name).PAGES:
            if _legacy_inactive(module, title):
                out.append(f"{module}: {title}")
    return out


def index_columns(entries):
    """Contents of the report as two text columns."""
    lines, section = [], None
    for number, name, module, title, *_ in entries:
        if name != section:
            lines += ([""] if lines else []) + [f"{name}"]
            section = name
        lines.append(f"  {number}  {title}"[:92])
    per = -(-len(lines) // 2)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def next_run_dir(base=None):
    """results/DSP_Engineering_Report/runNNN_<date> (NNN one above the highest existing run)."""
    base = Path(base or REPORT_DIR)
    base.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for p in base.iterdir() if (m := re.match(r"run(\d+)_", p.name))]
    folder = base / f"run{(max(nums) + 1 if nums else 1):03d}_{datetime.now():%Y-%m-%d}"
    folder.mkdir()
    return folder


def prepare(data, mode):
    """Analysis needed by the pages of this mode (studies, Monte Carlo, requirements)."""
    full = mode in ("ENGINEERING", "FULL")
    studies = full and cfg.INCLUDE_PARAMETER_SWEEPS
    C.collect_engineering(data, studies=studies)
    data["skipped"] = [] if studies else ["parameter studies (mode / INCLUDE_PARAMETER_SWEEPS)"]
    data["eng"]["requirements"] = C.requirement_rows(data)
    if full and cfg.INCLUDE_TOLERANCE_ANALYSIS:
        print(f"  engineering: system Monte Carlo ({cfg.MC_SYSTEM_RUNS} boards) ...")
        data["eng"]["mc"] = C.system_monte_carlo(data["engine"])
        print("  engineering: LC Monte Carlo per filter variant ...")
        data["eng"]["lc_mc"] = {n: C.lc_monte_carlo_stats(data, n) for n in params.RECON_LC_VARIANTS}
    else:
        data["skipped"].append("tolerance Monte Carlo (mode / INCLUDE_TOLERANCE_ANALYSIS)")
    data["skipped"] += [f"legacy page (inactive block): {s}" for s in skipped_legacy()] if mode == "FULL" else []
    return data


def build_engineering_report(mode=None, output_dir=None, data=None):
    """
    Run the model, the studies and the exports, and write the engineering report.

    Parameters
    ----------
    mode : str or None
        ENGINEERING, SUMMARY, LAB_VALIDATION or FULL; None = report_config.REPORT_MODE.
    output_dir : Path or None
        Parent of the run folders; None = results/DSP_Engineering_Report.
    data : dict or None
        Precomputed collect_data() result (tests); None = run the model.

    Returns
    -------
    Path
        The PDF that was written.
    """
    mode = (mode or cfg.REPORT_MODE).upper()
    entries = plan(mode)
    started = datetime.now()
    t0 = time.time()
    print(f"DSP Engineering Report {cfg.REPORT_VERSION}, mode {mode}: running the model ...")
    if data is None:
        data = _build.collect_data(nsd_sweep=any(e[5] == "legacy" for e in entries))
    prepare(data, mode)
    folder = next_run_dir(output_dir)
    info = X.run_info(data, mode, started)
    data["run_info"] = info
    if cfg.INCLUDE_REVISION_COMPARISON:
        partial = {"report_version": cfg.REPORT_VERSION, "mode": mode, "baseline": X._metrics(data["base"]),
                   "params": X.params_dict()}
        data["revision"] = X.revision_comparison(partial, folder)
    stamp = f"{cfg.REPORT_VERSION} {mode}  |  {started:%Y-%m-%d %H:%M}  |  commit {_ctx.git_state()}"
    suffix = "" if mode == "ENGINEERING" else f"_{mode}"
    pdf_path = folder / f"DSP_Engineering_Report_{cfg.REPORT_VERSION}{suffix}.pdf"
    failed = []
    visualization.apply_plot_style()
    with matplotlib.rc_context({"figure.constrained_layout.use": False}), PdfPages(pdf_path) as pdf:
        fig = _page.text_page("Contents", f"DSP Engineering Report {cfg.REPORT_VERSION} — {mode} "
                              f"({len(entries) + 1} pages)", stamp, index_columns(entries), 6.6)
        fig.text(0.04, 0.05, "All values are SIMULATION RESULTS of the DSP reference model (no laboratory data unless "
                 "page 06-04 says so). Evidence levels: MODEL, DATASHEET, ESTIMATED, ASSUMPTION, UNVERIFIED, "
                 "SYNTHESIS, MEASURED.", fontsize=7.5, color="0.3")
        pdf.savefig(fig)
        plt.close(fig)
        for number, _, module, title, make_page, key in entries:
            def page(parameters, values, caption, grid, _n=number, _m=module, _t=title):
                return _page.new_page(_n, _m, _t, stamp, parameters, values, caption, grid)
            try:
                fig = make_page(data, page)
            except Exception as error:      # a broken page must not stop the report
                failed.append((number, title, repr(error)))
                plt.close("all")
                fig, _ = page({}, {"ERROR": type(error).__name__}, f"Page generation failed: {error}", None)
            pdf.savefig(fig)
            plt.close(fig)
            print(f"  {number}  {module} — {title}")
    terminal = _build.terminal_report(data)
    errors = "\n".join(f"  {n} {t}: {e}" for n, t, e in failed) or "  none"
    invalid = "\n".join(f"  {w}: {r}" for w, r in data["engine"].invalid) or "  none"
    text = (f"{stamp}\n\n{terminal}\nPages: {len(entries) + 1}, hardware runs: {data['engine'].runs}, "
            f"time {time.time() - t0:.0f} s\nInvalid sweep points (skipped):\n{invalid}\nSkipped:\n"
            + ("\n".join(f"  {s}" for s in data.get("skipped", [])) or "  none")
            + f"\nPage errors:\n{errors}\n")
    if cfg.EXPORT_NUMERICAL_RESULTS:
        X.export_all(data, folder, mode, info, text)
    else:
        (folder / "terminal_report.txt").write_text(text, encoding="utf-8")
    print(f"Report saved: {pdf_path}  ({len(entries) + 1} pages, {len(failed)} page errors, "
          f"{time.time() - t0:.0f} s)")
    return pdf_path
