"""Report 04 build: run the whole model once and save every page as PDF."""

import contextlib
import io
import shutil
from importlib import import_module
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import main
import params
import visualization

_pipeline = import_module("06_pipeline")
run_ideal_reference_pipeline = _pipeline.run_ideal_reference_pipeline
run_bit_true_fpga_pipeline = _pipeline.run_bit_true_fpga_pipeline
print_pipeline_report = _pipeline.print_pipeline_report
print_fixed_point_report = _pipeline.print_fixed_point_report

_context = import_module("07_graph_report.01_report_context")
_page = import_module("07_graph_report.02_report_page")
_engine = import_module("07_graph_report.05_sweep_engine")
config = import_module("07_graph_report.report_config")
SECTION_MODULES = {
    "01": ("01", "IDEAL REFERENCE", "07_graph_report.10_section_01_ideal"),
    "02": ("02", "BIT-TRUE FPGA", "07_graph_report.11_section_02_fpga"),
    "03": ("03", "PHYSICAL DAC", "07_graph_report.12_section_03_dac"),
    "04": ("04", "ANALOG OUTPUT", "07_graph_report.13_section_04_analog"),
    "05": ("05", "VIRTUAL INSTRUMENTS", "07_graph_report.14_section_05_instruments"),
    "FINAL": ("FINAL", "COMPLETE SYSTEM", "07_graph_report.15_section_final"),
}
apply_zero_order_hold = import_module("03_physical_dac").apply_zero_order_hold


def collect_data(nsd_sweep: bool = True) -> dict:
    """
    Run 01 -> 05 and the EVM sweep with the values from params.

    Parameters
    ----------
    nsd_sweep : bool
        Run the EVM-vs-NSD sweep of main.py (only the legacy pages 03 / FINAL use it).

    Returns
    -------
    dict
        Every signal and measurement the report pages need.
    """

    # 1. Model chain (same calls as main.py)
    r = run_ideal_reference_pipeline()
    fpga = run_bit_true_fpga_pipeline() if main.USE_FIXED_POINT_FPGA else r
    dac, analog = main.run_hardware(fpga)
    fs_a, full_scale = dac["analog_sampling_rate"], dac["full_scale"]
    meas = main.measure(analog["output"], r, fs_a, analog["full_scale"])

    # 2. Ideal DAC: the ideal IF held on the analog grid (no DAC errors),
    #    also the reference for gain / phase / delay of the analyzer
    ideal_held = apply_zero_order_hold(r["if_samples"], params.ANALOG_OVERSAMPLING)
    ideal_sync = main.measure(ideal_held, r, fs_a, full_scale)["sync"]

    # 3. EVM sweep and the sweep engine (shared cache for every study page)
    measured, theory = main.evm_nsd_sweep(fpga, r) if nsd_sweep else (None, None)
    engine = _engine.SweepEngine(r, fpga)

    return {
        "r": r, "fpga": fpga, "dac": dac, "analog": analog, "tx": analog["output"],
        "tx_full_scale": analog["full_scale"], "meas": meas,
        "ideal_sync": ideal_sync, "ideal_held": ideal_held,
        "sweep_x": main.EVM_NSD_SWEEP, "sweep_measured": measured, "sweep_theory": theory,
        "fs_a": fs_a, "m": params.ANALOG_OVERSAMPLING, "full_scale": full_scale,
        "rbw": params.SPECTRUM_RBW_HZ, "fc": params.IF_FREQUENCY,
        "half_band": (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE / 2,
        "start": len(r["rrc_coefficients"]),
        "engine": engine,
        "base": engine.point(),
    }


def terminal_report(data: dict) -> str:
    """
    Text of the terminal report (01, 02 and the transmitter output).

    Parameters
    ----------
    data : dict
        Output of collect_data().

    Returns
    -------
    str
        The report as printed by main.py.
    """

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        print_pipeline_report(data["r"])
        if main.USE_FIXED_POINT_FPGA:
            print_fixed_point_report(data["fpga"]["fixed_point"])
        sync, ideal = data["meas"]["sync"], data["ideal_sync"]
        print(f"EVM at the transmitter output: {data['meas']['evm_percent']:.2f} %")
        print(f"Hardware: {main.hardware_label()}")
        main.print_electrical_report(data["dac"]["electrical"], data["analog"])
        print(f"Analyzer vs ideal: gain {sync['gain'] / ideal['gain']:.4f}, "
              f"phase {sync['phase_deg'] - ideal['phase_deg']:+.3f} deg")
    return output.getvalue()


def plan(sections=None) -> list:
    """
    Report page plan in signal-chain order with the final figure numbers.

    Parameters
    ----------
    sections : list of str or None
        Section keys to include ("01" ... "05", "FINAL"); None = report_config.SECTIONS.

    Returns
    -------
    list of (number, section title, module, title, page function)
    """

    entries = []
    for key in sections or config.SECTIONS:
        prefix, name, module_name = SECTION_MODULES[key]
        for index, (module, title, function) in enumerate(import_module(module_name).PAGES, 1):
            entries.append((f"{prefix}-{index:02d}", name, module, title, function))
    return entries


def _index_columns(entries) -> list[str]:
    """Figure index as three text columns."""
    lines, section = [], None
    for number, name, module, title, _ in entries:
        if name != section:
            lines += ([""] if lines else []) + [f"{number.split('-')[0]}  {name}"]
            section = name
        lines.append(f"  {number}  {module} — {title}"[:78])
    per = -(-len(lines) // 3)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def build_report(output_dir: Path, new_major: bool, sections=None) -> Path:
    """
    Save one PDF per page, the combined report, the terminal report and params.

    Parameters
    ----------
    output_dir : Path
        Folder that holds the version folders (results/DSP_Graphs).
    new_major : bool
        True starts a new major version (v1.0, v2.0, ...).
    sections : list of str or None
        Sections to build; None = report_config.SECTIONS.

    Returns
    -------
    Path
        The version folder that was written.
    """

    # 1. Run the model
    print("Running the model (01 ... 05) ...")
    data = collect_data()
    entries = plan(sections)

    # 2. Version folder and stamp
    folder = _context.next_version_dir(output_dir, new_major)
    version = folder.name
    stamp = _context.run_stamp(version)
    pages_dir = folder / "pages"
    pages_dir.mkdir()

    # 3. Pages: configuration, index, figures; one PDF each and one combined PDF
    visualization.apply_plot_style()
    failed = []
    with matplotlib.rc_context({"figure.constrained_layout.use": False}), \
            PdfPages(folder / f"DSP_Report_{version}.pdf") as combined:
        front = [
            _page.text_page("00-01", "Baseline configuration", stamp,
                            _context.parameter_columns(), 7.4),
            _page.text_page("00-02", f"Figure index ({len(entries)} figures)", stamp,
                            _index_columns(entries), 5.6),
            _page.text_page("00-03", "Parameter sources (tags in params.py)", stamp,
                            _context.source_columns(), 4.6),
        ]
        for fig in front:
            combined.savefig(fig)
            plt.close(fig)
        for number, _, module, title, make_page in entries:
            def page(parameters, values, caption, grid, _n=number, _m=module, _t=title):
                return _page.new_page(_n, _m, _t, stamp, parameters, values, caption, grid)
            try:
                fig = make_page(data, page)
            except Exception as error:          # a broken page must not stop the report
                failed.append((number, title, repr(error)))
                fig, _ = page({}, {"ERROR": type(error).__name__}, f"Page generation failed: {error}",
                              None)
            name = f"{number}_{module}_{title}".replace(" ", "_").replace("/", "-")
            name = "".join(ch for ch in name if ch.isalnum() or ch in "_-.+")[:80]
            if config.SAVE_SINGLE_PAGES:
                fig.savefig(pages_dir / f"{name}.pdf")
            combined.savefig(fig)
            plt.close(fig)
            print(f"  {number}  {module} — {title}")

    # 4. Traceability: terminal report, invalid sweep points and the exact params.py
    engine = data["engine"]
    invalid = "\n".join(f"  {what}: {why}" for what, why in engine.invalid) or "  none"
    errors = "\n".join(f"  {n} {t}: {e}" for n, t, e in failed) or "  none"
    (folder / "terminal_report.txt").write_text(
        f"{stamp}\n\n{terminal_report(data)}\nPages: {len(entries) + len(front)}, hardware runs: {engine.runs}\n"
        f"Invalid sweep points (skipped):\n{invalid}\nPage errors:\n{errors}\n", encoding="utf-8")
    shutil.copy(Path(params.__file__), folder / "params_snapshot.py")
    (folder / "Parameter_Sources.md").write_text(_context.source_markdown(), encoding="utf-8")
    shutil.copy(Path(config.__file__), folder / "report_config_snapshot.py")

    print(f"Report saved: {folder}  ({len(entries) + len(front)} pages, {len(failed)} page errors)")
    return folder
