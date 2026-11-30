"""
Engineering report v0.6 (default of py main.py):

    py -m 07_graph_report                       -> results/DSP_Engineering_Report/runNNN_<date>/
    py -m 07_graph_report --mode SUMMARY        -> ENGINEERING | SUMMARY | LAB_VALIDATION | FULL

Legacy figure report (v0.5 layout, one section per model block):

    py -m 07_graph_report --legacy [--major] [--sections 01,03]

Legacy report: save every figure of the model as a separate PDF page with the run
parameters, measured values and a description, into versioned folders.

    py -m 07_graph_report            -> results/DSP_Graphs/v0.N (next minor version)
    py -m 07_graph_report --major    -> results/DSP_Graphs/vN.0 (next major version)

main.py only shows the figures; this command only writes the report.
"""

from importlib import import_module

_build = import_module("07_graph_report.04_build_report")
build_report = _build.build_report
collect_data = _build.collect_data
GRAPHS_DIR = import_module("07_graph_report.01_report_context").GRAPHS_DIR


def build_engineering_report(mode=None, output_dir=None, data=None):
    """Engineering report v0.6 (see 24_eng_build.build_engineering_report)."""
    return import_module("07_graph_report.24_eng_build").build_engineering_report(mode, output_dir, data)
