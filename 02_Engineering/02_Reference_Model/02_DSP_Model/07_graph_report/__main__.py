"""Command line: py -m 07_graph_report [--mode ENGINEERING|SUMMARY|LAB_VALIDATION|FULL]
                                    | --legacy [--major] [--sections 01,03] | --filters"""

import sys
from importlib import import_module

import matplotlib

matplotlib.use("Agg")    # write files only, open no windows

_report = import_module("07_graph_report")
build_report, GRAPHS_DIR = _report.build_report, _report.GRAPHS_DIR    # noqa: E402

if __name__ == "__main__":
    arguments = sys.argv[1:]
    sections = None
    if "--sections" in arguments:
        sections = arguments[arguments.index("--sections") + 1].split(",")
    if "--filters" in arguments:     # one PDF per board filter variant
        import_module("07_graph_report.16_filter_reports").build_filter_reports(GRAPHS_DIR.parent / "Filter_Reports")
    elif "--legacy" in arguments or "--major" in arguments or sections:     # v0.5 figure report
        build_report(GRAPHS_DIR, new_major="--major" in arguments, sections=sections)
    else:
        mode = arguments[arguments.index("--mode") + 1] if "--mode" in arguments else None
        _report.build_engineering_report(mode)
