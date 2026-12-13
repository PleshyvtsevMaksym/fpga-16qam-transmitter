"""Reporting: one figure style for every group, report.md and results.json per measurement group."""

import json
import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from analysis import LEVELS

matplotlib.use("Agg")
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
NOT_MEASURED = "Not Measured"
NOT_APPLICABLE = "Not Applicable"
NOT_AVAILABLE = "Not Available"
A_NOT_MEASURED = ("Not Measured: no instrument-native scope measurements in this dataset (on the Digilent setup they "
                  "are unavailable through the SDK; the RIGOL MSO1074Z gives them over SCPI).")
METHOD_NOTES = {                     # text of a method section that has no results
    NOT_MEASURED: "Not Measured: no hardware dataset in this run.",
    NOT_APPLICABLE: "Not Applicable: the method gives no meaningful result for this group.",
    NOT_AVAILABLE: "Not Available: the instrument or function is not available in this setup.",
}

COLORS = {"L1": "tab:green", "L2": "tab:blue", "L3": "tab:orange"}
METHOD_NAMES = {"A": "Direct Hardware Measurements", "B": "Hardware Data and Software Analysis",
                "C": "Software Simulation"}
METHOD_SHORT = {"A": "A: Scope built-in", "B": "B: Scope data + Python", "C": "C: Simulation"}
METHOD_CAPTION = "A = Direct Hardware Measurements, B = Hardware Data and Software Analysis, C = Software Simulation"
FIGURE_INFO = {}                     # file name -> header of the figure (id, title, method, level)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})


# Line style of a level and method: C = solid, B = dashed; the colour belongs to the level
def line_style(level: str, method: str) -> dict:
    return {"color": COLORS[level], "linestyle": "-" if method == "C" else "--",
            "label": f"{LEVELS[level]}, {METHOD_SHORT[method]}"}


# Marker style for scatter plots: C = filled dots, B = hollow circles
def marker_style(level: str, method: str) -> dict:
    if method == "C":
        return {"color": COLORS[level], "s": 3, "marker": "o"}
    return {"facecolors": "none", "edgecolors": COLORS[level], "s": 8, "marker": "o", "linewidths": 0.5}


# Number as text with the given decimals; None = not measured
def fmt(value, decimals: int = 2) -> str:
    if value is None:
        return NOT_MEASURED
    if isinstance(value, str):
        return value
    if value != 0 and abs(value) < 10 ** -decimals:
        return f"{value:.1e}"                # small but not zero: do not print it as 0.00
    return f"{value:.{decimals}f}"


def label_points(axis, x, y, decimals=1, offset=6, color="black") -> None:
    # write the value next to each point
    for x_value, y_value in zip(x, y):
        if y_value is None or not np.isfinite(y_value):
            continue
        axis.annotate(f"{y_value:.{decimals}f}", (x_value, y_value), textcoords="offset points",
                      xytext=(0, offset), ha="center", fontsize=7, color=color)


# Folder of one group inside results/; the files of the previous run are overwritten, so the old ones go first
def group_folder(group: str, title: str, clear: bool = True) -> Path:
    folder = RESULTS_DIR / f"{group}_{title.replace(' ', '_')}"
    folder.mkdir(parents=True, exist_ok=True)
    if not clear:
        return folder
    for old in list(folder.glob("*.png")) + list(folder.glob("*.md")) + list(folder.glob("*.json")):
        old.unlink()
    return folder


# Method line of a figure: simulation alone, or simulation against the scope data
def methods_text(measured: bool) -> str:
    if measured:
        return f"{METHOD_SHORT['C']} vs {METHOD_SHORT['B']}"
    return METHOD_SHORT["C"]


# Header of one figure: id and title, method, level
def figure_header(figure_id: str, title: str, method: str, level: str) -> dict:
    return {"id": figure_id, "title": title, "method": method, "level": level}


# Save a figure as PNG into the group folder and close it; returns the file name
def save_figure(fig, folder: Path, name: str, header: dict | None = None) -> str:
    # 1. Three header lines on top, the method caption at the bottom
    if header is not None:
        fig.suptitle(f"{header['id']}  {header['title']}\nMethod:  {header['method']}\nLevel:  {header['level']}",
                     x=0.01, ha="left", fontsize=10)
        FIGURE_INFO[f"{name}.png"] = header
    fig.text(0.5, 0.005, METHOD_CAPTION, ha="center", va="bottom", fontsize=8, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    # 2. File
    fig.savefig(folder / f"{name}.png", dpi=150)
    plt.close(fig)
    return f"{name}.png"


# Markdown table from column names and rows
def markdown_table(columns: list, rows: list) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = []
        for cell in row:
            cells.append(str(cell))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# JSON cannot hold NumPy numbers or arrays; turn them into plain Python values
def _plain(value):
    if isinstance(value, dict):
        plain = {}
        for key, item in value.items():
            plain[str(key)] = _plain(item)
        return plain
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            items.append(_plain(item))
        return items
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


# Tables and figures of one report section: a table or figure without a section belongs to "comparative"
def section_lines(result: dict, section: str) -> list:
    lines = []
    for table in result["tables"]:
        if table.get("section", "comparative") == section:
            lines += [f"### {table['title']}", "", markdown_table(table["columns"], table["rows"]), ""]
    for figure in result["figures"]:
        if result.get("figure_sections", {}).get(figure, "comparative") == section:
            lines += [f"![{figure}]({figure})", ""]
    return lines


# report.md (chapter 5 template) and results.json of one group; requirement rows come from verification
def write_group(result: dict, folder: Path, requirement_rows: list) -> None:
    # 1. Objective and methodology with the input parameters
    lines = [f"# {result['group']} {result['title']}", "", "## Objective", "", result["objective"], "",
             "Applicable requirements: " + (", ".join(result["requirements"]) or "none"), "", "## Methodology", ""]
    for step in result["methodology"]:
        lines.append(f"- {step}")
    lines += ["", "### Input parameters", ""]
    for key, value in result["inputs"].items():
        lines.append(f"- {key}: {value}")

    # 2. One section per method: its results, or why there are none
    for method in ("A", "B", "C"):
        status = result["methods"].get(method, NOT_APPLICABLE)
        lines += ["", f"## Method {method}: {METHOD_NAMES[method]}", ""]
        note = result.get("method_notes", {}).get(method)
        if note:
            lines += [note, ""]
        elif method == "A" and status == NOT_MEASURED:
            lines += [A_NOT_MEASURED, ""]
        elif status in METHOD_NOTES:
            lines += [METHOD_NOTES[status], ""]
        elif status != "done":
            lines += [status, ""]
        lines += section_lines(result, method)

    # 3. Comparative analysis: the tables and figures that put levels and methods side by side
    lines += ["", "## Comparative Analysis", ""] + section_lines(result, "comparative")

    # 4. Evaluation: requirements, limitations, conclusion
    lines += ["## Evaluation", ""]
    if requirement_rows:
        lines += [markdown_table(["ID", "Target", "Simulation (C)", "Experimental (B)", "Status"], requirement_rows), ""]
    lines += ["### Known measurement limitations", ""]
    for limitation in result["limitations"]:
        lines.append(f"- {limitation}")
    if result.get("conclusions"):
        lines += ["", "### Conclusion", ""]
        for conclusion in result["conclusions"]:
            lines.append(f"- {conclusion}")

    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result["figure_info"] = {}
    for figure in result["figures"]:
        if figure in FIGURE_INFO:
            result["figure_info"][figure] = FIGURE_INFO[figure]
    (folder / "results.json").write_text(json.dumps(_plain(result), indent=1), encoding="utf-8")


# Copy scope screenshots (Method A) of a dataset into the group folder; returns the copied names
def copy_screenshots(dataset: dict | None, names: list, folder: Path) -> list:
    copied = []
    if dataset is None:
        return copied
    for name in names:
        source = dataset["folder"] / name
        if source.exists():
            shutil.copy(source, folder / f"A_{name}")
            copied.append(f"A_{name}")
    return copied
