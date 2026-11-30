"""Report 02 page: A4 landscape page with header, relevant parameters, graphs, measured values and caption."""

import textwrap

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

PAGE_SIZE = (11.69, 8.27)       # A4 landscape, inches
PLOT_RECT = (0.075, 0.175, 0.70, 0.82)     # left, bottom, right, top of the graph area
VALUES_TITLE = "SIMULATION RESULTS"        # model predictions, never lab measurements (v0.6 audit A-08)


COLUMN_CHARS = 44   # characters that fit one parameter column


def _columns(items: dict, num_columns: int) -> list[str]:
    """Split {"name": "value"} into text columns of aligned lines."""
    lines = [(name, value) for name, value in items.items()]
    per_column = max(1, -(-len(lines) // num_columns))
    columns = []
    for start in range(0, len(lines), per_column):
        chunk = lines[start:start + per_column]
        width = max(len(name) for name, _ in chunk)
        room = max(12, COLUMN_CHARS - width - 2)
        rows = []
        for name, value in chunk:
            parts = textwrap.wrap(str(value), room) or [""]
            rows.append(f"{name:<{width}}  {parts[0]}")
            rows += [f"{'':<{width}}  {part}" for part in parts[1:]]
        columns.append("\n".join(rows))
    return columns


def new_page(
    number: str,
    module: str,
    title: str,
    stamp: str,
    parameters: dict,
    values: dict | None,
    caption: str,
    grid: tuple | None
):
    """
    Create one report page and return it with its empty plot axes.

    Layout: header (number, module, title, stamp), relevant parameters band,
    graph area (left, rows x columns of axes), SIMULATION RESULTS (right),
    fixed caption (bottom).

    Parameters
    ----------
    number : str
        Figure number in chain order, e.g. "04-07".
    module : str
        Model block, e.g. "Reconstruction Filter".
    title : str
        What the graph shows, e.g. "EVM vs Cutoff Frequency".
    stamp : str
        Version, date and commit (run_stamp).
    parameters : dict
        Parameters relevant to this graph, {"name": "value with unit"}.
    values : dict or None
        Measured values, {"name": "value with unit"}; None = written later (write_values).
    caption : str
        Fixed 1 ... 3 sentence description: what is plotted, what is varied,
        what the parameter controls.
    grid : tuple or None
        (rows, columns) of axes in the graph area; None = no axes (custom layout in PLOT_RECT).

    Returns
    -------
    fig, axes
        The page and its list of axes (row by row).
    """

    fig = plt.figure(figsize=PAGE_SIZE, layout="none")

    # 1. Header
    fig.text(0.04, 0.965, f"{number}   {module} — {title}", fontsize=12.5, weight="bold",
             va="center")
    fig.text(0.96, 0.965, stamp, fontsize=7.2, color="0.35", ha="right", va="center")
    fig.add_artist(Line2D([0.04, 0.96], [0.943, 0.943], color="0.2", linewidth=0.8))

    # 2. Relevant parameters (up to four columns)
    fig.text(0.04, 0.932, "PARAMETERS", fontsize=7, weight="bold", va="top", color="0.25")
    for index, column in enumerate(_columns(parameters, 4)):
        fig.text(0.115 + index * 0.215, 0.932, column, fontsize=6.6, family="monospace",
                 va="top", linespacing=1.3)
    fig.add_artist(Line2D([0.04, 0.96], [0.858, 0.858], color="0.75", linewidth=0.6))

    # 3. Graph area (grid None: the page function places its own axes in PLOT_RECT)
    axes = []
    if grid is not None:
        rows, cols = grid
        left, bottom, right, top = PLOT_RECT
        spec = GridSpec(rows, cols, figure=fig, left=left, bottom=bottom, right=right,
                        top=top - 0.035, hspace=0.55 if rows > 1 else 0.2,
                        wspace=0.45 if cols > 1 else 0.2)
        axes = [fig.add_subplot(spec[r, c]) for r in range(rows) for c in range(cols)]

    # 4. Simulation results (also filled later with write_values); a full-width text page
    #    (no grid, no values) gets no results box
    if values is not None or grid is not None:
        fig.text(0.775, 0.84, VALUES_TITLE, fontsize=8.5, weight="bold", va="top")
    if values:
        write_values(fig, values)

    # 5. Caption
    fig.add_artist(Line2D([0.04, 0.96], [0.1, 0.1], color="0.75", linewidth=0.6))
    fig.text(0.04, 0.088, textwrap.fill(caption, 180), fontsize=7.8, va="top", linespacing=1.35)

    return fig, axes


VALUE_NAME_CHARS = 20      # longer names get their own line
VALUE_LINE_CHARS = 43      # longer values wrap (fits 0.775 ... 0.97 of the page at 6.3 pt)


def write_values(fig, values: dict):
    """
    Write the SIMULATION RESULTS lines of a page (computed by the page function).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Page from new_page.
    values : dict
        {"name": "value with unit"}, at most about 30 lines.
    """

    width = min(max((len(name) for name in values), default=0), VALUE_NAME_CHARS)
    size = 7.2 if width + max((len(str(v)) for v in values.values()), default=0) <= 36 else 6.3
    room = max(VALUE_LINE_CHARS - width - 2, 12)
    lines = []
    for name, value in values.items():
        name = str(name)
        if len(name) > width:
            lines.append(name)
            name = ""
        parts = textwrap.wrap(str(value), room) or [""]
        lines.append(f"{name:<{width}}  {parts[0]}")
        lines += [f"{'':<{width}}    {part}" for part in parts[1:]]
    fig.text(0.775, 0.81, "\n".join(lines), fontsize=size, family="monospace", va="top",
             linespacing=1.45)


def text_page(number: str, title: str, stamp: str, columns: list[str], font_size: float):
    """
    Page that holds only monospace text columns (configuration, figure index).

    Parameters
    ----------
    number : str
        Page number, e.g. "00-01".
    title : str
        Page title.
    stamp : str
        Version, date and commit.
    columns : list of str
        Text columns, left to right.
    font_size : float
        Font size of the columns.

    Returns
    -------
    matplotlib.figure.Figure
        The page.
    """

    fig = plt.figure(figsize=PAGE_SIZE, layout="none")
    fig.text(0.04, 0.965, f"{number}   {title}", fontsize=12.5, weight="bold", va="center")
    fig.text(0.96, 0.965, stamp, fontsize=7.2, color="0.35", ha="right", va="center")
    fig.add_artist(Line2D([0.04, 0.96], [0.943, 0.943], color="0.2", linewidth=0.8))
    width = 0.92 / max(1, len(columns))
    for index, column in enumerate(columns):
        fig.text(0.04 + index * width, 0.92, column, fontsize=font_size, family="monospace",
                 va="top", linespacing=1.35)
    return fig
