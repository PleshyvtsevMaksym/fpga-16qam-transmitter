"""Report 06 plot tools: consistent sweep plots, heatmaps, PSD axes and measured-value summaries."""

from importlib import import_module

import matplotlib
import matplotlib.ticker
import numpy as np
from matplotlib.patches import Rectangle

import params

_inst = import_module("05_measurement_instruments")

# Okabe-Ito colours (colour-blind safe), black = reference / ideal
IDEAL = "#000000"
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#999999"
CYCLE = [BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, IDEAL, GREY]

EVM_TARGET = import_module("07_graph_report.report_config").EVM_TARGET_PCT           # % = MER 28.2 dB (EN 300 429, SYS-012)
ACLR_TARGET = params.ACLR_TARGET_DB
MER_METHOD = ("MER per TR 101 290 6.9.2: timing + gain/phase corrected; offset, AI, QE not corrected; "
              "no equaliser; data-aided reference")                      # DSP-004
EVM_LABEL = f"{EVM_TARGET:.1f} % target (MER {params.MER_TARGET_DB:g} dB)"


def fmt(value, unit="", digits=3):
    """Number with unit, '-' for None / NaN."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{value:.{digits}g} {unit}".strip()


def evm_text(evm, digits=3):
    """EVM_avg with EVM_TR = EVM_avg / sqrt(1.8) (TR 101 290 Annex C.1) and MER, for value boxes (DSP-003)."""
    if evm is None or not np.isfinite(evm):
        return "-"
    return f"{evm:.{digits}f} % (TR {evm / np.sqrt(1.8):.{digits}f} %, MER {-20 * np.log10(evm / 100):.1f} dB)"


def in_band(bandwidth_hz):
    """Noise bandwidth written next to an SNR value (TR 101 290 6.7, DSP-006)."""
    return f"in {bandwidth_hz / 1e6:.4g} MHz"


def mhz(f):
    return f"{f / 1e6:g} MHz"


def psd(samples, sampling_rate, full_scale, rbw=None):
    """Spectrum-analyzer PSD: frequency in MHz, PSD in dBFS/Hz."""
    f, p = _inst.compute_psd(samples, sampling_rate, rbw or params.SPECTRUM_RBW_HZ, full_scale)
    return f / 1e6, p


def psd_axes(ax, title, low=None, high=None, xlim=None, unit="dBFS/Hz"):
    ax.set_title(title)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(f"PSD ({unit})")
    if low is not None:
        ax.set_ylim(low, high)
    if xlim is not None:
        ax.set_xlim(*xlim)


def mark_baseline(ax, x, label="baseline", vertical=True):
    if x is None:
        return
    if vertical:
        ax.axvline(x, color=GREY, linestyle="--", linewidth=0.9, label=label)
    else:
        ax.axhline(x, color=GREY, linestyle="--", linewidth=0.9, label=label)


def mark_target(ax, value, label, horizontal=True):
    """Target line; if outside the data range, a note instead (axis not stretched)."""
    low, high = ax.get_ylim() if horizontal else ax.get_xlim()
    if low <= value <= high:
        (ax.axhline if horizontal else ax.axvline)(value, color=VERMILION, linestyle=":",
                                                   linewidth=1.1, label=label)
    else:
        where = "above" if value > high else "below"
        ax.text(0.98, 0.03, f"{label}: {where} axis", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, color=VERMILION,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))


def plot_sweep(ax, x, y, *, label=None, color=BLUE, marker="o", baseline=None,
               target=None, target_label=None, xlabel="", ylabel="", title="",
               logx=False, logy=False, linestyle="-"):
    """
    One sweep curve with baseline marker, threshold line and invalid points shown as x.

    Parameters
    ----------
    ax : Axes
    x, y : array
        Parameter values and metric values (NaN = invalid / skipped point).
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ax.plot(x, y, marker=marker, markersize=3.5, color=color, label=label, linestyle=linestyle)
    if logx:
        ax.set_xscale("log")
        xs = np.asarray(x, dtype=float)
        if xs.size <= 6 and np.all(xs > 0) and xs.max() / xs.min() < 100:
            ax.set_xticks(xs, [fmt(v) for v in xs])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if logy:
        ax.set_yscale("log")
    bad = ~np.isfinite(y)
    if np.any(bad) and np.any(~bad):
        low = np.nanmin(y)
        ax.plot(x[bad], np.full(bad.sum(), low), "x", color=VERMILION, markersize=6,
                label="invalid (skipped)")
    if baseline is not None:
        mark_baseline(ax, baseline)
    tidy_y(ax, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if target is not None:
        mark_target(ax, target, target_label or "target")
    return ax


def tidy_y(ax, values, min_span_fraction=0.02):
    """No offset notation; a nearly constant curve gets a span of at least 2 % of its level."""
    if ax.get_yscale() != "linear":
        return
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size:
        centre, span = (v.max() + v.min()) / 2, v.max() - v.min()
        need = max(abs(centre) * min_span_fraction, 1e-12)
        if span < need:
            ax.set_ylim(centre - need, centre + need)
        else:
            ax.set_autoscaley_on(True)
            ax.relim()
            ax.autoscale_view(scalex=False)


def twin(ax, x, y, ylabel, label, color=VERMILION, marker="s", loc="center right"):
    """Second y axis with one dashed curve (no offset notation)."""
    other = ax.twinx()
    other.plot(x, y, marker=marker, linestyle="--", color=color, markersize=3, label=label)
    other.set_ylabel(ylabel)
    other.grid(False)
    tidy_y(other, y)
    other.legend(fontsize=6.5, loc=loc)
    return other


def legend(ax, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=6.5, **kwargs)


def heatmap(ax, z, x_labels, y_labels, *, title, xlabel, ylabel, unit, fmt_cell="{:.1f}",
            baseline=None, cmap="viridis", fig=None, reverse=False):
    """
    Annotated heatmap; NaN cells hatched as invalid, baseline cell boxed.

    Parameters
    ----------
    z : 2D array
        Rows = y values, columns = x values.
    baseline : (row, col) or None
        Cell of the baseline configuration.
    """

    z = np.asarray(z, dtype=float)
    data = np.ma.masked_invalid(z)
    image = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap + ("_r" if reverse else ""))
    ax.set_xticks(range(len(x_labels)), x_labels)
    ax.set_yticks(range(len(y_labels)), y_labels)
    finite = z[np.isfinite(z)]
    mid = (finite.min() + finite.max()) / 2 if finite.size else 0
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]):
                dark = (z[i, j] < mid) != reverse
                ax.text(j, i, fmt_cell.format(z[i, j]), ha="center", va="center", fontsize=6.3,
                        color="white" if dark else "black")
            else:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                       edgecolor=GREY, linewidth=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color=GREY)
    if baseline is not None:
        ax.add_patch(Rectangle((baseline[1] - 0.5, baseline[0] - 0.5), 1, 1, fill=False,
                               edgecolor=VERMILION, linewidth=2))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    if fig is not None:
        fig.colorbar(image, ax=ax, label=unit, fraction=0.05, pad=0.02)
    return image


def sweep_values(name, x, y, unit, baseline_x=None, target=None, digits=3, prefix=""):
    """
    SIMULATION RESULTS lines of one sweep: baseline value, range, target crossing.

    Returns
    -------
    dict
        {"<name> @ baseline": ..., "<name> min/max": ..., "<name> = target at": ...}
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(y)
    out = {}
    if not np.any(good):
        return {f"{name}": "no valid point"}
    if baseline_x is not None:
        if np.any(np.isclose(x, baseline_x)):
            value = y[np.isclose(x, baseline_x)][0]
        else:
            value = np.nan
        out[f"{prefix}{name} @ base"] = fmt(value, unit, digits)
    out[f"{prefix}{name} min/max"] = f"{fmt(np.nanmin(y), '', digits)} / {fmt(np.nanmax(y), unit, digits)}"
    if target is not None:
        crossing = crossing_x(x[good], y[good], target)
        out[f"{prefix}{name} = {target:g} at"] = "not crossed" if crossing is None else fmt(crossing, "", 3)
    invalid = int((~good).sum())
    if invalid:
        out[f"{prefix}{name} invalid pts"] = str(invalid)
    return out


def crossing_x(x, y, level):
    """First x where the piecewise-linear y(x) crosses level (None if never)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float) - level
    for i in range(len(x) - 1):
        if y[i] == 0:
            return float(x[i])
        if y[i] * y[i + 1] < 0:
            return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return None


def residual_isi(h, h_rx, sps):
    """Worst and RMS residual ISI (dB) of transmit h convolved with receive filter h_rx."""
    rc = np.convolve(h, h_rx[::-1])
    centre = int(np.argmax(np.abs(rc)))
    taps = rc[centre % sps::sps]
    main_index = centre // sps
    side = np.delete(taps, main_index) / rc[centre]
    return float(20 * np.log10(np.max(np.abs(side)))), float(10 * np.log10(np.sum(side ** 2)))


def frequency_response(system, sampling_rate, length=1 << 16):
    """
    Frequency response of a linear block measured with an impulse through the model.

    Parameters
    ----------
    system : callable
        x -> y (the model function, same length).

    Returns
    -------
    f (Hz), H (complex), impulse response
    """
    impulse = np.zeros(length)
    impulse[0] = 1.0
    h = system(impulse)
    return np.fft.rfftfreq(length, 1 / sampling_rate), np.fft.rfft(h), h


def group_delay(f, response):
    """Group delay (s) from the unwrapped phase of a frequency response."""
    phase = np.unwrap(np.angle(response))
    return -np.gradient(phase, 2 * np.pi * f)


def legacy(old_function, *groups):
    """
    Wrap a page function of the original 31-page report (03_report_figures) as a new page.

    The old function draws one axes with its own values and description; the new
    header, PARAMETERS band (groups of 01_report_context.relevant) and numbering are added.
    """

    relevant = import_module("07_graph_report.01_report_context").relevant

    def page_function(d, page):
        def old_page(number, title, values, description):
            fig, axes = page(relevant(*groups), values, description, (1, 1))
            return fig, axes[0]
        return old_function(d, old_page)

    return page_function
