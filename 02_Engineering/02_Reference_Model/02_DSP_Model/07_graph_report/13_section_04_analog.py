"""
Report section 04 — analog output: reconstruction filter (response, families, order /
cutoff / ripple / stopband studies, heatmaps), output stage (gain, clipping, output and
load impedance, swing) and the amplifier noise.

Filter responses are measured with an impulse through the model function itself
(apply_reconstruction_filter); end-to-end curves use the bit-true FPGA and the baseline
DAC, measured at the output load.
"""

from importlib import import_module

import numpy as np

import params

_analog = import_module("04_analog_output")
_old = import_module("07_graph_report.03_report_figures")
_eng = import_module("07_graph_report.05_sweep_engine")
_page = import_module("07_graph_report.02_report_page")
T = import_module("07_graph_report.06_plot_tools")
cfg = import_module("07_graph_report.report_config")
relevant = import_module("07_graph_report.01_report_context").relevant

FS, FC = params.SAMPLE_RATE, params.IF_FREQUENCY
FS_A = params.ANALOG_OVERSAMPLING * FS
BW = params.RF_CHANNEL_BW_HZ
IMAGE_HZ = FS - FC
EVM_T = T.EVM_TARGET
K_B = 1.380649e-23

BASE_FILTER = dict(filter_type=params.RECON_FILTER_TYPE, filter_order=params.RECON_FILTER_ORDER,
                   filter_cutoff_hz=params.RECON_FILTER_CUTOFF_HZ, filter_ripple_db=params.RECON_FILTER_RIPPLE_DB,
                   filter_stopband_db=params.RECON_FILTER_STOPBAND_DB)
FAMILIES = [
    ("butter", None, None, "Butterworth"),
    ("bessel", None, None, "Bessel"),
    ("cheby1", cfg.FAMILY_RIPPLE_DB, None, f"Chebyshev I {cfg.FAMILY_RIPPLE_DB:g} dB"),
    ("ellip", cfg.FAMILY_RIPPLE_DB, cfg.FAMILY_STOPBAND_DB,
     f"Elliptic {cfg.FAMILY_RIPPLE_DB:g}/{cfg.FAMILY_STOPBAND_DB:g} dB"),
]


def _ser(results, key):
    return _eng.series(results, key)


def _filter(**over):
    """Filter settings: baseline plus overrides (pipeline keyword names)."""
    return {**BASE_FILTER, **over}


_RESPONSES = {}


def response(filter_type, filter_order, filter_cutoff_hz, filter_ripple_db, filter_stopband_db):
    """(f, H, h) of the model filter on the analog grid (cached)."""
    key = (filter_type, filter_order, filter_cutoff_hz, filter_ripple_db, filter_stopband_db)
    if key not in _RESPONSES:
        _RESPONSES[key] = T.frequency_response(
            lambda x: _analog.apply_reconstruction_filter(x, "V", FS_A, filter_type, filter_order, filter_cutoff_hz,
                                                          filter_ripple_db, filter_stopband_db), FS_A, 1 << 16)
    return _RESPONSES[key]


def filter_metrics(**settings):
    """Image attenuation, in-channel ripple, group delay and its variation, -3 dB frequency."""
    try:
        f, h, imp = response(**_filter(**settings))
    except ValueError:
        return None
    mag = np.abs(h)
    ref = np.interp(FC, f, mag)
    band = (f >= FC - BW / 2) & (f <= FC + BW / 2)
    gd = T.group_delay(f, h)
    below = np.nonzero(mag < mag[0] / np.sqrt(2))[0]
    return {
        "image_att": float(20 * np.log10(ref / np.interp(IMAGE_HZ, f, mag))),
        "image2_att": float(20 * np.log10(ref / np.interp(FS + FC, f, mag))),
        "ripple": float(20 * np.log10(mag[band].max() / mag[band].min())),
        "gd_fc": float(np.interp(FC, f, gd)),
        "gd_var": float(gd[band].max() - gd[band].min()),
        "f3db": float(f[below[0]]) if below.size else np.nan,
        "gain_fc_db": float(20 * np.log10(ref)),
    }


def _fm(results, key, scale=1.0):
    return np.array([np.nan if r is None else r[key] * scale for r in results])


# ------------------------------------------------------------------ 01 reconstruction filter

def page_filter_response(d, page):
    f, h, _ = response(**_filter())
    m = filter_metrics()
    mag_db = 20 * np.log10(np.abs(h) + 1e-300)
    gd = T.group_delay(f, h) * 1e9
    fig, ax = page({**relevant("filter"), "Analog grid": f"{FS_A / 1e6:g} MSa/s",
                    "Measured with": "impulse through apply_reconstruction_filter", "Channel": f"{BW / 1e6:g} MHz"},
                   {"-3 dB frequency": T.fmt(m["f3db"] / 1e6, "MHz"),
                    "Gain at fc": f"{m['gain_fc_db']:.3f} dB",
                    f"Att. at {IMAGE_HZ / 1e6:g} MHz": f"{m['image_att']:.1f} dB",
                    f"Att. at {(FS + FC) / 1e6:g} MHz": f"{m['image2_att']:.1f} dB",
                    "Ripple in channel": f"{m['ripple']:.3f} dB",
                    "Group delay at fc": f"{m['gd_fc'] * 1e9:.1f} ns",
                    "GD var. in channel": f"{m['gd_var'] * 1e9:.2f} ns"},
                   "Reconstruction-filter response measured with an impulse through the model: magnitude up to "
                   "Fs_a/2 with the DAC image frequencies, passband detail around the channel, phase and group delay. "
                   "Order, cutoff and family set the image attenuation and the in-channel distortion.", (2, 2))
    wide = f >= 1e5
    ax[0].semilogx(f[wide] / 1e6, mag_db[wide], color=T.BLUE)
    for k in (1, 2, 3):
        for s in (-1, 1):
            ax[0].axvline((k * FS + s * FC) / 1e6, color=T.ORANGE, linestyle=":", linewidth=0.8)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", title="Magnitude (dotted: images k Fs +- fc)", ylim=(-160, 5))
    zoom = f <= 3 * params.RECON_FILTER_CUTOFF_HZ
    ax[1].plot(f[zoom] / 1e6, mag_db[zoom], color=T.BLUE)
    ax[1].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.25, label="channel")
    ax[1].set(xlabel="Frequency (MHz)", ylabel="dB", title="Passband and transition", ylim=(-40, 3))
    T.legend(ax[1])
    ax[2].plot(f[zoom] / 1e6, np.degrees(np.unwrap(np.angle(h)))[zoom], color=T.GREEN)
    ax[2].set(xlabel="Frequency (MHz)", ylabel="deg", title="Phase")
    ax[3].plot(f[zoom] / 1e6, gd[zoom], color=T.PURPLE)
    ax[3].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.25, label="channel")
    ax[3].set(xlabel="Frequency (MHz)", ylabel="ns", title="Group delay")
    T.legend(ax[3])
    return fig


def _step_metrics(h):
    step = np.cumsum(h)
    final = step[-1]
    t = np.arange(step.size) / FS_A
    t10 = t[np.argmax(step >= 0.1 * final)]
    t90 = t[np.argmax(step >= 0.9 * final)]
    outside = np.nonzero(np.abs(step - final) > 0.01 * abs(final))[0]
    return {"overshoot": float(100 * (step.max() - final) / final), "rise": float(t90 - t10),
            "settle": float(t[outside[-1] + 1]) if outside.size else 0.0, "peak": float(t[np.argmax(h)])}


def page_filter_impulse_step(d, page):
    _, _, h = response(**_filter())
    t = np.arange(h.size) / FS_A * 1e9
    s = _step_metrics(h)
    show = t <= 400
    fig, ax = page({**relevant("filter"), "Analog grid": f"{FS_A / 1e6:g} MSa/s"},
                   {"Impulse peak at": f"{s['peak'] * 1e9:.1f} ns", "Rise 10-90 %": f"{s['rise'] * 1e9:.1f} ns",
                    "Overshoot": f"{s['overshoot']:.2f} %", "Settling to 1 %": f"{s['settle'] * 1e9:.1f} ns",
                    "Symbol period": f"{1e9 / params.SYMBOL_RATE:g} ns"},
                   "Impulse and step response of the reconstruction filter. The delay, rise time, overshoot and "
                   "settling compared with the symbol period show how much the filter itself disturbs the symbols.",
                   (1, 2))
    ax[0].plot(t[show], h[show] * FS_A / 1e9, color=T.BLUE)
    ax[0].set(xlabel="Time (ns)", ylabel="h(t) (1/ns)", title="Impulse response")
    step = np.cumsum(h)
    ax[1].plot(t[show], step[show], color=T.GREEN, label="step")
    ax[1].axhspan(0.99 * step[-1], 1.01 * step[-1], color=T.GREY, alpha=0.2, label="+-1 %")
    ax[1].set(xlabel="Time (ns)", ylabel="Output", title="Step response")
    T.legend(ax[1], loc="lower right")
    return fig


def page_filter_families(d, page):
    order = params.RECON_FILTER_ORDER
    fig, ax = page({"Order": f"{order}", "Cutoff": f"{params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz",
                    "Chebyshev / elliptic": f"ripple {cfg.FAMILY_RIPPLE_DB:g} dB, stopband {cfg.FAMILY_STOPBAND_DB:g} dB",
                    "Analog grid": f"{FS_A / 1e6:g} MSa/s"}, None,
                   "The four filter families at the same order and cutoff: magnitude, passband detail, group delay "
                   "and step response. Steeper families attenuate the image more but add ripple, group-delay "
                   "variation and ringing.", (2, 2))
    values = {}
    zoom_hi = 3 * params.RECON_FILTER_CUTOFF_HZ
    for (ftype, rp, rs, name), color in zip(FAMILIES, (T.BLUE, T.GREEN, T.ORANGE, T.PURPLE)):
        f, h, imp = response(ftype, order, params.RECON_FILTER_CUTOFF_HZ, rp, rs)
        m = filter_metrics(filter_type=ftype, filter_ripple_db=rp, filter_stopband_db=rs)
        mag = 20 * np.log10(np.abs(h) + 1e-300)
        ax[0].plot(f / 1e6, mag, color=color, label=name, linewidth=0.9)
        z = f <= zoom_hi
        ax[1].plot(f[z] / 1e6, mag[z], color=color, label=name, linewidth=0.9)
        gd = T.group_delay(f, h) * 1e9
        gd[np.abs(h) < 10 ** (-40 / 20)] = np.nan          # phase undefined deep in the stopband
        ax[2].plot(f[z] / 1e6, gd[z], color=color, label=name, linewidth=0.9)
        t = np.arange(400) / FS_A * 1e9
        ax[3].plot(t, np.cumsum(imp)[:400], color=color, label=name, linewidth=0.9)
        values[f"{name.split()[0]} img"] = f"{m['image_att']:.1f} dB"
        values[f"{name.split()[0]} GD var"] = f"{m['gd_var'] * 1e9:.2f} ns"
    ax[0].axvline(IMAGE_HZ / 1e6, color=T.GREY, linestyle=":", label="first image")
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", title="Magnitude", ylim=(-140, 5), xlim=(0, 2 * FS / 1e6))
    ax[1].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.25)
    ax[1].set(xlabel="Frequency (MHz)", ylabel="dB", title="Passband (shaded: channel)", ylim=(-30, 3))
    ax[2].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.25)
    ax[2].set(xlabel="Frequency (MHz)", ylabel="ns", title="Group delay (where |H| > -40 dB)")
    ax[3].set(xlabel="Time (ns)", ylabel="Output", title="Step response")
    T.legend(ax[0], loc="lower left")
    _page.write_values(fig, values)
    return fig


def page_family_tradeoff(d, page):
    e = d["engine"]
    rows, values = [], {}
    for ftype, rp, rs, name in FAMILIES:
        for order in cfg.FAMILY_ORDERS:
            s = dict(filter_type=ftype, filter_order=order, filter_ripple_db=rp, filter_stopband_db=rs)
            m = e.point("fpga", at="load", **s, filter_lc=None)
            fm = filter_metrics(**s)
            rows.append((name, order, m, fm))
    fig, ax = page({"Families": "Butterworth, Bessel, Chebyshev I, elliptic", "Orders": str(cfg.FAMILY_ORDERS),
                    "Cutoff": f"{params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz", "Load": "full chain (fpga source)"},
                   None,
                   "Trade-off between image rejection (filter attenuation at Fs - fc) and in-channel quality (EVM "
                   "at the load and group-delay variation) for each family and order. The best filter sits at the "
                   "top left: high attenuation with low EVM.", (1, 2))
    markers = {3: "o", 5: "s", 7: "^"}
    for (ftype, rp, rs, name), color in zip(FAMILIES, (T.BLUE, T.GREEN, T.ORANGE, T.PURPLE)):
        pts = [r for r in rows if r[0] == name]
        evm = [np.nan if m is None else m["evm"] for _, _, m, _ in pts]
        att = [np.nan if fm is None else fm["image_att"] for _, _, _, fm in pts]
        gdv = [np.nan if fm is None else fm["gd_var"] * 1e9 for _, _, _, fm in pts]
        ax[0].plot(evm, att, "-", color=color, linewidth=0.8, label=name)
        ax[1].plot(cfg.FAMILY_ORDERS, gdv, "-", color=color, linewidth=0.8, label=name)
        for (_, order, m, fm), x, y, g in zip(pts, evm, att, gdv):
            ax[0].plot(x, y, markers[order], color=color, markersize=4)
            ax[1].plot(order, g, markers[order], color=color, markersize=4)
        values[f"{name.split()[0]} EVM"] = " / ".join(f"{v:.2f}" for v in evm) + " %"
        values[f"{name.split()[0]} att"] = " / ".join(f"{v:.0f}" for v in att) + " dB"
    values["Orders"] = " / ".join(str(o) for o in cfg.FAMILY_ORDERS)
    ax[0].set(xlabel="EVM at load (%)", ylabel=f"Attenuation at {IMAGE_HZ / 1e6:g} MHz (dB)",
              title="Image rejection vs EVM (o 3, s 5, ^ 7 poles)")
    T.tidy_y(ax[0], [r[3]["image_att"] for r in rows if r[3] is not None])
    ax[1].set(xlabel="Order", ylabel="GD variation in channel (ns)", title="Group-delay variation", xticks=cfg.FAMILY_ORDERS)
    ax[1].set_yscale("log")
    T.legend(ax[0])
    T.legend(ax[1])
    _page.write_values(fig, values)
    return fig


def _filter_sweep_page(d, page, name, xs, settings, xlabel, baseline, caption, params_band, logx=False):
    e = d["engine"]
    res = [e.point("fpga", at="load", **settings(x), filter_lc=None) for x in xs]
    fms = [filter_metrics(**settings(x)) for x in xs]
    evm, aclr = _ser(res, "evm"), _ser(res, "aclr")
    att, gdv = _fm(fms, "image_att"), _fm(fms, "gd_var", 1e9)
    img_load = -_ser(res, "image_dbc")
    fig, ax = page(params_band,
                   {**T.sweep_values("EVM", xs, evm, "%", baseline, EVM_T),
                    **T.sweep_values("Image att.", xs, att, "dB", baseline),
                    **T.sweep_values("Image at load", xs, img_load, "dBc", baseline, prefix="-"),
                    **T.sweep_values("GD var.", xs, gdv, "ns", baseline),
                    **T.sweep_values("ACLR", xs, aclr, "dB", baseline, T.ACLR_TARGET)},
                   caption, (2, 2))
    T.plot_sweep(ax[0], xs, evm, baseline=baseline, xlabel=xlabel, ylabel="EVM (%)", title="EVM at the load",
                 color=T.VERMILION, target=EVM_T, target_label=T.EVM_LABEL, logx=logx)
    T.plot_sweep(ax[1], xs, att, baseline=baseline, xlabel=xlabel, ylabel="dB", logx=logx,
                 title=f"Image rejection at {IMAGE_HZ / 1e6:g} MHz", label="filter attenuation", color=T.BLUE)
    ax[1].plot(xs, img_load, "s--", color=T.ORANGE, markersize=3, label="-image at load (dBc)")
    T.tidy_y(ax[1], np.r_[att, img_load])
    T.plot_sweep(ax[2], xs, gdv, baseline=baseline, xlabel=xlabel, ylabel="ns", logx=logx,
                 title="Group-delay variation in channel", color=T.PURPLE)
    T.plot_sweep(ax[3], xs, aclr, baseline=baseline, xlabel=xlabel, ylabel="dB", logx=logx,
                 title="ACLR at the load", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    for a in ax:
        T.legend(a)
    return fig


def page_order_sweep(d, page):
    xs = cfg.FILTER_ORDERS
    return _filter_sweep_page(
        d, page, "order", xs, lambda o: dict(filter_order=int(o)), "Filter order", params.RECON_FILTER_ORDER,
        "Filter order sweep at fixed cutoff and family: EVM at the load, image rejection (filter attenuation and "
        "the image measured at the load), group-delay variation and ACLR. More poles reject the image better and "
        "add group-delay variation. The image at the load stops improving near 92 dBc: there it reaches the noise floor.",
        {"Order sweep": f"{xs[0]} ... {xs[-1]}", "Type": str(params.RECON_FILTER_TYPE),
         "Cutoff": f"{params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz", "Load": "full chain (fpga source)"})


def page_cutoff_sweep(d, page):
    xs = cfg.FILTER_CUTOFFS_HZ / 1e6
    return _filter_sweep_page(
        d, page, "cutoff", xs, lambda c: dict(filter_cutoff_hz=float(c) * 1e6), "Cutoff (MHz)",
        params.RECON_FILTER_CUTOFF_HZ / 1e6,
        "Cutoff sweep at fixed order and family. A low cutoff cuts into the channel edge (EVM, group delay); a "
        "high cutoff lets more of the first image through.",
        {"Cutoff sweep": f"{xs[0]:g} ... {xs[-1]:g} MHz", "Type": str(params.RECON_FILTER_TYPE),
         "Order": str(params.RECON_FILTER_ORDER), "Load": "full chain (fpga source)"})


def page_ripple_stopband(d, page):
    e = d["engine"]
    order = params.RECON_FILTER_ORDER
    rip = cfg.RIPPLE_SWEEP_DB
    stop = cfg.STOPBAND_SWEEP_DB
    s_rip = [dict(filter_type="cheby1", filter_ripple_db=float(r), filter_stopband_db=None) for r in rip]
    s_stop = [dict(filter_type="ellip", filter_ripple_db=cfg.FAMILY_RIPPLE_DB, filter_stopband_db=float(a))
              for a in stop]
    r_rip = [e.point("fpga", at="load", **s, filter_lc=None) for s in s_rip]
    r_stop = [e.point("fpga", at="load", **s, filter_lc=None) for s in s_stop]
    f_rip = [filter_metrics(**s) for s in s_rip]
    f_stop = [filter_metrics(**s) for s in s_stop]
    fig, ax = page({"Ripple sweep": f"Chebyshev I, {rip[0]} ... {rip[-1]} dB",
                    "Stopband sweep": f"elliptic, {stop[0]} ... {stop[-1]} dB, ripple {cfg.FAMILY_RIPPLE_DB:g} dB",
                    "Order / cutoff": f"{order} / {params.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz",
                    "Load": "full chain (fpga source)"},
                   {**T.sweep_values("EVM(ripple)", rip, _ser(r_rip, "evm"), "%"),
                    **T.sweep_values("Att(ripple)", rip, _fm(f_rip, "image_att"), "dB"),
                    **T.sweep_values("EVM(stop)", stop, _ser(r_stop, "evm"), "%"),
                    **T.sweep_values("Att(stop)", stop, _fm(f_stop, "image_att"), "dB")},
                   "Chebyshev I passband ripple and elliptic stopband attenuation swept one at a time. Ripple buys "
                   "a steeper edge (more image rejection) at the cost of in-channel amplitude and delay variation; "
                   "the elliptic stopband floor limits how far the image can be pushed down.", (2, 2))
    T.plot_sweep(ax[0], rip, _ser(r_rip, "evm"), xlabel="Passband ripple (dB)", ylabel="EVM (%)", logx=True,
                 title="Chebyshev I: EVM at the load", color=T.VERMILION, label="EVM")
    T.twin(ax[0], rip, _fm(f_rip, "gd_var", 1e9), "GD var. (ns)", "GD variation", color=T.PURPLE, loc="lower right")
    T.plot_sweep(ax[1], rip, _fm(f_rip, "image_att"), xlabel="Passband ripple (dB)", ylabel="dB", logx=True,
                 title=f"Chebyshev I: attenuation at {IMAGE_HZ / 1e6:g} MHz", color=T.BLUE)
    T.plot_sweep(ax[2], stop, _ser(r_stop, "evm"), xlabel="Stopband attenuation (dB)", ylabel="EVM (%)",
                 title="Elliptic: EVM at the load", color=T.VERMILION, label="EVM")
    T.plot_sweep(ax[3], stop, _fm(f_stop, "image_att"), xlabel="Stopband attenuation (dB)", ylabel="dB",
                 title=f"Elliptic: attenuation at {IMAGE_HZ / 1e6:g} MHz", color=T.BLUE, label="filter")
    ax[3].plot(stop, stop, ":", color=T.GREY, label="y = x (spec)")
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


def _heatmap_grid(d, kind):
    orders, cutoffs = cfg.HEATMAP_ORDERS, cfg.HEATMAP_CUTOFFS_HZ
    z = np.full((len(orders), len(cutoffs)), np.nan)
    e = d["engine"]
    for i, o in enumerate(orders):
        for j, c in enumerate(cutoffs):
            s = dict(filter_order=int(o), filter_cutoff_hz=float(c))
            if kind == "evm":
                m = e.point("fpga", at="load", **s, filter_lc=None)
                z[i, j] = np.nan if m is None else m["evm"]
            else:
                fm = filter_metrics(**s)
                z[i, j] = np.nan if fm is None else (fm["image_att"] if kind == "att" else fm["gd_var"] * 1e9)
    base = None
    if params.RECON_FILTER_ORDER in orders and np.any(np.isclose(cutoffs, params.RECON_FILTER_CUTOFF_HZ)):
        base = (orders.index(params.RECON_FILTER_ORDER),
                int(np.nonzero(np.isclose(cutoffs, params.RECON_FILTER_CUTOFF_HZ))[0][0]))
    return z, orders, cutoffs, base


def _heatmap_page(d, page, kind, title, unit, caption, fmt_cell, reverse, target=None):
    z, orders, cutoffs, base = _heatmap_grid(d, kind)
    values = {"Baseline": T.fmt(z[base] if base else np.nan, unit), "Min": T.fmt(np.nanmin(z), unit),
              "Max": T.fmt(np.nanmax(z), unit)}
    if target is not None:
        values[f"Cells meeting {target}"] = f"{int(np.sum(z >= target if kind == 'att' else z <= target))} of {z.size}"
    fig, ax = page({"Type": str(params.RECON_FILTER_TYPE), "Orders": f"{orders[0]} ... {orders[-1]}",
                    "Cutoffs": f"{cutoffs[0] / 1e6:g} ... {cutoffs[-1] / 1e6:g} MHz",
                    "Evaluated": "full chain at load" if kind == "evm" else "model filter response"},
                   values, caption, (1, 1))
    T.heatmap(ax[0], z, [f"{c / 1e6:g}" for c in cutoffs], [str(o) for o in orders], title=title + "; red box = baseline",
              xlabel="Cutoff (MHz)", ylabel="Filter order", unit=unit, fmt_cell=fmt_cell, baseline=base, fig=fig,
              reverse=reverse)
    return fig


def page_heatmap_evm(d, page):
    return _heatmap_page(d, page, "evm", "EVM at the load (%)", "%",
                         "EVM at the load for every order and cutoff pair (Butterworth, rest of the chain at baseline).",
                         "{:.2f}", True)


def page_heatmap_att(d, page):
    return _heatmap_page(d, page, "att", f"Attenuation at {IMAGE_HZ / 1e6:g} MHz (dB)", "dB",
                         "Filter attenuation at the first DAC image for every order and cutoff pair, from the model's "
                         "own response.", "{:.0f}", False)


def page_heatmap_gd(d, page):
    return _heatmap_page(d, page, "gd", "Group-delay variation in channel (ns)", "ns",
                         "Group-delay variation across the channel for every order and cutoff pair. Low order and high "
                         "cutoff keep the delay flat; the price is a weaker image rejection.", "{:.1f}", True)


# ------------------------------------------------------------------ 02 output stage

def page_clipping(d, page):
    e = d["engine"]
    g = cfg.CLIP_STUDY_GAIN
    _, clean = e.hardware("fpga")
    rails = dict(voltage_min_v=-cfg.OPAMP_STUDY_RAIL_V, voltage_max_v=cfg.OPAMP_STUDY_RAIL_V)
    _, clip = e.hardware("fpga", voltage_gain=g, **rails)
    _, lin = e.hardware("fpga", voltage_gain=g, voltage_min_v=None, voltage_max_v=None)
    m_clip = e.point("fpga", at="load", voltage_gain=g, **rails)
    m_lin = e.point("fpga", at="load", voltage_gain=g, voltage_min_v=None, voltage_max_v=None)
    n = clip["load_clean"].size
    fs_a = FS_A
    start = max(0, int(np.argmax(np.abs(lin["load_clean"][n // 10:]))) + n // 10 - int(1.5e-6 * fs_a))
    win = slice(start, start + int(3e-6 * fs_a))
    t = (np.arange(n)[win] - start) / fs_a * 1e6
    fig, ax = page({"Study gain": f"{g:g} V/V", "Rails": f"+-{cfg.OPAMP_STUDY_RAIL_V:g} V (op-amp option study; board has no op-amp)",
                    **relevant("stage"), "Reference": "same gain without rails"},
                   {"Clipped samples": f"{clip['clipped_samples']} ({100 * clip['clipped_samples'] / n:.2f} %)",
                    "EVM clipped": T.fmt(m_clip and m_clip["evm"], "%"), "EVM no rails": T.fmt(m_lin and m_lin["evm"], "%"),
                    "ACLR clipped": T.fmt(m_clip and m_clip["aclr"], "dB"), "ACLR no rails": T.fmt(m_lin and m_lin["aclr"], "dB"),
                    "HD3 clipped": T.fmt(m_clip and m_clip["hd3"], "dBc"), "HD3 no rails": T.fmt(m_lin and m_lin["hd3"], "dBc")},
                   f"Output stage driven into its rails with a gain of {g:g}: the load voltage with and without the "
                   "swing limit, and the spectra. Clipping flattens the peaks of the 16-QAM envelope and spreads "
                   "power into the adjacent channels and the odd harmonics.", (1, 2))
    rail = cfg.OPAMP_STUDY_RAIL_V * clip["gain"] / g
    ax[0].plot(t, lin["load_clean"][win], color=T.IDEAL, linewidth=0.8, label="no rails")
    ax[0].plot(t, clip["load_clean"][win], color=T.VERMILION, linewidth=0.9, label="with rails")
    if rail:
        for s in (1, -1):
            ax[0].axhline(s * rail, color=T.GREY, linestyle=":", linewidth=0.8)
    ax[0].set(xlabel="Time from window start (us)", ylabel="Load voltage (V)", title="Waveform (dotted: rail at the load)")
    T.legend(ax[0], loc="upper right")
    f, p = T.psd(lin["load_clean"], fs_a, lin["full_scale"])
    f2, p2 = T.psd(clip["load_clean"], fs_a, lin["full_scale"])
    ax[1].plot(f, p, color=T.IDEAL, linewidth=0.6, label="no rails")
    ax[1].plot(f2, p2, color=T.VERMILION, linewidth=0.6, label="with rails")
    T.psd_axes(ax[1], "PSD at the load (0 dBFS = unclipped FS)", -170, -50, (0, 50))
    T.legend(ax[1], loc="upper right")
    return fig


def page_gain_sweep(d, page):
    e = d["engine"]
    gains = cfg.GAIN_SWEEP
    res = [e.point("fpga", at="load", voltage_gain=float(g)) for g in gains]
    clipped = []
    for g in gains:
        _, a = e.hardware("fpga", voltage_gain=float(g))
        clipped.append(100 * a["clipped_samples"] / a["load_clean"].size)
    g0 = params.OUTPUT_VOLTAGE_GAIN
    fig, ax = page({"Gain sweep": f"{gains[0]} ... {gains[-1]} V/V", **relevant("stage"), "Load": "full chain"},
                   {**T.sweep_values("Power", gains, _ser(res, "power_dbm"), "dBm", g0),
                    **T.sweep_values("Clipped", gains, clipped, "%", g0),
                    **T.sweep_values("EVM", gains, _ser(res, "evm"), "%", g0, EVM_T),
                    **T.sweep_values("ACLR", gains, _ser(res, "aclr"), "dB", g0, T.ACLR_TARGET)},
                   "Output-stage voltage gain sweep with the baseline rails: channel power at the load rises 6 dB per "
                   "doubling until the peaks reach the rails; then clipping raises EVM and lowers ACLR.", (2, 2))
    T.plot_sweep(ax[0], gains, _ser(res, "power_dbm"), baseline=g0, xlabel="Gain (V/V)", ylabel="dBm", logx=True,
                 title="Channel power at the load", color=T.BLUE)
    T.plot_sweep(ax[1], gains, clipped, baseline=g0, xlabel="Gain (V/V)", ylabel="%", logx=True,
                 title="Clipped samples", color=T.VERMILION)
    T.plot_sweep(ax[2], gains, _ser(res, "evm"), baseline=g0, xlabel="Gain (V/V)", ylabel="EVM (%)", logx=True,
                 title="EVM at the load", color=T.PURPLE, target=EVM_T, target_label=T.EVM_LABEL)
    T.plot_sweep(ax[3], gains, _ser(res, "aclr"), baseline=g0, xlabel="Gain (V/V)", ylabel="dB", logx=True,
                 title="ACLR at the load", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    for a in ax:
        T.legend(a)
    return fig


def page_impedance_swing(d, page):
    e = d["engine"]
    rout, rl, sw = cfg.ROUT_SWEEP_OHM, cfg.RL_SWEEP_OHM, cfg.SWING_SWEEP_V
    r_out = [e.point("fpga", at="load", output_impedance_ohm=float(v)) for v in rout]
    r_rl = [e.point("fpga", at="load", load_impedance_ohm=float(v)) for v in rl]
    r_sw = [e.point("fpga", at="load", voltage_gain=1.0, voltage_min_v=-float(v), voltage_max_v=float(v)) for v in sw]
    vr_out = _ser(r_out, lambda m: m["vrms"] * 1e3)
    vr_rl = _ser(r_rl, lambda m: m["vrms"] * 1e3)
    v_src = vr_out[list(rout).index(0)] if 0 in rout else np.nan
    theory_rl = v_src * np.array(rl) / (np.array(rl) + params.OUTPUT_IMPEDANCE_OHM)
    fig, ax = page({"R_out sweep": f"{rout[0]} ... {rout[-1]} ohm", "R_L sweep": f"{rl[0]} ... {rl[-1]} ohm",
                    "Swing sweep": f"+-{sw[0]} ... +-{sw[-1]} V", **relevant("stage")},
                   {**T.sweep_values("Vrms(R_out)", rout, vr_out, "mV", params.OUTPUT_IMPEDANCE_OHM),
                    **T.sweep_values("Vrms(R_L)", rl, vr_rl, "mV", params.LOAD_IMPEDANCE_OHM),
                    **T.sweep_values("P(R_L)", rl, _ser(r_rl, "power_dbm"), "dBm", params.LOAD_IMPEDANCE_OHM),
                    **T.sweep_values("EVM(swing)", sw, _ser(r_sw, "evm"), "%", params.OUTPUT_VOLTAGE_MAX_V, EVM_T)},
                   "Back-termination R_out, load R_L and output swing swept one at a time. R_out and R_L form the "
                   "divider R_L/(R_L+R_out) that sets the load voltage (power peaks at R_L = R_out); a swing below "
                   "the signal peak clips.", (2, 2))
    T.plot_sweep(ax[0], rout, vr_out, baseline=params.OUTPUT_IMPEDANCE_OHM, xlabel="R_out (ohm)", ylabel="mV",
                 title="Vrms at the load vs R_out", color=T.BLUE, label="simulated")
    T.plot_sweep(ax[1], rl, vr_rl, baseline=params.LOAD_IMPEDANCE_OHM, xlabel="R_L (ohm)", ylabel="mV", logx=True,
                 title="Vrms at the load vs R_L", color=T.GREEN, label="simulated")
    ax[1].plot(rl, theory_rl, ":", color=T.GREY, label="divider theory")
    T.twin(ax[1], rl, _ser(r_rl, "power_dbm"), "Power (dBm)", "power", color=T.ORANGE, loc="lower right")
    T.plot_sweep(ax[2], sw, _ser(r_sw, "evm"), baseline=params.OUTPUT_VOLTAGE_MAX_V, xlabel="Swing +-V (V)",
                 ylabel="EVM (%)", logx=True, title="EVM vs output swing", color=T.VERMILION,
                 target=EVM_T, target_label=T.EVM_LABEL)
    T.plot_sweep(ax[3], sw, _ser(r_sw, "aclr"), baseline=params.OUTPUT_VOLTAGE_MAX_V, xlabel="Swing +-V (V)",
                 ylabel="dB", logx=True, title="ACLR vs output swing", color=T.GREEN,
                 target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


# ------------------------------------------------------------------ 03 analog noise

def _noise_density(e_n, i_n, r_s, temp, noise_gain):
    """Load noise density, V/sqrt(Hz) (same formula as 04-03 add_analog_noise)."""
    e_in = np.sqrt((e_n or 0.0) ** 2 + ((i_n or 0.0) * r_s) ** 2 + 4 * K_B * temp * r_s)
    return e_in * noise_gain


def page_noise_breakdown(d, page):
    a, fs_a = d["analog"], d["fs_a"]
    e_n = params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ or 0.0
    i_n = params.OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ or 0.0
    r_s, temp = params.OUTPUT_SOURCE_RESISTANCE_OHM, params.ANALOG_TEMPERATURE_K
    parts = {"e_n": e_n, "i_n R_s": i_n * r_s, "sqrt(4kTR_s)": np.sqrt(4 * K_B * temp * r_s)}
    e_in = np.sqrt(sum(v ** 2 for v in parts.values()))
    noise_gain = a["noise_density"] / e_in if e_in > 0 else 0
    p_fs = a["full_scale"] ** 2 / 2
    dac_v = None if params.DAC_NSD_DBFS_HZ is None else np.sqrt(p_fs * 10 ** (params.DAC_NSD_DBFS_HZ / 10))
    fig, ax = page({**relevant("noise"), "Noise gain to load": f"{noise_gain:.3f}"},
                   {**{f"{k}": f"{v * 1e9:.2f} nV/rtHz ({100 * v ** 2 / e_in ** 2:.0f} %)" for k, v in parts.items()},
                    "e_in (input)": f"{e_in * 1e9:.2f} nV/rtHz", "On load": f"{a['noise_density'] * 1e9:.2f} nV/rtHz",
                    "On load (dBFS)": f"{10 * np.log10(a['noise_density'] ** 2 / p_fs):.1f} dBFS/Hz",
                    "DAC NSD on load": "-" if dac_v is None else f"{dac_v * 1e9:.2f} nV/rtHz"},
                   "Amplifier noise breakdown: op-amp voltage noise, current noise through the source resistance and "
                   "resistor thermal noise, summed in power, times the noise gain to the load; compared with the DAC "
                   "noise floor at the same plane. Right: load PSD with and without the amplifier noise.", (1, 2))
    names = list(parts) + ["e_in", "on load", "DAC NSD"]
    vals = [v * 1e9 for v in parts.values()] + [e_in * 1e9, a["noise_density"] * 1e9,
                                                 np.nan if dac_v is None else dac_v * 1e9]
    ax[0].barh(range(len(names)), vals, color=[T.BLUE] * 3 + [T.PURPLE, T.VERMILION, T.GREY])
    ax[0].set_yticks(range(len(names)), names)
    ax[0].set(xlabel="nV/sqrt(Hz)", title="Noise density breakdown")
    f, p_clean = T.psd(a["load_clean"], fs_a, a["full_scale"])
    _, p_noisy = T.psd(a["output"], fs_a, a["full_scale"])
    ax[1].plot(f, p_noisy, color=T.VERMILION, linewidth=0.6, label="with amplifier noise")
    ax[1].plot(f, p_clean, color=T.IDEAL, linewidth=0.6, label="without")
    T.psd_axes(ax[1], "PSD on the load", -190, -50, (0, fs_a / 2e6))
    T.legend(ax[1], loc="upper right")
    return fig


def page_noise_sweeps(d, page):
    e = d["engine"]
    a = d["analog"]
    e_n0 = params.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ
    i_n0 = params.OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ
    r_s0, t0 = params.OUTPUT_SOURCE_RESISTANCE_OHM, params.ANALOG_TEMPERATURE_K
    e_in0 = _noise_density(e_n0, i_n0, r_s0, t0, 1.0)
    ng = a["noise_density"] / e_in0 if e_in0 > 0 else 1.0
    sig = d["base"]["vrms"] ** 2

    def snr(density):
        return 10 * np.log10(sig / (np.asarray(density) ** 2 * BW))

    ens, ins, rss, temps = cfg.EN_SWEEP_V_RTHZ, cfg.IN_SWEEP_A_RTHZ, cfg.RS_SWEEP_OHM, cfg.TEMPERATURE_SWEEP_K
    d_en = [_noise_density(v, i_n0, r_s0, t0, ng) for v in ens]
    d_in = [_noise_density(e_n0, v, r_s0, t0, ng) for v in ins]
    d_rs = [_noise_density(e_n0, i_n0, v, t0, ng) for v in rss]
    d_t = [_noise_density(e_n0, i_n0, r_s0, v, ng) for v in temps]
    r_en = [e.point("fpga", at="load", opamp_voltage_noise_v_rthz=float(v)) for v in ens]
    fig, ax = page({"e_n sweep": f"{ens[0] * 1e9:g} ... {ens[-1] * 1e9:g} nV/rtHz",
                    "i_n sweep": f"{ins[0] * 1e12:g} ... {ins[-1] * 1e12:g} pA/rtHz",
                    "R_s sweep": f"{rss[0]} ... {rss[-1]} ohm", "T sweep": f"{temps[0]} ... {temps[-1]} K",
                    **relevant("noise"), "Noise gain": f"{ng:.3f}"},
                   {**T.sweep_values("EVM(e_n)", ens * 1e9, _ser(r_en, "evm"), "%", (e_n0 or 0) * 1e9, EVM_T),
                    **T.sweep_values(f"SNR(e_n) {T.in_band(BW)}", ens * 1e9, snr(d_en), "dB", (e_n0 or 0) * 1e9),
                    **T.sweep_values(f"SNR(i_n) {T.in_band(BW)}", ins * 1e12, snr(d_in), "dB", (i_n0 or 0) * 1e12),
                    **T.sweep_values(f"SNR(R_s) {T.in_band(BW)}", rss, snr(d_rs), "dB", r_s0),
                    **T.sweep_values(f"SNR(T) {T.in_band(BW)}", temps, snr(d_t), "dB", t0)},
                   "Amplifier noise parameters swept one at a time: in-channel SNR of the amplifier noise alone on "
                   "the load (from the 04-03 formula and the measured signal power) and, for e_n, the EVM measured "
                   "at the load. Load noise density on the right axes.", (2, 2))
    T.plot_sweep(ax[0], ens * 1e9, _ser(r_en, "evm"), baseline=(e_n0 or 0) * 1e9, logx=True, xlabel="e_n (nV/rtHz)",
                 ylabel="EVM (%)", title="e_n: EVM at the load", color=T.VERMILION, label="EVM",
                 target=EVM_T, target_label=T.EVM_LABEL)
    T.twin(ax[0], ens * 1e9, snr(d_en), "Channel SNR (dB)", "SNR (amp only)", color=T.BLUE, loc="center left")
    for k, (x, dens, base, lab, unit_scale) in enumerate((
            (ins * 1e12, d_in, (i_n0 or 0) * 1e12, "i_n (pA/rtHz)", 1),
            (np.array(rss, float), d_rs, r_s0, "R_s (ohm)", 1),
            (np.array(temps, float), d_t, t0, "Temperature (K)", 1)), start=1):
        T.plot_sweep(ax[k], x, snr(dens), baseline=base, logx=k < 3, xlabel=lab, ylabel="Channel SNR (dB)",
                     title=f"{lab.split()[0]}: amplifier-noise SNR", color=T.BLUE, label="SNR")
        T.twin(ax[k], x, np.array(dens) * 1e9, "Load density (nV/rtHz)", "density", color=T.ORANGE, loc="lower left")
    for a_ in ax:
        T.legend(a_, loc="upper right")
    return fig


PAGES = [
    ("Recon. Filter", "Input / output waveform (baseline)", T.legacy(_old.page_analog_output, "filter")),
    ("Recon. Filter", "PSD before / after, images (baseline)", T.legacy(_old.page_analog_output_spectrum, "filter")),
    ("Recon. Filter", "Magnitude, phase, group delay, ripple", page_filter_response),
    ("Recon. Filter", "Impulse and step response", page_filter_impulse_step),
    ("Recon. Filter", "Four families compared", page_filter_families),
    ("Recon. Filter", "Family and order: EVM vs image rejection", page_family_tradeoff),
    ("Recon. Filter", "Order sweep (end to end)", page_order_sweep),
    ("Recon. Filter", "Cutoff sweep (end to end)", page_cutoff_sweep),
    ("Recon. Filter", "Ripple and stopband sweeps (end to end)", page_ripple_stopband),
    ("Recon. Filter", "Heatmap order x cutoff -> EVM", page_heatmap_evm),
    ("Recon. Filter", "Heatmap order x cutoff -> image attenuation", page_heatmap_att),
    ("Recon. Filter", "Heatmap order x cutoff -> group-delay variation", page_heatmap_gd),
    ("Output Stage", "Amplification, buffer, load (baseline)", T.legacy(_old.page_output_stage, "stage")),
    ("Output Stage", "Clipping waveform and spectrum", page_clipping),
    ("Output Stage", "Gain sweep (end to end)", page_gain_sweep),
    ("Output Stage", "R_out, R_L and swing sweeps (end to end)", page_impedance_swing),
    ("Analog Noise", "Breakdown and output PSD", page_noise_breakdown),
    ("Analog Noise", "e_n, i_n, R_s, T sweeps", page_noise_sweeps),
]


# ================================================================== phase 2: chain to the cable end

_cable_mod = import_module("04_analog_output")
NO_CABLE = dict(cable_length_m=None)
PLANES = [("electrical", "DAC_PINS"), ("filtered", "FILTER_OUTPUT"), ("amplifier", "AMPLIFIER_OUTPUT"),
          ("cable_input", "CABLE_INPUT"), ("load", "CABLE_OUTPUT")]


def _rel_evm(m, ref):
    if m is None or ref is None:
        return np.nan
    s, r = np.asarray(m["symbols"]), np.asarray(ref["symbols"])
    return float(100 * np.sqrt(np.mean(np.abs(s - r) ** 2) / np.mean(np.abs(r) ** 2)))


def _dbm_hz(dbfs_hz, full_scale, r_ref=50.0):
    """dBFS/Hz at a plane with full scale (V peak) -> dBm/Hz into r_ref."""
    if dbfs_hz is None:
        return np.nan
    return dbfs_hz + 10 * np.log10(full_scale ** 2 / 2 / r_ref) + 30


def page_budget(d, page):
    e = d["engine"]
    keep = {"keep_symbols": True}
    rows = []
    for at, label in PLANES:
        m = e.point("fpga", at=at, measure={"keep_psd": False})
        dac, an = e.hardware("fpga")
        _, _, fs, _ = e.plane(dac, an, at, e.source("fpga"))
        rows.append((label, m, fs))
    steps = [
        ("ideal reference", "ideal", {**_eng.DAC_IDEAL, **_eng.ANALOG_IDEAL, **NO_CABLE}),
        ("+ FPGA fixed point", "fpga", {**_eng.DAC_IDEAL, **_eng.ANALOG_IDEAL, **NO_CABLE}),
        ("+ physical DAC", "fpga", {**_eng.ANALOG_IDEAL, **NO_CABLE}),
        ("+ recon. filter", "fpga", {"opamp_voltage_noise_v_rthz": None, "opamp_current_noise_a_rthz": None,
                                     **NO_CABLE}),
        ("+ amplifier noise", "fpga", dict(NO_CABLE)),
        ("+ cable (baseline)", "fpga", {}),
    ]
    res = [e.point(src, at="load", measure=keep, **ov) for _, src, ov in steps]
    ref = res[0]
    cum = np.array([_rel_evm(m, ref) for m in res])
    inc = np.sqrt(np.maximum(np.diff(cum ** 2), 0))
    fig, ax = page({"Planes": ", ".join(lab for _, lab in PLANES), "dBm/Hz": "into 50 ohm at each plane's voltage",
                    **relevant("filter", "stage", "noise", "cable"), "Budget": "symbols vs ideal-chain symbols"},
                   {**{f"{lab}": f"MER {T.fmt(m and m['mer_db'], 'dB')}, P {T.fmt(m and m['channel_dbfs'] + 10 * np.log10(fs ** 2 / 2 / 50) + 30, 'dBm', 4)}"
                       for lab, m, fs in rows},
                    **{f"{name}": f"{c:.4f} %" for (name, _, _), c in zip(steps[1:], cum[1:])},
                    "Total EVM at load": T.evm_text(res[-1]['evm'])},
                   "Noise and error budget per reference plane. Top: channel power and noise floor in absolute units "
                   "(dBm, dBm/Hz into 50 ohm) and MER at every plane from the DAC pins to the cable end. Bottom: "
                   "chain-only EVM (symbols compared with the ideal chain, so the RRC floor cancels) as each block "
                   "is switched on, and the share each block adds (RSS increments).", (2, 2))
    labels = [lab.replace("_", "\n") for lab, _, _ in rows]
    x = np.arange(len(rows))
    power = [np.nan if m is None else m["channel_dbfs"] + 10 * np.log10(fs ** 2 / 2 / 50) + 30 for _, m, fs in rows]
    floor = [np.nan if m is None else _dbm_hz(m["floor_dbfs_hz"], fs) for _, m, fs in rows]
    ax[0].plot(x, power, "o-", color=T.BLUE, label="channel power (dBm)")
    ax[0].set_xticks(x, labels, fontsize=6)
    ax[0].set(ylabel="dBm", title="Channel power per plane")
    T.twin(ax[0], x, floor, "Floor (dBm/Hz)", "floor (dBm/Hz)", color=T.VERMILION, loc="lower left")
    T.legend(ax[0], loc="upper right")
    mer = [np.nan if m is None else m["mer_db"] for _, m, _ in rows]
    ax[1].bar(x, mer, color=T.GREEN)
    ax[1].set_xticks(x, labels, fontsize=6)
    ax[1].set(ylabel="MER (dB)", title="MER per plane (RRC floor included)")
    T.tidy_y(ax[1], mer)
    ax[1].set_ylim(min(mer) - 0.5, max(mer) + 0.3)
    names = [n for n, _, _ in steps]
    ax[2].plot(range(1, len(steps)), cum[1:], "o-", color=T.VERMILION)
    ax[2].set_xticks(range(1, len(steps)), names[1:], rotation=25, ha="right", fontsize=6.5)
    ax[2].set(ylabel="Chain-only EVM (%)", title="Cumulative (measured)", yscale="log")
    ax[3].barh(range(len(inc)), inc, color=T.PURPLE)
    ax[3].set_yticks(range(len(inc)), names[1:], fontsize=6.5)
    ax[3].set(xlabel="RSS increment (%)", title="Added by each block", xscale="log")
    return fig


def _amp_ser(results, key):
    return np.array([np.nan if a is None else a[key] for a in results], dtype=float)


def page_amp_limits(d, page):
    e = d["engine"]
    bws = cfg.AMP_BW_SWEEP_HZ
    srs = np.array(cfg.AMP_SLEW_SWEEP_V_PER_US, float)
    ils = cfg.AMP_CURRENT_SWEEP_A
    r_bw = [e.point("fpga", at="load", amp_bandwidth_hz=float(v)) for v in bws]
    r_sr = [e.point("fpga", at="load", amp_slew_rate_v_per_s=float(v) * 1e6) for v in srs]
    r_il = [e.point("fpga", at="load", amp_current_limit_a=float(v)) for v in ils]
    a_sr = [e.hardware("fpga", amp_slew_rate_v_per_s=float(v) * 1e6)[1] for v in srs]
    a_il = [e.hardware("fpga", amp_current_limit_a=float(v))[1] for v in ils]
    n = d["analog"]["output"].size
    sl = 100 * _amp_ser(a_sr, "slew_limited_samples") / n
    cl = 100 * _amp_ser(a_il, "current_limited_samples") / n
    need_sr = float(np.max(np.abs(np.diff(d["analog"]["amplifier"]))) * FS_A / 1e6)
    peak_i = float(np.max(np.abs(d["analog"]["amplifier"])) / (params.OUTPUT_IMPEDANCE_OHM + (params.LOAD_IMPEDANCE_OHM or np.inf)) * 1e3)
    fig, ax = page({"BW sweep": f"{bws[0] / 1e6:g} ... {bws[-1] / 1e6:g} MHz", "Slew sweep": f"{srs[0]:g} ... {srs[-1]:g} V/us",
                    "Current sweep": f"{ils[0] * 1e3:g} ... {ils[-1] * 1e3:g} mA", **relevant("stage", "amp"),
                    "Model": "04-04, one limit at a time (others off)"},
                   {"Needed slew (signal)": f"{need_sr:.1f} V/us", "Peak output current": f"{peak_i:.2f} mA",
                    **T.sweep_values("EVM(BW)", bws / 1e6, _ser(r_bw, "evm"), "%"),
                    **T.sweep_values("ACLR(BW)", bws / 1e6, _ser(r_bw, "aclr"), "dB"),
                    **T.sweep_values("EVM(SR)", srs, _ser(r_sr, "evm"), "%", target=EVM_T),
                    **T.sweep_values("EVM(I_max)", ils * 1e3, _ser(r_il, "evm"), "%", target=EVM_T),
                    "Candidates (datasheet)": "OPA695 5000, THS4271 1000, OPA847 950 V/us"},
                   "Optional amplifier limits (04-04), each swept alone through the full chain to the cable end: "
                   "closed-loop bandwidth (one pole), slew rate and output-current limit. The signal needs only "
                   f"about {need_sr:.0f} V/us and {peak_i:.1f} mA, so the candidate op-amps are far from these limits; "
                   "the baseline keeps all three off.", (2, 2))
    T.plot_sweep(ax[0], bws / 1e6, _ser(r_bw, "evm"), logx=True, xlabel="Amplifier BW (MHz)", ylabel="EVM (%)",
                 title="Bandwidth", color=T.VERMILION, label="EVM")
    T.twin(ax[0], bws / 1e6, _ser(r_bw, "image_dbc"), "Image Fs-fc (dBc)", "image", color=T.BLUE)
    T.plot_sweep(ax[1], srs, _ser(r_sr, "evm"), logx=True, xlabel="Slew rate (V/us)", ylabel="EVM (%)",
                 title="Slew rate", color=T.VERMILION, label="EVM", target=EVM_T, target_label=T.EVM_LABEL)
    ax[1].axvline(need_sr, color=T.GREY, linestyle=":", label="needed")
    T.twin(ax[1], srs, sl, "Slew-limited samples (%)", "limited", color=T.ORANGE)
    T.plot_sweep(ax[2], ils * 1e3, _ser(r_il, "evm"), logx=True, xlabel="Current limit (mA)", ylabel="EVM (%)",
                 title="Output current limit", color=T.VERMILION, label="EVM", target=EVM_T, target_label=T.EVM_LABEL)
    ax[2].axvline(peak_i, color=T.GREY, linestyle=":", label="peak current")
    T.twin(ax[2], ils * 1e3, cl, "Current-limited samples (%)", "limited", color=T.ORANGE)
    T.plot_sweep(ax[3], ils * 1e3, _ser(r_il, "aclr"), logx=True, xlabel="Current limit (mA)", ylabel="ACLR (dB)",
                 title="ACLR vs current limit", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    for a in ax:
        T.legend(a, loc="upper right")
    return fig


def _response(length, z0=None, zs=None, zl="base", f=None):
    f = np.linspace(0, 100e6, 2001) if f is None else f
    return f, _cable_mod.cable_response(
        f, length, params.CABLE_IMPEDANCE_OHM if z0 is None else z0, params.CABLE_VELOCITY_FACTOR,
        params.CABLE_LOSS_DB_100M_SQRT_MHZ, params.CABLE_LOSS_DB_100M_PER_MHZ,
        params.OUTPUT_IMPEDANCE_OHM if zs is None else zs, params.LOAD_IMPEDANCE_OHM if zl == "base" else zl)


def page_matching(d, page):
    e = d["engine"]
    rls = np.array(cfg.MATCH_RL_SWEEP_OHM, float)
    z0, zs = params.CABLE_IMPEDANCE_OHM, params.OUTPUT_IMPEDANCE_OHM
    gam = (rls - z0) / (rls + z0)
    rl_db = -20 * np.log10(np.maximum(np.abs(gam), 1e-12))
    ml_db = -10 * np.log10(1 - gam ** 2)
    res = {L: [e.point("fpga", at="load", cable_length_m=L, load_impedance_ohm=float(r)) for r in rls]
           for L in cfg.MATCH_CABLE_LENGTHS_M}
    fig, ax = page({"R_L sweep": f"{rls[0]:g} ... {rls[-1]:g} ohm", "R_out": f"{zs:g} ohm", "Z0": f"{z0:g} ohm",
                    "Cable lengths": f"{cfg.MATCH_CABLE_LENGTHS_M} m", **relevant("cable")},
                   {**{f"Gamma_L @ {r:g}": f"{g:+.3f} (RL {l:.1f} dB)" for r, g, l in zip(rls, gam, rl_db)},
                    **T.sweep_values("P 1 m", rls, _ser(res[cfg.MATCH_CABLE_LENGTHS_M[0]], "power_dbm"), "dBm",
                                     params.LOAD_IMPEDANCE_OHM),
                    **T.sweep_values(f"EVM {cfg.MATCH_CABLE_LENGTHS_M[-1]:g} m", rls,
                                     _ser(res[cfg.MATCH_CABLE_LENGTHS_M[-1]], "evm"), "%", params.LOAD_IMPEDANCE_OHM)},
                   "Source/load matching through the cable. The load reflection Gamma_L = (R_L - Z0)/(R_L + Z0) and the "
                   "back-termination R_out set how much of the wave returns; with a matched source the reflection is "
                   "absorbed at the source, otherwise it bounces and ripples the response. Power and EVM are measured "
                   "at the cable end; return and mismatch loss are analytic.", (2, 2))
    for zl, color, lab in ((50.0, T.BLUE, "R_L 50"), (75.0, T.GREEN, "R_L 75"), (100.0, T.ORANGE, "R_L 100"),
                           (None, T.VERMILION, "open")):
        f, r = _response(cfg.MATCH_CABLE_LENGTHS_M[-1], zl=zl)
        ax[0].plot(f / 1e6, 20 * np.log10(np.abs(r["load"])), color=color, label=lab)
        f, r = _response(cfg.MATCH_CABLE_LENGTHS_M[-1], zs=25.0, zl=zl)
        ax[0].plot(f / 1e6, 20 * np.log10(np.abs(r["load"])), ":", color=color, linewidth=0.8)
    ax[0].axvspan((FC - BW / 2) / 1e6, (FC + BW / 2) / 1e6, color=T.SKY, alpha=0.3)
    ax[0].set(xlabel="Frequency (MHz)", ylabel="|v_L / v_s| (dB)",
              title=f"{cfg.MATCH_CABLE_LENGTHS_M[-1]:g} m: solid R_out 50, dotted R_out 25")
    T.legend(ax[0], loc="lower left")
    T.plot_sweep(ax[1], rls, _ser(res[cfg.MATCH_CABLE_LENGTHS_M[0]], "power_dbm"), logx=True,
                 baseline=params.LOAD_IMPEDANCE_OHM, xlabel="R_L (ohm)", ylabel="dBm",
                 title="Power into R_L (1 m cable)", color=T.BLUE, label="measured")
    for (L, rr), color in zip(res.items(), (T.BLUE, T.VERMILION)):
        ax[2].plot(rls, _ser(rr, "evm"), "o-", color=color, markersize=3.5, label=f"{L:g} m")
    ax[2].set_xscale("log")
    ax[2].set(xlabel="R_L (ohm)", ylabel="EVM (%)", title="EVM at the cable end")
    T.tidy_y(ax[2], np.r_[[_ser(rr, "evm") for rr in res.values()]].ravel())
    T.plot_sweep(ax[3], rls, rl_db, logx=True, baseline=params.LOAD_IMPEDANCE_OHM, xlabel="R_L (ohm)",
                 ylabel="dB", title="Return loss and mismatch loss (analytic)", color=T.PURPLE, label="return loss")
    ax[3].plot(rls, ml_db, "s--", color=T.ORANGE, markersize=3, label="mismatch loss")
    ax[3].set_ylim(0, 45)
    for a in ax[1:]:
        T.legend(a)
    return fig


def page_cable_model(d, page):
    lengths = cfg.CABLE_PLOT_LENGTHS_M
    f = np.linspace(0, 100e6, 2001)
    fig, ax = page({**relevant("cable", "stage"), "Lengths shown": f"{lengths} m",
                    "Model": "lossy TL, ABCD, loss a sqrt(f) + b f"}, None,
                   "Coaxial cable model (04-05): line loss and the load/source transfer for several lengths, the delay, "
                   "and the step response at the load. The loss grows with sqrt(f) and length, so a long cable tilts "
                   "the channel and attenuates the images; the delay is a pure time shift that the VSA removes.", (2, 2))
    values = {}
    for L, color in zip(lengths, (T.BLUE, T.GREEN, T.VERMILION)):
        _, r = _response(L, f=f)
        ax[0].plot(f / 1e6, -r["loss_db"], color=color, label=f"{L:g} m")
        ax[1].plot(f / 1e6, 20 * np.log10(np.abs(r["load"])), color=color, label=f"{L:g} m")
        gd = T.group_delay(f[1:], r["load"][1:]) * 1e9
        ax[2].plot(f[1:] / 1e6, gd, color=color, label=f"{L:g} m")
        loss_fc = float(np.interp(FC, f, r["loss_db"]))
        tilt = float(np.interp(FC + BW / 2, f, r["loss_db"]) - np.interp(FC - BW / 2, f, r["loss_db"]))
        values[f"{L:g} m loss @ fc"] = f"{loss_fc:.3f} dB"
        values[f"{L:g} m tilt / delay"] = f"{tilt:.4f} dB / {r['delay_s'] * 1e9:.1f} ns"
    ax[0].set(xlabel="Frequency (MHz)", ylabel="dB", title="Line loss (matched)")
    ax[1].set(xlabel="Frequency (MHz)", ylabel="dB", title="v_load / v_source (incl. 50/50 divider)")
    ax[2].set(xlabel="Frequency (MHz)", ylabel="ns", title="Group delay")
    # step response at the load (100 m and 1 m) through the model function itself
    fs_a = FS_A
    x = np.zeros(4096)
    x[200:] = 1.0
    t = np.arange(x.size) / fs_a * 1e9
    for L, color in zip((lengths[0], lengths[-1]), (T.BLUE, T.VERMILION)):
        y = _cable_mod.apply_coax_cable(x, "V", fs_a, L, params.CABLE_IMPEDANCE_OHM, params.CABLE_VELOCITY_FACTOR,
                                        params.CABLE_LOSS_DB_100M_SQRT_MHZ, params.CABLE_LOSS_DB_100M_PER_MHZ,
                                        params.OUTPUT_IMPEDANCE_OHM, params.LOAD_IMPEDANCE_OHM)["output"]
        ax[3].plot(t[150:1400], y[150:1400], color=color, label=f"{L:g} m")
    ax[3].set(xlabel="Time (ns)", ylabel="V (1 V source step)", title="Step response at the load")
    for a in ax:
        T.legend(a)
    _page.write_values(fig, values)
    return fig


def page_cable_signal(d, page):
    e = d["engine"]
    L = cfg.CABLE_DEMO_LENGTH_M
    _, base = e.hardware("fpga")
    _, long = e.hardware("fpga", cable_length_m=L)
    m_b = e.point("fpga", at="load")
    m_l = e.point("fpga", at="load", cable_length_m=L)
    fs_a = FS_A
    n0 = base["load_clean"].size // 2
    win = slice(n0, n0 + int(1.5e-6 * fs_a))
    t = np.arange(win.stop - win.start) / fs_a * 1e6
    fig, ax = page({**relevant("cable"), "Long cable (illustration)": f"{L:g} m",
                    "Planes": "CABLE_INPUT vs CABLE_OUTPUT"},
                   {"Baseline delay": f"{base['cable_delay_s'] * 1e9:.2f} ns",
                    "Baseline P in/out": f"{m_b['power_dbm']:.3f} dBm at load",
                    "Baseline EVM": T.evm_text(m_b['evm']),
                    f"{L:g} m delay": f"{long['cable_delay_s'] * 1e9:.1f} ns",
                    f"{L:g} m power": f"{m_l['power_dbm']:.2f} dBm", f"{L:g} m EVM": T.evm_text(m_l['evm']),
                    f"{L:g} m ACLR": T.fmt(m_l["aclr"], "dB")},
                   f"Signal at the cable input and at the cable end: the baseline 1 m cable (top) only delays the "
                   f"signal by a few ns; a {L:g} m cable (bottom) visibly delays and attenuates it and tilts the "
                   "spectrum (more loss at higher frequency).", (2, 2))
    ax[0].plot(t, base["cable_input"][win] * 1e3, color=T.IDEAL, linewidth=0.8, label="cable input")
    ax[0].plot(t, base["load_clean"][win] * 1e3, color=T.BLUE, linewidth=0.8, label="cable end")
    ax[0].set(xlabel="Time in window (us)", ylabel="mV", title="Baseline cable: waveforms")
    f1, p1 = T.psd(base["cable_input"], fs_a, base["full_scale"])
    f2, p2 = T.psd(base["load_clean"], fs_a, base["full_scale"])
    ax[1].plot(f1, p1, color=T.IDEAL, linewidth=0.6, label="cable input")
    ax[1].plot(f2, p2, color=T.BLUE, linewidth=0.6, label="cable end")
    T.psd_axes(ax[1], "Baseline cable: PSD", -170, -50, (0, 50))
    ax[2].plot(t, long["cable_input"][win] * 1e3, color=T.IDEAL, linewidth=0.8, label="cable input")
    ax[2].plot(t, long["load_clean"][win] * 1e3, color=T.VERMILION, linewidth=0.8, label="cable end")
    ax[2].set(xlabel="Time in window (us)", ylabel="mV", title=f"{L:g} m cable: waveforms")
    f3, p3 = T.psd(long["load_clean"], fs_a, long["full_scale"])
    ax[3].plot(f1, p1, color=T.IDEAL, linewidth=0.6, label="cable input")
    ax[3].plot(f3, p3, color=T.VERMILION, linewidth=0.6, label="cable end")
    T.psd_axes(ax[3], f"{L:g} m cable: PSD", -170, -50, (0, 50))
    for a in ax:
        T.legend(a, loc="upper right")
    return fig


def page_cable_sweeps(d, page):
    e = d["engine"]
    Ls = np.array(cfg.CABLE_LENGTH_SWEEP_M, float)
    r50 = [e.point("fpga", at="load", cable_length_m=float(L)) for L in Ls]
    r75 = [e.point("fpga", at="load", cable_length_m=float(L), load_impedance_ohm=75.0) for L in Ls]
    f = np.array([FC - BW / 2, FC, FC + BW / 2])
    tilt = []
    for L in Ls:
        _, r = _response(float(L), f=f)
        tilt.append(float(r["loss_db"][2] - r["loss_db"][0]))
    L0 = params.CABLE_LENGTH_M
    fig, ax = page({"Length sweep": f"{Ls[0]:g} ... {Ls[-1]:g} m", **relevant("cable", "stage"),
                    "Mismatch case": "R_L = 75 ohm on the 50 ohm cable"},
                   {**T.sweep_values("EVM", Ls, _ser(r50, "evm"), "%", L0, EVM_T),
                    **T.sweep_values("Power", Ls, _ser(r50, "power_dbm"), "dBm", L0),
                    **T.sweep_values("ACLR", Ls, _ser(r50, "aclr"), "dB", L0, T.ACLR_TARGET),
                    **T.sweep_values("Tilt", Ls, tilt, "dB", L0),
                    **T.sweep_values("EVM 75 ohm", Ls, _ser(r75, "evm"), "%", L0)},
                   "Cable length sweep measured at the cable end, matched 50 ohm load and a 75 ohm mismatch: EVM, "
                   "power, ACLR and the analytic loss tilt across the channel. Only very long cables matter at 5 MHz; "
                   "with a mismatch the reflections add a length-dependent ripple.", (2, 2))
    T.plot_sweep(ax[0], Ls, _ser(r50, "evm"), baseline=L0, logx=True, xlabel="Cable length (m)", ylabel="EVM (%)",
                 title="EVM at the cable end", color=T.BLUE, label="50 ohm load", target=EVM_T,
                 target_label=T.EVM_LABEL)
    ax[0].plot(Ls, _ser(r75, "evm"), "s--", color=T.ORANGE, markersize=3, label="75 ohm load")
    T.tidy_y(ax[0], np.r_[_ser(r50, "evm"), _ser(r75, "evm")])
    T.plot_sweep(ax[1], Ls, _ser(r50, "power_dbm"), baseline=L0, logx=True, xlabel="Cable length (m)",
                 ylabel="dBm", title="Channel power at the cable end", color=T.BLUE, label="50 ohm load")
    ax[1].plot(Ls, _ser(r75, "power_dbm"), "s--", color=T.ORANGE, markersize=3, label="75 ohm load")
    T.tidy_y(ax[1], np.r_[_ser(r50, "power_dbm"), _ser(r75, "power_dbm")])
    T.plot_sweep(ax[2], Ls, _ser(r50, "aclr"), baseline=L0, logx=True, xlabel="Cable length (m)", ylabel="dB",
                 title="ACLR", color=T.GREEN, target=T.ACLR_TARGET, target_label=f"{T.ACLR_TARGET:g} dB target")
    T.plot_sweep(ax[3], Ls, tilt, baseline=L0, logx=True, xlabel="Cable length (m)", ylabel="dB",
                 title="Loss tilt across the channel (analytic)", color=T.PURPLE)
    for a in ax:
        T.legend(a, loc="upper left")
    return fig


MC_SHORT = {"dac_iv_transimpedance_ohm": "R_T", "output_impedance_ohm": "R_out", "load_impedance_ohm": "R_L",
            "filter_cutoff_hz": "f_c", "voltage_gain": "G", "dac_full_scale_current_a": "I_FS"}


def page_monte_carlo(d, page):
    e = d["engine"]
    rng = np.random.default_rng(cfg.MC_SEED)
    base = {k: v for k, v in main_settings().items() if k in cfg.MC_TOLERANCES}
    runs, draws = [], []
    for _ in range(cfg.MC_RUNS):
        ov = {k: float(v * (1 + cfg.MC_TOLERANCES[k] * rng.uniform(-1, 1) * np.sqrt(3))) for k, v in base.items()
              if v is not None}
        draws.append(ov)
        runs.append(e.point("fpga", at="load", **ov))
    evm, p = _ser(runs, "evm"), _ser(runs, "power_dbm")
    b = d["base"]
    fig, ax = page({"Runs / seed": f"{cfg.MC_RUNS} / {cfg.MC_SEED}",
                    "Tolerances (1 sigma, uniform)": ", ".join(f"{MC_SHORT.get(k, k)} {v * 100:g} %"
                                                               for k, v in cfg.MC_TOLERANCES.items()),
                    "Level": "BEHAVIOURAL (no netlist): circuit-level Monte Carlo PENDING"},
                   {"EVM mean / max": f"{np.nanmean(evm):.3f} / {np.nanmax(evm):.3f} %",
                    "EVM baseline": T.evm_text(b['evm']),
                    "Power mean / sigma": f"{np.nanmean(p):.2f} / {np.nanstd(p):.3f} dBm",
                    "Power min / max": f"{np.nanmin(p):.2f} / {np.nanmax(p):.2f} dBm",
                    "Runs meeting EVM": f"{int(np.sum(evm <= EVM_T))} of {cfg.MC_RUNS}",
                    "Invalid runs": str(int(np.sum(~np.isfinite(evm))))},
                   "Behavioural tolerance Monte Carlo: resistor values (I/V, back-termination, load), filter cutoff, "
                   "amplifier gain and DAC full-scale current drawn uniformly within their tolerances, full chain to "
                   "the cable end. This is not a circuit-level analysis (no netlist yet); it shows how much the "
                   "output power and EVM spread from component tolerances alone.", (1, 2))
    ax[0].hist(p[np.isfinite(p)], bins=15, color=T.BLUE)
    ax[0].axvline(b["power_dbm"], color=T.VERMILION, linestyle="--", label="baseline")
    ax[0].set(xlabel="Power at the cable end (dBm)", ylabel="Runs", title="Output power spread")
    T.legend(ax[0])
    ax[1].hist(evm[np.isfinite(evm)], bins=15, color=T.GREEN)
    ax[1].axvline(b["evm"], color=T.VERMILION, linestyle="--", label="baseline")
    ax[1].set(xlabel="EVM (%)", ylabel="Runs", title="EVM spread")
    ax[1].ticklabel_format(axis="x", useOffset=False)
    T.legend(ax[1])
    return fig


def main_settings():
    import main
    return main.hardware_settings(d_fpga_placeholder())


def d_fpga_placeholder():
    return {"if_samples": None, "full_scale": None}


PAGES += [
    ("Reference Planes", "Noise and error budget per plane", page_budget),
    ("Output Stage", "Amplifier bandwidth, slew rate, current limit", page_amp_limits),
    ("Coaxial Cable", "Source / load matching and reflections", page_matching),
    ("Coaxial Cable", "Cable model: loss, transfer, delay, step", page_cable_model),
    ("Coaxial Cable", "Signal at the cable input and end", page_cable_signal),
    ("Coaxial Cable", "Cable length sweep (end to end)", page_cable_sweeps),
    ("Tolerances", "Behavioural Monte Carlo (circuit level pending)", page_monte_carlo),
]
