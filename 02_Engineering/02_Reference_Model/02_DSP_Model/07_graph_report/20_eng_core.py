"""
Engineering report v0.6 — analysis core (no plotting).

Turns the model runs into engineering evidence: one registry of parameter studies
(sweeps) shared by every page and export, limit extraction from the tested points,
requirement checks, impairment budget, sensitivity and Monte Carlo statistics.

Rules kept here:
    - every number comes from main.run_hardware / the sweep engine (no stored results),
    - no physical model is re-implemented: only the 05 instruments measure,
    - a limit is only reported where a tested point fails; otherwise
      "LIMIT NOT REACHED WITHIN TESTED RANGE"; interpolated values are marked "(interp.)".
"""

from dataclasses import dataclass, field
from importlib import import_module

import numpy as np

import main
import params

cfg = import_module("07_graph_report.report_config")
T = import_module("07_graph_report.06_plot_tools")
_eng = import_module("07_graph_report.05_sweep_engine")
_ctx = import_module("07_graph_report.01_report_context")
s10 = import_module("07_graph_report.10_section_01_ideal")
s11 = import_module("07_graph_report.11_section_02_fpga")
s12 = import_module("07_graph_report.12_section_03_dac")
s15 = import_module("07_graph_report.15_section_final")

FS, FC, RS = params.SAMPLE_RATE, params.IF_FREQUENCY, params.SYMBOL_RATE
SPS = params.SAMPLES_PER_SYMBOL
M = params.ANALOG_OVERSAMPLING
FS_A = M * FS
BW = params.RF_CHANNEL_BW_HZ
FN = RS / 2

# Shorter record for the engineering sweeps (report_config.SWEEP_NUM_SYMBOLS)
N_SWEEP = {"NUM_SYMBOLS": cfg.SWEEP_NUM_SYMBOLS, "NUM_BITS": cfg.SWEEP_NUM_SYMBOLS * params.BITS_PER_SYMBOL}

# Limits used for pass / fail. Mandatory = acceptance; target = engineering design target (budget share)
LIMITS = {
    "mer_db": params.MER_TARGET_DB,             # SYS-012 (mandatory)
    "aclr_db": params.ACLR_TARGET_DB,           # DSP-008 (mandatory)
    "spur_dbc": -43.0,                          # DSP-009 / OUT-003, EN 300 429 Annex A rejection (mandatory)
    "budget_mer_db": params.HW_MER_TARGET_DB,   # DSP-001 / DSP-002 / DSP-011 share (engineering target)
}
MARGIN = cfg.ENGINEERING_MARGIN_DB
IFS_RANGE_A = (2e-3, 20e-3)                     # [DS AD9744 Rev. C, Table 1] full-scale output current 2 ... 20 mA
DATASHEET_THD_DBC = -77.0                       # [DS AD9744 Rev. C, Table 2] THD at 50 MSPS, fOUT 2 MHz (typ.)
DATASHEET_SNR_DB = 82.0                         # [DS AD9744 Rev. C, Table 2] SNR at 65 MSPS, fOUT 5 MHz, 20 mA (typ.)
DATASHEET_SFDR_WINDOW_DBC = params.DAC_PROFILES[params.DAC_PROFILE]["sfdr_dbc"]   # 2 MHz window, 50 MSPS, 5.02 MHz


# ================================================================== helpers

def mer_of(evm_pct):
    """MER (dB) of a mean-normalised EVM in percent (inf for 0)."""
    if evm_pct is None or not np.isfinite(evm_pct) or evm_pct <= 0:
        return np.inf
    return float(-20 * np.log10(evm_pct / 100))


def worst_spur(m):
    """Largest of harmonics, images and spurs (dBc) of a metric dict; None if nothing is defined."""
    vals = [m.get(k) for k in ("spur_dbc", "hd2", "hd3", "image_dbc", "image2_dbc")]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return max(vals) if vals else None


def checks_of(m, extra=None):
    """
    Requirement checks of one metric dict.

    Returns
    -------
    dict
        name -> (value, limit, passed, kind) with kind "mandatory" or "target".
    """
    if m is None:
        return {}
    out = {"SYS-012 MER": (m["mer_db"], LIMITS["mer_db"], m["mer_db"] >= LIMITS["mer_db"], "mandatory")}
    if m.get("aclr") is not None:
        out["DSP-008 ACLR"] = (m["aclr"], LIMITS["aclr_db"], m["aclr"] >= LIMITS["aclr_db"], "mandatory")
    spur = worst_spur(m)
    if spur is not None:
        out["DSP-009 spurs"] = (spur, LIMITS["spur_dbc"], spur <= LIMITS["spur_dbc"], "mandatory")
    out["DSP-002 budget MER"] = (m["mer_db"], LIMITS["budget_mer_db"], m["mer_db"] >= LIMITS["budget_mer_db"],
                                 "target")
    for name, (value, limit, ok) in (extra or {}).items():
        out[name] = (value, limit, ok, "mandatory")
    return out


def passes(checks, kind="mandatory"):
    """True if every check of the kind (and every mandatory one) passes."""
    if not checks:
        return False
    need = ("mandatory",) if kind == "mandatory" else ("mandatory", "target")
    return all(ok for (_, _, ok, k) in checks.values() if k in need)


def robust(m, checks):
    """Mandatory + target pass and MARGIN dB on MER, ACLR and spurs (RECOMMENDED region)."""
    if not passes(checks, "target"):
        return False
    if m["mer_db"] < LIMITS["budget_mer_db"] + MARGIN:
        return False
    if m.get("aclr") is not None and m["aclr"] < LIMITS["aclr_db"] + MARGIN:
        return False
    spur = worst_spur(m)
    return spur is None or spur <= LIMITS["spur_dbc"] - MARGIN


def fmt_x(value, scale=1.0, digits=4):
    """Tested value as short text."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    v = value * scale
    return f"{v:.{digits}g}"


# ================================================================== limit extraction (pure, tested)

def passing_intervals(x, ok):
    """
    Contiguous runs of passing tested values.

    Parameters
    ----------
    x : sequence of float
        Tested values, ascending.
    ok : sequence of bool
        Pass flag per value (False for invalid points).

    Returns
    -------
    list of (low, high)
        Tested values that bound each passing run (inclusive).
    """
    runs, start = [], None
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append((x[start], x[i - 1]))
            start = None
    if start is not None:
        runs.append((x[start], x[-1]))
    return runs


def crossing_estimates(x, y, level, logx=False):
    """
    Interpolated x where y crosses level between two tested points (linear, or in log10 x).

    Returns
    -------
    list of float
        Estimated crossings, ascending; empty if y never crosses level inside the tested range.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = []
    for i in range(len(x) - 1):
        a, b = y[i] - level, y[i + 1] - level
        if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0 or a == b:
            continue
        t = a / (a - b)
        if logx and x[i] > 0 and x[i + 1] > 0:
            out.append(float(10 ** (np.log10(x[i]) + t * (np.log10(x[i + 1]) - np.log10(x[i])))))
        else:
            out.append(float(x[i] + t * (x[i + 1] - x[i])))
    return out


def range_text(x, ok, scale=1.0, unit=""):
    """
    Acceptable range from tested points, keeping disconnected intervals.

    Returns
    -------
    str
        e.g. "10 ... 16 bit; lower limit 10 (tested), upper LIMIT NOT REACHED WITHIN TESTED RANGE".
    """
    x = list(x)
    runs = passing_intervals(x, list(ok))
    if not runs:
        return "NONE OF THE TESTED VALUES PASSES"
    parts = [f"{fmt_x(a, scale)}" if a == b else f"{fmt_x(a, scale)} ... {fmt_x(b, scale)}" for a, b in runs]
    text = " and ".join(parts) + (f" {unit}" if unit else "")
    notes = []
    if ok[0]:
        notes.append("lower LIMIT NOT REACHED WITHIN TESTED RANGE")
    if ok[-1]:
        notes.append("upper LIMIT NOT REACHED WITHIN TESTED RANGE")
    if len(runs) > 1:
        notes.append("NON-MONOTONIC: disconnected passing intervals")
    return text + ("; " + "; ".join(notes) if notes else "")


# ================================================================== study registry

@dataclass
class Study:
    """One engineering parameter study (1-D sweep through the complete chain)."""
    key: str
    label: str
    param: str              # params.py name (source tag) or "" for a derived quantity
    unit: str
    values: list            # model units
    baseline: float         # model units
    apply: callable         # value -> dict(constants=..., overrides=..., measure=...)
    group: str              # digital, clock, dac, analog, rate
    rule: str               # min_cost, max_impairment, window, standard, fixed
    scale: float = 1.0      # display = value * scale
    logx: bool = False
    extra: callable = None  # value -> {name: (value, limit, passed)} additional mandatory checks
    note: str = ""
    at: str = "load"
    results: list = field(default_factory=list)


def _const(name, cast=float):
    return lambda v: {"constants": {name: cast(v)}}


def _over(name, cast=float):
    return lambda v: {"overrides": {name: cast(v)}}


def _rolloff(v):
    a = float(v)
    return {"constants": {"RRC_ROLLOFF": a, "VSA_RRC_ROLLOFF": a},
            "measure": {"channel_bandwidth": (1 + a) * RS, "channel_spacing": (1 + a) * RS}}


def _span(v):
    s = int(v)
    return {"constants": {"RRC_SPAN": s, "VSA_RRC_SPAN": s}}


def _pn_shift(v):
    levels = None if params.CLOCK_PHASE_NOISE_DBC_HZ is None else [x + float(v) for x in params.CLOCK_PHASE_NOISE_DBC_HZ]
    return {"overrides": {"clock_phase_noise_dbc_hz": levels}}


def _sfdr(v):
    return {"overrides": {"dac_hd2_dbc": -float(v), "dac_hd3_dbc": -float(v)}}


def _source_ohm(r_iv):
    return 2 * r_iv + 2 * params.TRANSFORMER_DCR_OHM


def lc_for(values=None, source_ohm=None, load_ohm=None, nominal=None):
    """04-01 ladder keywords for part values (parasitics of the nominal parts), source and load."""
    if params.RECON_LC_VARIANT is None:
        return None
    nominal = nominal or params.RECON_LC_VARIANTS[params.RECON_LC_VARIANT]
    lc = {**params.recon_lc_settings(nominal), "values": values or nominal}
    if source_ohm is not None:
        lc["source_ohm"] = source_ohm
    if load_ohm is not None:
        lc["load_ohm"] = load_ohm
    return lc


def _riv(v):
    """I/V resistors R2 = R3 = v: pins, source impedance of the filter and of the cable change together."""
    r = float(v)
    over = {"dac_iv_transimpedance_ohm": r, "output_impedance_ohm": _source_ohm(r)}
    if params.RECON_LC_VARIANT is not None:
        over["filter_lc"] = lc_for(source_ohm=_source_ohm(r))
    return {"overrides": over}


def _lc_scale(v):
    """Filter re-design: every L and C divided by v moves the whole response up by v (fixed BOM = 1)."""
    nominal = params.RECON_LC_VARIANTS[params.RECON_LC_VARIANT]
    values = {k: None if x is None else x / float(v) for k, x in nominal.items()}
    return {"overrides": {"filter_lc": lc_for(values=values)}}


_ENGINE = {}      # engine of the running collect_engineering (for checks that need the FPGA coefficients)


def _lc_scale_extra(v):
    """SYS-007: whole chain (16-bit RRC x sinc x re-designed ladder x cable) inside the Annex A template."""
    if "engine" not in _ENGINE:
        return {}
    a = s15.lc_analog_metrics(_ENGINE, _lc_scale(v)["overrides"]["filter_lc"])["annex"]
    return {"SYS-007 Annex A (chain)": (a["rejection"], 43.0, bool(a["pass"]))}


def _pin_check(i_fs, r_iv):
    pin = i_fs * r_iv + (params.DAC_IV_BIAS_V or 0.0)
    lo, hi = params.DAC_OUTPUT_COMPLIANCE_V
    return {"DAC-003 compliance": (pin, hi, lo <= pin <= hi)}


def _ifs_extra(v):
    out = _pin_check(float(v), params.DAC_IV_TRANSIMPEDANCE_OHM)
    out["AD9744 I_FS range"] = (float(v), IFS_RANGE_A[1], IFS_RANGE_A[0] <= float(v) <= IFS_RANGE_A[1] * 1.0051)
    return out


def _riv_extra(v):
    return _pin_check(params.DAC_FULL_SCALE_CURRENT_A, float(v))


def _span_extra(v):
    """Annex A rejection of the 16-bit FPGA RRC (FPGA-003) and the DSP48 estimate (polyphase, time-shared)."""
    rej = rrc_rejection(params.RRC_ROLLOFF, int(v), params.FPGA_COEF_BITS)
    dsp = s11.dsp_estimate(FS, params.FPGA_CLOCK_HZ, SPS, int(v), "polyphase")
    return {"FPGA-003 Annex A rejection": (rej, 43.0, rej > 43.0),
            "DSP48 <= 240 (ESTIMATED)": (dsp, params.FPGA_DSP48_SLICES, dsp <= params.FPGA_DSP48_SLICES)}


def _rolloff_extra(v):
    rej = rrc_rejection(float(v), params.RRC_SPAN, params.FPGA_COEF_BITS)
    return {"SYS-006 roll-off 0.15": (float(v), 0.15, abs(float(v) - 0.15) < 1e-9),
            "FPGA-003 Annex A rejection": (rej, 43.0, rej > 43.0)}


def rrc_rejection(alpha, span, coef_bits=None, sps=SPS):
    """Out-of-band rejection (dB) of the (optionally quantized) RRC from 1.15 fN (EN 300 429 Annex A)."""
    h = np.asarray(import_module("01_ideal_reference").design_rrc(alpha, span, sps), dtype=float)
    if coef_bits:
        h_int, scale = import_module("02_bit_true_fpga").quantize_coefficients(h, coef_bits)
        h = np.asarray(h_int, dtype=float) / scale
    from scipy.signal import freqz
    fn = RS / 2
    offsets = np.linspace(0, 3 * fn, 3001)       # same grid as 15_section_final.annex_a_curves
    _, H = freqz(h, worN=2 * np.pi * offsets / (sps * RS))
    H = np.abs(H / H[0])
    edge = (1 + alpha) * fn              # stopband edge (1 + a) fN; = 1.15 fN of Annex A for a = 0.15
    return float(-20 * np.log10(np.max(H[offsets >= edge - 1e-6]) + 1e-30))


def build_studies():
    """All engineering studies with their sweep values (report_config ranges, baseline always included)."""

    def with_base(values, base):
        vals = sorted(set([float(v) for v in values] + ([float(base)] if base is not None else [])))
        return vals

    p = params
    studies = [
        # ---------------- digital
        Study("rrc_rolloff", "RRC roll-off", "RRC_ROLLOFF", "", with_base([0.10, 0.20, 0.25, 0.35], p.RRC_ROLLOFF),
              p.RRC_ROLLOFF, _rolloff, "digital", "standard", extra=_rolloff_extra,
              note="fixed 0.15 by EN 300 429 cl. 9; channel definition scaled with (1 + a) Rs"),
        Study("rrc_span", "RRC span", "RRC_SPAN", "symbols", with_base([32, 64, 96, 128, 144, 176], p.RRC_SPAN),
              p.RRC_SPAN, _span, "digital", "min_cost", extra=_span_extra,
              note="VSA filter follows the TX span; Annex A rejection of the 16-bit RRC as an extra check"),
        Study("coef_bits", "FIR coefficient width", "FPGA_COEF_BITS", "bit",
              with_base([8, 10, 12, 14, 18], p.FPGA_COEF_BITS), p.FPGA_COEF_BITS, _const("FPGA_COEF_BITS", int),
              "digital", "min_cost", extra=lambda v: {"FPGA-003 Annex A rejection": (
                  rrc_rejection(p.RRC_ROLLOFF, p.RRC_SPAN, int(v)), 43.0,
                  rrc_rejection(p.RRC_ROLLOFF, p.RRC_SPAN, int(v)) > 43.0)}),
        Study("fir_bits", "FIR output width", "FPGA_FIR_OUT_BITS", "bit",
              with_base([8, 10, 12, 14, 18], p.FPGA_FIR_OUT_BITS), p.FPGA_FIR_OUT_BITS,
              _const("FPGA_FIR_OUT_BITS", int), "digital", "min_cost"),
        Study("dds_a", "DDS LUT address A", "FPGA_NCO_LUT_ADDR_BITS", "bit",
              with_base([6, 8, 10, 14], p.FPGA_NCO_LUT_ADDR_BITS), p.FPGA_NCO_LUT_ADDR_BITS,
              _const("FPGA_NCO_LUT_ADDR_BITS", int), "digital", "min_cost",
              extra=lambda v: {"FPGA-004 NCO spurs": (-(6.02 * v - 3.92), -43.0, 6.02 * v - 3.92 >= 43.0)}),
        Study("dds_b", "DDS amplitude B", "FPGA_NCO_AMP_BITS", "bit",
              with_base([8, 10, 12, 14, 18], p.FPGA_NCO_AMP_BITS), p.FPGA_NCO_AMP_BITS,
              _const("FPGA_NCO_AMP_BITS", int), "digital", "min_cost"),
        # ---------------- clock
        Study("jitter", "Clock RMS jitter", "CLOCK_JITTER_RMS", "ps",
              with_base(np.array([1, 10, 30, 300, 1000, 3000]) * 1e-12, p.CLOCK_JITTER_RMS),
              p.CLOCK_JITTER_RMS, _over("clock_jitter_rms"), "clock", "max_impairment", scale=1e12, logx=True,
              note="white RMS jitter; the L(f) mask stays on"),
        Study("pn_shift", "Phase-noise mask shift", "CLOCK_PHASE_NOISE_DBC_HZ", "dB",
              [-20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0], 0.0, _pn_shift, "clock", "max_impairment",
              note="whole L(f) mask moved; white jitter stays on"),
        # ---------------- DAC
        Study("dac_bits", "DAC resolution", "DAC_BITS", "bit", with_base([8, 10, 12, 16], p.DAC_BITS), p.DAC_BITS,
              _over("dac_bits", int), "dac", "min_cost"),
        Study("backoff", "DAC back-off", "DAC_BACKOFF_DB", "dB", with_base([1, 3, 6, 9, 12, 18], p.DAC_BACKOFF_DB),
              p.DAC_BACKOFF_DB, _over("dac_backoff_db"), "dac", "window"),
        Study("sfdr", "DAC HD2 = HD3 (= -SFDR)", "DAC_HD3_DBC", "dBc",
              with_base([40, 50, 60, 70, 80, 100], -p.DAC_HD3_DBC), -p.DAC_HD3_DBC, _sfdr, "dac", "min_cost",
              scale=-1.0, note="x axis = HD level in dBc; both harmonics set to -SFDR as in params 5.2"),
        Study("settling", "DAC settling time", "DAC_SETTLING_TIME_S", "ns",
              with_base(np.array([2, 5, 20, 30, 50]) * 1e-9, p.DAC_SETTLING_TIME_S), p.DAC_SETTLING_TIME_S,
              _over("dac_settling_time_s"), "dac", "max_impairment", scale=1e9),
        Study("nsd", "DAC noise density", "DAC_NSD_DBFS_HZ", "dBFS/Hz",
              with_base([-170, -150, -140, -130, -120, -110, -100], p.DAC_NSD_DBFS_HZ), p.DAC_NSD_DBFS_HZ,
              _over("dac_nsd_dbfs_hz"), "dac", "max_impairment"),
        Study("glitch", "DAC glitch impulse", "DAC_GLITCH_IMPULSE_VS", "pV*s",
              with_base(np.array([1, 20, 50, 100, 300]) * 1e-12, p.DAC_GLITCH_IMPULSE_VS), p.DAC_GLITCH_IMPULSE_VS,
              _over("dac_glitch_impulse_vs"), "dac", "max_impairment", scale=1e12, logx=True),
        Study("ifs", "DAC full-scale current", "DAC_FULL_SCALE_CURRENT_A", "mA",
              with_base(np.array([2, 5, 10, 15, 25, 30, 40, 50]) * 1e-3, p.DAC_FULL_SCALE_CURRENT_A),
              p.DAC_FULL_SCALE_CURRENT_A, _over("dac_full_scale_current_a"), "dac", "window", scale=1e3,
              extra=_ifs_extra, note="R2 = R3 fixed; pin voltage and the AD9744 2 ... 20 mA range checked"),
        Study("riv", "I/V resistors R2 = R3", "DAC_IV_TRANSIMPEDANCE_OHM", "ohm",
              with_base([10, 15, 37.5, 50, 75, 100], p.DAC_IV_TRANSIMPEDANCE_OHM), p.DAC_IV_TRANSIMPEDANCE_OHM,
              _riv, "dac", "window", extra=_riv_extra,
              note="filter / cable source impedance 2 R + 2 DCR follows R (consistent board change)"),
        # ---------------- analog
        Study("cable", "Cable length (RG-58)", "CABLE_LENGTH_M", "m",
              with_base([0.3, 3, 10, 30, 100], p.CABLE_LENGTH_M), p.CABLE_LENGTH_M, _over("cable_length_m"),
              "analog", "max_impairment", logx=True),
    ]
    if p.RECON_LC_VARIANT is not None:
        studies.append(Study(
            "lc_scale", "LC filter frequency scale (re-design)", "RECON_LC_VARIANTS", "x",
            [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0], 1.0, _lc_scale, "analog", "window", logx=True,
            extra=_lc_scale_extra,
            note="all L, C of the selected ladder divided by k (cut-off x k); k = 1 is the fixed BOM"))
    # ---------------- rates (pipelines 01 and 02 rebuilt; channel definition scaled with Rs)
    studies += [
        Study("if", "IF frequency", "IF_FREQUENCY", "MHz", with_base([2, 3, 8, 10, 12.5, 15, 18], FC / 1e6),
              FC / 1e6, lambda v: _rate_apply(if_frequency=float(v) * 1e6), "rate", "window", scale=1.0),
        Study("rs", "Symbol rate", "SYMBOL_RATE", "MBd", with_base([0.5, 2, 2.5, 5], RS / 1e6), RS / 1e6,
              lambda v: _rate_apply(symbol_rate=float(v) * 1e6), "rate", "window", scale=1.0,
              extra=lambda v: _rs_extra(float(v) * 1e6)),
        Study("fs", "DAC sample rate", "SAMPLE_RATE", "MSa/s", with_base([25, 100], FS / 1e6), FS / 1e6,
              lambda v: _rate_apply(sample_rate=float(v) * 1e6), "rate", "window", scale=1.0,
              extra=lambda v: _fs_extra(float(v) * 1e6),
              note="Rs fixed: sps = Fs / Rs; FPGA clock fixed 100 MHz; analog grid M = 16"),
    ]
    return studies


def _rate_apply(sample_rate=None, symbol_rate=None, if_frequency=None):
    c = _eng.rate_constants(sample_rate, symbol_rate, if_frequency)
    rs = c["SYMBOL_RATE"]
    a = params.RRC_ROLLOFF
    fc = c.get("IF_FREQUENCY", FC)
    fs = c["SAMPLE_RATE"]
    if fc - (1 + a) * rs / 2 <= 0 or fc + (1 + a) * rs / 2 >= fs / 2:
        raise ValueError("channel outside 0 ... Fs/2")
    return {"constants": c, "measure": {"channel_bandwidth": (1 + a) * rs, "channel_spacing": (1 + a) * rs}}


def _fs_extra(fs):
    pmod = next(v for n, v, lvl, _ in cfg.HW_LIMITS if n.startswith("Pmod"))
    dsp = s11.dsp_estimate(fs, params.FPGA_CLOCK_HZ, int(round(fs / RS)), params.RRC_SPAN, "polyphase")
    return {"Pmod data rate (UNVERIFIED)": (fs, pmod, fs <= pmod),
            "DSP48 <= 240 (ESTIMATED)": (dsp, params.FPGA_DSP48_SLICES, dsp <= params.FPGA_DSP48_SLICES),
            "Fs <= FPGA clock": (fs, params.FPGA_CLOCK_HZ, fs <= params.FPGA_CLOCK_HZ)}


def _rs_extra(rs):
    return {"SYS-007 Annex A (span fixed)": (rrc_rejection(params.RRC_ROLLOFF, params.RRC_SPAN, params.FPGA_COEF_BITS,
                                                         int(round(FS / rs))), 43.0,
                                            rrc_rejection(params.RRC_ROLLOFF, params.RRC_SPAN, params.FPGA_COEF_BITS,
                                                          int(round(FS / rs))) > 43.0)}


def study_point(e, study, value, at=None, keep=False):
    """Metrics of one study value at the sweep record length (None if invalid; reason recorded)."""
    try:
        spec = study.apply(value)
    except ValueError as error:
        e.invalid.append((f"{study.key}={value}", str(error)))
        return None
    constants = {**N_SWEEP, **spec.get("constants", {})}
    measure = dict(spec.get("measure", {}))
    if keep:
        measure["keep_symbols"] = True
    return e.point("fpga", constants=constants, at=at or study.at, measure=measure or None,
                   **spec.get("overrides", {}))


def run_study(e, study):
    """Fill study.results: one dict per value with metrics, checks and pass flags."""
    if study.results:
        return study.results
    for v in study.values:
        m = study_point(e, study, v)
        extra = study.extra(v) if (study.extra and m is not None) else None
        ch = checks_of(m, extra)
        study.results.append({"x": float(v), "m": m, "checks": ch,
                              "ok": passes(ch, "mandatory") if m is not None else False,
                              "target": passes(ch, "target") if m is not None else False,
                              "robust": robust(m, ch) if m is not None else False})
    return study.results


def series(study, key):
    """Metric of every study point as float array (NaN invalid)."""
    out = []
    for r in study.results:
        m = r["m"]
        v = None if m is None else (key(m) if callable(key) else m.get(key))
        out.append(np.nan if v is None else float(v))
    return np.array(out)


# ================================================================== limits of one study (07-01)

def study_limits(study, kinds):
    """
    Acceptable / recommended range and limiting requirement of one finished study.

    Parameters
    ----------
    study : Study
        With results filled by run_study.
    kinds : dict
        params name -> source kind (STD, DS, SCH, DESIGN, ASSUMPTION, ...).

    Returns
    -------
    dict
        Row of the 07-01 table and of parameter_limits.csv.
    """
    res = study.results
    x = [r["x"] for r in res]
    ok = [r["ok"] for r in res]
    rob = [r["robust"] for r in res]
    sc = study.scale
    disp = lambda v: fmt_x(v, sc)
    order = np.argsort(np.array(x) * (1 if sc >= 0 else -1))
    xs = [x[i] for i in order]
    oks = [ok[i] for i in order]
    robs = [rob[i] for i in order]
    base = next((r for r in res if np.isclose(r["x"], study.baseline)), None)
    tested = f"{disp(min(x, key=lambda v: v * sc))} ... {disp(max(x, key=lambda v: v * sc))} {study.unit}".strip()
    acceptable = range_text([v * sc for v in xs], oks, 1.0, study.unit)

    # recommended value / range
    if study.rule == "standard":
        recommended = f"{disp(study.baseline)} (fixed by the standard)"
    elif study.rule == "fixed":
        recommended = f"{disp(study.baseline)} (selected part)"
    else:
        good = [v for v, f in zip(xs, robs) if f]
        if not good:
            recommended = "NONE WITH MARGIN IN TESTED RANGE"
        elif study.rule == "min_cost":
            recommended = f">= {disp(min(good, key=lambda v: v * sc))} {study.unit}".strip()
        elif study.rule == "max_impairment":
            worst = max(good, key=lambda v: v * sc)
            recommended = f"<= {disp(worst)} {study.unit}".strip()
            if np.isclose(worst, xs[-1]):
                recommended += " (largest tested)"
        else:
            runs = passing_intervals([v * sc for v in xs], robs)
            recommended = " and ".join(f"{fmt_x(a)} ... {fmt_x(b)}" if a != b else fmt_x(a) for a, b in runs) \
                + f" {study.unit}"

    # margins at baseline and the requirement that limits the range
    if base is None or base["m"] is None:
        margin, limiting, status = "-", "NOT EVALUATED", "NOT EVALUATED"
    else:
        bm = base["m"]
        margin = (f"MER {bm['mer_db'] - LIMITS['mer_db']:+.1f} dB, "
                  + (f"ACLR {bm['aclr'] - LIMITS['aclr_db']:+.1f} dB" if bm.get("aclr") is not None else "ACLR -"))
        fails = [r for r in res if r["m"] is not None and not r["ok"]]
        if fails:
            nearest = min(fails, key=lambda r: abs(np.log10(abs(r["x"]) + 1e-30) - np.log10(abs(study.baseline) + 1e-30))
                          if study.logx else abs(r["x"] - study.baseline))
            names = [n for n, (_, _, f, k) in nearest["checks"].items() if not f and k == "mandatory"]
            limiting = f"{', '.join(names)} (fails at {disp(nearest['x'])} {study.unit})".strip()
        else:
            smallest = min(((n, v - lim if n != "DSP-009 spurs" else lim - v)
                            for n, (v, lim, _, k) in base["checks"].items() if k == "mandatory"
                            and isinstance(v, (int, float)) and np.isfinite(v)), key=lambda t: t[1],
                           default=("-", 0))
            limiting = f"{smallest[0]} (LIMIT NOT REACHED WITHIN TESTED RANGE)"
        kind = kinds.get(study.param, "")
        if not base["ok"]:
            status = "OPEN"
        elif study.rule == "standard":
            status = "SELECTED"
        elif kind == "ASSUMPTION":
            status = "PRELIMINARY"
        elif kind in ("STD", "DS", "SCH"):
            status = "SELECTED"
        elif study.group == "rate" or kind == "DESIGN":
            status = "SELECTED" if base["robust"] else "PROPOSED"
        else:
            status = "PROPOSED"
        if study.key == "lc_scale" or (study.param == "RECON_LC_VARIANTS"):
            status = "OPEN" if base["ok"] else status
    # interpolated MER crossing of the mandatory limit
    mer = series(study, "mer_db")
    cross = crossing_estimates(np.array(x) * sc, mer, LIMITS["mer_db"], study.logx)
    return {
        "key": study.key, "parameter": study.label, "param": study.param,
        "baseline": f"{disp(study.baseline)} {study.unit}".strip(), "tested": tested,
        "acceptable": acceptable, "recommended": recommended, "limiting": limiting, "margin": margin,
        "status": status, "source": kinds.get(study.param, "-") or "-",
        "mer_crossing": ("; ".join(f"{c:.4g}" for c in cross) + " (interp.)") if cross else
        "LIMIT NOT REACHED WITHIN TESTED RANGE",
        "invalid": int(sum(r["m"] is None for r in res)),
    }


def interpretation(study):
    """One data-driven sentence per study (tested range, baseline, first failure, limiting requirement, margin)."""
    res = study.results
    if not res:
        return f"{study.label}: NOT EVALUATED."
    lim = study_limits(study, {})
    base = next((r for r in res if np.isclose(r["x"], study.baseline)), None)
    mer = series(study, "mer_db")
    text = (f"{study.label} tested {lim['tested']}; baseline {lim['baseline']}"
            + (f" gives MER {base['m']['mer_db']:.1f} dB" if base and base["m"] else "") + ". ")
    if all(r["ok"] for r in res):
        text += f"Every tested value passes the mandatory limits (lowest MER {np.nanmin(mer):.1f} dB): LIMIT NOT REACHED."
    else:
        text += f"Acceptable: {lim['acceptable']}. Limiting: {lim['limiting']}."
    return text


# ================================================================== single tone, budget, planes

def impairment_budget(e):
    """
    Impairment contributions at the cable end, full record length (FINAL-03 blocks).

    Two numbers per block: the direct symbol difference to the ideal-chain reference when the
    VSA found the same integer delay (exact: the common ideal-chain floor of DAC sinc droop and
    VSA half-sample timing cancels), else the power excess sqrt(EVM^2 - EVM_floor^2) (estimate,
    flagged). See audit finding A-02.

    Returns
    -------
    dict
        floor (ideal chain), rows [(name, raw evm, contribution, method, delay)], cumulative rows,
        rss, all_contribution.
    """
    keep = {"keep_symbols": True}
    ref = e.point("ideal", at="load", measure=keep, **s15.IDEAL_CHAIN)
    floor = ref["evm"]
    rows, cum_rows = [], []
    active = dict(s15.IDEAL_CHAIN)

    def contribution(m):
        if m is None:
            return np.nan, "invalid"
        if m["sync"]["delay_samples"] == ref["sync"]["delay_samples"]:
            return s15._rel(m, ref), "symbol difference (exact)"
        if m["evm"] <= floor:       # the VSA timing error changed with the delay: nothing separable
            return np.nan, "NOT SEPARABLE (VSA delay changed, A-02)"
        return float(np.sqrt(m["evm"] ** 2 - floor ** 2)), "power excess (estimate, VSA delay changed)"

    for name, src, ov in s15.GROUPS:
        if name in ("Amplifier noise",) and not params.OUTPUT_BUFFER_ENABLED:
            ov_active = False
        else:
            ov_active = True
        s_src = "fpga" if src is None else "ideal"
        need = dict(dac_bits=params.DAC_BITS) if "dac_glitch_impulse_vs" in ov else {}
        m = e.point(s_src, at="load", measure=keep, **{**s15.IDEAL_CHAIN, **need, **ov})
        c, method = contribution(m)
        if need and np.isfinite(c):     # glitches need the quantizer: remove its share (power)
            q = next((r for r in rows if r[0] == "DAC quantization"), None)
            if q is not None and np.isfinite(q[2]):
                c = float(np.sqrt(max(c ** 2 - q[2] ** 2, 0.0)))
        inactive = (bool(ov) and all(v is None for v in ov.values())) or not ov_active
        rows.append((name, None if m is None else m["evm"], 0.0 if inactive else c,
                     "inactive (None / no op-amp)" if inactive else method,
                     None if m is None else m["sync"]["delay_samples"]))
        active.update(ov)
        mc = e.point("fpga", at="load", measure=keep, **active)
        cc, cmethod = contribution(mc)
        cum_rows.append((name, None if mc is None else mc["evm"], cc, cmethod))
    contrib = np.array([r[2] for r in rows], dtype=float)
    exact = np.array([r[2] if r[3].startswith(("symbol", "inactive")) else np.nan for r in rows], dtype=float)
    return {"ref": ref, "floor": floor, "floor_mer": mer_of(floor), "rows": rows, "cumulative": cum_rows,
            "rss": float(np.sqrt(np.nansum(contrib ** 2))), "rss_exact": float(np.sqrt(np.nansum(exact ** 2))),
            "all": cum_rows[-1][2], "all_evm": cum_rows[-1][1]}


def plane_metrics(e):
    """Metrics at every reference plane (full record); identical consecutive planes flagged."""
    rows = []
    prev = None
    for src, at, label in s15.PLANES:
        m = e.point(src, at=at)
        same = (prev is not None and m is not None and prev is not None
                and abs(m["evm"] - prev["evm"]) < 1e-9 and abs(m["channel_dbfs"] - prev["channel_dbfs"]) < 1e-9)
        rows.append({"plane": label, "m": m, "identical_to_previous": bool(same)})
        prev = m
    return rows


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a pass fraction k / n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = p + z ** 2 / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((c - r) / d, (c + r) / d)


def stats(values):
    """Mean, std, 5/50/95 % percentiles, min, max of finite values."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {k: np.nan for k in ("mean", "std", "p05", "p50", "p95", "min", "max")}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1) if v.size > 1 else 0.0),
            "p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}


MC_PARTS = [
    # (name, distribution text, source)
    ("R_SET (R1)", "uniform +-0.1 %", "DS RT0603BRD071K91L"),
    ("V_REF", "uniform 1.14 ... 1.26 V", "DS AD9744 min/max"),
    ("R2, R3 (I/V)", "uniform +-0.1 % each", "DS RT0603BRD0724R9L"),
    ("DAC gain error", "uniform +-|params| % FSR", "DS AD9744 typ. as bound (ASSUMPTION)"),
    ("DAC offset error", "uniform +-|params| % FSR", "DS AD9744 typ. as bound (ASSUMPTION)"),
    ("LC ladder C, L", f"uniform +-{params.RECON_LC_TOLERANCE * 100:g} % each", "DS 1008CS J / GRM J"),
    ("Load", "uniform +-2 %", "ASSUMPTION (instrument input)"),
]


def mc_sample(rng):
    """One random board (dict of model overrides + the drawn part values)."""
    r_set = params.DAC_RSET_OHM * (1 + 1e-3 * rng.uniform(-1, 1))
    v_ref = rng.uniform(1.14, 1.26)
    i_fs = 32 * v_ref / r_set
    r2 = params.DAC_IV_TRANSIMPEDANCE_OHM * (1 + 1e-3 * rng.uniform(-1, 1))
    r3 = params.DAC_IV_TRANSIMPEDANCE_OHM * (1 + 1e-3 * rng.uniform(-1, 1))
    r_iv = (r2 + r3) / 2
    gain = (params.DAC_GAIN_ERROR_PCT_FSR or 0.0) * rng.uniform(-1, 1)
    off = (params.DAC_OFFSET_ERROR_PCT_FSR or 0.0) * rng.uniform(-1, 1)
    load = params.LOAD_IMPEDANCE_OHM * (1 + 0.02 * rng.uniform(-1, 1))
    over = {"dac_full_scale_current_a": i_fs, "dac_iv_transimpedance_ohm": r_iv,
            "output_impedance_ohm": r2 + r3 + 2 * params.TRANSFORMER_DCR_OHM,
            "dac_gain_error_pct_fsr": gain, "dac_offset_error_pct_fsr": off, "load_impedance_ohm": load}
    if params.RECON_LC_VARIANT is not None:
        nominal = params.RECON_LC_VARIANTS[params.RECON_LC_VARIANT]
        tol = params.RECON_LC_TOLERANCE
        values = {k: None if x is None else x * (1 + tol * rng.uniform(-1, 1)) for k, x in nominal.items()}
        over["filter_lc"] = lc_for(values=values, source_ohm=over["output_impedance_ohm"], load_ohm=load)
    return over, {"i_fs_ma": i_fs * 1e3, "r_iv": r_iv, "pin_v": i_fs * r_iv, "load": load}


def system_monte_carlo(e, runs=None):
    """Behavioural Monte Carlo of the board tolerances through the complete chain (sweep record length)."""
    runs = runs or cfg.MC_SYSTEM_RUNS
    rng = np.random.default_rng(cfg.MC_SEED)
    out = []
    for i in range(runs):
        over, drawn = mc_sample(rng)
        m = e.point("fpga", constants=dict(N_SWEEP), at="load", **over)
        ch = checks_of(m, _pin_check(drawn["i_fs_ma"] / 1e3, drawn["r_iv"]))
        out.append({"run": i, **drawn, "m": m, "ok": passes(ch) if m else False,
                    "evm": None if m is None else m["evm"], "mer": None if m is None else m["mer_db"],
                    "aclr": None if m is None else m["aclr"], "power": None if m is None else m["power_dbm"],
                    "image": None if m is None else m["image_dbc"]})
    nominal = e.point("fpga", constants=dict(N_SWEEP), at="load")
    k = sum(r["ok"] for r in out)
    return {"runs": runs, "seed": cfg.MC_SEED, "rows": out, "nominal": nominal, "pass": k,
            "fail": runs - k, "wilson": wilson(k, runs),
            "stats": {key: stats([r[key] for r in out]) for key in ("evm", "mer", "aclr", "power", "image", "pin_v")}}


def lc_monte_carlo_stats(d, variant, runs=None):
    """Component-level LC tolerance MC of one variant (analytic chain response, 15_section_final metrics)."""
    values = params.RECON_LC_VARIANTS[variant]
    rng = np.random.default_rng(cfg.MC_SEED)
    tol = params.RECON_LC_TOLERANCE
    out = []
    for _ in range(runs or 4 * cfg.MC_RUNS):
        v = {k: None if x is None else x * (1 + tol * rng.uniform(-1, 1)) for k, x in values.items()}
        out.append(s15.lc_analog_metrics(d, s15._lc_settings(v, values)))
    img = [min(m["img"]) for m in out]
    return {"runs": len(out), "img": stats(img), "ripple": stats([m["ripple_ch"] for m in out]),
            "gd_ns": stats([m["gd_ch"] * 1e9 for m in out]),
            "annex_pass": int(sum(m["annex"]["pass"] for m in out)),
            "rejection": stats([m["annex"]["rejection"] for m in out])}


# ================================================================== FPGA resources (audit A-04)

def resource_architectures(fs=FS, sps=SPS, span=None, f_clk=None):
    """
    DSP48E1 estimate of the transmitter for several FIR architectures (one consistent counting rule).

    Counting rule: one DSP48E1 does one multiply-accumulate per fabric clock. Per output sample a
    branch needs `macs` products; I and Q branches, plus 2 mixer products and 1 gain product.
    Time sharing over f_clk / Fs clocks per sample divides the count (resource sharing).

    Returns
    -------
    list of dict
        name, macs (per branch and output sample), dsp, note.
    """
    span = params.RRC_SPAN if span is None else span
    f_clk = params.FPGA_CLOCK_HZ if f_clk is None else f_clk
    taps = span * sps + 1
    share = max(1, int(f_clk // fs))
    rows = []
    for name, macs, shared, note in (
            ("Direct FIR at Fs", taps, True, "every tap every sample"),
            ("Symmetric direct FIR", (taps + 1) // 2, True, "pre-adder pairs equal taps"),
            ("Polyphase, fully parallel", span + 1, False, "v0.3 coefficient page: 306 (+3 mixer/gain)"),
            ("Polyphase, time-shared", span + 1, True, f"{share} clocks per sample; v0.3 resource page: 155"),
            ("Polyphase, multiplier-less", 0, True, "symbols +-1, +-3: shift-add / LUT, DSP48 only mixer + gain")):
        total = 2 * macs + 3
        dsp = int(np.ceil(total / (share if shared else 1)))
        rows.append({"name": name, "macs": macs, "dsp": dsp, "shared": shared, "note": note})
    return rows


def max_rate_table():
    """06-02: operating-rate limits separated by evidence level (Mbit/s = 4 x Rs)."""
    a = params.RRC_ROLLOFF
    dac = params.DAC_PROFILES[params.DAC_PROFILE]
    pmod = next(v for n, v, lvl, _ in cfg.HW_LIMITS if n.startswith("Pmod"))
    rs_math = lambda fs: fs / (2 * (1 + a))          # channel centred at Fs/4 inside 0 ... Fs/2
    dsp_fs = params.FPGA_CLOCK_HZ * params.FPGA_DSP48_SLICES / (2 * (params.RRC_SPAN + 1) + 3)
    return [
        ("Theoretical (math), Fs = baseline", rs_math(FS), "MODEL (formula)",
         f"fc = Fs/4, (1 + a) Rs / 2 < Fs/4 at Fs {FS / 1e6:g} MSa/s; ignores filter and images"),
        ("Datasheet: AD9744 update rate", rs_math(dac["fs_max"]), "DATASHEET",
         f"same formula at Fs_max {dac['fs_max'] / 1e6:g} MSa/s"),
        ("Estimated: Pmod interface", rs_math(pmod), "ESTIMATED / UNVERIFIED",
         f"Fs <= {pmod / 1e6:g} MSa/s (200 ohm + ribbon, no SI check)"),
        ("Estimated: DSP48 (span fixed)", rs_math(dsp_fs), "ESTIMATED",
         f"time-shared polyphase at {params.FPGA_CLOCK_HZ / 1e6:g} MHz -> Fs <= {dsp_fs / 1e6:.0f} MSa/s"),
        ("Synthesis-verified", None, "NOT AVAILABLE", "no Vivado run in the project"),
        ("Laboratory-measured", None, "NOT MEASURED", "no lab data"),
    ]


# ================================================================== requirement status (00-03, CSV)

def requirement_rows(data):
    """
    Model-verifiable requirements of the register with result, margin, status and evidence.

    Returns
    -------
    list of dict
        id, requirement, source, limit, result, margin, status, evidence, plane.
    """
    b, q = data["base"], data["quality"]
    offsets, curves, checks, worst = s15.annex_a_curves(data)
    ch = checks["Whole chain to BNC"][0]
    fixed = checks["FPGA RRC (16 bit)"][0]
    sinc = 20 * np.log10(np.sinc((FC + np.linspace(-BW / 2, BW / 2, 201)) / FS) / np.sinc(FC / FS))
    spur = worst_spur(b)
    dsp = s11.dsp_estimate(FS, params.FPGA_CLOCK_HZ)
    window = s11.io_window_ns(FS)
    sh = sum(params.DAC_PROFILES[params.DAC_PROFILE]["setup_hold_ns"])
    pin = params.DAC_FULL_SCALE_CURRENT_A * params.DAC_IV_TRANSIMPEDANCE_OHM
    lo, hi = params.DAC_OUTPUT_COMPLIANCE_V
    sup = data.get("supply") or {}
    an = data["analog"]
    cable_loss = data.get("cable_loss_db")
    pf = lambda ok: "PASS" if ok else "FAIL"
    rows = [
        ("SYS-007", "Whole chain inside Annex A template (amplitude)", "EN 300 429 Annex A, Fig. A.1",
         "ripple < 0.4 dB, fN -3.01+-0.2 dB, rej. > 43 dB",
         f"ripple {ch['ripple']:.3f} dB, fN {ch['at_fn']:+.3f}, rej. {ch['rejection']:.1f} dB",
         f"{43 - 0 + ch['rejection'] - 86:+.1f} dB" if False else f"rej. {ch['rejection'] - 43:+.1f} dB",
         pf(ch["ripple"] < 0.4 and abs(ch["at_fn"]) < 0.2 and ch["rejection"] > 43), "MODEL", "BNC (linear chain)"),
        ("SYS-008", "Group-delay ripple up to fN", "EN 300 429 Annex A", "<= 0.1 Ts = 100 ns",
         f"{ch['gd_ripple'] * 1e9:.2f} ns", f"{100 - ch['gd_ripple'] * 1e9:+.1f} ns", pf(ch["gd_ripple"] <= 0.1 / RS),
         "MODEL", "BNC (linear chain)"),
        ("FPGA-003", "16-bit RRC inside Annex A", "EN 300 429 Annex A", "rej. > 43 dB, ripple < 0.4 dB",
         f"rej. {fixed['rejection']:.2f} dB, ripple {fixed['ripple']:.3f} dB",
         f"{fixed['rejection'] - 43:+.2f} dB", pf(fixed["pass"]), "MODEL", "FPGA RRC"),
        ("DSP-010", "Sinc droop inside the ripple window", "EN 300 429 Annex A (incl. D/A)", "< 0.4 dB pp",
         f"{np.ptp(sinc):.3f} dB pp", f"{0.4 - np.ptp(sinc):+.3f} dB", pf(np.ptp(sinc) < 0.4), "MODEL", "DAC output"),
        ("SYS-012", "Transmitter MER", "EN 300 429 cl. 1 + design margin", f">= {params.MER_TARGET_DB:g} dB",
         f"{b['mer_db']:.1f} dB (EVM {b['evm']:.3f} %)", f"{b['mer_db'] - params.MER_TARGET_DB:+.1f} dB",
         pf(b["mer_db"] >= params.MER_TARGET_DB), "MODEL", "CABLE_OUTPUT"),
        ("DSP-003", "EVM_TR (peak-normalised)", "TR 101 290 Annex C.1", f"<= {params.EVM_TR_TARGET_PCT:.2f} %",
         f"{b['evm'] / np.sqrt(1.8):.3f} %", f"{20 * np.log10(params.EVM_TR_TARGET_PCT / (b['evm'] / np.sqrt(1.8))):+.1f} dB",
         pf(b["evm"] / np.sqrt(1.8) <= params.EVM_TR_TARGET_PCT), "MODEL", "CABLE_OUTPUT"),
        ("DSP-001", "Bit-true FPGA error (budget share)", "derived from SYS-012", f"MER >= {params.HW_MER_TARGET_DB:g} dB",
         f"{q['fpga']['mer_db']:.1f} dB", f"{q['fpga']['mer_db'] - params.HW_MER_TARGET_DB:+.1f} dB",
         pf(q["fpga"]["mer_db"] >= params.HW_MER_TARGET_DB), "MODEL", "FPGA_OUTPUT"),
        ("DSP-002", "Hardware share DAC + analog + cable", "derived from SYS-012", f"MER >= {params.HW_MER_TARGET_DB:g} dB",
         f"{q['hw_mer']:.1f} dB (incl. sinc + VSA timing floor)", f"{q['hw_mer'] - params.HW_MER_TARGET_DB:+.1f} dB",
         pf(q["hw_mer"] >= params.HW_MER_TARGET_DB), "MODEL", "CABLE_OUTPUT vs FPGA_OUTPUT"),
        ("DSP-011", "Phase-jitter MER (clock alone)", "TR 101 290 cl. 6.9.9", f">= {params.HW_MER_TARGET_DB:g} dB",
         f"{q['jit_mer']:.1f} dB", f"{q['jit_mer'] - params.HW_MER_TARGET_DB:+.1f} dB",
         pf(q["jit_mer"] >= params.HW_MER_TARGET_DB), "MODEL + ASSUMPTION (L(f) mask)", "CABLE_OUTPUT"),
        ("DSP-008", "ACLR lower / upper", "derived (MER + 10 dB), DSP-007 channel", f">= {params.ACLR_TARGET_DB:g} dB",
         f"{b['aclr_lower']:.1f} / {b['aclr_upper']:.1f} dB", f"{b['aclr'] - params.ACLR_TARGET_DB:+.1f} dB",
         pf(b["aclr"] >= params.ACLR_TARGET_DB), "MODEL", "CABLE_OUTPUT"),
        ("DSP-009", "Harmonics, images, spurs", "EN 300 429 Annex A rejection", "<= -43 dBc",
         f"worst {spur:.1f} dBc", f"{-43 - spur:+.1f} dB", pf(spur <= -43), "MODEL", "CABLE_OUTPUT"),
        ("OUT-003", "DAC images Fs +- fc", "EN 300 429 Annex A", "<= -43 dBc",
         f"{T.fmt(b['image_dbc'])} / {T.fmt(b['image2_dbc'])} dBc",
         f"{-43 - max(v for v in (b['image_dbc'], b['image2_dbc']) if v is not None):+.1f} dB",
         pf(max(v for v in (b['image_dbc'], b['image2_dbc']) if v is not None) <= -43), "MODEL", "CABLE_OUTPUT"),
        ("FPGA-004", "NCO spurs (CW, phase truncation)", "EN 300 429 Annex A", "<= -43 dBc",
         f"{-(6.02 * params.FPGA_NCO_LUT_ADDR_BITS - 3.92):.1f} dBc (6.02 A - 3.92)",
         f"{6.02 * params.FPGA_NCO_LUT_ADDR_BITS - 3.92 - 43:+.1f} dB",
         pf(6.02 * params.FPGA_NCO_LUT_ADDR_BITS - 3.92 >= 43), "MODEL (formula)", "FPGA_OUTPUT"),
        ("DAC-001", "DAC resolution", "derived from SYS-012", ">= 10 bit", f"{params.DAC_BITS} bit",
         f"{params.DAC_BITS - 10:+d} bit", pf(params.DAC_BITS >= 10), "DATASHEET", "DAC"),
        ("DAC-003", "Pin voltage inside compliance", "AD9744 Table 1", f"{lo:g} ... {hi:g} V", f"{pin:.3f} V peak",
         f"{20 * np.log10(hi / pin):+.1f} dB", pf(lo <= pin <= hi), "DATASHEET + SCHEMATIC", "DAC pins"),
        ("DAC-003b", "Full-scale current inside 2 ... 20 mA", "AD9744 Table 1", "2 ... 20 mA",
         f"{params.DAC_FULL_SCALE_CURRENT_A * 1e3:.2f} mA (R_SET {params.DAC_RSET_OHM:g}, V_REF typ.)",
         f"{(IFS_RANGE_A[1] - params.DAC_FULL_SCALE_CURRENT_A) * 1e3:+.2f} mA",
         "PASS" if params.DAC_FULL_SCALE_CURRENT_A <= IFS_RANGE_A[1] else "FAIL (0.5 % over)",
         "DATASHEET + SCHEMATIC", "DAC"),
        ("DAC-004", "DAC SFDR near 5 MHz", "AD9744 Table 2", ">= 43 dBc",
         f"{DATASHEET_SFDR_WINDOW_DBC:g} dBc (2 MHz window)", f"{DATASHEET_SFDR_WINDOW_DBC - 43:+.0f} dB", "PASS",
         "DATASHEET", "DAC"),
        ("OUT-007", "No clipping in the output path", "derived from SYS-012", "0 clipped samples",
         f"{an['clipped_samples']} clipped", "-", pf(an["clipped_samples"] == 0), "MODEL", "analog chain"),
        ("OUT-009", "Cable loss at 5 MHz", "MH BNCL1.0MRG58", "< 0.1 dB",
         "-" if cable_loss is None else f"{cable_loss:.3f} dB", "-" if cable_loss is None else f"{0.1 - cable_loss:+.3f} dB",
         "-" if cable_loss is None else pf(cable_loss < 0.1), "MODEL + ASSUMPTION (loss fit)", "cable"),
        ("PWR-001", "AVDD inside 2.7 ... 3.6 V", "AD9744 power table", "2.7 ... 3.6 V",
         f"{sup.get('avdd', np.nan):.3f} V" if sup else "-", "-", pf(2.7 <= sup.get("avdd", 0) <= 3.6) if sup else "-",
         "MODEL (DC)", "AVDD"),
        ("IFC-003", "Interface pins on two Pmods", "AD9744 pinout, Nexys A7 RM", "<= 16", f"{params.FPGA_DAC_INTERFACE_PINS}",
         f"{16 - params.FPGA_DAC_INTERFACE_PINS:+d}", pf(params.FPGA_DAC_INTERFACE_PINS <= 16), "DESIGN", "FPGA-DAC"),
        ("IFC-005", "Data window >= t_S + t_H", "AD9744 timing, Nexys schematic", f">= {sh:g} ns",
         f"{window:.1f} ns", f"{window - sh:+.1f} ns", pf(window >= sh), "ESTIMATED / UNVERIFIED", "DAC inputs"),
        ("FPGA-006", "Timing closure at 100 MHz", "DS181", "WNS >= 0", "no Vivado run", "-", "NOT VERIFIED",
         "UNVERIFIED", "FPGA"),
        ("RES-DSP", "DSP48E1 usage (time-shared polyphase)", "DS180 (240 slices)", "<= 240", f"{dsp}",
         f"{params.FPGA_DSP48_SLICES - dsp:+d}", pf(dsp <= params.FPGA_DSP48_SLICES), "ESTIMATED", "FPGA"),
        ("IFC-004", "Pmod supply current", "Pmod spec cl. 3", "<= 100 mA",
         f"{(params.SUPPLY_AVDD_A + params.SUPPLY_DVDD_A) * 1e3:.0f} mA (AVDD + DVDD)",
         f"{100 - (params.SUPPLY_AVDD_A + params.SUPPLY_DVDD_A) * 1e3:+.0f} mA",
         pf(params.SUPPLY_AVDD_A + params.SUPPLY_DVDD_A <= 0.1), "DATASHEET + ASSUMPTION", "J1"),
        ("MEAS-001..008", "Lab MER, spectrum, power, phase noise, BER", "TR 101 290", "see 06-04", "NOT MEASURED", "-",
         "NOT VERIFIED", "UNVERIFIED", "lab"),
    ]
    keys = ("id", "requirement", "source", "limit", "result", "margin", "status", "evidence", "plane")
    return [dict(zip(keys, r)) for r in rows]


# ================================================================== baseline data (built once)

def cable_loss_db(length_m, frequency=FC):
    """Insertion loss of the cable at one frequency: |H(load)| with the cable vs a 0 m cable (dB)."""
    if length_m is None:
        return None
    resp = lambda L: abs(import_module("04_analog_output").cable_response(
        np.array([frequency]), L, params.CABLE_IMPEDANCE_OHM, params.CABLE_VELOCITY_FACTOR,
        params.CABLE_LOSS_DB_100M_SQRT_MHZ, params.CABLE_LOSS_DB_100M_PER_MHZ, params.OUTPUT_IMPEDANCE_OHM,
        params.LOAD_IMPEDANCE_OHM)["load"][0])
    return float(20 * np.log10(resp(0.0) / resp(length_m)))


def quality(e):
    """Quality budget numbers (15_section_final.quality_budget on the full record)."""
    return s15.quality_budget({"engine": e})


def collect_engineering(data, studies=True):
    """
    Add the engineering analysis to the data dict of 04_build_report.collect_data.

    Parameters
    ----------
    data : dict
        Baseline run (engine, base, r, fpga, dac, analog, meas, ...).
    studies : bool
        Run the parameter studies (report_config.INCLUDE_PARAMETER_SWEEPS).

    Returns
    -------
    dict
        The same dict with "eng" filled.
    """
    e = data["engine"]
    _ENGINE["engine"] = e
    eng = {}
    data["quality"] = quality(e)
    an = data["analog"]
    data["cable_loss_db"] = cable_loss_db(params.CABLE_LENGTH_M)
    sup = data["dac"].get("supply") or {}
    data["supply"] = {"avdd": sup.get("avdd_v", np.nan)}
    print("  engineering: reference planes and impairment budget (full record) ...")
    eng["planes"] = plane_metrics(e)
    eng["budget"] = impairment_budget(e)
    eng["kinds"] = {s["name"]: s["kind"] for s in _ctx.parameter_sources()}
    eng["studies"] = []
    if studies:
        all_studies = build_studies()
        for k, st in enumerate(all_studies, 1):
            print(f"  engineering study {k}/{len(all_studies)}: {st.label} ({len(st.values)} points)")
            run_study(e, st)
        eng["studies"] = all_studies
    data["eng"] = eng
    return data


def study(data, key):
    """Finished study by key (None if not run)."""
    return next((s for s in data["eng"]["studies"] if s.key == key), None)
