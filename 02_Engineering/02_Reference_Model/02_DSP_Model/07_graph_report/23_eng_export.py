"""
Engineering report v0.6 — numerical exports, run information and the revision comparison.

Files written next to the PDF (report_config.EXPORT_NUMERICAL_RESULTS):
    summary.json, requirements_status.csv, parameter_sweeps.csv, parameter_limits.csv,
    impairment_budget.csv, reference_plane_metrics.csv, component_tolerance_results.csv,
    params_snapshot.py, report_config_snapshot.py, Parameter_Sources.md, audit_findings.md,
    terminal_report.txt
"""

import csv
import json
import platform
import shutil
import subprocess
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np

import params

C = import_module("07_graph_report.20_eng_core")
B = import_module("07_graph_report.22_eng_pages_b")
cfg = import_module("07_graph_report.report_config")
_ctx = import_module("07_graph_report.01_report_context")

# Metrics compared between two runs (key in summary.json "baseline", unit, digits)
REVISION_METRICS = [("evm", "%", 4), ("mer_db", "dB", 2), ("power_dbm", "dBm", 2), ("aclr", "dB", 1),
                    ("hd2", "dBc", 1), ("hd3", "dBc", 1), ("spur_dbc", "dBc", 1), ("image_dbc", "dBc", 1),
                    ("floor_dbfs_hz", "dBFS/Hz", 1)]


def _num(v):
    """JSON-safe number (None for NaN / inf / missing)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f if np.isfinite(f) else None


def _metrics(m):
    """Scalar metrics of one engine point (no arrays)."""
    if m is None:
        return None
    out = {k: _num(v) for k, v in m.items() if k not in ("f", "psd", "symbols", "sync")}
    if "sync" in m:
        out["delay_samples"] = _num(m["sync"]["delay_samples"])
    return out


def params_dict():
    """Every upper-case scalar / list setting of params.py as text (for the revision comparison)."""
    out = {}
    for name in dir(params):
        if name.isupper():
            v = getattr(params, name)
            if isinstance(v, (int, float, str, bool, type(None), list, tuple)):
                out[name] = repr(v)
    return out


def git_details():
    """(commit, working tree status) of the repository."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_ctx.MODEL_DIR, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "."], cwd=_ctx.MODEL_DIR, capture_output=True,
                               text=True, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        return "no git", "no git"
    return commit, ("clean" if not dirty else f"{len(dirty)} changed / untracked files")


def run_info(data, mode, started):
    """Run information block (00-04 page and summary.json)."""
    e = data["engine"]
    commit, tree = git_details()
    studies = data.get("eng", {}).get("studies", [])
    skipped = data.get("skipped", [])
    p = params
    blocks_on = [n for n, on in (("DAC jitter", p.CLOCK_JITTER_RMS is not None),
                                 ("phase-noise mask", p.CLOCK_PHASE_NOISE_DBC_HZ is not None),
                                 ("glitches", p.DAC_GLITCH_IMPULSE_VS is not None),
                                 ("settling", p.DAC_SETTLING_TIME_S is not None),
                                 ("DAC NSD", p.DAC_NSD_DBFS_HZ is not None),
                                 ("transformer", p.TRANSFORMER_TURNS_RATIO is not None),
                                 ("LC ladder", p.RECON_LC_VARIANT is not None),
                                 ("cable", p.CABLE_LENGTH_M is not None)) if on]
    blocks_off = [n for n, off in (("op-amp output stage", not p.OUTPUT_BUFFER_ENABLED),
                                   ("generic prototype filter (LC ladder used)", p.RECON_LC_VARIANT is not None),
                                   ("analog noise of op-amp", p.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ is None
                                    or not p.OUTPUT_BUFFER_ENABLED)) if off]
    mc = data.get("eng", {}).get("mc")
    return {
        "Report version": cfg.REPORT_VERSION,
        "Mode": mode,
        "Date": started.strftime("%Y-%m-%d %H:%M:%S"),
        "Git commit": commit[:12],
        "Working tree": tree,
        "Python / NumPy": f"{platform.python_version()} / {np.__version__}",
        "Symbols (baseline)": f"{p.NUM_SYMBOLS}",
        "Symbols (sweeps, MC)": f"{cfg.SWEEP_NUM_SYMBOLS}",
        "Noise seed": f"{p.NOISE_SEED}",
        "MC seed / runs": f"{cfg.MC_SEED} / {mc['runs'] if mc else 0} system, {4 * cfg.MC_RUNS} per LC variant",
        "Simulation runs": f"{e.runs} hardware runs",
        "Studies": f"{sum(1 for s in studies if s.results)} run, {len(skipped)} skipped",
        "Invalid sweep points": f"{len(e.invalid)}",
        "Enabled blocks": ", ".join(blocks_on),
        "Disabled blocks": ", ".join(blocks_off) or "none",
    }


def previous_summary(run_dir):
    """summary.json of the newest earlier run folder (None if there is none)."""
    parent = Path(run_dir).parent
    runs = sorted(p for p in parent.glob("run*") if p.is_dir() and p != Path(run_dir)
                  and (p / "summary.json").exists())
    if not runs:
        return None, None
    path = runs[-1] / "summary.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")), runs[-1].name
    except (OSError, ValueError):
        return None, runs[-1].name


def revision_comparison(current, run_dir):
    """Comparison of the baseline metrics with the previous run (None if there is no previous run)."""
    prev, name = previous_summary(run_dir)
    if prev is None:
        return None
    reasons = []
    for key in ("report_version", "mode"):
        if prev.get(key) != current.get(key):
            reasons.append(f"{key} {prev.get(key)} -> {current.get(key)}")
    pp, cp = prev.get("params", {}), current.get("params", {})
    changes = [f"{k}: {pp.get(k)} -> {cp.get(k)}" for k in sorted(set(pp) | set(cp)) if pp.get(k) != cp.get(k)]
    if any(c.startswith(("NUM_SYMBOLS", "NOISE_SEED")) for c in changes):
        reasons.append("record length or seed changed")
    rows = []
    for key, unit, dig in REVISION_METRICS:
        a = (prev.get("baseline") or {}).get(key)
        b = (current.get("baseline") or {}).get(key)
        diff = "-" if a is None or b is None else f"{b - a:+.{dig}f} {unit}"
        rows.append({"metric": key, "previous": "-" if a is None else f"{a:.{dig}f} {unit}",
                     "current": "-" if b is None else f"{b:.{dig}f} {unit}", "difference": diff})
    return {"previous_run": name, "comparable": not reasons, "reasons": reasons, "rows": rows,
            "config_changes": changes}


def summary_dict(data, mode, info):
    """Everything numeric of the run as one JSON-ready dict."""
    eng = data.get("eng", {})
    bud = eng.get("budget")
    out = {
        "report_version": cfg.REPORT_VERSION, "mode": mode, "run_info": info,
        "plane": "CABLE_OUTPUT", "label": "SIMULATION RESULTS (model predictions, not measurements)",
        "baseline": _metrics(data["base"]),
        "quality": None if "quality" not in data else {
            "fpga_mer_db": _num(data["quality"]["fpga"]["mer_db"]), "hw_mer_db": _num(data["quality"]["hw_mer"]),
            "jitter_mer_db": _num(data["quality"]["jit_mer"]), "jitter_mer_theory_db": _num(data["quality"]["jit_theory"])},
        "planes": [{"plane": r["plane"], "identical_to_previous": r["identical_to_previous"], **(_metrics(r["m"]) or {})}
                   for r in eng.get("planes", [])],
        "budget": None if bud is None else {
            "ideal_chain_floor_evm": _num(bud["floor"]), "rss_exact": _num(bud["rss_exact"]), "rss_all": _num(bud["rss"]),
            "all_blocks_vs_ideal_chain": _num(bud["all"])},
        "vsa_floor": None if "vsa_floor" not in data else {
            k: _num(v) for k, v in {**data["vsa_floor"]["split"], "sinc_part": data["vsa_floor"]["sinc_part"],
                                    "timing_part": data["vsa_floor"]["timing_part"],
                                    "chain_integer_timing": data["vsa_floor"]["base"],
                                    "chain_shift_inverse_sinc": data["vsa_floor"]["chain_both"]}.items()},
        "requirements": eng.get("requirements", []),
        "parameter_limits": [C.study_limits(s, eng["kinds"]) for s in eng.get("studies", []) if s.results],
        "monte_carlo": None if not eng.get("mc") else {
            "runs": eng["mc"]["runs"], "seed": eng["mc"]["seed"], "pass": eng["mc"]["pass"],
            "wilson95": [_num(x) for x in eng["mc"]["wilson"]],
            "stats": {k: {kk: _num(vv) for kk, vv in v.items()} for k, v in eng["mc"]["stats"].items()}},
        "invalid_points": [{"point": w, "reason": r} for w, r in data["engine"].invalid],
        "params": params_dict(),
    }
    return out


def _csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def sweep_rows(studies):
    """One CSV row per tested point of every study."""
    rows = []
    for st in studies:
        for r in st.results:
            m = r["m"] or {}
            rows.append({"study": st.key, "parameter": st.param, "label": st.label, "value": r["x"] * st.scale,
                         "unit": st.unit, "baseline": np.isclose(r["x"], st.baseline), "valid": r["m"] is not None,
                         "evm_pct": _num(m.get("evm")), "mer_db": _num(m.get("mer_db")), "aclr_db": _num(m.get("aclr")),
                         "power_dbm": _num(m.get("power_dbm")), "worst_spur_dbc": _num(C.worst_spur(m)) if m else None,
                         "image_dbc": _num(m.get("image_dbc")), "pass_mandatory": r["ok"], "pass_target": r["target"],
                         "pass_with_margin": r["robust"],
                         "checks": "; ".join(f"{n}={_num(v)}/{_num(l)}:{'ok' if p_ else 'FAIL'}"
                                             for n, (v, l, p_, _) in r["checks"].items())})
    return rows


def audit_markdown(data):
    lines = ["# DSP Engineering Report v0.6 — audit findings", "",
             "Findings of the v0.5 report review; numbers from this run.", "",
             "| ID | Topic | Finding | Action | Status |", "|---|---|---|---|---|"]
    for a in B.audit_findings(data):
        lines.append("| " + " | ".join(str(x).replace("|", "/") for x in a) + " |")
    return "\n".join(lines) + "\n"


def export_all(data, folder, mode, info, terminal_text):
    """Write every export file of one run; returns the summary dict."""
    folder = Path(folder)
    eng = data.get("eng", {})
    summary = summary_dict(data, mode, info)
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    _csv(folder / "requirements_status.csv", eng.get("requirements", []),
         ["id", "requirement", "source", "limit", "result", "margin", "status", "evidence", "plane"])
    _csv(folder / "parameter_sweeps.csv", sweep_rows(eng.get("studies", [])),
         ["study", "parameter", "label", "value", "unit", "baseline", "valid", "evm_pct", "mer_db", "aclr_db",
          "power_dbm", "worst_spur_dbc", "image_dbc", "pass_mandatory", "pass_target", "pass_with_margin", "checks"])
    _csv(folder / "parameter_limits.csv", summary["parameter_limits"],
         ["key", "parameter", "param", "source", "baseline", "tested", "acceptable", "recommended", "limiting",
          "margin", "status", "mer_crossing", "invalid"])
    bud = eng.get("budget")
    if bud:
        rows = [{"kind": "single", "block": n, "evm_pct": _num(ev), "contribution_pct": _num(c), "method": mth,
                 "vsa_delay": dl} for n, ev, c, mth, dl in bud["rows"]]
        rows += [{"kind": "cumulative", "block": n, "evm_pct": _num(ev), "contribution_pct": _num(c), "method": mth}
                 for n, ev, c, mth in bud["cumulative"]]
        rows += [{"kind": "summary", "block": k, "contribution_pct": _num(bud[v])}
                 for k, v in (("ideal-chain floor", "floor"), ("RSS exact", "rss_exact"), ("RSS all", "rss"),
                              ("all blocks", "all"))]
        _csv(folder / "impairment_budget.csv", rows, ["kind", "block", "evm_pct", "contribution_pct", "method",
                                                      "vsa_delay"])
    _csv(folder / "reference_plane_metrics.csv", summary["planes"],
         ["plane", "identical_to_previous", "evm", "mer_db", "channel_dbfs", "power_dbm", "aclr_lower", "aclr_upper",
          "hd2", "hd3", "spur_dbc", "spur_hz", "image_dbc", "image2_dbc", "floor_dbfs_hz", "vrms", "vpeak",
          "delay_samples"])
    mc = eng.get("mc")
    rows = []
    if mc:
        rows = [{"kind": "system", "run": r["run"], "i_fs_ma": r["i_fs_ma"], "r_iv_ohm": r["r_iv"], "pin_v": r["pin_v"],
                 "load_ohm": r["load"], "evm_pct": _num(r["evm"]), "mer_db": _num(r["mer"]), "aclr_db": _num(r["aclr"]),
                 "power_dbm": _num(r["power"]), "image_dbc": _num(r["image"]), "pass": r["ok"]} for r in mc["rows"]]
    for name, r in (eng.get("lc_mc") or {}).items():
        rows.append({"kind": f"LC {name}", "run": r["runs"], "image_rejection_min_db": _num(r["img"]["min"]),
                     "image_rejection_p05_db": _num(r["img"]["p05"]), "ripple_p95_db": _num(r["ripple"]["p95"]),
                     "gd_ripple_p95_ns": _num(r["gd_ns"]["p95"]), "annex_pass": r["annex_pass"]})
    _csv(folder / "component_tolerance_results.csv", rows,
         ["kind", "run", "i_fs_ma", "r_iv_ohm", "pin_v", "load_ohm", "evm_pct", "mer_db", "aclr_db", "power_dbm",
          "image_dbc", "pass", "image_rejection_min_db", "image_rejection_p05_db", "ripple_p95_db",
          "gd_ripple_p95_ns", "annex_pass"])
    shutil.copy(Path(params.__file__), folder / "params_snapshot.py")
    shutil.copy(Path(cfg.__file__), folder / "report_config_snapshot.py")
    (folder / "Parameter_Sources.md").write_text(_ctx.source_markdown(), encoding="utf-8")
    if eng:
        (folder / "audit_findings.md").write_text(audit_markdown(data), encoding="utf-8")
    (folder / "terminal_report.txt").write_text(terminal_text, encoding="utf-8")
    return summary


def started_now():
    return datetime.now()
