"""Report 01 context: output folder versions, git state and the parameter block."""

import re
import subprocess
from datetime import datetime
from pathlib import Path

import params

MODEL_DIR = Path(__file__).resolve().parent.parent
GRAPHS_DIR = MODEL_DIR.parent / "results" / "DSP_Graphs"


def next_version_dir(base_dir: Path, new_major: bool) -> Path:
    """
    Create the next version folder vMAJOR.MINOR (v0.0, v0.1, ...).

    Parameters
    ----------
    base_dir : Path
        Folder that holds the version folders.
    new_major : bool
        True starts the next major version (v1.0 after v0.7).

    Returns
    -------
    Path
        The new, empty version folder.
    """

    # 1. Existing versions
    base_dir.mkdir(parents=True, exist_ok=True)
    versions = []
    for folder in base_dir.iterdir():
        match = re.fullmatch(r"v(\d+)\.(\d+)", folder.name)
        if folder.is_dir() and match:
            versions.append((int(match.group(1)), int(match.group(2))))

    # 2. Next version number
    if not versions:
        major, minor = 0, 0
    else:
        last_major, last_minor = max(versions)
        major, minor = (last_major + 1, 0) if new_major else (last_major, last_minor + 1)

    # 3. Create the folder
    folder = base_dir / f"v{major}.{minor}"
    folder.mkdir()
    return folder


def git_state() -> str:
    """
    Short commit hash of the model, with "+changes" when files are not committed.

    Returns
    -------
    str
        For example "7185a93+changes", or "no git" outside a repository.
    """

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=MODEL_DIR,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "."], cwd=MODEL_DIR,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "no git"
    return commit + ("+changes" if dirty else "")


def _value(value, scale, unit):
    """Format a parameter that may be None (effect switched off)."""
    return "off" if value is None else f"{value * scale:g} {unit}"


def _hz(frequency):
    """Short frequency text: 100, 1k, 10k, 1M."""

    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if frequency >= scale:
            return f"{frequency / scale:g}{unit}"
    return f"{frequency:g}"


def _filter(p):
    """Reconstruction filter in a few characters: butter 5, 15 MHz."""
    if p.RECON_FILTER_TYPE is None:
        return "off"
    return f"{p.RECON_FILTER_TYPE} {p.RECON_FILTER_ORDER}, {p.RECON_FILTER_CUTOFF_HZ / 1e6:g} MHz"


def _electrical(p):
    """03-08 output in a few characters: I diff 20 mA, I/V 25 ohm."""
    if p.DAC_OUTPUT_TYPE == "voltage":
        return f"V {p.DAC_OUTPUT_FULL_SCALE_V:g} V FS, mid {p.DAC_OUTPUT_MIDSCALE_V:g} V"
    text = f"I {p.DAC_CURRENT_MODE[:4]} {p.DAC_FULL_SCALE_CURRENT_A * 1e3:.3g} mA"
    if p.DAC_IV_TRANSIMPEDANCE_OHM is not None:
        text += f", I/V {p.DAC_IV_TRANSIMPEDANCE_OHM:g} ohm"
    return text


def _stage(p):
    """04-02 output stage in a few characters: buf G1 +-2.5V 50/50."""
    text = "buf" if p.OUTPUT_BUFFER_ENABLED else "no buf"
    if p.OUTPUT_VOLTAGE_GAIN is not None:
        text += f" G{p.OUTPUT_VOLTAGE_GAIN:g}"
    if p.OUTPUT_VOLTAGE_MAX_V is not None:
        text += f" {p.OUTPUT_VOLTAGE_MIN_V:g}/{p.OUTPUT_VOLTAGE_MAX_V:g}V"
    load = "hiZ" if p.LOAD_IMPEDANCE_OHM is None else f"{p.LOAD_IMPEDANCE_OHM:g}"
    text += f" {p.OUTPUT_IMPEDANCE_OHM:g}/{load} ohm"
    if p.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ is not None:
        text += f" {p.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ * 1e9:g}nV"
    return text


def parameter_columns() -> list[str]:
    """
    Parameters of the run, as four text columns for the top of every page.

    Returns
    -------
    list of str
        Transmitter, FPGA, DAC and clock/output/instrument columns.
    """

    p = params
    mask = ["off"] if p.CLOCK_PHASE_NOISE_DBC_HZ is None else [
        f"{_hz(f)} {l:g}" for f, l in zip(p.CLOCK_PHASE_NOISE_OFFSETS_HZ, p.CLOCK_PHASE_NOISE_DBC_HZ)]
    mask_lines = [", ".join(mask[i:i + 3]) for i in range(0, len(mask), 3)]
    transmitter = "\n".join([
        "TRANSMITTER (01)",
        f"Modulation      16-QAM EN 300 429, PRBS15",
        f"Symbols         {p.NUM_SYMBOLS}",
        f"Symbol rate     {p.SYMBOL_RATE / 1e6:g} MBd",
        f"Sample rate     {p.SAMPLE_RATE / 1e6:g} MSa/s",
        f"Samples/symbol  {p.SAMPLES_PER_SYMBOL}",
        f"IF              {p.IF_FREQUENCY / 1e6:g} MHz",
        f"RRC             a = {p.RRC_ROLLOFF}, span {p.RRC_SPAN}",
    ])
    fpga = "\n".join([
        "FPGA (02)",
        f"Board           {p.FPGA_BOARD}",
        f"Part / clock    {p.FPGA_PART}, {p.FPGA_CLOCK_HZ / 1e6:g} MHz",
        f"Coefficients    {p.FPGA_COEF_BITS} bit",
        f"FIR output      {p.FPGA_FIR_OUT_BITS} bit, {p.FPGA_ROUNDING}",
        f"DDS P/A/B       {p.FPGA_NCO_PHASE_BITS}/{p.FPGA_NCO_LUT_ADDR_BITS}/{p.FPGA_NCO_AMP_BITS} bit",
        f"Output gain     {p.FPGA_GAIN_BITS} bit",
        f"Interface       {p.FPGA_DAC_INTERFACE_PINS} pins, {p.FPGA_IO_STANDARD}",
    ])
    dac = "\n".join([
        "DAC (03)",
        f"Resolution      {p.DAC_BITS} bit, back-off {p.DAC_BACKOFF_DB:g} dB",
        f"HD2 / HD3       {_value(p.DAC_HD2_DBC, 1, 'dBc')} / {_value(p.DAC_HD3_DBC, 1, 'dBc')}",
        f"HD test level   {p.DAC_HD_TEST_LEVEL_DBFS:g} dBFS",
        f"Offset / gain   {_value(p.DAC_OFFSET_ERROR_PCT_FSR, 1, '%')} / "
        f"{_value(p.DAC_GAIN_ERROR_PCT_FSR, 1, '%')} FSR",
        f"NSD             {_value(p.DAC_NSD_DBFS_HZ, 1, 'dBFS/Hz')}",
        f"Glitch          {_value(p.DAC_GLITCH_IMPULSE_VS, 1e12, 'pV*s')}, "
        f"{p.DAC_GLITCH_DURATION_S * 1e9:g} ns",
        f"Settling        {_value(p.DAC_SETTLING_TIME_S, 1e9, 'ns')} to {p.DAC_SETTLING_ACCURACY * 100:g} %",
        f"Pins (03-08)    {_electrical(p)}",
    ])
    other = "\n".join([
        "CLOCK / OUTPUT / INSTRUMENTS",
        f"Jitter clk/DAC  {_value(p.CLOCK_JITTER_RMS, 1e12, 'ps')} / {_value(p.DAC_JITTER_RMS, 1e12, 'ps')}",
        f"L(f) dBc/Hz     {mask_lines[0]}",
        *[f"                {line}" for line in mask_lines[1:]],
        f"Analog grid     M = {p.ANALOG_OVERSAMPLING} ({p.ANALOG_OVERSAMPLING * p.SAMPLE_RATE / 1e6:g} MSa/s)",
        f"Recon. filter   {_filter(p)}",
        f"Output stage    {_stage(p)}",
        f"Analyzer RBW    {p.SPECTRUM_RBW_HZ / 1e3:g} kHz",
        f"VSA filter      RRC a = {p.VSA_RRC_ROLLOFF}, span {p.VSA_RRC_SPAN}",
    ])
    return [transmitter, fpga, dac, other]


def run_stamp(version: str) -> str:
    """Version, date and git state for the page header."""
    return f"{version}  |  {datetime.now():%Y-%m-%d %H:%M}  |  commit {git_state()}"


def _opt(value, scale, unit, digits=4):
    return "off" if value is None else f"{value * scale:.{digits}g} {unit}"


def relevant(*groups: str) -> dict:
    """
    Baseline parameters of the named groups for the PARAMETERS band of a page.

    Parameters
    ----------
    *groups : str
        Any of "tx", "rrc", "fpga", "dds", "dac", "clock", "dynamics", "electrical",
        "filter", "stage", "noise", "analyzer", "vsa", "rf", "scope".

    Returns
    -------
    dict
        {"name": "value with unit"} in the order of the groups.
    """

    p = params
    table = {
        "tx": {"Symbol rate": f"{p.SYMBOL_RATE / 1e6:g} MBd", "Sample rate": f"{p.SAMPLE_RATE / 1e6:g} MSa/s",
               "IF": f"{p.IF_FREQUENCY / 1e6:g} MHz", "Symbols": f"{p.NUM_SYMBOLS}"},
        "rrc": {"Roll-off": f"{p.RRC_ROLLOFF}", "Span": f"{p.RRC_SPAN} symbols",
                "Samples/symbol": f"{p.SAMPLES_PER_SYMBOL}"},
        "fpga": {"Coefficients": f"{p.FPGA_COEF_BITS} bit", "FIR output": f"{p.FPGA_FIR_OUT_BITS} bit",
                 "Rounding": p.FPGA_ROUNDING, "Output gain": f"{p.FPGA_GAIN_BITS} bit",
                 "DAC codes": f"{p.DAC_BITS} bit, {p.DAC_BACKOFF_DB:g} dB back-off"},
        "dds": {"DDS P / A / B": f"{p.FPGA_NCO_PHASE_BITS} / {p.FPGA_NCO_LUT_ADDR_BITS} / {p.FPGA_NCO_AMP_BITS} bit"},
        "dac": {"DAC bits": f"{p.DAC_BITS}", "Back-off": f"{p.DAC_BACKOFF_DB:g} dB",
                "HD2 / HD3": f"{_opt(p.DAC_HD2_DBC, 1, '')}/ {_opt(p.DAC_HD3_DBC, 1, 'dBc')}",
                "Offset / gain": f"{_opt(p.DAC_OFFSET_ERROR_PCT_FSR, 1, '')}/ {_opt(p.DAC_GAIN_ERROR_PCT_FSR, 1, '% FSR')}"},
        "clock": {"Clock jitter": _opt(p.CLOCK_JITTER_RMS, 1e12, "ps"),
                  "DAC jitter": _opt(p.DAC_JITTER_RMS, 1e12, "ps"),
                  "L(f) mask": "off" if p.CLOCK_PHASE_NOISE_DBC_HZ is None else
                  f"{p.CLOCK_PHASE_NOISE_DBC_HZ[0]:g} ... {p.CLOCK_PHASE_NOISE_DBC_HZ[-1]:g} dBc/Hz"},
        "dynamics": {"Analog grid": f"M = {p.ANALOG_OVERSAMPLING} ({p.ANALOG_OVERSAMPLING * p.SAMPLE_RATE / 1e6:g} MSa/s)",
                     "Glitch": f"{_opt(p.DAC_GLITCH_IMPULSE_VS, 1e12, 'pV*s')}, {p.DAC_GLITCH_DURATION_S * 1e9:g} ns",
                     "Settling": f"{_opt(p.DAC_SETTLING_TIME_S, 1e9, 'ns')} to {p.DAC_SETTLING_ACCURACY * 100:g} %",
                     "DAC NSD": _opt(p.DAC_NSD_DBFS_HZ, 1, "dBFS/Hz")},
        "electrical": {"DAC output": _electrical(p)},
        "filter": {"Recon. filter": _filter(p),
                   "Ripple / stopband": f"{_opt(p.RECON_FILTER_RIPPLE_DB, 1, '')}/ {_opt(p.RECON_FILTER_STOPBAND_DB, 1, 'dB')}"},
        "stage": {"Output stage": _stage(p)},
        "noise": {"e_n / i_n": f"{_opt(p.OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ, 1e9, 'nV/rtHz')} / "
                               f"{_opt(p.OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ, 1e12, 'pA/rtHz')}",
                  "R_s / T": f"{p.OUTPUT_SOURCE_RESISTANCE_OHM:g} ohm / {p.ANALOG_TEMPERATURE_K:g} K"},
        "amp": {"Amp BW / slew": f"{_opt(getattr(p, 'OUTPUT_AMP_BANDWIDTH_HZ', None), 1e-6, 'MHz')} / "
                                 f"{_opt(getattr(p, 'OUTPUT_AMP_SLEW_RATE_V_PER_S', None), 1e-6, 'V/us')}",
                "Amp current limit": _opt(getattr(p, "OUTPUT_AMP_CURRENT_LIMIT_A", None), 1e3, "mA")},
        "cable": {"Cable": ("none (divider)" if getattr(p, "CABLE_LENGTH_M", None) is None else
                            f"{p.CABLE_LENGTH_M:g} m, Z0 {p.CABLE_IMPEDANCE_OHM:g} ohm, vf {p.CABLE_VELOCITY_FACTOR:g}"),
                  "Cable loss": ("-" if getattr(p, "CABLE_LENGTH_M", None) is None else
                                 f"{p.CABLE_LOSS_DB_100M_SQRT_MHZ:g} sqrt(MHz) + {p.CABLE_LOSS_DB_100M_PER_MHZ:g} MHz "
                                 "dB/100 m")},
        "analyzer": {"Analyzer RBW": f"{p.SPECTRUM_RBW_HZ / 1e3:g} kHz (Hann, Welch)"},
        "vsa": {"VSA filter": f"RRC a = {p.VSA_RRC_ROLLOFF}, span {p.VSA_RRC_SPAN}"},
        "rf": {"Channel BW": f"{p.RF_CHANNEL_BW_HZ / 1e6:.4g} MHz",
               "Channel spacing": f"{p.RF_CHANNEL_SPACING_HZ / 1e6:.4g} MHz"},
        "scope": {"Scope": f"{_opt(p.SCOPE_BANDWIDTH_HZ, 1e-6, 'MHz')}, {p.SCOPE_SAMPLE_RATE / 1e6:g} MSa/s, "
                           f"{p.SCOPE_ADC_BITS} bit",
                  "Scope range / noise": f"{p.SCOPE_VERTICAL_RANGE_V:g} V / {p.SCOPE_NOISE_RMS_V * 1e3:g} mV RMS"},
    }
    out = {}
    for group in groups:
        out.update(table[group])
    return out


SOURCE_KINDS = {               # tag in params.py -> heading in the report
    "STD": "Standard",
    "DS": "Datasheet / technical documentation",
    "SCH": "Our DAC board (schematic / BOM)",
    "DERIVED": "Derived (calculated from other parameters)",
    "DESIGN": "Our own design choice",
    "LAB": "Lab instrument setting",
    "SIM": "Simulation setting",
    "ASSUMPTION": "Assumption (no source yet)",
}
_TAG = re.compile(r"#\s*\[(" + "|".join(SOURCE_KINDS) + r")\b([^\]]*)\]\s*(.*)")


def parameter_sources(path: Path = None) -> list[dict]:
    """
    Read the source tag of every parameter from the comments in params.py.

    Each top-level assignment in params.py carries a comment "# [KIND detail] text".
    The function returns one entry per parameter with its value from the loaded module.

    Parameters
    ----------
    path : Path or None
        params.py file; None = the imported params module.

    Returns
    -------
    list of dict
        {"name", "value", "kind", "detail", "text"} in file order; kind "" = no tag.
    """

    # 1. Split the file into top-level statements
    path = Path(path or params.__file__)
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"[A-Z][A-Z_0-9]*\s*=", line)]
    ends = [next((j for j in range(i + 1, len(lines))
                  if lines[j] and not lines[j][0].isspace() and lines[j][0] not in ")]}"), len(lines))
            for i in starts]

    # 2. First tag inside each statement
    entries = []
    for i, end in zip(starts, ends):
        name = lines[i].split("=")[0].strip()
        match = next((m for m in (_TAG.search(line) for line in lines[i:end]) if m), None)
        value = getattr(params, name, None)
        entries.append({
            "name": name,
            "value": value if not isinstance(value, dict) else "{...}",
            "kind": match.group(1) if match else "",
            "detail": match.group(2).strip(" ,") if match else "",
            "text": match.group(3).strip() if match else "",
        })
    return entries


def _short(value) -> str:
    """Value as a short string for the source table."""
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "[...]" if len(str(value)) > 18 else str(value)
    return str(value)[:18]


def source_columns(width: int = 112) -> list[str]:
    """Parameter-source page as two text columns, grouped by kind of source."""
    entries = parameter_sources()
    lines = []
    for kind, heading in SOURCE_KINDS.items():
        group = [e for e in entries if e["kind"] == kind]
        if not group:
            continue
        lines += ([""] if lines else []) + [f"{heading} [{kind}]  ({len(group)})"]
        for e in group:
            source = f"{e['detail']}: {e['text']}" if e["detail"] else e["text"]
            lines.append(f"  {e['name']:<32} {_short(e['value']):<13} {source}"[:width])
    untagged = [e["name"] for e in entries if not e["kind"]]
    if untagged:
        lines += ["", "No tag: " + ", ".join(untagged)]
    per = -(-len(lines) // 2)
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


def source_markdown() -> str:
    """Parameter-source table as Markdown, for the thesis notes."""
    out = ["# Parameter sources (generated from params.py)", "",
           "| Parameter | Value | Source kind | Source | Note |", "|---|---|---|---|---|"]
    for e in parameter_sources():
        note = e["text"].replace("|", "/")
        out.append(f"| {e['name']} | {_short(e['value'])} | {SOURCE_KINDS.get(e['kind'], '-')} "
                   f"| {e['detail'] or '-'} | {note} |")
    counts = {k: sum(e["kind"] == k for e in parameter_sources()) for k in SOURCE_KINDS}
    out += ["", "Count: " + ", ".join(f"{k} {n}" for k, n in counts.items())]
    return "\n".join(out) + "\n"
