"""Requirements verification: measurable requirements of 04_Requirements_Register.xlsx against the group results."""

import json

import params
from report import NOT_APPLICABLE, NOT_MEASURED, RESULTS_DIR, fmt, markdown_table

# One row per measurable requirement (register 2026-12-04). check: ">=", "<=", "abs<=" (|value| <= target),
# "==" or "report" (only reported). hardware = also needs the final FPGA + DAC board measurement.
# evidence = a second metric of Method B that must pass too (else the result is Inconclusive).
REQUIREMENTS = [
    {"id": "SYS-001", "text": "PRBS of EN 300 429 recovered bit for bit", "source": "EN 300 429 cl. 7.1",
     "group": "M07", "levels": ["L1", "L2", "L3"], "metric": "prbs_match", "check": "==", "target": 1,
     "hardware": True},
    {"id": "SYS-003", "text": "At least one PRBS period (32 767 bits) per run", "source": "EN 300 429 cl. 7.1",
     "group": "M07", "levels": ["L1", "L2", "L3"], "metric": "bits_compared", "check": ">=", "target": 32767,
     "hardware": False},
    {"id": "SYS-004", "text": "Mean symbol energy 1 after scaling by 1/sqrt(10)", "source": "EN 300 429 Fig. 7",
     "group": "M06", "levels": ["L1", "L2"], "metric": "mean_energy_error_pct", "check": "abs<=", "target": 1.0,
     "hardware": False},
    {"id": "SYS-007", "text": "RRC in-band ripple < 0.4 dB up to fN", "source": "EN 300 429 Annex A",
     "group": "M02", "levels": ["L1", "L2"], "metric": "passband_ripple_db", "check": "<=", "target": 0.4,
     "hardware": False},
    {"id": "DSP-016", "text": "RRC span gives > 43 dB out-of-band rejection", "source": "EN 300 429 Annex A",
     "group": "M02", "levels": ["L1", "L2"], "metric": "stopband_db", "check": ">=", "target": 43.0,
     "hardware": False},
    {"id": "SYS-008", "text": "Transmit filter group-delay ripple <= 100 ns up to fN", "source": "EN 300 429 Annex A",
     "group": "M02", "levels": ["L1", "L2"], "metric": "group_delay_ripple_ns", "check": "<=", "target": 100.0,
     "hardware": False},
    {"id": "SYS-009", "text": "Occupied bandwidth (99 %) within (1 + alpha) Rs = 1.15 MHz",
     "source": "EN 300 429 cl. 9, Annex B", "group": "M04", "levels": ["L1", "L2", "L3"], "metric": "obw_hz",
     "check": "<=", "target": 1.15e6, "hardware": True},
    {"id": "SYS-012", "text": "MER >= 28.2 dB", "source": "EN 300 429 cl. 1 + derivation",
     "group": "M06", "levels": ["L1", "L2", "L3"], "metric": "mer_db", "check": ">=", "target": params.MER_TARGET_DB,
     "hardware": True},
    {"id": "SYS-013", "text": "Carrier at 5 MHz, offset within the 50 ppm clock accuracy (250 Hz)",
     "source": "Own (SYS-013), DSC1033 datasheet", "group": "M05", "levels": ["L1", "L2", "L3"], "metric": "cfo_hz",
     "check": "abs<=", "target": 250.0, "hardware": True},
    {"id": "DSP-001", "text": "Bit-true FPGA chain MER >= 38.2 dB", "source": "Derived from SYS-012",
     "group": "M06", "levels": ["L2"], "metric": "mer_db", "check": ">=", "target": params.HW_MER_TARGET_DB,
     "hardware": True},
    {"id": "DSP-002", "text": "DAC + analog output MER >= 38.2 dB", "source": "Derived from SYS-012",
     "group": "M06", "levels": ["L3"], "metric": "mer_db", "check": ">=", "target": params.HW_MER_TARGET_DB,
     "hardware": True},
    {"id": "DSP-003", "text": "EVM normalised to the outermost point (TR 101 290) <= 2.90 %",
     "source": "TR 101 290 Annex C.1", "group": "M06", "levels": ["L1", "L2", "L3"], "metric": "evm_tr_pct",
     "check": "<=", "target": params.EVM_TR_TARGET_PCT, "hardware": True},
    {"id": "DSP-008", "text": "ACLR >= 38.2 dB in the neighbour channel", "source": "Derived from SYS-012, DSP-007",
     "group": "M04", "levels": ["L1", "L2", "L3"], "metric": "aclr_min_db", "check": ">=",
     "target": params.ACLR_TARGET_DB, "hardware": True},
    {"id": "DSP-009", "text": "Harmonics, images and spurs <= -43 dBc", "source": "EN 300 429 Annex A",
     "group": "M04", "levels": ["L1", "L2", "L3"], "metric": "worst_spur_dbc", "check": "<=", "target": -43.0,
     "hardware": True},
    {"id": "FPGA-004", "text": "NCO spurs <= -43 dBc", "source": "EN 300 429 Annex A",
     "group": "M04", "levels": ["L2"], "metric": "worst_spur_dbc", "check": "<=", "target": -43.0,
     "hardware": True},
    {"id": "DSP-010", "text": "ZOH sinc droop inside the 0.4 dB in-band ripple", "source": "EN 300 429 Annex A",
     "group": "M08", "levels": ["L3"], "metric": "sinc_ripple_db", "check": "<=", "target": 0.4,
     "hardware": True},
    {"id": "OUT-001", "text": "DAC + transformer + LC filter in-band ripple < 0.4 dB (5 MHz +- 500 kHz)",
     "source": "EN 300 429 Annex A", "group": "M08", "levels": ["L3"], "metric": "chain_ripple_db",
     "check": "<=", "target": 0.4, "hardware": True},
    {"id": "OUT-002", "text": "Analog chain group-delay ripple <= 100 ns up to fN", "source": "EN 300 429 Annex A",
     "group": "M08", "levels": ["L3"], "metric": "group_delay_ripple_ns", "check": "<=", "target": 100.0,
     "hardware": True},
    {"id": "OUT-003", "text": "DAC images (Fs +- 5 MHz) >= 43 dB below the signal", "source": "EN 300 429 Annex A",
     "group": "M08", "levels": ["L3"], "metric": "image_dbc", "check": "<=", "target": -43.0, "hardware": True},
    {"id": "OUT-007", "text": "No clipping in the output path", "source": "Derived from SYS-012",
     "group": "M03", "levels": ["L2", "L3"], "metric": "clipping_pct", "check": "<=", "target": 0.0,
     "hardware": True},
    {"id": "OUT-008", "text": "Residual carrier, amplitude imbalance and quadrature error reported",
     "source": "TR 101 290 cl. 6.9.4", "group": "M06", "levels": ["L1", "L2", "L3"], "metric": "origin_offset_db",
     "check": "report", "target": None, "hardware": True},
    {"id": "MEAS-005", "text": "Lab MER at least 10 dB inside the measurement floor", "source": "TR 101 290 Annex E.6.4",
     "group": "M01", "levels": ["L1", "L2", "L3"], "metric": "floor_margin_db", "check": ">=", "target": 10.0,
     "hardware": False, "evidence": "replay_margin_db"},
    {"id": "MEAS-007", "text": "BER = 0 over at least one PRBS period after the cable", "source": "Own acceptance test",
     "group": "M07", "levels": ["L1", "L2", "L3"], "metric": "error_free_full_period", "check": "==", "target": 1,
     "hardware": True},
    {"id": "OUT-004", "text": "Spectrum at the BNC output inside the Annex A template", "source": "EN 300 429 Annex A",
     "group": None, "levels": [], "metric": None, "check": "report", "target": None, "hardware": True},
    {"id": "DSP-011", "text": "Phase-jitter MER >= 38.2 dB", "source": "TR 101 290 cl. 6.9.9",
     "group": None, "levels": [], "metric": None, "check": "report", "target": None, "hardware": True},
    {"id": "MEAS-008", "text": "Symbol clock frequency and jitter measured", "source": "TR 101 290 cl. 6.5",
     "group": None, "levels": [], "metric": None, "check": "report", "target": None, "hardware": True},
]

TARGET_TEXT = {">=": ">= {}", "<=": "<= {}", "abs<=": "|x| <= {}", "==": "= {}", "report": "reported"}


# True / False for one value against the requirement; None when there is no value
def _passes(value, requirement):
    if value is None:
        return None
    check = requirement["check"]
    target = requirement["target"]
    if check == ">=":
        return value >= target
    if check == "<=":
        return value <= target
    if check == "abs<=":
        return abs(value) <= target
    if check == "==":
        return value == target
    return True


# Values of one method for every level of a requirement (None = not measured)
def _values(requirement, metrics, method):
    values = {}
    for level in requirement["levels"]:
        values[level] = metrics.get(level, {}).get(method, {}).get(requirement["metric"])
    return values


# Status of one requirement from its simulation (C) and experimental (B) values:
# FAIL when the simulation fails; Inconclusive when only the lab replay fails (the replay of a passing model
# measures the generator and scope chain, not the transmitter) or when the evidence metric fails
def _status(requirement, simulated, experimental, b_applicable, evidence=None):
    # 1. Pass / fail of every value (None = no value)
    c_results = []
    for value in simulated.values():
        c_results.append(_passes(value, requirement))
    b_results = []
    for value in experimental.values():
        b_results.append(_passes(value, requirement))
    c_passed = bool(c_results) and None not in c_results and False not in c_results
    b_passed = b_applicable and bool(b_results) and None not in b_results and False not in b_results
    evidence_failed = False
    if evidence:
        for value in evidence.values():
            if _passes(value, requirement) is False:
                evidence_failed = True

    # 2. Status words
    if requirement["check"] == "report" and (c_passed or b_passed):
        status = "Reported (no threshold)"
    elif False in c_results:
        status = "FAIL (Simulated)"
    elif evidence_failed and False not in b_results:
        status = f"Inconclusive: the main lab value passes, the evidence {requirement['evidence']} does not"
    elif False in b_results and c_passed:
        status = "Inconclusive: Simulated PASS, lab replay does not pass (see limitations)"
    elif False in b_results:
        status = "Inconclusive: lab value fails, no simulated value"
    elif c_passed and b_passed and not evidence_failed:
        status = "PASS (Simulated + Preliminary lab)"
    elif c_passed:
        status = "PASS (Simulated)"
    elif b_passed:
        status = "PASS (Preliminary lab)"
    else:
        status = NOT_MEASURED

    # 3. Model and generator replay never prove the final hardware
    if requirement["hardware"]:
        status += "; Requires Final Hardware Verification"
    return status


# Value table of one method as text: "L1 30.1, L2 29.8"
def _value_text(values, decimals=2):
    if not values:
        return NOT_MEASURED
    parts = []
    for level, value in values.items():
        parts.append(f"{level} {fmt(value, decimals)}")
    return ", ".join(parts)


# Evaluate the requirements of one group result; rows for report.md and for the summary
def evaluate(result: dict) -> list:
    rows = []
    for requirement in REQUIREMENTS:
        if requirement["group"] != result["group"]:
            continue
        simulated = _values(requirement, result["metrics"], "C")
        experimental = _values(requirement, result["metrics"], "B")
        evidence = None
        if requirement.get("evidence"):
            evidence = _values(dict(requirement, metric=requirement["evidence"]), result["metrics"], "B")
        b_applicable = result["methods"]["B"] != NOT_APPLICABLE
        target = TARGET_TEXT[requirement["check"]].format(requirement["target"])
        b_text = _value_text(experimental) if b_applicable else NOT_APPLICABLE
        if evidence:
            b_text += f"; {requirement['evidence']}: {_value_text(evidence)}"
        rows.append([requirement["id"], target, _value_text(simulated), b_text,
                     _status(requirement, simulated, experimental, b_applicable, evidence)])
    return rows


# verification_summary.md from every results.json in results/
def write_summary() -> str:
    # 1. Group results present on disk
    results = {}
    for path in sorted(RESULTS_DIR.glob("M*/results.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        results[result["group"]] = result

    # 2. One row per requirement
    rows = []
    for requirement in REQUIREMENTS:
        group = requirement["group"]
        if group is None or group not in results:
            status = NOT_MEASURED + ("; Requires Final Hardware Verification" if requirement["hardware"] else "")
            rows.append([requirement["id"], requirement["text"], requirement["source"], "-", group or "-",
                         NOT_MEASURED, NOT_MEASURED, status, "no measurement in this setup"])
            continue
        for row in evaluate(results[group]):
            if row[0] == requirement["id"]:
                limitation = "; ".join(results[group]["limitations"][:1])
                rows.append([requirement["id"], requirement["text"], requirement["source"], row[1], group,
                             row[2], row[3], row[4], limitation])

    # 3. File
    columns = ["ID", "Requirement", "Source", "Target", "Group", "Simulation (C)", "Experimental (B)",
               "Status", "Main limitation"]
    text = "\n".join([
        "# Requirements verification summary", "",
        "C = Software Simulation (full transmit model), B = Hardware Data and Software Analysis (generator replay "
        "of the model loop, scope capture). B on level 3 checks the replay of the modelled signal and the "
        "measuring chain, not the AD9744 or the PCB.", "",
        "Status words: PASS / FAIL with the evidence behind them (Simulated, Preliminary lab); Inconclusive = the "
        "simulation passes but the lab replay does not, so the measurement chain cannot resolve it; Not Measured = "
        "no value; Reported = metric without a threshold.", "",
        markdown_table(columns, rows), "",
    ])
    path = RESULTS_DIR / "verification_summary.md"
    path.write_text(text, encoding="utf-8")
    return str(path)
