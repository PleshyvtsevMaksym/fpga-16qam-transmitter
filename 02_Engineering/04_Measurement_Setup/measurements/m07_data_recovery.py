"""M07 Data recovery: bits back from the received symbols, BER / SER, PRBS check and the AWGN sweep."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measurement_settings as settings
import params
import report
from report import LEVELS, NOT_APPLICABLE, NOT_MEASURED

prbs15_generator = import_module("01_ideal_reference").prbs15_generator

GROUP = "M07"
TITLE = "Data Recovery Analysis"
OBJECTIVE = "Check that the original bit stream is recovered from every level, and how the BER behaves in noise."
REQUIREMENTS = ["SYS-001", "SYS-003", "SYS-005", "MEAS-007"]
PRBS_PERIOD = 2 ** 15 - 1
FIRST_BYTES = [0x03, 0xF6, 0x08, 0x34]     # [STD EN 300 429 cl. 7.1] first PRBS output bytes after loading


# First bytes of a bit stream (MSB first)
def first_bytes(bits: np.ndarray, count: int) -> list:
    values = []
    for k in range(count):
        byte = 0
        for bit in bits[8 * k:8 * k + 8]:
            byte = 2 * byte + int(bit)
        values.append(byte)
    return values


# Recovery numbers of one measurement; prbs = the PRBS bits the received stream must start with
def recovery(measurement: dict, prbs: np.ndarray) -> dict:
    data = analysis.recover_data(measurement)
    start = data["received_bits"][:prbs.size]
    return {
        "bits_compared": data["bits"]["compared"], "bit_errors": data["bits"]["errors"], "ber": data["bits"]["rate"],
        "ber_upper_95": data["bits"]["upper_bound_95"], "symbols_compared": data["symbols"]["compared"],
        "symbol_errors": data["symbols"]["errors"], "ser": data["symbols"]["rate"],
        "prbs_match": int(np.array_equal(start, prbs)),
        "first_bytes": first_bytes(data["received_bits"], len(FIRST_BYTES)),
    }


# AWGN sweep on the received symbols of one level: SER and BER per Es/N0
def awgn_sweep(measurement: dict, rng: np.random.Generator) -> dict:
    data_recovery = analysis.data_recovery
    reference = measurement["reference"]
    sent_bits = data_recovery.recover_bits(reference, params.QAM_AVG_ENERGY)
    ref_i, ref_q = data_recovery.slice_symbols(reference, params.QAM_AVG_ENERGY)
    ser = []
    ber = []
    for es_n0 in settings.AWGN_ES_N0_DB:
        symbol_errors = 0
        bit_errors = 0
        for _ in range(settings.AWGN_REPEATS):
            noisy = data_recovery.add_awgn(measurement["symbols"], es_n0, rng)
            rx_i, rx_q = data_recovery.slice_symbols(noisy, params.QAM_AVG_ENERGY)
            symbol_errors += int(np.count_nonzero((rx_i != ref_i) | (rx_q != ref_q)))
            bits = data_recovery.recover_bits(noisy, params.QAM_AVG_ENERGY)
            bit_errors += int(np.count_nonzero(bits != sent_bits))
        # no errors at all = below the resolution of the sweep: not drawn (NaN) instead of a zero
        ser.append(symbol_errors / (reference.size * settings.AWGN_REPEATS) if symbol_errors else np.nan)
        ber.append(bit_errors / (sent_bits.size * settings.AWGN_REPEATS) if bit_errors else np.nan)
    return {"es_n0_db": list(settings.AWGN_ES_N0_DB), "ser": ser, "ber": ber}


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    model = analysis.model_levels()
    hardware = analysis.hardware_levels(dataset)
    rng = np.random.default_rng(settings.AWGN_SEED)

    # 1. Method C: the whole model run (one PRBS period) and the AWGN sweep
    metrics = {}
    sweeps = {}
    for level in LEVELS:
        measurement = model["levels"][level]["measurement"]
        a = recovery(measurement, model["bits"])
        a["error_free_full_period"] = int(a["bit_errors"] == 0 and a["bits_compared"] >= PRBS_PERIOD)
        metrics[level] = {"C": a, "B": {}}
        sweeps[level] = awgn_sweep(measurement, rng)

    # 2. Method B: the loop repeated in the capture, not a PRBS period. The PRBS check uses the length of the loop
    #    really played (lab 128 symbols, Digilent 64): a longer reference made a correct record look wrong.
    if hardware is not None:
        for level in LEVELS:
            loop_symbols = len(dataset["loops"][level]["normalized_symbols"])
            loop_bits = np.asarray(prbs15_generator(loop_symbols * params.BITS_PER_SYMBOL))
            b = recovery(hardware[level]["measurement"], loop_bits)
            b["bits_in_record"] = b.pop("bits_compared")     # repeats of one loop, not one PRBS period
            b["unique_bits"] = int(loop_bits.size)
            b["ber_upper_95"] = 3 / loop_bits.size            # repeats are not independent: only the unique bits count
            b["error_free_full_period"] = None
            metrics[level]["B"] = b

    # 3. Figure: SER and BER against Es/N0 with the AWGN theory of 16-QAM
    theory_es_n0 = np.linspace(min(settings.AWGN_ES_N0_DB), max(settings.AWGN_ES_N0_DB), 100)
    theory_ser = []
    theory_ber = []
    for value in theory_es_n0:
        theory_ser.append(analysis.data_recovery.theory_ser_16qam(value))
        theory_ber.append(analysis.data_recovery.theory_ber_16qam(value))
    fig_ser, ax_ser = plt.subplots(figsize=(9, 4.5))
    fig_ber, ax_ber = plt.subplots(figsize=(9, 4.5))
    ax = [ax_ser, ax_ber]
    ax[0].semilogy(theory_es_n0, theory_ser, color="black", label="16-QAM AWGN theory (exact)")
    ax[1].semilogy(theory_es_n0, theory_ber, color="black", label="Gray 16-QAM theory (SER/4)")
    for level in LEVELS:
        style = report.line_style(level, "C")
        ax[0].semilogy(sweeps[level]["es_n0_db"], sweeps[level]["ser"], marker="o", markersize=3, **style)
        ax[1].semilogy(sweeps[level]["es_n0_db"], sweeps[level]["ber"], marker="o", markersize=3, **style)
    ax[0].set_ylabel("SER")
    ax[1].set_ylabel("BER (after differential decoding)")
    for axis in ax:
        axis.set_xlabel("Es/N0, dB (noise added to the received symbols)")
        axis.set_ylim(1e-6, 1)
        axis.legend(fontsize=7)
    level_line = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter"
    figures = [report.save_figure(fig_ser, folder, "m07_1_ser", report.figure_header(
        "M07.1", "SER over Es/N0", report.METHOD_SHORT["C"], level_line))]
    figures.append(report.save_figure(fig_ber, folder, "m07_2_ber", report.figure_header(
        "M07.2", "BER over Es/N0", report.METHOD_SHORT["C"], level_line)))

    # 4. Table
    rows = []
    for level in LEVELS:
        for method in ("C", "B"):
            v = metrics[level][method]
            if not v:
                rows.append([LEVELS[level], method] + [NOT_MEASURED] * 6)
                continue
            compared = v.get("bits_compared", v.get("bits_in_record"))
            if "unique_bits" in v:
                compared = f"{compared} ({v['unique_bits']} unique)"
            upper = NOT_APPLICABLE if v["ber_upper_95"] is None else f"{v['ber_upper_95']:.1e}"
            byte_text = ""
            for byte in v["first_bytes"]:
                byte_text += f"{byte:02X} "
            rows.append([LEVELS[level], method, compared, v["bit_errors"], f"{v['ber']:.1e}", upper,
                         f"{v['symbol_errors']} / {v['symbols_compared']}",
                         ("yes" if v["prbs_match"] else "no") + f" ({byte_text.strip()})"])

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"bits per model run": params.NUM_BITS, "PRBS period": PRBS_PERIOD,
                   "Es/N0 sweep": f"{settings.AWGN_ES_N0_DB} dB, {settings.AWGN_REPEATS} noise draws each",
                   "expected first bytes": "03 F6 08 34 (EN 300 429 cl. 7.1)"},
        "methodology": [
            "Received symbols (VSA) -> hard decision -> EN 300 429 demapping -> differential decoding "
            "(receive model 05-01, 05-02).",
            "Sent bits: the same chain applied to the reference symbols; the received stream must also equal the "
            "PRBS of the transmit model from its first bit (PRBS recovery).",
            "BER upper bound with no errors: 3 / N (95 % confidence, independent bits); for the lab N = the unique bits "
            "of the played loop, because its repeats are the same bits again.",
            "AWGN sweep: complex white noise added to the received symbols of each level at the given Es/N0; the "
            "SER is compared with the exact 16-QAM formula, the BER with the Gray approximation SER / 4 "
            "(differential coding of the MSBs raises it slightly).",
        ],
        "methods": {"C": "done", "B": "done" if hardware is not None else NOT_MEASURED, "A": NOT_APPLICABLE},
        "tables": [{"title": "Data recovery",
                    "columns": ["Level", "Method", "Bits compared", "Bit errors", "BER", "BER upper 95 %",
                                "Symbol errors", "PRBS recovered (first bytes)"], "rows": rows}],
        "figures": figures,
        "metrics": metrics,
        "limitations": [
            "Error-free recovery of one record is not a BER of zero: with N bits and no errors the BER is only "
            "below 3 / N at 95 % confidence.",
            "Hardware records repeat one short loop (lab 128 symbols, Digilent 64), so they never hold a full PRBS period; "
            "MEAS-007 needs the real transmitter.",
            "The VSA syncs on known data, so recovery here follows measurement-grade synchronization, not a "
            "blind receiver.",
        ],
    }
