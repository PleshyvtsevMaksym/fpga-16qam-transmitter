"""M01 System and measurement chain characterization: L1, L2, L3 and the lab chain measured with simple test signals."""

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np

import analysis
import measurement_settings as settings
import params
import report
from acquisition import load_capture
from hardware.settings import load_settings
from report import NOT_APPLICABLE, NOT_AVAILABLE, NOT_MEASURED, fmt
from virtual_instruments import band_power_db, compute_mer, compute_psd, sine_fit, sine_fit_4p

_fpga = import_module("02_bit_true_fpga")
generate_nco = _fpga.generate_nco
shift_right = _fpga.shift_right
saturate = _fpga.saturate

GROUP = "M01"
TITLE = "System and Measurement Chain Characterization"
OBJECTIVE = ("Find the fundamental impairments of the transmitter levels (L1 ideal, L2 FPGA, L3 full transmitter) "
             "and of the measurement chain (generator -> cable -> scope) with simple test signals, before the "
             "16-QAM signal is evaluated.")
REQUIREMENTS = ["MEAS-005"]
HARMONIC_WIDTH_HZ = 50e3           # band around each harmonic or tone for its power
HARMONIC_ORDERS = [2, 3, 4]        # 4 x 5 MHz = 20 MHz stays below Fs / 2 = 25 MHz
DC_EXCLUDE_HZ = 0.5e6              # SFDR search starts here (1/f noise and DC of the lab chain)
TONE_SAMPLES = 8192                # one period of every coherent test tone at Fs = 50 MSa/s
TWO_TONE_OFFSET_HZ = 150e3         # tones at IF +- 150 kHz: IMD3 at IF +- 450 kHz, inside the QAM channel
REPEAT_RUNS = 10
OFF_DB = -300.0                    # an impairment switched off in the error budget (power ratio 1e-30)
LABELS = {"L1": "L1 Ideal", "L2": "L2 FPGA", "L3": "L3 Full transmitter", "EQ": "Measurement chain"}
MODEL_LEVELS = "L1 Ideal, L2 Bit-True FPGA, L3 Full Transmitter (simulation)"
EQUIPMENT_COLOR = "gray"
A_NOTE = "Not Measured: instrument-native measurement unavailable (Digilent SDK has no scope measurements)."


# Nearest frequency with a whole number of periods in TONE_SAMPLES (no window leakage, periodic DDS)
def coherent(frequency: float) -> float:
    return round(frequency / params.SAMPLE_RATE * TONE_SAMPLES) * params.SAMPLE_RATE / TONE_SAMPLES


# L1 test signal: ideal cosine tone(s) at the DAC input, two periods, full scale = 1
def ideal_tones(frequencies: list, peak: float) -> np.ndarray:
    n = np.arange(2 * TONE_SAMPLES)
    total = np.zeros(n.size)
    for frequency in frequencies:
        total += np.cos(2 * np.pi * frequency * n / params.SAMPLE_RATE)
    return peak * total / len(frequencies)


# L2 test signal: FPGA DDS tone(s) scaled to DAC codes with the FPGA output gain and rounding, full scale = 1
def fpga_tones(frequencies: list, peak: float) -> np.ndarray:
    # 1. DDS cosine of every tone
    total = np.zeros(2 * TONE_SAMPLES, dtype=np.int64)
    for frequency in frequencies:
        cos, sin, actual = generate_nco(2 * TONE_SAMPLES, params.SAMPLE_RATE, frequency, params.FPGA_NCO_PHASE_BITS,
                                        params.FPGA_NCO_LUT_ADDR_BITS, params.FPGA_NCO_AMP_BITS)
        total = total + cos

    # 2. Output gain gain_int / 2^gain_shift (as in the 02 pipeline), then DAC_BITS codes
    max_code = len(frequencies) * (2 ** (params.FPGA_NCO_AMP_BITS - 1) - 1)
    gain = peak * 2 ** (params.DAC_BITS - 1) / max_code
    gain_shift = int(np.floor(np.log2((2 ** (params.FPGA_GAIN_BITS - 1) - 1) / gain)))
    gain_int = int(round(gain * 2 ** gain_shift))
    codes, clipped = saturate(shift_right(total * gain_int, gain_shift, params.FPGA_ROUNDING), params.DAC_BITS)
    return codes / 2 ** (params.DAC_BITS - 1)


# L3 test signal: DAC codes through the PCB chain model; returns the load voltage and its rate
def pcb_output(fpga_samples: np.ndarray, **overrides) -> tuple[np.ndarray, float]:
    pcb = analysis.transmit_model.run_pcb_chain({"if_samples": fpga_samples, "full_scale": 1.0}, **overrides)
    return pcb["output"], pcb["analog_sampling_rate"]


# Second (settled) period of a two-period test record
def settled(samples: np.ndarray) -> np.ndarray:
    return samples[samples.size // 2:]


# The three model levels for one set of tones: settled samples and sample rate of each
def model_tones(frequencies: list, peak: float, seed: int = params.NOISE_SEED) -> dict:
    l2 = fpga_tones(frequencies, peak)
    l3, analog_rate = pcb_output(l2, seed=seed)
    return {"L1": (settled(ideal_tones(frequencies, peak)), params.SAMPLE_RATE),
            "L2": (settled(l2), params.SAMPLE_RATE),
            "L3": (settled(l3), analog_rate)}


# Amplitude and phase (radians, of a cosine) of a known frequency by least squares
def tone_phasor(samples: np.ndarray, sampling_rate: float, frequency: float) -> tuple[float, float]:
    t = np.arange(samples.size) / sampling_rate
    columns = np.column_stack([np.cos(2 * np.pi * frequency * t), np.sin(2 * np.pi * frequency * t),
                               np.ones(samples.size)])
    a, b, dc = np.linalg.lstsq(columns, samples, rcond=None)[0]
    return float(np.hypot(a, b)), float(np.arctan2(-b, a))


# Residual after the 4-parameter fit: SINAD, SNR (harmonics taken out) and the residual PSD, up to band_hz
def residual_analysis(samples: np.ndarray, sampling_rate: float, band_hz: float) -> dict:
    # 1. Fit and residual PSD
    fit = sine_fit_4p(samples, sampling_rate)
    frequencies, psd = compute_psd(fit["residual"], sampling_rate, settings.SPECTRUM_RBW_HZ, 1.0)
    signal_db = 20 * np.log10(fit["amplitude_v"])          # compute_psd is in dB re 1 V peak: a sine of A = 20 log A
    total_db = band_power_db(frequencies, psd, 0.0, band_hz)

    # 2. Harmonic power inside the band (distortion), the rest is noise
    harmonics = 0.0
    for order in HARMONIC_ORDERS:
        center = order * fit["frequency_hz"]
        if center + HARMONIC_WIDTH_HZ < band_hz:
            harmonics += 10 ** (band_power_db(frequencies, psd, center - HARMONIC_WIDTH_HZ,
                                              center + HARMONIC_WIDTH_HZ) / 10)
    noise = max(10 ** (total_db / 10) - harmonics, 1e-300)
    return {"fit": fit, "sinad_db": float(signal_db - total_db), "snr_db": float(signal_db - 10 * np.log10(noise)),
            "residual_rms": float(np.sqrt(10 ** (total_db / 10))), "frequencies": frequencies,
            "psd_dbc": psd - signal_db}


# Harmonics, THD (HD2-HD4) and SFDR of a tone record in dBc, from the same PSD estimator as the QAM measurements
def tone_spectrum(samples: np.ndarray, sampling_rate: float, frequency: float, band_hz: float) -> dict:
    # 1. PSD and the fundamental
    frequencies, psd = compute_psd(samples, sampling_rate, settings.SPECTRUM_RBW_HZ, 1.0)
    fundamental = band_power_db(frequencies, psd, frequency - HARMONIC_WIDTH_HZ, frequency + HARMONIC_WIDTH_HZ)

    # 2. Harmonics inside the band and THD from them
    harmonics = {}
    total = 0.0
    for order in HARMONIC_ORDERS:
        center = order * frequency
        if center + HARMONIC_WIDTH_HZ >= band_hz:
            continue
        harmonics[order] = band_power_db(frequencies, psd, center - HARMONIC_WIDTH_HZ, center + HARMONIC_WIDTH_HZ) - fundamental
        total += 10 ** (harmonics[order] / 10)

    # 3. SFDR: fundamental peak bin over the largest other bin in the band
    near = np.abs(frequencies - frequency) <= HARMONIC_WIDTH_HZ
    peak = float(np.max(psd[near]))
    others = (~near) & (frequencies >= DC_EXCLUDE_HZ) & (frequencies <= band_hz)
    return {"hd2_dbc": harmonics.get(2), "hd3_dbc": harmonics.get(3), "hd4_dbc": harmonics.get(4),
            "thd_pct": 100 * float(np.sqrt(total)), "sfdr_db": peak - float(np.max(psd[others])),
            "frequencies": frequencies, "psd_dbc": psd - peak}


# IMD3 of a two-tone record in dBc: strongest third-order product relative to one tone
def two_tone_imd3(samples: np.ndarray, sampling_rate: float, low: float, high: float) -> dict:
    frequencies, psd = compute_psd(samples, sampling_rate, settings.SPECTRUM_RBW_HZ, 1.0)
    tone_low = band_power_db(frequencies, psd, low - HARMONIC_WIDTH_HZ, low + HARMONIC_WIDTH_HZ)
    tone_high = band_power_db(frequencies, psd, high - HARMONIC_WIDTH_HZ, high + HARMONIC_WIDTH_HZ)
    lower = band_power_db(frequencies, psd, 2 * low - high - HARMONIC_WIDTH_HZ, 2 * low - high + HARMONIC_WIDTH_HZ)
    upper = band_power_db(frequencies, psd, 2 * high - low - HARMONIC_WIDTH_HZ, 2 * high - low + HARMONIC_WIDTH_HZ)
    near = np.abs(frequencies - (low + high) / 2) <= 2 * (high - low)
    return {"imd3_dbc": max(lower, upper) - (tone_low + tone_high) / 2, "frequencies": frequencies,
            "psd_dbc": psd - float(np.max(psd[near]))}


# Amplitude and phase of L1, L2, L3 at every frequency of a list
def response_of_levels(frequencies: list, peak: float) -> tuple[dict, dict]:
    amplitude = {"L1": [], "L2": [], "L3": []}
    phase = {"L1": [], "L2": [], "L3": []}
    for frequency in frequencies:
        levels = model_tones([frequency], peak)
        for level in levels:
            samples, rate = levels[level]
            value, angle = tone_phasor(samples, rate, frequency)
            amplitude[level].append(value)
            phase[level].append(angle)
    return amplitude, phase


# Phase added by each level: L1 against the ideal input (phase 0), L2 against L1, L3 against L2
def added_phase(phase: dict) -> dict:
    l1 = np.array(phase["L1"])
    l2 = np.array(phase["L2"])
    l3 = np.array(phase["L3"])
    return {"L1": l1, "L2": np.angle(np.exp(1j * (l2 - l1))), "L3": np.angle(np.exp(1j * (l3 - l2)))}


# Group delay in ns from an unwrapped phase over frequency (midpoints returned with it)
def group_delay_ns(frequencies, phase) -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.asarray(frequencies)
    unwrapped = np.unwrap(np.asarray(phase))
    delay = -1e9 * np.diff(unwrapped) / (2 * np.pi * np.diff(frequencies))
    return (frequencies[1:] + frequencies[:-1]) / 2, delay


# Phase in degrees with its best straight line removed (a constant delay is no phase distortion)
def phase_deviation_deg(frequencies, phase) -> np.ndarray:
    unwrapped = np.unwrap(np.asarray(phase))
    line = np.polyval(np.polyfit(np.asarray(frequencies), unwrapped, 1), np.asarray(frequencies))
    return np.degrees(unwrapped - line)


# Value of a curve at the frequency nearest to the IF
def at_if(frequencies, values):
    return np.asarray(values)[int(np.argmin(np.abs(np.asarray(frequencies) - params.IF_FREQUENCY)))]


# Model part (Method C): frequency and phase response, linearity, noise, SINAD, repeatability and error budget
def characterize_model() -> dict:
    peak = 10 ** (-params.DAC_BACKOFF_DB / 20)
    tone_hz = coherent(params.IF_FREQUENCY)
    band = params.SAMPLE_RATE / 2
    model = {"tone_hz": tone_hz, "peak": peak}

    # 1. Frequency response over the first Nyquist zone and the passband detail fc +- 1 MHz
    grid = []
    for frequency in np.linspace(0.25e6, 20e6, 40):
        grid.append(coherent(frequency))
    detail = []
    for frequency in np.arange(params.IF_FREQUENCY - 1e6, params.IF_FREQUENCY + 1e6 + 1, 50e3):
        detail.append(coherent(frequency))
    model["grid_hz"] = np.array(grid)
    model["detail_hz"] = np.array(detail)
    model["grid_amplitude"], grid_phase = response_of_levels(grid, peak)
    model["detail_amplitude"], detail_phase = response_of_levels(detail, peak)

    # 2. Phase and group delay added by each level
    model["grid_phase"] = added_phase(grid_phase)
    model["detail_phase"] = added_phase(detail_phase)
    model["group_delay"] = {}
    for level in ("L1", "L2", "L3"):
        model["delay_hz"], model["group_delay"][level] = group_delay_ns(detail, model["detail_phase"][level])

    # 3. Test tone at the IF (spectrum, residual) and the two-tone test
    tones = model_tones([tone_hz], peak)
    low = coherent(params.IF_FREQUENCY - TWO_TONE_OFFSET_HZ)
    high = coherent(params.IF_FREQUENCY + TWO_TONE_OFFSET_HZ)
    pairs = model_tones([low, high], peak)
    model["two_tone_hz"] = (low, high)
    model["tone"] = {}
    model["two_tone"] = {}
    for level in tones:
        samples, rate = tones[level]
        model["tone"][level] = tone_spectrum(samples, rate, tone_hz, band)
        model["tone"][level]["residual"] = residual_analysis(samples, rate, band)
        model["tone"][level]["sinad_3p_db"] = sine_fit(samples, rate)["sinad_db"]
        model["tone"][level]["amplitude"] = tone_phasor(samples, rate, tone_hz)[0]
        samples, rate = pairs[level]
        model["two_tone"][level] = two_tone_imd3(samples, rate, low, high)

    # 4. SINAD over frequency (grid) and over amplitude at the IF (L2, L3)
    model["sinad_grid"] = {"L2": [], "L3": []}
    for frequency in grid:
        levels = model_tones([frequency], peak)
        for level in ("L2", "L3"):
            samples, rate = levels[level]
            model["sinad_grid"][level].append(residual_analysis(samples, rate, band)["sinad_db"])
    model["amplitude_dbfs"] = np.arange(-40.0, 4.0, 2.0)
    model["sinad_amplitude"] = {"L2": [], "L3": []}
    for level_dbfs in model["amplitude_dbfs"]:
        levels = model_tones([tone_hz], 10 ** (level_dbfs / 20))
        for level in ("L2", "L3"):
            samples, rate = levels[level]
            model["sinad_amplitude"][level].append(residual_analysis(samples, rate, band)["sinad_db"])

    # 5. Noise: L3 with the output off (zero codes); L2 as the QAM error against L1 (zero codes give an exact zero)
    off, analog_rate = pcb_output(np.zeros(2 * TONE_SAMPLES))
    off = settled(off)
    qam = analysis.model_levels()["levels"]
    noise_frequencies, noise_psd = compute_psd(off, analog_rate, settings.SPECTRUM_RBW_HZ, 1.0)
    l2_error = qam["L2"]["samples"] - qam["L1"]["samples"]
    model["noise"] = {
        "L3": {"rms_mv": 1e3 * float(np.std(off)), "channel_dbv": analysis.channel_power_dbv(off, analog_rate),
               "qam_channel_dbv": analysis.channel_power_dbv(qam["L3"]["samples"], qam["L3"]["sample_rate"]),
               "frequencies": noise_frequencies, "psd": noise_psd},
        "L2": {"error_channel_db": analysis.channel_power_dbv(l2_error, params.SAMPLE_RATE),
               "qam_channel_db": analysis.channel_power_dbv(qam["L2"]["samples"], params.SAMPLE_RATE)},
    }
    model["noise"]["L3"]["mer_db"] = model["noise"]["L3"]["qam_channel_dbv"] - model["noise"]["L3"]["channel_dbv"]
    model["noise"]["L2"]["mer_db"] = model["noise"]["L2"]["qam_channel_db"] - model["noise"]["L2"]["error_channel_db"]

    # 6. Repeatability: L1 and L2 run twice must be identical; L3 with REPEAT_RUNS noise and jitter seeds
    model["l1_identical"] = bool(np.array_equal(ideal_tones([tone_hz], peak), ideal_tones([tone_hz], peak)))
    model["l2_bit_exact"] = bool(np.array_equal(fpga_tones([tone_hz], peak), fpga_tones([tone_hz], peak)))
    model["repeat_vpp"] = []
    model["repeat_sinad"] = []
    for run in range(REPEAT_RUNS):
        samples, rate = model_tones([tone_hz], peak, params.NOISE_SEED + 100 + run)["L3"]
        analysed = residual_analysis(samples, rate, band)
        model["repeat_vpp"].append(2 * analysed["fit"]["amplitude_v"])
        model["repeat_sinad"].append(analysed["sinad_db"])

    # 7. Error budget of L3: SINAD at the IF with only one impairment of the PCB chain switched on
    ideal_chain = {"dac_hd2_dbc": OFF_DB, "dac_hd3_dbc": OFF_DB, "clock_jitter_rms": 0.0, "dac_nsd_dbfs_hz": OFF_DB}
    cases = [("Linear chain only (no impairment on)", {}),
             ("+ DAC nonlinearity HD2 / HD3", {"dac_hd2_dbc": params.DAC_HD2_DBC, "dac_hd3_dbc": params.DAC_HD3_DBC}),
             ("+ clock jitter", {"clock_jitter_rms": params.CLOCK_JITTER_RMS}),
             ("+ DAC noise (NSD)", {"dac_nsd_dbfs_hz": params.DAC_NSD_DBFS_HZ}),
             ("All impairments (L3 as modelled)", {"dac_hd2_dbc": params.DAC_HD2_DBC, "dac_hd3_dbc": params.DAC_HD3_DBC,
                                                   "clock_jitter_rms": params.CLOCK_JITTER_RMS,
                                                   "dac_nsd_dbfs_hz": params.DAC_NSD_DBFS_HZ})]
    l2_tone = fpga_tones([tone_hz], peak)
    model["budget"] = []
    for name, switched_on in cases:
        chain = dict(ideal_chain)
        chain.update(switched_on)
        samples, rate = pcb_output(l2_tone, **chain)
        model["budget"].append((name, residual_analysis(settled(samples), rate, band)["sinad_db"]))
    return model


# Synchronous lab sweep: amplitude, phase and its spread over the repeated captures of every frequency
def lab_sync_sweep(dataset: dict) -> dict | None:
    m01 = dataset.get("m01")
    if not m01 or not m01["sync_sweep"]:
        return None
    sweep = {"frequency_hz": [], "amplitude_v": [], "phase": [], "phase_std_deg": []}
    for entry in m01["sync_sweep"]:
        amplitudes = []
        phasors = []
        for name in entry["files"]:
            capture = load_capture(dataset["folder"] / f"{name}.npz")
            amplitude, phase = tone_phasor(capture["voltage"], capture["sample_rate"], entry["frequency_hz"])
            amplitudes.append(amplitude)
            phasors.append(np.exp(1j * phase))
        mean = np.mean(phasors)
        sweep["frequency_hz"].append(entry["frequency_hz"])
        sweep["amplitude_v"].append(float(np.mean(amplitudes)))
        sweep["phase"].append(float(np.angle(mean)))
        sweep["phase_std_deg"].append(float(np.degrees(np.std(np.angle(np.array(phasors) / mean)))))
    return sweep


# MER the VSA finds on the played L1 loop, alone and through the linear response measured by the synchronous sweep:
# shows how much of the lab QAM MER the frequency response of generator + scope explains
def predicted_replay_mer(dataset: dict, sync: dict) -> dict:
    # 1. Played loop, four copies (periodic, so the response is applied exactly in the frequency domain)
    loop = dataset["loops"]["L1"]
    samples = np.tile(loop["if_samples"], 4)
    peak = float(np.max(np.abs(loop["if_samples"])))
    frequencies = np.abs(np.fft.fftfreq(samples.size, 1 / loop["sample_rate"]))

    # 2. Measured response: amplitude relative to the IF, phase without its linear part (a delay)
    sweep_hz = np.array(sync["frequency_hz"])
    amplitude = np.array(sync["amplitude_v"]) / at_if(sweep_hz, sync["amplitude_v"])
    phase = np.radians(phase_deviation_deg(sweep_hz, sync["phase"]))
    response = np.interp(frequencies, sweep_hz, amplitude) * np.exp(1j * np.interp(frequencies, sweep_hz, phase))
    positive = np.fft.fftfreq(samples.size) >= 0
    response = np.where(positive, response, np.conj(response))

    # 3. Same VSA on the loop alone and on the loop through the response
    alone = analysis.measure_loop(samples, loop, peak)
    shaped = analysis.measure_loop(np.real(np.fft.ifft(np.fft.fft(samples) * response)), loop, peak)
    return {"loop_mer_db": compute_mer(alone["symbols"], alone["reference"]),
            "response_mer_db": compute_mer(shaped["symbols"], shaped["reference"])}


# Python analysis of one sine capture (Method B): 3- and 4-parameter fit, residual, harmonics
def analyze_sine(capture: dict) -> dict:
    band = capture["sample_rate"] / 2
    residual = residual_analysis(capture["voltage"], capture["sample_rate"], band)
    fit = residual["fit"]
    spectrum = tone_spectrum(capture["voltage"], capture["sample_rate"], fit["frequency_hz"], band)
    return {"frequency_hz": fit["frequency_hz"], "vpp_fit": 2 * fit["amplitude_v"], "dc_v": fit["dc_v"],
            "sinad_db": residual["sinad_db"], "snr_db": residual["snr_db"],
            "sinad_3p_db": sine_fit(capture["voltage"], capture["sample_rate"])["sinad_db"],
            "residual_rms_mv": 1e3 * fit["residual_rms_v"], "hd2_dbc": spectrum["hd2_dbc"],
            "hd3_dbc": spectrum["hd3_dbc"], "thd_pct": spectrum["thd_pct"], "sfdr_db": spectrum["sfdr_db"],
            "spectrum": spectrum, "residual": residual}


# Statistics of repeated values: mean, std, min, max and peak-to-peak
def spread(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "min": float(np.min(values)),
            "max": float(np.max(values)), "pp": float(np.max(values) - np.min(values))}


# Table row of a spread: name, mean, std, min, max, peak-to-peak
def spread_row(name: str, values: dict, decimals: int) -> list:
    row = [name]
    for key in ("mean", "std", "min", "max", "pp"):
        row.append(fmt(values[key], decimals))
    return row


# L1 value as a bound: its error is only the floating-point and estimator floor, not an impairment
def bound(value, sign: str, decimals: int = 0) -> str:
    if value is None:
        return NOT_MEASURED
    return f"{sign} {fmt(value, decimals)} (numerical floor)"


# Equipment part (Method B, A where the scope gives numbers): sweep, harmonics, noise, SINAD, repeatability
def characterize_equipment(dataset: dict, sine: dict) -> dict:
    meta = dataset["sine"]
    data = dataset["folder"]
    expected_vpp = sine["amplitude_vpp"]
    lab = {"sweep": [], "scope": {}}

    # 1. Sine sweep (free running): gain, SINAD, harmonics per frequency
    for name, entry in meta["sweep"].items():
        result = analyze_sine(load_capture(data / f"{name}.npz"))
        result["set_hz"] = entry["frequency_hz"]
        result["gain_db"] = 20 * np.log10(result["vpp_fit"] / expected_vpp)
        result["scope"] = entry["scope_measurements"]
        lab["sweep"].append(result)
        if result["set_hz"] == sine["frequency_hz"]:
            lab["at_if"] = result
    lab.setdefault("at_if", lab["sweep"][0])

    # 2. Repeatability: the same sine captured again and again
    vpp = []
    sinad = []
    frequency = []
    for k in range(len(meta["repeats"])):
        result = analyze_sine(load_capture(data / f"repeat_{k}.npz"))
        vpp.append(result["vpp_fit"])
        sinad.append(result["sinad_db"])
        frequency.append(result["frequency_hz"])
    lab["repeat"] = {"vpp": vpp, "sinad": sinad, "frequency": frequency}

    # 3. Noise with the output off, QAM scope view: broadband, PSD, in the QAM channel
    noise = load_capture(data / "noise.npz")
    lab["noise_frequencies"], lab["noise_psd"] = compute_psd(noise["voltage"], noise["sample_rate"],
                                                           settings.SPECTRUM_RBW_HZ, 1.0)
    lab["noise_rms_mv"] = 1e3 * float(np.std(noise["voltage"]))
    lab["noise_channel_dbv"] = analysis.channel_power_dbv(noise["voltage"], noise["sample_rate"])
    lab["noise_band_hz"] = noise["sample_rate"] / 2
    lab["noise_scope"] = meta["noise"].get("scope_measurements", {})

    # 4. Extra M01 captures: synchronous sweep (phase), amplitude sweep, two tones
    lab["sync"] = lab_sync_sweep(dataset)
    lab["amplitude"] = None
    lab["two_tone"] = None
    m01 = dataset.get("m01")
    if m01:
        lab["amplitude"] = {"vpp": [], "sinad": [], "snr": []}
        for entry in m01["amplitude"]:
            result = analyze_sine(load_capture(data / f"{entry['file']}.npz"))
            lab["amplitude"]["vpp"].append(entry["vpp"])
            lab["amplitude"]["sinad"].append(result["sinad_db"])
            lab["amplitude"]["snr"].append(result["snr_db"])
        capture = load_capture(data / "two_tone.npz")
        low, high = m01["settings"]["two_tone_hz"]
        lab["two_tone"] = two_tone_imd3(capture["voltage"], capture["sample_rate"], low, high)
        lab["two_tone_hz"] = (low, high)
    return lab


def run(dataset) -> dict:
    folder = report.group_folder(GROUP, TITLE)
    sine = load_settings()["acquisition"]["sine"]
    method_b = report.METHOD_SHORT["B"]
    method_c = report.METHOD_SHORT["C"]
    measured = dataset is not None and dataset.get("sine") is not None
    both = f"{method_c} vs {method_b}" if measured else method_c
    level_line = MODEL_LEVELS + (", Measurement chain (lab)" if measured else "")

    # 1. Method C: the model levels
    model = characterize_model()
    in_band = np.abs(model["detail_hz"] - params.IF_FREQUENCY) <= params.SYMBOL_RATE / 2
    delay_band = np.abs(model["delay_hz"] - params.IF_FREQUENCY) <= params.SYMBOL_RATE / 2
    metrics = {}
    for level in ("L1", "L2", "L3"):
        detail_db = 20 * np.log10(np.array(model["detail_amplitude"][level]) / at_if(model["detail_hz"], model["detail_amplitude"][level]))
        delay = model["group_delay"][level][delay_band]
        tone = model["tone"][level]
        metrics[level] = {"C": {
            "amplitude_at_if": tone["amplitude"], "flatness_db": float(np.max(detail_db[in_band]) - np.min(detail_db[in_band])),
            "group_delay_ns": float(np.mean(delay)), "group_delay_ripple_ns": float(np.max(delay) - np.min(delay)),
            "hd2_dbc": tone["hd2_dbc"], "hd3_dbc": tone["hd3_dbc"], "thd_pct": tone["thd_pct"], "sfdr_db": tone["sfdr_db"],
            "imd3_dbc": model["two_tone"][level]["imd3_dbc"], "sinad_db": tone["residual"]["sinad_db"],
            "sinad_3p_db": tone["sinad_3p_db"], "snr_db": tone["residual"]["snr_db"],
        }, "B": {}}
    metrics["L2"]["C"]["noise_limited_mer_db"] = model["noise"]["L2"]["mer_db"]
    metrics["L3"]["C"]["noise_rms_mv"] = model["noise"]["L3"]["rms_mv"]
    metrics["L3"]["C"]["noise_channel_dbv"] = model["noise"]["L3"]["channel_dbv"]
    metrics["L3"]["C"]["noise_limited_mer_db"] = model["noise"]["L3"]["mer_db"]
    metrics["L3"]["C"]["repeat_vpp"] = spread(1e3 * np.array(model["repeat_vpp"]))
    metrics["L3"]["C"]["repeat_sinad"] = spread(model["repeat_sinad"])
    best = int(np.argmax(model["sinad_amplitude"]["L3"]))
    metrics["L3"]["C"]["best_amplitude_dbfs"] = float(model["amplitude_dbfs"][best])

    # 2. Method B: the measurement chain, and MEAS-005 with the QAM captures of the same dataset
    lab = None
    eq = {}
    if measured:
        lab = characterize_equipment(dataset, sine)
        at = lab["at_if"]
        eq = {"vpp": at["vpp_fit"], "gain_db": at["gain_db"], "dc_v": at["dc_v"],
              "frequency_error_ppm": 1e6 * (at["frequency_hz"] / sine["frequency_hz"] - 1),
              "sinad_db": at["sinad_db"], "sinad_3p_db": at["sinad_3p_db"], "snr_db": at["snr_db"],
              "residual_rms_mv": at["residual_rms_mv"], "hd2_dbc": at["hd2_dbc"], "hd3_dbc": at["hd3_dbc"],
              "thd_pct": at["thd_pct"], "sfdr_db": at["sfdr_db"], "noise_rms_mv": lab["noise_rms_mv"],
              "noise_channel_dbv": lab["noise_channel_dbv"],
              "repeat_vpp": spread(1e3 * np.array(lab["repeat"]["vpp"])), "repeat_sinad": spread(lab["repeat"]["sinad"]),
              "repeat_frequency_std_hz": float(np.std(lab["repeat"]["frequency"]))}
        if lab["two_tone"] is not None:
            eq["imd3_dbc"] = lab["two_tone"]["imd3_dbc"]
        if lab["sync"] is not None:
            sync = lab["sync"]
            delay_hz, delay = group_delay_ns(sync["frequency_hz"], sync["phase"])
            channel = np.abs(delay_hz - params.IF_FREQUENCY) <= settings.RF_CHANNEL_BW_HZ / 2
            gain = 20 * np.log10(np.array(sync["amplitude_v"]) / at_if(sync["frequency_hz"], sync["amplitude_v"]))
            in_channel = np.abs(np.array(sync["frequency_hz"]) - params.IF_FREQUENCY) <= settings.RF_CHANNEL_BW_HZ / 2
            eq["flatness_db"] = float(np.max(gain[in_channel]) - np.min(gain[in_channel]))
            eq["group_delay_ripple_ns"] = float(np.max(delay[channel]) - np.min(delay[channel]))
            eq["phase_std_deg"] = float(np.max(sync["phase_std_deg"]))
            lab["delay_hz"], lab["delay"] = delay_hz, delay
            eq.update(predicted_replay_mer(dataset, sync))
        if lab["amplitude"] is not None:
            eq["best_amplitude_vpp"] = float(lab["amplitude"]["vpp"][int(np.argmax(lab["amplitude"]["sinad"]))])

        # MEAS-005: the lab MER of the QAM captures (M06) against three floors: the output-off noise, the active
        # sine, and the replay of the ideal L1 signal (its model MER is far higher, so its lab MER is the QAM floor)
        hardware = analysis.hardware_levels(dataset)
        lab_mer = {}
        for level in ("L1", "L2", "L3"):
            lab_mer[level] = compute_mer(hardware[level]["measurement"]["symbols"], hardware[level]["measurement"]["reference"])
        for level in ("L1", "L2", "L3"):
            capture = dataset["captures"][level]
            floor = analysis.channel_power_dbv(capture["voltage"], capture["sample_rate"]) - lab["noise_channel_dbv"]
            metrics[level]["B"] = {"lab_mer_db": lab_mer[level], "floor_db": floor, "floor_margin_db": floor - lab_mer[level],
                                   "active_margin_db": eq["sinad_db"] - lab_mer[level],
                                   "replay_margin_db": lab_mer["L1"] - lab_mer[level]}
    metrics["setup"] = {"B": eq}

    figures = []

    # 3. M01.1 Frequency response: first Nyquist zone and the channel fc +- 1 MHz, 0 dB at the IF
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for level in ("L1", "L2", "L3"):
        width = 3 if level == "L1" else 1.5
        grid_db = 20 * np.log10(np.array(model["grid_amplitude"][level]) / at_if(model["grid_hz"], model["grid_amplitude"][level]))
        detail_db = 20 * np.log10(np.array(model["detail_amplitude"][level]) / at_if(model["detail_hz"], model["detail_amplitude"][level]))
        ax[0].plot(model["grid_hz"] / 1e6, grid_db, color=report.COLORS[level], linewidth=width,
                   label=f"{LABELS[level]}, {method_c}")
        ax[1].plot(model["detail_hz"] / 1e6, detail_db, color=report.COLORS[level], linewidth=width,
                   label=f"{LABELS[level]}: flatness in fc +- fN {fmt(metrics[level]['C']['flatness_db'], 3)} dB")
    if measured:
        sweep_hz = []
        sweep_db = []
        for result in lab["sweep"]:
            sweep_hz.append(result["set_hz"] / 1e6)
            sweep_db.append(result["gain_db"] - lab["at_if"]["gain_db"])
        ax[0].plot(sweep_hz, sweep_db, marker="o", color=EQUIPMENT_COLOR, linestyle="--", label=f"{LABELS['EQ']}, {method_b}")
        report.label_points(ax[0], sweep_hz, sweep_db, 1, 6, EQUIPMENT_COLOR)
        if lab["sync"] is not None:
            sync = lab["sync"]
            sync_db = 20 * np.log10(np.array(sync["amplitude_v"]) / at_if(sync["frequency_hz"], sync["amplitude_v"]))
            ax[0].plot(np.array(sync["frequency_hz"]) / 1e6, sync_db, marker="s", markersize=3, color="black",
                       linestyle=":", label=f"{LABELS['EQ']} (synchronous sweep), {method_b}")
            near = np.abs(np.array(sync["frequency_hz"]) - params.IF_FREQUENCY) <= 1e6
            ax[1].plot(np.array(sync["frequency_hz"])[near] / 1e6, sync_db[near], marker="s", color=EQUIPMENT_COLOR,
                       linestyle="--", label=f"{LABELS['EQ']}: flatness in channel {fmt(eq['flatness_db'], 3)} dB, {method_b}")
    ax[1].axvspan((params.IF_FREQUENCY - settings.RF_CHANNEL_BW_HZ / 2) / 1e6,
                  (params.IF_FREQUENCY + settings.RF_CHANNEL_BW_HZ / 2) / 1e6, color="gray", alpha=0.08,
                  label=f"QAM channel {settings.RF_CHANNEL_BW_HZ / 1e6:g} MHz")
    ax[0].set_title("Amplitude response, 0 dB at the IF")
    ax[1].set_title("Channel detail fc +- 1 MHz")
    for axis in ax:
        axis.set_xlabel("frequency, MHz")
        axis.set_ylabel("amplitude relative to the IF, dB")
        axis.legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m01_1_frequency_response",
                                      report.figure_header("M01.1", "Frequency Response", both, level_line)))

    # 4. M01.2 Phase response and group delay (constant delay removed: only the distortion is compared)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for level in ("L2", "L3"):
        ax[0].plot(model["grid_hz"] / 1e6, phase_deviation_deg(model["grid_hz"], model["grid_phase"][level]),
                   color=report.COLORS[level], label=f"{LABELS[level]} (added by the level), {method_c}")
        relative = model["group_delay"][level] - at_if(model["delay_hz"], model["group_delay"][level])
        ax[1].plot(model["delay_hz"] / 1e6, relative, color=report.COLORS[level],
                   label=f"{LABELS[level]}: ripple in fc +- fN {fmt(metrics[level]['C']['group_delay_ripple_ns'], 2)} ns, "
                         f"{method_c}")
    if measured and lab["sync"] is not None:
        sync = lab["sync"]
        ax[0].plot(np.array(sync["frequency_hz"]) / 1e6, phase_deviation_deg(sync["frequency_hz"], sync["phase"]),
                   marker="s", markersize=3, color=EQUIPMENT_COLOR, linestyle="--",
                   label=f"{LABELS['EQ']} (phase spread <= {fmt(eq['phase_std_deg'], 2)} deg), {method_b}")
        near = np.abs(lab["delay_hz"] - params.IF_FREQUENCY) <= 1e6
        relative = lab["delay"] - at_if(lab["delay_hz"], lab["delay"])
        ax[1].plot(lab["delay_hz"][near] / 1e6, relative[near], marker="s", color=EQUIPMENT_COLOR, linestyle="--",
                   label=f"{LABELS['EQ']}: ripple in channel {fmt(eq['group_delay_ripple_ns'], 2)} ns, {method_b}")
    ax[1].axvspan((params.IF_FREQUENCY - params.SYMBOL_RATE / 2) / 1e6, (params.IF_FREQUENCY + params.SYMBOL_RATE / 2) / 1e6,
                  color="gray", alpha=0.08)
    ax[0].set_title("Phase deviation from a linear phase (constant delay removed)", fontsize=9)
    ax[1].set_title("Group delay relative to the IF, fc +- fN shaded", fontsize=9)
    ax[0].set_ylabel("phase deviation, deg")
    ax[1].set_ylabel("group delay - group delay at the IF, ns")
    for axis in ax:
        axis.set_xlabel("frequency, MHz")
        axis.legend(fontsize=7)
    eq_phase = measured and lab["sync"] is not None
    figures.append(report.save_figure(fig, folder, "m01_2_phase_group_delay", report.figure_header(
        "M01.2", "Phase Response and Group Delay", both if eq_phase else method_c,
        level_line.replace("L1 Ideal, ", "") if eq_phase else "L2 Bit-True FPGA, L3 Full Transmitter (simulation)")))

    # 5. M01.3 Harmonic distortion: spectrum of the IF tone, harmonics dotted
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for level in ("L1", "L2", "L3"):
        tone = model["tone"][level]
        ax.plot(tone["frequencies"] / 1e6, tone["psd_dbc"], color=report.COLORS[level], linewidth=0.6,
                label=f"{LABELS[level]}: HD2 {fmt(tone['hd2_dbc'], 1)}, HD3 {fmt(tone['hd3_dbc'], 1)} dBc, "
                      f"SFDR {fmt(tone['sfdr_db'], 1)} dB, {method_c}")
    if measured:
        at = lab["at_if"]
        ax.plot(at["spectrum"]["frequencies"] / 1e6, at["spectrum"]["psd_dbc"], color=EQUIPMENT_COLOR, linewidth=0.6,
                label=f"{LABELS['EQ']}: HD2 {fmt(at['hd2_dbc'], 1)}, HD3 {fmt(at['hd3_dbc'], 1)} dBc, "
                      f"SFDR {fmt(at['sfdr_db'], 1)} dB, {method_b}")
    for order in [1] + HARMONIC_ORDERS:
        ax.axvline(order * model["tone_hz"] / 1e6, color="tab:red", linestyle=":", linewidth=0.7)
    ax.set_xlim(0, settings.SPECTRUM_PLOT_MAX_HZ / 1e6)
    ax.set_ylim(-200, 10)
    ax.set_title(f"{model['tone_hz'] / 1e6:.2f} MHz tone, 0 dB = tone peak; L1 shows the estimator floor")
    ax.set_xlabel("frequency, MHz")
    ax.set_ylabel("dBc")
    ax.legend(fontsize=7, loc="upper right")
    figures.append(report.save_figure(fig, folder, "m01_3_harmonic_distortion",
                                      report.figure_header("M01.3", "Harmonic Distortion", both, level_line)))

    # 6. M01.4 Two-tone IMD3 around the IF
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for level in ("L1", "L2", "L3"):
        two = model["two_tone"][level]
        ax.plot(two["frequencies"] / 1e6, two["psd_dbc"], color=report.COLORS[level], linewidth=0.7,
                label=f"{LABELS[level]}: IMD3 {fmt(two['imd3_dbc'], 1)} dBc, {method_c}")
    if measured and lab["two_tone"] is not None:
        ax.plot(lab["two_tone"]["frequencies"] / 1e6, lab["two_tone"]["psd_dbc"], color=EQUIPMENT_COLOR, linewidth=0.7,
                label=f"{LABELS['EQ']}: IMD3 {fmt(eq['imd3_dbc'], 1)} dBc, {method_b}")
    low, high = model["two_tone_hz"]
    ax.axvline((2 * low - high) / 1e6, color="tab:red", linestyle=":", linewidth=0.7)
    ax.axvline((2 * high - low) / 1e6, color="tab:red", linestyle=":", linewidth=0.7)
    ax.set_xlim((params.IF_FREQUENCY - 1e6) / 1e6, (params.IF_FREQUENCY + 1e6) / 1e6)
    ax.set_ylim(-200, 10)
    ax.set_title(f"Two tones IF +- {TWO_TONE_OFFSET_HZ / 1e3:g} kHz, each at half the peak; IMD3 positions dotted")
    ax.set_xlabel("frequency, MHz")
    ax.set_ylabel("dBc (0 dB = tone peak)")
    ax.legend(fontsize=7, loc="upper right")
    eq_two = measured and lab["two_tone"] is not None
    figures.append(report.save_figure(fig, folder, "m01_4_two_tone_imd3", report.figure_header(
        "M01.4", "Two-Tone IMD3", both if eq_two else method_c, level_line if eq_two else MODEL_LEVELS)))

    # 7. M01.5 Noise floor: output-off PSD and the noise-limited MER in the QAM channel
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    l3_noise = model["noise"]["L3"]
    ax[0].plot(l3_noise["frequencies"] / 1e6, l3_noise["psd"], color=report.COLORS["L3"], linewidth=0.6,
               label=f"{LABELS['L3']} output off: {fmt(l3_noise['rms_mv'], 3)} mV rms, {method_c}")
    names = ["L2 FPGA\n(active error)", "L3 Full transmitter\n(output off)"]
    values = [model["noise"]["L2"]["mer_db"], l3_noise["mer_db"]]
    colors = [report.COLORS["L2"], report.COLORS["L3"]]
    if measured:
        ax[0].plot(lab["noise_frequencies"] / 1e6, lab["noise_psd"], color=EQUIPMENT_COLOR, linewidth=0.6,
                   label=f"{LABELS['EQ']} output off: {fmt(lab['noise_rms_mv'], 2)} mV rms "
                         f"(0-{lab['noise_band_hz'] / 1e6:.2f} MHz), {method_b}")
        names.append("Measurement chain\n(output off, L3 capture)")
        values.append(metrics["L3"]["B"]["floor_db"])
        colors.append(EQUIPMENT_COLOR)
    ax[0].set_xlim(0, settings.SPECTRUM_PLOT_MAX_HZ / 1e6)
    ax[0].set_xlabel("frequency, MHz")
    ax[0].set_ylabel("dB re 1 V peak / Hz")
    ax[0].set_title("Noise PSD with the output off (L1: no noise model, L2: zero codes give an exact zero)", fontsize=9)
    ax[0].legend(fontsize=7)
    positions = np.arange(len(names))
    ax[1].bar(positions, values, color=colors)
    report.label_points(ax[1], positions, values, 1, 2)
    ax[1].axhline(params.MER_TARGET_DB, color="red", label=f"SYS-012 {params.MER_TARGET_DB} dB")
    ax[1].set_xticks(positions, names)
    ax[1].set_ylabel("QAM channel power / noise in the channel, dB")
    ax[1].set_title(f"Noise-limited MER in the {settings.RF_CHANNEL_BW_HZ / 1e6:g} MHz QAM channel")
    ax[1].legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m01_5_noise_floor", report.figure_header(
        "M01.5", "Noise Floor", both, "L2 Bit-True FPGA, L3 Full Transmitter (simulation)"
        + (", Measurement chain (lab)" if measured else ""))))

    # 8. M01.6 Repeatability: L3 noise seeds and the repeated lab captures
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    runs = np.arange(REPEAT_RUNS)
    l3 = metrics["L3"]["C"]
    ax[0].plot(runs, 1e3 * np.array(model["repeat_vpp"]) - l3["repeat_vpp"]["mean"], marker="o", color=report.COLORS["L3"],
               label=f"{LABELS['L3']}: std {fmt(l3['repeat_vpp']['std'], 4)} mV, {method_c}")
    ax[1].plot(runs, model["repeat_sinad"], marker="o", color=report.COLORS["L3"],
               label=f"{LABELS['L3']}: std {fmt(l3['repeat_sinad']['std'], 3)} dB, {method_c}")
    if measured:
        lab_vpp = 1e3 * np.array(lab["repeat"]["vpp"]) - eq["repeat_vpp"]["mean"]
        ax[0].plot(np.arange(lab_vpp.size), lab_vpp, marker="s", color=EQUIPMENT_COLOR,
                   label=f"{LABELS['EQ']}: std {fmt(eq['repeat_vpp']['std'], 3)} mV, {method_b}")
        report.label_points(ax[0], np.arange(lab_vpp.size), lab_vpp, 2, 6, EQUIPMENT_COLOR)
        ax[1].plot(np.arange(len(lab["repeat"]["sinad"])), lab["repeat"]["sinad"], marker="s", color=EQUIPMENT_COLOR,
                   label=f"{LABELS['EQ']}: std {fmt(eq['repeat_sinad']['std'], 3)} dB, {method_b}")
    identical = (f"L1 run twice: {'identical' if model['l1_identical'] else 'DIFFERENT'}; "
                 f"L2 run twice: {'bit-exact' if model['l2_bit_exact'] else 'NOT bit-exact'}")
    ax[0].set_title(f"Vpp - mean per run ({identical})", fontsize=9)
    ax[1].set_title("SINAD per run (4-parameter fit)")
    ax[0].set_ylabel("Vpp - mean, mV")
    ax[1].set_ylabel("SINAD, dB")
    for axis in ax:
        axis.set_xlabel("run / capture")
        axis.margins(y=0.2)
        axis.legend(fontsize=7)
    figures.append(report.save_figure(fig, folder, "m01_6_repeatability", report.figure_header(
        "M01.6", "Repeatability", both, "L3 Full Transmitter (simulation, noise seeds)"
        + (", Measurement chain (lab)" if measured else ""))))

    # 9. M01.7 SINAD: over frequency, over amplitude, residual spectrum at the IF
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    for level in ("L2", "L3"):
        ax[0].plot(model["grid_hz"] / 1e6, model["sinad_grid"][level], color=report.COLORS[level],
                   label=f"{LABELS[level]}, {method_c}")
        ax[1].plot(model["amplitude_dbfs"], model["sinad_amplitude"][level], color=report.COLORS[level], marker="o",
                   markersize=3, label=f"{LABELS[level]}, {method_c}")
        residual = model["tone"][level]["residual"]
        ax[2].plot(residual["frequencies"] / 1e6, residual["psd_dbc"], color=report.COLORS[level], linewidth=0.6,
                   label=f"{LABELS[level]}, {method_c}")
    jitter_limit = -20 * np.log10(2 * np.pi * model["grid_hz"] * params.CLOCK_JITTER_RMS)
    ax[0].plot(model["grid_hz"] / 1e6, jitter_limit, color="black", linestyle=":", linewidth=0.8,
               label=f"jitter limit -20 log(2 pi f sigma), sigma = {params.CLOCK_JITTER_RMS * 1e12:g} ps")
    if measured:
        sweep_hz = []
        sinad_4p = []
        sinad_3p = []
        for result in lab["sweep"]:
            sweep_hz.append(result["set_hz"] / 1e6)
            sinad_4p.append(result["sinad_db"])
            sinad_3p.append(result["sinad_3p_db"])
        ax[0].plot(sweep_hz, sinad_4p, marker="o", color=EQUIPMENT_COLOR, linestyle="--",
                   label=f"{LABELS['EQ']}, 4-parameter fit, {method_b}")
        report.label_points(ax[0], sweep_hz, sinad_4p, 1, 6, EQUIPMENT_COLOR)
        ax[0].plot(sweep_hz, sinad_3p, marker="x", color=EQUIPMENT_COLOR, linestyle=":",
                   label=f"{LABELS['EQ']}, 3-parameter fit (frequency bias), {method_b}")
        if lab["amplitude"] is not None:
            dbfs = 20 * np.log10(np.array(lab["amplitude"]["vpp"]) / sine["amplitude_vpp"])
            ax[1].plot(dbfs, lab["amplitude"]["sinad"], marker="s", color=EQUIPMENT_COLOR, linestyle="--",
                       label=f"{LABELS['EQ']} (0 dB = {sine['amplitude_vpp']:g} Vpp), {method_b}")
        residual = lab["at_if"]["residual"]
        ax[2].plot(residual["frequencies"] / 1e6, residual["psd_dbc"], color=EQUIPMENT_COLOR, linewidth=0.6,
                   label=f"{LABELS['EQ']}, {method_b}")
    ax[1].axvline(metrics["L3"]["C"]["best_amplitude_dbfs"], color="gray", linestyle="--", linewidth=0.7,
                  label=f"L3 best: {fmt(metrics['L3']['C']['best_amplitude_dbfs'], 0)} dBFS")
    ax[0].set_title(f"SINAD over frequency (model: 0-{params.SAMPLE_RATE / 2e6:g} MHz, "
                    f"L1 > {fmt(metrics['L1']['C']['sinad_db'], 0)} dB)", fontsize=9)
    ax[1].set_title(f"SINAD over amplitude at {model['tone_hz'] / 1e6:.2f} MHz", fontsize=9)
    ax[2].set_title("Residual spectrum after removing the fitted tone", fontsize=9)
    ax[0].set_xlabel("frequency, MHz")
    ax[1].set_xlabel("tone peak, dBFS")
    ax[2].set_xlabel("frequency, MHz")
    ax[0].set_ylabel("SINAD, dB")
    ax[1].set_ylabel("SINAD, dB")
    ax[2].set_ylabel("dBc / Hz (0 dB = tone power)")
    ax[2].set_xlim(0, settings.SPECTRUM_PLOT_MAX_HZ / 1e6)
    for axis in ax:
        axis.legend(fontsize=6)
    figures.append(report.save_figure(fig, folder, "m01_7_sinad", report.figure_header(
        "M01.7", "SINAD", both, "L2 Bit-True FPGA, L3 Full Transmitter (simulation)"
        + (", Measurement chain (lab)" if measured else ""))))

    # 10. Tables: Method C (model levels), Method B (lab chain), comparison, error budget
    l1 = metrics["L1"]["C"]
    l2 = metrics["L2"]["C"]
    l3 = metrics["L3"]["C"]
    na = NOT_APPLICABLE
    eq_peak = None
    if eq:
        eq_peak = eq["vpp"] / 2
    tables = []
    rows = []
    for name, value in model["budget"]:
        rows.append([name, fmt(value, 1)])
    tables.append({"section": "C", "title": "L3 error budget: SINAD at the IF with one impairment switched on",
                   "columns": ["PCB chain impairments", "SINAD, dB"], "rows": rows})
    if measured:
        rows = []
        for result in lab["sweep"]:
            rows.append([fmt(result["set_hz"] / 1e6, 2), fmt(1e6 * (result["frequency_hz"] / result["set_hz"] - 1), 2),
                         fmt(result["vpp_fit"], 4), fmt(result["gain_db"], 3), fmt(result["sinad_db"], 1),
                         fmt(result["sinad_3p_db"], 1), fmt(result["snr_db"], 1), fmt(result["hd2_dbc"], 1),
                         fmt(result["hd3_dbc"], 1), fmt(result["sfdr_db"], 1)])
        tables.append({"section": "B", "title": f"Measurement chain: sine sweep, {sine['amplitude_vpp']:g} Vpp set, high-Z input",
                       "columns": ["Set, MHz", "Frequency error, ppm", "Vpp (fit), V", "Gain, dB", "SINAD 4p, dB",
                                   "SINAD 3p, dB", "SNR, dB", "HD2, dBc", "HD3, dBc", "SFDR, dB"], "rows": rows})
        rows = [spread_row("Lab Vpp, mV", eq["repeat_vpp"], 3), spread_row("Lab SINAD, dB", eq["repeat_sinad"], 3),
                spread_row("L3 model Vpp, mV", l3["repeat_vpp"], 4), spread_row("L3 model SINAD, dB", l3["repeat_sinad"], 3)]
        tables.append({"section": "B", "title": f"Repeatability ({len(lab['repeat']['vpp'])} lab captures, {REPEAT_RUNS} L3 seeds)",
                       "columns": ["Quantity", "Mean", "Std", "Min", "Max", "Peak-to-peak"], "rows": rows})
        rows = []
        for level in ("L1", "L2", "L3"):
            b = metrics[level]["B"]
            rows.append([level, fmt(b["lab_mer_db"], 1), fmt(b["floor_db"], 1), fmt(b["floor_margin_db"], 1),
                         fmt(eq["sinad_db"], 1), fmt(b["active_margin_db"], 1), fmt(b["replay_margin_db"], 1)])
        if "response_mer_db" in eq:
            tables.append({"section": "B", "title": "Lab QAM MER explained by the measured linear response (L1 loop)",
                           "columns": ["Played L1 loop alone (VSA), dB", "Loop through the measured response, dB",
                                       "Lab MER of the L1 capture, dB"],
                           "rows": [[fmt(eq["loop_mer_db"], 1), fmt(eq["response_mer_db"], 1),
                                     fmt(metrics["L1"]["B"]["lab_mer_db"], 1)]]})
        tables.append({"section": "B", "title": "MEAS-005 measurement capability: lab QAM MER (M06 captures) against the chain",
                       "columns": ["Played level", "Lab MER, dB", "Output-off floor, dB", "Floor - MER, dB",
                                   "Chain SINAD at the IF, dB", "SINAD - MER, dB", "L1 replay MER - MER, dB"], "rows": rows})

    rows = [
        ["Tone amplitude at the IF", f"{fmt(l1['amplitude_at_if'], 4)} FS", f"{fmt(l2['amplitude_at_if'], 4)} FS",
         f"{fmt(l3['amplitude_at_if'], 4)} V (50 ohm load)", f"{fmt(eq_peak, 4)} V (high-Z)"],
        ["Gain at the IF, dB", "0 (reference)", fmt(20 * np.log10(l2["amplitude_at_if"] / l1["amplitude_at_if"]), 4),
         na, fmt(eq.get("gain_db"), 3)],
        ["Flatness in the channel, dB", bound(l1["flatness_db"], "<", 12), fmt(l2["flatness_db"], 4),
         fmt(l3["flatness_db"], 4), fmt(eq.get("flatness_db"), 3)],
        ["Group delay added, ns", "0", fmt(l2["group_delay_ns"], 2), fmt(l3["group_delay_ns"], 2),
         "Not Measured (trigger latency unknown)"],
        ["Group delay ripple in the channel, ns", "0", fmt(l2["group_delay_ripple_ns"], 3), fmt(l3["group_delay_ripple_ns"], 3),
         fmt(eq.get("group_delay_ripple_ns"), 2)],
        ["HD2, dBc", bound(l1["hd2_dbc"], "<"), fmt(l2["hd2_dbc"], 1), fmt(l3["hd2_dbc"], 1), fmt(eq.get("hd2_dbc"), 1)],
        ["HD3, dBc", bound(l1["hd3_dbc"], "<"), fmt(l2["hd3_dbc"], 1), fmt(l3["hd3_dbc"], 1), fmt(eq.get("hd3_dbc"), 1)],
        ["THD (HD2-HD4 only), %", bound(l1["thd_pct"], "<", 6), fmt(l2["thd_pct"], 4), fmt(l3["thd_pct"], 4), fmt(eq.get("thd_pct"), 4)],
        ["SFDR, dB", bound(l1["sfdr_db"], ">"), fmt(l2["sfdr_db"], 1), fmt(l3["sfdr_db"], 1), fmt(eq.get("sfdr_db"), 1)],
        ["Two-tone IMD3, dBc", bound(l1["imd3_dbc"], "<"), fmt(l2["imd3_dbc"], 1), fmt(l3["imd3_dbc"], 1), fmt(eq.get("imd3_dbc"), 1)],
        ["SINAD at the IF (4p fit), dB", bound(l1["sinad_db"], ">"), fmt(l2["sinad_db"], 1), fmt(l3["sinad_db"], 1),
         fmt(eq.get("sinad_db"), 1)],
        ["SINAD at the IF (3p fit), dB", bound(l1["sinad_3p_db"], ">"), fmt(l2["sinad_3p_db"], 1), fmt(l3["sinad_3p_db"], 1),
         fmt(eq.get("sinad_3p_db"), 1)],
        ["SNR (harmonics removed), dB", bound(l1["snr_db"], ">"), fmt(l2["snr_db"], 1), fmt(l3["snr_db"], 1), fmt(eq.get("snr_db"), 1)],
        ["Noise, output off, mV rms", na, "0 (exact zero codes)", fmt(l3.get("noise_rms_mv"), 4), fmt(eq.get("noise_rms_mv"), 3)],
        ["Noise in the QAM channel, dBV", na, na, fmt(l3.get("noise_channel_dbv"), 1), fmt(eq.get("noise_channel_dbv"), 1)],
        ["Noise-limited MER in the channel, dB", na, fmt(l2.get("noise_limited_mer_db"), 1), fmt(l3.get("noise_limited_mer_db"), 1),
         fmt(metrics["L3"]["B"].get("floor_db"), 1)],
        ["Repeatability", "identical" if model["l1_identical"] else "DIFFERENT",
         "bit-exact" if model["l2_bit_exact"] else "NOT bit-exact",
         f"Vpp std {fmt(l3['repeat_vpp']['std'], 4)} mV, SINAD std {fmt(l3['repeat_sinad']['std'], 3)} dB",
         f"Vpp std {fmt(eq['repeat_vpp']['std'], 3)} mV, SINAD std {fmt(eq['repeat_sinad']['std'], 3)} dB" if eq else NOT_MEASURED],
        ["Best amplitude (max SINAD)", na, na, f"{fmt(l3['best_amplitude_dbfs'], 0)} dBFS",
         f"{fmt(eq.get('best_amplitude_vpp'), 2)} Vpp" if eq.get("best_amplitude_vpp") else NOT_MEASURED],
    ]
    tables.append({"section": "comparative", "title": "System characterization at the IF test tone",
                   "columns": ["Quantity", "L1 Ideal (C)", "L2 FPGA (C)", "L3 Full transmitter (C)",
                               "Measurement chain (B)"], "rows": rows})

    if measured:
        name_at_if = f"sine_{sine['frequency_hz'] / 1e6:g}MHz"
        screens = report.copy_screenshots(dataset, [f"{name_at_if}_waveform.png", f"{name_at_if}_fft.png",
                                                    "noise_waveform.png", "noise_fft.png"], folder)
        figures += screens
    else:
        screens = []
    figure_sections = {}
    for screen in screens:
        figure_sections[screen] = "A"

    # 11. Conclusions from the numbers of this run
    conclusions = [
        f"Model levels at the IF: L2 SINAD {fmt(l2['sinad_db'], 1)} dB (DDS phase truncation and 14-bit codes), "
        f"L3 SINAD {fmt(l3['sinad_db'], 1)} dB; the L3 error budget shows which PCB impairment sets it.",
        "L1 values are numerical and estimator floors, not impairments; they are given as bounds.",
    ]
    if measured:
        conclusions.append(
            f"Measurement chain at the IF: SINAD {fmt(eq['sinad_db'], 1)} dB with the 4-parameter fit against "
            f"{fmt(eq['sinad_3p_db'], 1)} dB with the 3-parameter fit: the 3-parameter frequency estimate is biased "
            "and its residual is mostly the frequency error, not the chain.")
        conclusions.append(
            f"Lab QAM MER ({fmt(metrics['L1']['B']['lab_mer_db'], 1)} / {fmt(metrics['L2']['B']['lab_mer_db'], 1)} / "
            f"{fmt(metrics['L3']['B']['lab_mer_db'], 1)} dB) is far below the chain SINAD and the output-off floor: "
            "the QAM replay and analysis path, not the sine performance of the chain, limits it (open problem, see M06).")

    return {
        "group": GROUP, "title": TITLE, "objective": OBJECTIVE, "requirements": REQUIREMENTS,
        "inputs": {"model test tone": f"{model['tone_hz'] / 1e6:.4f} MHz (coherent), peak {fmt(model['peak'], 3)} FS "
                                      f"(DAC_BACKOFF_DB = {params.DAC_BACKOFF_DB:g}), injected at the DAC input",
                   "model records": f"{2 * TONE_SAMPLES} samples at {params.SAMPLE_RATE / 1e6:g} MSa/s, second period analysed",
                   "two-tone": f"IF +- {TWO_TONE_OFFSET_HZ / 1e3:g} kHz, each tone at half the peak",
                   "QAM channel": f"{settings.RF_CHANNEL_BW_HZ / 1e6:g} MHz at {params.IF_FREQUENCY / 1e6:g} MHz",
                   "lab test sine": f"{sine['frequency_hz'] / 1e6:g} MHz, {sine['amplitude_vpp']} Vpp into the high-Z scope input",
                   "lab sweep": f"{[f / 1e6 for f in sine['sweep_hz']]} MHz", "lab repeats": sine["repeats"],
                   "noise capture": "output off, same scope view as the QAM captures"},
        "methodology": [
            "Diagnostic signals enter at the DAC input (FPGA output); PRBS, differential coder and mapper are not "
            "fed with sines (they are verified with the QAM signal in M03-M07). L1 ideal cosine; L2 the FPGA DDS "
            "cosine (32-bit phase, 12-bit LUT, 16-bit amplitude) with the FPGA output gain and rounding to 14-bit "
            "codes; L3 the L2 codes through the PCB chain model. RRC and mapper are bypassed by this path.",
            "Amplitude and phase by a least squares fit at the known tone frequency; group delay = -dphi/dw; "
            "phase is shown without its linear part (a constant delay is no distortion).",
            "SINAD from the residual of a 4-parameter sine fit (IEEE 1057; frequency fitted); the 3-parameter fit "
            "(FFT peak frequency) is given for comparison. SNR = SINAD with the HD2-HD4 bands taken out of the residual. "
            "Model SINAD in 0-25 MHz (DAC images are in M04 and M08), lab SINAD over the capture bandwidth.",
            "Harmonics, THD (HD2-HD4 only), SFDR and two-tone IMD3 from the same PSD estimator as the QAM measurements.",
            "Noise: L3 with zero codes; L2 as the error of its QAM output against L1; lab with the generator output off. "
            "Noise-limited MER = QAM channel power over the noise in the channel.",
            "Lab phase: the scope is started by the generator start (Digilent internal trigger), 3 captures per "
            "frequency; the phase spread shows whether the reference is stable. Only relative phase and group delay "
            "of generator + scope together; no absolute delay.",
            "L3 error budget: the PCB chain with every impairment off, then one switched on at a time; SINAD values "
            "are not added (the impairments are not shown to be independent).",
        ],
        "methods": {"A": NOT_AVAILABLE, "B": "done" if measured else NOT_MEASURED, "C": "done"},
        "method_notes": {"A": A_NOTE,
                         "B": None if measured else "Not Measured: no lab dataset in this run.",
                         "C": "Model levels L1, L2, L3 with the diagnostic tones; see the error budget below and the "
                              "comparison tables."},
        "tables": tables,
        "figures": figures,
        "figure_sections": figure_sections,
        "metrics": metrics,
        "limitations": [
            "L2 and L3 are models: they predict the FPGA and the full transmitter, they are not measured hardware.",
            "The L2 test tone needs an FPGA test mode (DDS straight to the DAC) that the HDL does not have yet.",
            "Generator and scope are measured together; their shares cannot be separated without a reference instrument.",
            "Lab absolute group delay is not measured (unknown trigger latency); only its variation over frequency.",
            "Lab frequency is measured against the scope time base of the same device.",
            "L2 SINAD changes from tone to tone: DDS phase truncation depends on the tuning word.",
        ],
        "conclusions": conclusions,
    }
