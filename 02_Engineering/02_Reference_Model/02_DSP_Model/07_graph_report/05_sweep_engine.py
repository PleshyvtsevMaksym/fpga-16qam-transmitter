"""
Report 05 sweep engine: controlled parameter changes, shared metric extraction and caching.

Every sweep changes only the named parameters and keeps the rest at the params.py
baseline. Upstream pipelines (01 ideal, 02 FPGA) are rebuilt when their constants
change; the hardware chain uses main.run_hardware(fpga, **overrides). Results are
cached as small metric dicts (never full signals), invalid points are recorded.
"""

import contextlib
from importlib import import_module

import numpy as np

import main
import params

_pipeline = import_module("06_pipeline")
_ideal = import_module("01_ideal_reference")
_inst = import_module("05_measurement_instruments")

PIPE_01 = import_module("06_pipeline.01_ideal_reference_pipeline")
PIPE_02 = import_module("06_pipeline.02_bit_true_fpga_pipeline")

# Analog-chain settings: a change here does not need a new DAC run
ANALOG_KEYS = set(main.hardware_settings({"if_samples": None})) - set(main.DAC_SETTINGS)

# All DAC impairments off: the DAC is an ideal ZOH (used for isolated studies)
DAC_IDEAL = dict(
    dac_bits=None, dac_hd2_dbc=None, dac_hd3_dbc=None, dac_offset_error_pct_fsr=None,
    dac_gain_error_pct_fsr=None, clock_jitter_rms=None, dac_jitter_rms=None,
    clock_phase_noise_offsets_hz=None, clock_phase_noise_dbc_hz=None,
    dac_glitch_impulse_vs=None, dac_settling_time_s=None, dac_nsd_dbfs_hz=None, dac_supply=None,
)

# Analog impairments off: no filter, no amplifier noise
ANALOG_IDEAL = dict(filter_type=None, filter_lc=None, transformer_turns_ratio=None, opamp_voltage_noise_v_rthz=None,
                    opamp_current_noise_a_rthz=None)


def _freeze(value):
    """Hashable form of a parameter value (lists -> tuples, dicts -> sorted tuples)."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


@contextlib.contextmanager
def patched_constants(**constants):
    """
    Temporarily replace module constants of params and the 01/02 pipelines.

    Parameters
    ----------
    **constants
        Upper-case params names, e.g. RRC_ROLLOFF=0.5, SAMPLE_RATE=200e6.

    Yields
    ------
    None
        Inside the block the pipelines and main.run_hardware see the new values.
    """

    saved = []
    try:
        for name, value in constants.items():
            if not hasattr(params, name):
                raise KeyError(f"Unknown params constant: {name}")
            for module in (params, PIPE_01, PIPE_02):
                if hasattr(module, name):
                    saved.append((module, name, getattr(module, name)))
                    setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)


def rate_constants(sample_rate=None, symbol_rate=None, if_frequency=None):
    """Consistent SAMPLE_RATE / SYMBOL_RATE / SAMPLES_PER_SYMBOL (+ IF) constants."""

    fs = params.SAMPLE_RATE if sample_rate is None else sample_rate
    rs = params.SYMBOL_RATE if symbol_rate is None else symbol_rate
    sps = fs / rs
    if abs(sps - round(sps)) > 1e-9:
        raise ValueError(f"Fs / Rs = {sps:g} is not an integer (architecture needs integer sps).")
    out = {"SAMPLE_RATE": fs, "SYMBOL_RATE": rs, "SAMPLES_PER_SYMBOL": int(round(sps))}
    if if_frequency is not None:
        out["IF_FREQUENCY"] = if_frequency
    return out


def measure_signal(samples, sampling_rate, full_scale, reference_symbols, *,
                   symbol_rate=None, if_frequency=None, rolloff=None, span=None,
                   channel_bandwidth=None, channel_spacing=None, dac_rate=None,
                   load_impedance=None, rbw=None, keep_psd=False, keep_symbols=False):
    """
    Shared measurement definition of every sweep point (analyzer + VSA + RF metrics).

    Parameters
    ----------
    samples : np.ndarray
        Real IF signal at sampling_rate.
    sampling_rate : float
        Sample rate of samples, Hz.
    full_scale : float
        Peak of a 0 dBFS sine at this reference plane (signal units).
    reference_symbols : np.ndarray
        Known transmitted symbols (Es = 1).
    symbol_rate, if_frequency, rolloff, span : float or None
        VSA settings; None = params baseline (rolloff/span = VSA_RRC_*).
    channel_bandwidth, channel_spacing : float or None
        ACLR definition, Hz; None = params RF_CHANNEL_BW_HZ / RF_CHANNEL_SPACING_HZ.
    dac_rate : float or None
        DAC clock for image positions k*Fs +- fc; None = params SAMPLE_RATE.
    load_impedance : float or None
        Ohm, for dBm; None = no dBm.
    rbw : float or None
        Analyzer RBW, Hz; None = params SPECTRUM_RBW_HZ.
    keep_psd, keep_symbols : bool
        Also return the PSD / the received symbols.

    Returns
    -------
    dict
        evm (%), mer_db, sync, channel_dbfs, power_dbm, aclr_lower, aclr_upper, aclr (worst),
        hd2, hd3 (dBc), spur_dbc, spur_hz, image_dbc (first image Fs - fc, dBc),
        image2_dbc (Fs + fc), floor_dbfs_hz, vrms, vpeak, dc.
    """

    rs = params.SYMBOL_RATE if symbol_rate is None else symbol_rate
    fc = params.IF_FREQUENCY if if_frequency is None else if_frequency
    alpha = params.VSA_RRC_ROLLOFF if rolloff is None else rolloff
    span = params.VSA_RRC_SPAN if span is None else span
    bw = params.RF_CHANNEL_BW_HZ if channel_bandwidth is None else channel_bandwidth
    spacing = params.RF_CHANNEL_SPACING_HZ if channel_spacing is None else channel_spacing
    fs_dac = params.SAMPLE_RATE if dac_rate is None else dac_rate
    rbw = params.SPECTRUM_RBW_HZ if rbw is None else rbw

    # 1. Spectrum analyzer
    f, psd = _inst.compute_psd(samples, sampling_rate, rbw, full_scale)

    # 2. VSA (matched RRC at the input rate)
    sps = int(round(sampling_rate / rs))
    if not np.isclose(sps * rs, sampling_rate):
        raise ValueError("Sampling rate must be an integer multiple of the symbol rate.")
    rrc = _ideal.design_rrc(alpha, span, sps)
    symbols, sync = _inst.demodulate_if(samples, rrc, sampling_rate, fc, sps, reference_symbols)
    evm = _inst.compute_evm(symbols, reference_symbols)

    # 3. RF metrics from the same PSD
    try:
        aclr = _inst.compute_aclr(f, psd, fc, bw, spacing)
    except ValueError:              # adjacent channel outside 0 ... fs/2: ACLR undefined
        aclr = {"channel_power": _inst.band_power_db(f, psd, fc - bw / 2, fc + bw / 2),
                "aclr_lower": None, "aclr_upper": None}
    channel = aclr["channel_power"]
    harmonics = {}
    for k in (2, 3):
        harmonics[k] = (_inst.compute_harmonics(f, psd, fc, bw, [k])[k]
                        if (k * fc + k * bw / 2) < sampling_rate / 2 else None)
    spur = _inst.compute_spurious(f, psd, fc, bw, params.RF_SPURIOUS_START_HZ)

    def image(center):
        if center + bw / 2 >= sampling_rate / 2 or center - bw / 2 <= 0:
            return None
        return float(_inst.band_power_db(f, psd, center - bw / 2, center + bw / 2) - channel)

    floor_band = (f > fc + 4 * bw) & (f < min(sampling_rate / 2, fs_dac / 2) * 0.95)
    for k in (2, 3):
        floor_band &= np.abs(f - k * fc) > 2 * bw
    ac = samples - np.mean(samples)
    out = {
        "evm": float(evm),
        "mer_db": float(-20 * np.log10(evm / 100)),
        "sync": sync,
        "channel_dbfs": float(channel),
        "power_dbm": (None if load_impedance is None else
                      float(_inst.dbfs_to_dbm(channel, full_scale, load_impedance))),
        "aclr_lower": aclr["aclr_lower"] and float(aclr["aclr_lower"]),
        "aclr_upper": aclr["aclr_upper"] and float(aclr["aclr_upper"]),
        "aclr": (None if aclr["aclr_lower"] is None else
                 float(min(aclr["aclr_lower"], aclr["aclr_upper"]))),
        "hd2": harmonics[2],
        "hd3": harmonics[3],
        "spur_dbc": float(spur["worst_dbc"]),
        "spur_hz": float(spur["frequency"]),
        "image_dbc": image(fs_dac - fc),
        "image2_dbc": image(fs_dac + fc),
        "floor_dbfs_hz": float(np.median(psd[floor_band])) if np.any(floor_band) else None,
        "vrms": float(np.sqrt(np.mean(ac ** 2))),
        "vpeak": float(np.max(np.abs(samples))),
        "dc": float(np.mean(samples)),
    }
    if keep_psd:
        out["f"], out["psd"] = f, psd
    if keep_symbols:
        out["symbols"] = symbols
    return out


def snr_db(reference, signal):
    """SNR of signal against a reference of equal length, dB (error = signal - reference)."""
    return float(10 * np.log10(np.mean(reference ** 2) / np.mean((signal - reference) ** 2)))


class SweepEngine:
    """
    Run controlled variations of the baseline transmitter and cache their metrics.

    Sources: "ideal" (01 floating point), "fpga" (02 bit-true), both rebuilt with
    params constants when `constants` is given. Reference planes ("at"):
    quantized, static, clocked (Fs); dac, electrical (DAC pins), filtered, source,
    load_clean, load (Fs_a).
    """

    def __init__(self, ideal, fpga):
        self._sources = {("ideal", ()): ideal, ("fpga", ()): fpga}
        self._metrics = {}
        self._dac_cache = (None, None)
        self.invalid = []           # (description, reason)
        self.runs = 0

    # ------------------------------------------------------------ upstream
    def source(self, name="fpga", constants=None):
        """01 or 02 result dict, rebuilt with patched constants (cached, at most a few)."""

        key = (name, _freeze(constants or {}))
        if key not in self._sources:
            if len(self._sources) > 12:      # keep memory bounded
                for old in [k for k in self._sources if k[1]][:6]:
                    del self._sources[old]
            with patched_constants(**(constants or {})):
                run = (_pipeline.run_ideal_reference_pipeline if name == "ideal"
                       else _pipeline.run_bit_true_fpga_pipeline)
                self._sources[key] = run()
        return self._sources[key]

    # ------------------------------------------------------------ hardware
    def hardware(self, source="fpga", constants=None, **overrides):
        """(dac, analog) of main.run_hardware; the DAC part is reused when only analog keys change."""

        src = source if isinstance(source, dict) else self.source(source, constants)
        dac_over = {k: v for k, v in overrides.items() if k not in ANALOG_KEYS}
        an_over = {k: v for k, v in overrides.items() if k in ANALOG_KEYS}
        key = (id(src), _freeze(constants or {}), _freeze(dac_over))
        with patched_constants(**(constants or {})):
            if self._dac_cache[0] == key:
                dac = self._dac_cache[1]
            else:
                dac, _ = main.run_hardware(src, **dac_over, filter_type=None, filter_lc=None)
                self._dac_cache = (key, dac)
            settings = main.hardware_settings(src)
            settings.update(an_over)
            analog_settings = {k: settings[k] for k in ANALOG_KEYS}
            analog = _pipeline.run_analog_output_pipeline(
                dac["electrical"], dac["analog_sampling_rate"], **analog_settings)
        self.runs += 1
        return dac, analog

    # ------------------------------------------------------------ metrics
    def plane(self, dac, analog, at, src):
        """(samples, sampling rate, full scale, load impedance) at a reference plane."""

        fs_a = dac["analog_sampling_rate"]
        fs = fs_a / int(round(fs_a / params.SAMPLE_RATE))
        if at in ("quantized", "static", "clocked"):
            return dac[at], fs, dac["full_scale"], None
        if at == "fpga":
            return src["if_samples"], fs, dac["full_scale"], None
        if at == "dac":
            return dac["output"], fs_a, dac["full_scale"], None
        if at == "electrical":
            e = dac["electrical"]
            return e["signal"], fs_a, e["full_scale"], None
        if at == "filtered":
            return analog["filtered"], fs_a, dac["electrical"]["full_scale"], None
        if at == "amplifier":           # AMPLIFIER_OUTPUT: source before Zout, 0 dBFS = |G| * FS at the pins
            return analog["amplifier"], fs_a, analog["amplifier_full_scale"], None
        if at == "cable_input":         # CABLE_INPUT: after the back-termination, same full scale as the load
            return analog["cable_input"], fs_a, analog["full_scale"], analog["load_impedance"]
        if at in ("load", "load_clean"):
            key = "output" if at == "load" else "load_clean"
            return analog[key], fs_a, analog["full_scale"], analog["load_impedance"]
        raise KeyError(f"Unknown reference plane: {at}")

    def point(self, source="fpga", constants=None, at="load", measure=None, **overrides):
        """
        Metrics of one configuration (cached).

        Parameters
        ----------
        source : str
            "ideal" or "fpga".
        constants : dict or None
            params constants for the rebuilt upstream chain (e.g. {"RRC_SPAN": 12}).
        at : str
            Reference plane (see class doc).
        measure : dict or None
            Extra measure_signal keyword arguments (VSA / channel definition).
        **overrides
            main.run_hardware settings.

        Returns
        -------
        dict or None
            measure_signal result, None for an invalid configuration (recorded).
        """

        key = (source, _freeze(constants or {}), at, _freeze(measure or {}), _freeze(overrides))
        if key in self._metrics:
            return self._metrics[key]
        try:
            src = self.source(source, constants)
            c = constants or {}
            settings = dict(
                symbol_rate=c.get("SYMBOL_RATE"), if_frequency=c.get("IF_FREQUENCY"),
                rolloff=c.get("RRC_ROLLOFF"), span=c.get("RRC_SPAN"),
                dac_rate=c.get("SAMPLE_RATE"))
            settings.update(measure or {})
            if at == "fpga":
                fs = c.get("SAMPLE_RATE", params.SAMPLE_RATE)
                full_scale = src.get("full_scale") or np.max(np.abs(src["if_samples"]))
                x, rate, ref_fs, load = src["if_samples"], fs, full_scale, None
            else:
                dac, analog = self.hardware(source, constants, **overrides)
                x, rate, ref_fs, load = self.plane(dac, analog, at, src)
            result = measure_signal(x, rate, ref_fs, src["normalized_symbols"],
                                    load_impedance=load, **settings)
        except (ValueError, KeyError, ZeroDivisionError) as error:
            self.invalid.append((f"{source} {constants or ''} {at} {overrides}", str(error)))
            result = None
        self._metrics[key] = result
        return result


def sweep(values, function):
    """
    One-dimensional sweep.

    Parameters
    ----------
    values : sequence
        Parameter values.
    function : callable
        value -> metric dict or None (invalid).

    Returns
    -------
    list
        One result (dict or None) per value.
    """
    return [function(v) for v in values]


def sweep_2d(x_values, y_values, function):
    """Two-dimensional sweep: result[i][j] = function(x_values[j], y_values[i]) (rows = y)."""
    return [[function(x, y) for x in x_values] for y in y_values]


def series(results, key):
    """Metric `key` of every result as a float array (NaN where invalid or missing)."""

    def get(result):
        if result is None:
            return np.nan
        value = key(result) if callable(key) else result.get(key)
        return np.nan if value is None else float(value)

    if results and isinstance(results[0], list):
        return np.array([[get(r) for r in row] for row in results])
    return np.array([get(r) for r in results])


# ------------------------------------------------------------------ single-tone (CW) mode

def tone_source(frequency, level_dbfs=0.0, length=1 << 18, sample_rate=None, dac_bits=None):
    """
    Coherent CW test tone in the FPGA output format (DAC codes * LSB), for the DAC chain.

    The tone has an odd whole number of cycles in the record (no FFT leakage):
        x[n] = round(A * sin(2 pi k n / N) * (2^(B-1) - 1)) * LSB,   A = 10^(level/20)

    Returns
    -------
    dict
        "if_samples", "full_scale" (same keys main.run_hardware reads), "frequency" (Hz),
        "cycles" (k), "length" (N).
    """

    fs = params.SAMPLE_RATE if sample_rate is None else sample_rate
    bits = params.DAC_BITS if dac_bits is None else dac_bits
    cycles = int(round(frequency * length / fs))
    cycles += 1 - cycles % 2                     # odd -> coprime with N = 2^k
    lsb = 1.0 / 2 ** (bits - 1)
    n = np.arange(length)
    codes = np.round(10 ** (level_dbfs / 20) * np.sin(2 * np.pi * cycles * n / length) * (2 ** (bits - 1) - 1))
    return {"if_samples": codes * lsb, "full_scale": 1.0, "frequency": cycles * fs / length,
            "cycles": cycles, "length": length}


def tone_metrics(samples, sampling_rate, frequency, band_high, fold_rate=None, harmonics=5,
                 start_hz=None, guard_bins=6):
    """
    Single-tone dynamic metrics like a converter data sheet (Blackman-Harris FFT).

    Signal = bins around the tone; harmonics k*f0 (folded about fold_rate, the DAC clock,
    when given); noise = everything else between start_hz and band_high without DC.
        SNR = Ps/Pn,  SINAD = Ps/(Pn + Ph),  THD = Ph/Ps,  ENOB = (SINAD - 1.76)/6.02
        SFDR = tone bin over the largest other bin (spur) in the band

    Returns
    -------
    dict
        snr, sinad, thd, sfdr (dB), enob (bits), spur_hz, hd (list of dBc, k = 2...),
        floor_dbc_hz (noise density relative to the tone, dBc/Hz), f (Hz), p_dbc (spectrum, dBc).
    """

    from scipy.signal.windows import blackmanharris

    x = np.asarray(samples, dtype=float)
    x = x - np.mean(x)
    n = x.size
    w = blackmanharris(n)
    spec = np.abs(np.fft.rfft(x * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / sampling_rate)
    df = f[1]
    start = 1e5 if start_hz is None else start_hz
    band = (f >= start) & (f <= band_high)
    used = np.zeros_like(band)

    def bins_at(fr):
        k = int(round(fr / df))
        lo, hi = max(k - guard_bins, 0), min(k + guard_bins + 1, f.size)
        sel = np.zeros_like(band)
        sel[lo:hi] = True
        return sel

    sig = bins_at(frequency)
    p_sig = spec[sig].sum()
    used |= sig
    hd, p_h = [], 0.0
    for k in range(2, harmonics + 1):
        fk = k * frequency
        if fold_rate:
            fk = abs(((fk + fold_rate / 2) % fold_rate) - fold_rate / 2)
        if not (start <= fk <= band_high):
            hd.append(None)
            continue
        sel = bins_at(fk) & ~used
        p = spec[sel].sum()
        hd.append(float(10 * np.log10(p / p_sig + 1e-30)))
        p_h += p
        used |= sel
    noise = band & ~used
    p_n = spec[noise].mean() * band.sum() if np.any(noise) else 1e-300
    others = band & ~sig
    peak_other = spec[others].max()
    enbw = n * np.sum(w ** 2) / np.sum(w) ** 2
    sinad = 10 * np.log10(p_sig / (p_n + p_h))
    return {
        "snr": float(10 * np.log10(p_sig / p_n)),
        "sinad": float(sinad),
        "thd": float(10 * np.log10(p_h / p_sig + 1e-30)),
        "sfdr": float(10 * np.log10(spec[sig].max() / peak_other)),
        "enob": float((sinad - 1.76) / 6.02),
        "spur_hz": float(f[others][np.argmax(spec[others])]),
        "hd": hd,
        "floor_dbc_hz": (float(10 * np.log10(np.median(spec[noise]) / p_sig / (enbw * df)))
                         if np.any(noise) else None),
        "f": f,
        "p_dbc": 10 * np.log10(spec / spec[sig].max() + 1e-30),
    }
