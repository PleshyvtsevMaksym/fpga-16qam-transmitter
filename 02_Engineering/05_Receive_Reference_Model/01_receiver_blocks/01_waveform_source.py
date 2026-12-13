"""R1 Waveform input: recorded real IF waveform and its sampling frequency -> GNU Radio stream."""

import numpy as np
from gnuradio import blocks


# Read a waveform file of the project: .npz with "voltage" and "sample_rate" (lab/software/acquisition.py)
# Source: format of save_capture() in 04_Measurement_Setup/lab/software/acquisition.py
def load_waveform(path) -> tuple[np.ndarray, float]:
    with np.load(path) as data:
        if "voltage" not in data or "sample_rate" not in data:
            raise ValueError("Waveform file must contain 'voltage' and 'sample_rate'.")
        waveform = np.asarray(data["voltage"], dtype=float).ravel()
        sample_rate = float(data["sample_rate"])
    return waveform, sample_rate


# Real IF samples -> Vector Source block (float stream, played once)
# Source: [GR] gnuradio.blocks.vector_source_f
def waveform_source(waveform: np.ndarray):
    # 1. Input validation
    waveform = np.asarray(waveform)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("Waveform must be a non-empty 1-D array.")
    if np.iscomplexobj(waveform):
        raise ValueError("Waveform must be real-valued (IF signal).")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Waveform contains NaN or Inf.")

    # 2. Stream block
    return blocks.vector_source_f(waveform.astype(np.float32).tolist(), False)
