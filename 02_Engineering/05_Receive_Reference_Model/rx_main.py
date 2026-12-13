"""Run the GNU Radio receive reference model on a recorded waveform file.

Usage (radioconda Python, see environment.yml):
    & "$env:USERPROFILE\\radioconda\\python.exe" rx_main.py <waveform.npz> [output.npz]
The input .npz needs "voltage" (real IF samples) and "sample_rate" (Sa/s).
The output .npz holds every receiver output; metrics are calculated in 04_Measurement_Setup."""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
run_receiver_pipeline = import_module("02_pipeline").run_receiver_pipeline
load_waveform = import_module("01_receiver_blocks").load_waveform


# Load the waveform, run the receiver, save all outputs next to the input (or to the given path)
def main(arguments: list[str]) -> None:
    if len(arguments) not in (1, 2):
        raise SystemExit("Usage: rx_main.py <waveform.npz> [output.npz]")
    input_path = Path(arguments[0])
    if len(arguments) == 2:
        output_path = Path(arguments[1])
    else:
        output_path = input_path.with_name(input_path.stem + "_rx.npz")

    waveform, sample_rate = load_waveform(input_path)
    result = run_receiver_pipeline(waveform, sample_rate)
    np.savez(output_path, **result)

    print(f"Symbols: {len(result['symbols'])}, bits: {len(result['bits'])}")
    print(f"Frame lock: {result['locked']} at bit {result['lock_bit']}, packets: {len(result['packets'])}, "
          f"sync bytes wrong after lock: {int(np.count_nonzero(~result['packet_sync_ok']))}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
