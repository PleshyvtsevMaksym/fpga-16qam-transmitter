"""Measurement Setup: run the measurement groups M01-M08 (py run.py sim | acquire | offline | full [--only M04 M06])."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lab"))
sys.path.insert(0, str(HERE))
import software                                   # adds the transmit and receive models to the path
import acquisition
import report
import verification

GROUPS = [
    "m01_system_characterization",
    "m02_pulse_shaping",
    "m03_time_domain",
    "m04_spectrum",
    "m05_timing_eye",
    "m06_constellation_quality",
    "m07_data_recovery",
    "m08_reconstruction_filter",
]


# Run the chosen groups on one dataset (None = simulation only) and write their reports
def run_groups(dataset, only: list) -> None:
    for name in GROUPS:
        if only and name[:3].upper() not in only:
            continue
        module = import_module(f"measurements.{name}")
        print(f"{module.GROUP} {module.TITLE} ...")
        result = module.run(dataset)
        folder = report.group_folder(module.GROUP, module.TITLE, clear=False)
        report.write_group(result, folder, verification.evaluate(result))
    print("Summary:", verification.write_summary())


def main():
    # 1. Mode and options
    parser = argparse.ArgumentParser(description="Measurement Setup of the 16-QAM transmitter")
    parser.add_argument("mode", choices=["sim", "acquire", "offline", "full"],
                        help="sim = Method C only; acquire = instruments -> data/; "
                             "offline = A + B + C from a saved dataset; full = acquire + offline")
    parser.add_argument("--only", nargs="*", default=[], help="groups to run, e.g. M04 M06")
    parser.add_argument("--dataset", help="dataset folder for offline (default: newest in data/)")
    args = parser.parse_args()

    # 2. Hardware acquisition: QAM levels and the M01 test signals into one new dataset
    folder = None
    if args.mode in ("acquire", "full"):
        folder = acquisition.new_dataset()
        acquisition.acquire_qam(folder)
        acquisition.acquire_sine(folder)
        print("Dataset:", folder)
        if args.mode == "acquire":
            return

    # 3. Dataset for Method A and B (none in sim mode: they are reported as Not Measured)
    dataset = None
    if args.mode == "offline":
        folder = Path(args.dataset) if args.dataset else acquisition.latest_dataset()
    if args.mode in ("offline", "full"):
        dataset = acquisition.load_dataset(folder)
        if dataset is None:
            print("No dataset found: Method A and B are reported as Not Measured.")

    run_groups(dataset, args.only)


if __name__ == "__main__":
    main()
