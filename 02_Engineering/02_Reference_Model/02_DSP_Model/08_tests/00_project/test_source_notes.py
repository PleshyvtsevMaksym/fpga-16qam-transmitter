"""Project rule: every model function has a '# Source:' line right above its def (standard / requirement / datasheet)."""

import re
import unittest
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2]
FOLDERS = ("01_ideal_reference", "02_bit_true_fpga", "03_physical_dac", "04_analog_output",
           "05_measurement_instruments", "06_pipeline")
KINDS = ("STD", "DS", "SCH", "DERIVED", "DESIGN", "LAB", "SIM", "ASSUMPTION")


class TestSourceNotes(unittest.TestCase):

    def test_every_model_function_has_a_source_note(self):
        missing = []
        files = [p for f in FOLDERS for p in (MODEL_DIR / f).glob("*.py")] + [MODEL_DIR / "validation.py"]
        for path in files:
            lines = path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if re.match(r"def \w+\(", line):
                    above = lines[i - 1] if i else ""
                    if not (above.startswith("# Source: [") and above[11:].split("]")[0] in KINDS):
                        missing.append(f"{path.relative_to(MODEL_DIR)}:{i + 1}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
