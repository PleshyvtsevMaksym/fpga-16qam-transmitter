"""Rebuild sym-lib-table and fp-lib-table of DAC_components.

Every component lives in <category>/<MPN>/ with <MPN>.kicad_sym, *.kicad_mod,
*.step (part notes are in 06_Notes/DAC_components/<MPN>.md). Each component folder becomes its own KiCad library named
after the folder, so the symbol is <MPN>:<MPN> and the footprint <MPN>:<MPN>.

Run from anywhere:  py DAC_components/update_tables.py (paths are relative to the project folders 01_FPGA_Interface / 02_DAC_Board)
Then restart KiCad (or reopen the project) to see new parts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATEGORIES = ["Passives", "Discretes", "Power", "ICs", "Connectors", "Modules", "Mechanical"]
BASE = "${KIPRJMOD}/../DAC_components"


def collect():
    """Return (category, name, has_symbol, has_footprint) for every component folder."""
    parts = []
    for category in CATEGORIES:
        folder = ROOT / category
        if not folder.is_dir():
            continue
        for part in sorted(p for p in folder.iterdir() if p.is_dir()):
            has_sym = (part / f"{part.name}.kicad_sym").is_file()
            has_fp = any(part.glob("*.kicad_mod"))
            parts.append((category, part.name, has_sym, has_fp))
    return parts


def write_table(kind, rows):
    """Write one KiCad library table (kind = 'sym' or 'fp')."""
    lines = [f"({kind}_lib_table", "\t(version 7)"]
    for category, name, uri in rows:
        lines.append(f'\t(lib (name "{name}") (type "KiCad") (uri "{uri}") (options "") (descr "{category}"))')
    lines.append(")")
    (ROOT / f"{kind}-lib-table").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parts = collect()
    write_table("sym", [(c, n, f"{BASE}/{c}/{n}/{n}.kicad_sym") for c, n, s, _ in parts if s])
    write_table("fp", [(c, n, f"{BASE}/{c}/{n}") for c, n, _, f in parts if f])
    for c, n, s, f in parts:
        missing = [x for x, ok in (("symbol", s), ("footprint", f)) if not ok]
        print(f"{c}/{n}" + (f"  (missing: {', '.join(missing)})" if missing else ""))
    print(f"{len(parts)} components -> sym-lib-table, fp-lib-table")


if __name__ == "__main__":
    main()
