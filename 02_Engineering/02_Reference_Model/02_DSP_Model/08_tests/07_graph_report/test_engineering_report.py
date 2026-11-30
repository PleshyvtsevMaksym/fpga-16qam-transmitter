"""Engineering report v0.6: modes and page plans, limit extraction, statistics, resources, exports."""

import csv
import json
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

import main
import params

cfg = import_module("07_graph_report.report_config")
page_module = import_module("07_graph_report.02_report_page")
C = import_module("07_graph_report.20_eng_core")
X = import_module("07_graph_report.23_eng_export")
build = import_module("07_graph_report.24_eng_build")
s11 = import_module("07_graph_report.11_section_02_fpga")


class TestDefaults(unittest.TestCase):

    def test_default_mode_and_version(self):
        self.assertEqual(cfg.REPORT_MODE, "ENGINEERING")
        self.assertEqual(cfg.REPORT_VERSION, "v0.6")
        self.assertTrue(main.GENERATE_REPORT)

    def test_flags_exist(self):
        for name in ("INCLUDE_DEBUG_PLOTS", "INCLUDE_INACTIVE_BLOCKS", "INCLUDE_PARAMETER_SWEEPS",
                     "INCLUDE_TOLERANCE_ANALYSIS", "INCLUDE_REVISION_COMPARISON", "EXPORT_NUMERICAL_RESULTS"):
            self.assertIsInstance(getattr(cfg, name), bool, name)

    def test_main_calls_the_report_builder(self):
        with mock.patch.object(build, "build_engineering_report", side_effect=RuntimeError("stop")) as b:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                main.main()
            b.assert_called_once_with()


class TestPlans(unittest.TestCase):

    def _numbers(self, mode):
        return [e[0] for e in build.plan(mode)]

    def test_engineering_size_and_numbering(self):
        entries = build.plan("ENGINEERING")
        self.assertTrue(30 <= len(entries) + 1 <= 37, len(entries))
        numbers = [e[0] for e in entries]
        self.assertEqual(len(numbers), len(set(numbers)))
        for sec in build.SECTIONS:
            nums = [int(n.split("-")[1]) for n in numbers if n.startswith(sec + "-")]
            self.assertEqual(nums, list(range(1, len(nums) + 1)), sec)
        self.assertEqual({n.split("-")[0] for n in numbers}, set(build.SECTIONS))

    def test_summary_is_short(self):
        self.assertTrue(3 <= len(build.plan("SUMMARY")) <= 5)

    def test_lab_validation_has_lab_page(self):
        self.assertIn("lab", [e[5] for e in build.plan("LAB_VALIDATION")])

    def test_full_adds_appendix(self):
        full = build.plan("FULL")
        self.assertGreater(len(full), len(build.plan("ENGINEERING")))
        self.assertTrue(any(e[0].startswith("A") for e in full))

    def test_inactive_legacy_pages_skipped(self):
        titles = [e[3] for e in build.plan("FULL")]
        if not params.OUTPUT_BUFFER_ENABLED and not cfg.INCLUDE_INACTIVE_BLOCKS:
            self.assertNotIn("Clipping waveform and spectrum", titles)
            self.assertTrue(build.skipped_legacy())

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            build.plan("NOPE")

    def test_index_matches_plan(self):
        entries = build.plan("ENGINEERING")
        text = "\n".join(build.index_columns(entries))
        for number, _, _, title, *_ in entries:
            self.assertIn(f"{number}  {title}"[:40], text)

    def test_run_folders_count_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = build.next_run_dir(tmp)
            b = build.next_run_dir(tmp)
            self.assertTrue(a.name.startswith("run001_"))
            self.assertTrue(b.name.startswith("run002_"))


class TestLimitExtraction(unittest.TestCase):

    def test_passing_intervals(self):
        self.assertEqual(C.passing_intervals([1, 2, 3, 4, 5], [False, True, True, False, True]), [(2, 3), (5, 5)])
        self.assertEqual(C.passing_intervals([1, 2], [False, False]), [])

    def test_range_text_limit_not_reached(self):
        t = C.range_text([8, 10, 12], [True, True, True], unit="bit")
        self.assertIn("LIMIT NOT REACHED WITHIN TESTED RANGE", t)
        self.assertIn("8 ... 12 bit", t)

    def test_range_text_non_monotonic(self):
        t = C.range_text([1, 2, 3, 4], [True, False, True, False])
        self.assertIn("NON-MONOTONIC", t)
        self.assertIn("1 and 3", t)

    def test_range_text_none(self):
        self.assertIn("NONE", C.range_text([1, 2], [False, False]))

    def test_crossing_estimates(self):
        self.assertEqual(C.crossing_estimates([0, 10], [40, 20], 30), [5.0])
        self.assertAlmostEqual(C.crossing_estimates([1, 100], [40, 20], 30, logx=True)[0], 10.0)
        self.assertEqual(C.crossing_estimates([0, 1], [40, 35], 30), [])

    def test_checks_and_robust(self):
        m = {"mer_db": 50.0, "aclr": 60.0, "spur_dbc": -70.0, "hd2": None, "hd3": None, "image_dbc": None,
             "image2_dbc": None}
        ch = C.checks_of(m)
        self.assertTrue(C.passes(ch))
        self.assertTrue(C.robust(m, ch))
        bad = dict(m, mer_db=20.0)
        self.assertFalse(C.passes(C.checks_of(bad)))
        self.assertEqual(C.checks_of(None), {})

    def test_study_limits_on_synthetic_points(self):
        st = C.Study("t", "Test", "DAC_BITS", "bit", [8, 10, 12, 14], 14, None, "dac", "min_cost")
        for x, mer in zip(st.values, [25.0, 35.0, 45.0, 55.0]):
            m = {"mer_db": mer, "aclr": 60.0, "spur_dbc": -70.0}
            ch = C.checks_of(m)
            st.results.append({"x": float(x), "m": m, "checks": ch, "ok": C.passes(ch),
                               "target": C.passes(ch, "target"), "robust": C.robust(m, ch)})
        row = C.study_limits(st, {"DAC_BITS": "DS"})
        self.assertIn("10 ... 14", row["acceptable"])
        self.assertIn("upper LIMIT NOT REACHED", row["acceptable"])
        self.assertEqual(row["recommended"], ">= 12 bit")
        self.assertIn("SYS-012 MER", row["limiting"])
        self.assertEqual(row["status"], "SELECTED")
        self.assertIn("(interp.)", row["mer_crossing"])

    def test_invalid_points_counted(self):
        st = C.Study("t", "Test", "", "", [1, 2], 1, None, "dac", "max_impairment")
        m = {"mer_db": 50.0, "aclr": 60.0, "spur_dbc": -70.0}
        st.results = [{"x": 1.0, "m": m, "checks": C.checks_of(m), "ok": True, "target": True, "robust": True},
                      {"x": 2.0, "m": None, "checks": {}, "ok": False, "target": False, "robust": False}]
        self.assertEqual(C.study_limits(st, {})["invalid"], 1)


class TestStatistics(unittest.TestCase):

    def test_wilson(self):
        lo, hi = C.wilson(50, 100)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, places=2)
        lo, hi = C.wilson(10, 10)
        self.assertLess(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)

    def test_stats(self):
        s = C.stats([1, 2, 3, None, np.nan])
        self.assertEqual(s["min"], 1)
        self.assertEqual(s["max"], 3)
        self.assertTrue(np.isnan(C.stats([])["mean"]))

    def test_mc_sample_inside_tolerances(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            over, drawn = C.mc_sample(rng)
            self.assertTrue(32 * 1.14 / params.DAC_RSET_OHM / 1.001 <= over["dac_full_scale_current_a"]
                            <= 32 * 1.26 / params.DAC_RSET_OHM / 0.999)
            self.assertAlmostEqual(drawn["pin_v"], drawn["i_fs_ma"] / 1e3 * drawn["r_iv"])


class TestResources(unittest.TestCase):

    def test_one_counting_rule(self):
        rows = {r["name"]: r for r in C.resource_architectures()}
        shared = rows["Polyphase, time-shared"]["dsp"]
        self.assertEqual(shared, s11.dsp_estimate(params.SAMPLE_RATE, params.FPGA_CLOCK_HZ))
        par = rows["Polyphase, fully parallel"]["dsp"]
        self.assertEqual(par, 2 * (params.RRC_SPAN + 1) + 3)
        self.assertLess(rows["Polyphase, multiplier-less"]["dsp"], shared)

    def test_max_rate_levels(self):
        levels = [r[2] for r in C.max_rate_table()]
        self.assertIn("NOT MEASURED", levels)
        self.assertIn("DATASHEET", levels)


class TestLabels(unittest.TestCase):

    def test_values_box_is_simulation_results(self):
        fig, _ = page_module.new_page("05-01", "M", "T", "s", {"a": "1"}, {"EVM": "1 %"}, "c", (1, 1))
        texts = [t.get_text() for t in fig.texts]
        plt.close(fig)
        self.assertIn("SIMULATION RESULTS", texts)
        self.assertNotIn("MEASURED VALUES", texts)

    def test_text_page_without_values_box(self):
        fig, _ = page_module.new_page("07-01", "M", "T", "s", {"a": "1"}, None, "c", None)
        texts = [t.get_text() for t in fig.texts]
        plt.close(fig)
        self.assertNotIn("SIMULATION RESULTS", texts)

    def test_no_stale_aclr_45_label(self):
        folder = Path(cfg.__file__).parent
        for path in folder.glob("1*_section_*.py"):
            self.assertNotIn("45 dB target", path.read_text(encoding="utf-8"), path.name)
            self.assertNotIn("45 dB adopted", path.read_text(encoding="utf-8"), path.name)

    def test_no_hardcoded_rrc_floor_caption(self):
        folder = Path(cfg.__file__).parent
        for path in folder.glob("1*_section_*.py"):
            self.assertNotIn("(1.58 %)", path.read_text(encoding="utf-8"), path.name)


class TestExports(unittest.TestCase):

    def _study(self):
        st = C.Study("dac_bits", "DAC resolution", "DAC_BITS", "bit", [10, 14], 14, None, "dac", "min_cost")
        for x in st.values:
            m = {"mer_db": 40.0 + x, "aclr": 60.0, "spur_dbc": -70.0, "evm": 1.0, "power_dbm": -9.0}
            ch = C.checks_of(m)
            st.results.append({"x": float(x), "m": m, "checks": ch, "ok": True, "target": True, "robust": True})
        return st

    def test_sweep_rows_and_csv(self):
        rows = X.sweep_rows([self._study()])
        self.assertEqual(len(rows), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.csv"
            X._csv(path, rows, ["study", "value", "mer_db", "pass_mandatory"])
            with open(path, encoding="utf-8") as f:
                read = list(csv.DictReader(f))
        self.assertEqual(read[1]["value"], "14.0")
        self.assertEqual(read[0]["study"], "dac_bits")

    def test_json_safe_numbers(self):
        self.assertIsNone(X._num(float("nan")))
        self.assertIsNone(X._num(None))
        self.assertEqual(X._num(np.float64(2.5)), 2.5)

    def test_params_dict_has_baseline(self):
        d = X.params_dict()
        self.assertEqual(d["NUM_SYMBOLS"], repr(params.NUM_SYMBOLS))

    def test_revision_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = base / "run001_2026-01-01"
            old.mkdir()
            prev = {"report_version": "v0.6", "mode": "ENGINEERING", "baseline": {"evm": 0.30, "mer_db": 50.0},
                    "params": {"NUM_SYMBOLS": "8192", "DAC_BITS": "12"}}
            (old / "summary.json").write_text(json.dumps(prev), encoding="utf-8")
            new = base / "run002_2026-01-02"
            new.mkdir()
            cur = {"report_version": "v0.6", "mode": "ENGINEERING", "baseline": {"evm": 0.25, "mer_db": 52.0},
                   "params": {"NUM_SYMBOLS": "8192", "DAC_BITS": "14"}}
            comp = X.revision_comparison(cur, new)
            self.assertEqual(comp["previous_run"], "run001_2026-01-01")
            self.assertTrue(comp["comparable"])
            self.assertIn("DAC_BITS: 12 -> 14", comp["config_changes"])
            evm = next(r for r in comp["rows"] if r["metric"] == "evm")
            self.assertEqual(evm["difference"], "-0.0500 %")
            self.assertIsNone(X.revision_comparison(cur, base / "nothing" / "run001_x"))


if __name__ == "__main__":
    unittest.main()
