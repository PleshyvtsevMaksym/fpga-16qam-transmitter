"""
Report configuration: what the PDF shows and how densely it sweeps.

Only reporting settings live here. The transmitter itself is configured in
params.py; nothing in this file changes the physical model. Sweep ranges are
in the units of the swept params.py value.
"""

import numpy as np

import params

# Design target drawn on every page: MER >= 28.2 dB (EN 300 429, register SYS-012) as EVM
MER_TARGET_DB = params.MER_TARGET_DB
EVM_TARGET_PCT = params.EVM_TARGET_PCT

# ------------------------------------------------------------------ report mode (v0.6)
# Every `py main.py` and `py -m 07_graph_report` builds the report of this mode.
#   ENGINEERING     default engineering report, sections 00-07 (about 35 pages)
#   SUMMARY         quick system-level report (about 5 pages)
#   FULL            ENGINEERING + every detailed research / diagnostic page of sections 01-05, FINAL
#   LAB_VALIDATION  model prediction vs imported lab measurements
REPORT_MODE = "ENGINEERING"
REPORT_VERSION = "v0.6"           # format version of the engineering report (page structure)

INCLUDE_DEBUG_PLOTS = False       # ENGINEERING: append the detailed pages of sections 01-05 (= FULL)
INCLUDE_INACTIVE_BLOCKS = False   # analysis pages of blocks that are switched off (op-amp, buffer) -> N/A otherwise
INCLUDE_PARAMETER_SWEEPS = True   # engineering sweeps (sections 01-05, 07-01); False = baseline pages only
INCLUDE_TOLERANCE_ANALYSIS = True # Monte Carlo pages 04-04 and 05-06 C
INCLUDE_REVISION_COMPARISON = True  # compare with summary.json of the previous run
EXPORT_NUMERICAL_RESULTS = True   # summary.json, CSV files, snapshots next to the PDF

# Engineering sweeps run with a shorter record than the baseline (runtime). The baseline and the
# impairment budget always use params.NUM_SYMBOLS; every sweep plot shows its own baseline point.
SWEEP_NUM_SYMBOLS = 2048          # 8192 bits; >= 13 x RRC span, EVM statistics +-2 % (1 sigma)
ENGINEERING_MARGIN_DB = 3.0       # robustness margin on top of a limit for a RECOMMENDED value (own choice)
MC_SYSTEM_RUNS = 60               # behavioural system Monte Carlo (04-04), full chain at SWEEP_NUM_SYMBOLS
LAB_DATA_DIR = "05_Measurements/02_Lab_Measurements"   # relative to the repository root (BachelorThesis)

# ------------------------------------------------------------------ execution
SECTIONS = ["01", "02", "03", "04", "05", "FINAL"]   # detailed sections (FULL mode appendix, py -m 07_graph_report --legacy)
SAVE_SINGLE_PAGES = True          # one PDF per page next to the combined report
SEEDS_FOR_STATISTICS = 3          # repeated noise realizations on statistics pages

# ------------------------------------------------------------------ 01 ideal reference
PRBS_SEEDS = [0x00A9, 0x7FFF, 0x0001, 0x1234, 0x5A5A, 0x2AAA, 0x7000]
PRBS_RECORD_BITS = [1024, 2048, 4096, 8192, 16384, 32767, 65534]
SPS_SWEEP = [4, 8, 10, 20, 25, 50, 100, 200]          # Rs fixed, Fs = sps * Rs
RRC_ROLLOFFS = [0.1, 0.15, 0.2, 0.35, 0.5, 1.0]
RRC_SPANS = [8, 16, 24, 48, 96, 152]                  # must contain params.RRC_SPAN
IF_SWEEP_HZ = np.array([1, 2, 5, 8, 10, 12, 15, 18, 20, 22]) * 1e6   # below Fs / 2 = 25 MHz
FS_SWEEP_HZ = np.array([25, 50, 100, 125, 150, 200]) * 1e6

OPAMP_STUDY_RAIL_V = 2.5           # +-V rails of the optional op-amp study pages (04); baseline board is passive

# ------------------------------------------------------------------ 02 bit-true FPGA
FIR_OUT_BITS = [8, 10, 12, 14, 16, 18, 20]
COEF_BITS = [6, 8, 10, 12, 14, 16, 18, 20]
DDS_PHASE_BITS = [16, 20, 24, 28, 32, 36, 40]
DDS_LUT_BITS = [6, 8, 10, 12, 14, 16]
DDS_AMP_BITS = [8, 10, 12, 14, 16, 18, 20]
FPGA_BACKOFF_DB = [-6, -4, -2, -1, 0, 1, 2, 4, 6, 9, 12]

# ------------------------------------------------------------------ 03 physical DAC
DAC_BITS = [6, 8, 10, 12, 14, 16]
DAC_BACKOFF_DB = [0, 0.5, 1, 2, 3, 6, 9, 12, 18]   # model rejects negative back-off
HEATMAP_DAC_BITS = [6, 8, 10, 12, 14, 16]
HEATMAP_BACKOFF_DB = [0, 3, 6, 9, 12, 18]
HD_SWEEP_DBC = [-100, -90, -80, -70, -60, -50, -40]
OFFSET_SWEEP_PCT = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
GAIN_SWEEP_PCT = [-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0]
JITTER_SWEEP_S = np.array([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]) * 1e-12
JITTER_STUDY_S = 10e-12           # jitter for the 03 illustration pages (baseline is off)
JITTER_IF_SWEEP_HZ = np.array([1, 2, 5, 10, 15, 20]) * 1e6         # below Fs / 2
PHASE_NOISE_SHIFT_DB = [-20, -10, 0, 10, 20, 30, 40]   # whole L(f) mask moved by this
OVERSAMPLING_SWEEP = [2, 4, 8, 16]
GLITCH_SWEEP_VS = np.array([0.1, 0.3, 1, 2, 5, 10, 30, 100]) * 1e-12
GLITCH_DURATION_SWEEP_S = np.array([1.25, 2.5, 5, 10, 20]) * 1e-9
SETTLING_SWEEP_S = np.array([1, 2, 5, 10, 20, 30, 50]) * 1e-9
NSD_SWEEP_DBFS_HZ = np.arange(-160, -75, 10)
NSD_PSD_EXAMPLES = [-160, -140, -120, -100]
FULL_SCALE_CURRENT_A = np.array([2, 5, 10, 15, 20, 25, 30]) * 1e-3
TRANSIMPEDANCE_OHM = [10, 25, 50, 75, 100, 200]
IV_BIAS_V = [0.0, 0.25, 0.5, 1.0, 1.5]

# ------------------------------------------------------------------ 04 analog output
FILTER_ORDERS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
FILTER_CUTOFFS_HZ = np.array([6, 8, 10, 12, 15, 20, 25, 30, 40]) * 1e6
HEATMAP_ORDERS = [2, 3, 4, 5, 6, 7, 8, 9]
HEATMAP_CUTOFFS_HZ = np.array([8, 10, 12, 15, 20, 25, 30, 40]) * 1e6
FAMILY_ORDERS = [3, 5, 7]
FAMILY_RIPPLE_DB = 0.5            # cheby1 / ellip comparison
FAMILY_STOPBAND_DB = 60.0         # ellip comparison
RIPPLE_SWEEP_DB = [0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0]
STOPBAND_SWEEP_DB = [20, 30, 40, 50, 60, 70, 80, 100]
GAIN_SWEEP = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
CLIP_STUDY_GAIN = 6.0             # gain that drives the stage into its rails (illustration)
ROUT_SWEEP_OHM = [0, 10, 25, 50, 75, 100, 200]
RL_SWEEP_OHM = [10, 25, 50, 75, 100, 200, 500, 1000, 10000]
SWING_SWEEP_V = [0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0, 2.5]
EN_SWEEP_V_RTHZ = np.array([1, 2, 4, 10, 30, 100, 300, 1000, 3000]) * 1e-9
IN_SWEEP_A_RTHZ = np.array([0.1, 1, 2.5, 10, 100, 1000, 10000]) * 1e-12
RS_SWEEP_OHM = [1, 10, 25, 50, 100, 1000, 10000]
TEMPERATURE_SWEEP_K = [250, 290, 330, 370, 400]

# ------------------------------------------------------------------ 05 instruments
RBW_SWEEP_HZ = [1e3, 3e3, 10e3, 30e3, 100e3, 300e3]
RECORD_LENGTH_SWEEP = [1 << 14, 1 << 16, 1 << 18, 1 << 20, None]
SCOPE_BW_SWEEP_HZ = np.array([25, 50, 100, 150, 200, 300]) * 1e6
SCOPE_RATE_SWEEP = np.array([50, 100, 200, 400, 800]) * 1e6
SCOPE_BITS_SWEEP = [4, 6, 8, 10, 12, 14]
SCOPE_RANGE_SWEEP_V = [0.2, 0.4, 0.6, 0.8, 1.0, 1.6, 2.4]
SCOPE_NOISE_SWEEP_V = np.array([0.1, 0.3, 1, 3, 10]) * 1e-3

# ------------------------------------------------------------------ 04 chain to the cable end (phase 2)
AMP_BW_SWEEP_HZ = np.array([5, 10, 20, 50, 100, 200, 350]) * 1e6
AMP_SLEW_SWEEP_V_PER_US = [1, 3, 10, 20, 50, 100, 1000]
AMP_CURRENT_SWEEP_A = np.array([1, 2, 5, 7, 10, 20, 50]) * 1e-3
MATCH_RL_SWEEP_OHM = [25, 37.5, 50, 75, 100, 150, 1000]
MATCH_CABLE_LENGTHS_M = [1.0, 30.0]
CABLE_LENGTH_SWEEP_M = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
CABLE_PLOT_LENGTHS_M = [1, 10, 100]
CABLE_DEMO_LENGTH_M = 100.0       # long cable used to make the cable effects visible (illustration)
MC_RUNS = 40                      # tolerance Monte Carlo (behavioural, no netlist)
MC_SEED = 2026
MC_TOLERANCES = {                 # relative 1-sigma tolerances (uniform +-, ASSUMPTION)
    "dac_iv_transimpedance_ohm": 0.01, "output_impedance_ohm": 0.01, "load_impedance_ohm": 0.02,
    "filter_cutoff_hz": 0.05, "voltage_gain": 0.01, "dac_full_scale_current_a": 0.02,
}

# ------------------------------------------------------------------ rate / hardware studies (phase 2)
SYMBOL_RATE_SWEEP = [0.5e6, 1e6, 2e6, 4e6, 5e6]
HEATMAP_RS = [0.5e6, 1e6, 2e6, 4e6, 5e6]
HEATMAP_IF_HZ = np.array([2, 5, 10, 15, 20, 30, 40]) * 1e6
THROUGHPUT_SPS = [4, 8, 16, 25, 100]
THROUGHPUT_FS_HZ = np.array([25, 50, 100, 125, 150, 200, 250]) * 1e6
TONE_SWEEP_HZ = np.array([1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45]) * 1e6
TONE_LEVEL_SWEEP_DBFS = [-60, -40, -30, -20, -12, -6, -3, -1, 0]
ENOB_BITS_SWEEP = [8, 10, 12, 14, 16]
COMPLIANCE_V = (-1.0, 1.25)       # DAC output compliance, datasheet (all four candidates)
RT_LIMIT_SWEEP_OHM = [10, 25, 50, 62.5, 75, 100, 150, 200]

# Hardware limits with their verification level: DATASHEET, ESTIMATED, UNVERIFIED, MODEL
HW_LIMITS = [
    # (name, max sample rate Hz, level, note)
    ("Nexys A7 oscillator", 100e6, "DATASHEET", "board clock; MMCM can multiply (up to 464 MHz BUFG, -1)"),
    ("Artix-7 DSP48 (-1)", 257e6, "DATASHEET", "DS181 two-register multiply Fmax; timing closure UNVERIFIED"),
    ("Artix-7 BRAM (-1)", 388e6, "DATASHEET", "DS181 block RAM Fmax (DDS LUT, coefficient ROM)"),
    ("Pmod I/O (200 ohm)", 50e6, "UNVERIFIED", "series resistors + ribbon: estimate only, needs SI check"),
    ("AD9744", 210e6, "DATASHEET", "board DAC, 3.3 V"),
]
FPGA_RESOURCES = {"DSP48E1": 240, "BRAM36": 135, "LUT": 63400, "FF": 126800, "IO (Pmod)": 32}

DAC_PROFILES = {}                  # filled from params.DAC_PROFILES below (board DAC only)
# Board DAC from params.DAC_PROFILES (AD9744, DSP-015); NSD given directly in dBFS/Hz
for _name, _p in params.DAC_PROFILES.items():
    DAC_PROFILES[_name] = dict(bits=_p["bits"], fs_max=_p["fs_max"], sfdr_dbc=_p["sfdr_dbc"], snr_db=None,
                               settling_s=_p["settling_s"], glitch_vs=_p["glitch_vs"], gain_pct=_p["gain_pct_fsr"],
                               offset_pct=_p["offset_pct_fsr"], noise_a_rthz=None,
                               nsd_dbfs_hz=_p["nsd_dbm_hz"] - params.DAC_FS_SINE_POWER_DBM, power_w=None, ports=1,
                               data_pins=_p["bits"], setup_hold_ns=_p["setup_hold_ns"], source=f"ADI {_name}")
FPGA_CLOCK_OPTIONS_HZ = [100e6, 200e6, 257e6]    # board clock, realistic estimate, DS181 DSP Fmax (-1)
IO_TIMING_NS = {"fpga_out_delay": 3.5, "skew": 1.0, "pmod_rc_rise": 4.4}   # ESTIMATED (DS181 LVCMOS33 F12, 200 ohm x 10 pF)
