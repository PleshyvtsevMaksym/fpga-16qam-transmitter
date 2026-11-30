"""Transmitter, FPGA fixed-point and hardware parameters of the 16-QAM model (values only).

SOURCE OF EVERY VALUE: the first bracket of each comment says where the value comes from.
The report page 00-03 lists them all (built from these brackets).

    [STD ...]         standard: EN 300 429 V1.2.1, TR 101 290 V1.4.1, EN 301 210 V1.1.1 (clause given)
    [DS part]         component datasheet (part number, document); for the DAC board parts as fitted
    [SCH ref]         our DAC board: schematic DAC_Board.kicad_sch / BOM_DAC_Board.xlsx (reference designator)
    [DERIVED]         calculated from other parameters (formula in the comment)
    [DESIGN ID]       our own choice; ID = requirements register row / decision with date
    [ASSUMPTION]      no source yet: typical value, to be replaced by a datasheet or a measurement
    [SIM]             simulation setting only, no hardware meaning
    [LAB]             setting of the lab instrument (the same value is used in the lab)
"""


# ============================================================
# 1. MODULATION PARAMETERS (01 ideal reference)
# ============================================================

BITS_PER_SYMBOL = 4                 # [STD EN 300 429 cl. 9, Fig. 7] 16-QAM: 4 bits per symbol
NUM_SYMBOLS = 9024                  # [DESIGN SYS-003, 2026-11-30] 3 framing groups of 1504 bytes (36 096 bits >= one PRBS15 period; was 8192)
NUM_BITS = NUM_SYMBOLS * BITS_PER_SYMBOL   # [DERIVED] NUM_SYMBOLS * BITS_PER_SYMBOL

FRAME_EN300429 = True               # [STD EN 300 429 cl. 7.1, Fig. 2b] bit source = 188-byte packets, sync 47h / B8h, PRBS reload per 8 packets (no RS, no interleaver: DESIGN); False = plain PRBS15

QAM_AVG_ENERGY = 10.0               # [DERIVED] mean of I^2 + Q^2 for the EN 300 429 Fig. 7 levels +-1, +-3


# ============================================================
# 2. SIGNAL PARAMETERS (01 ideal reference)
# ============================================================

SYMBOL_RATE = 1_000_000       # [DESIGN SYS-010, 2026-11-28] 1 MBd
SAMPLE_RATE = 50_000_000      # [DESIGN DSP-013, 2026-11-28] 50 MSa/s = Nexys 100 MHz / 2: Pmod timing window ~14 ns
IF_FREQUENCY = 5_000_000      # [DESIGN SYS-013, 2026-11-28] 5 MHz: 1st Nyquist zone, images at 45 / 55 MHz

SAMPLES_PER_SYMBOL = SAMPLE_RATE // SYMBOL_RATE   # [DERIVED] SAMPLE_RATE / SYMBOL_RATE = 50


# ============================================================
# 3. RRC FILTER PARAMETERS (01 ideal reference)
# ============================================================

RRC_ROLLOFF = 0.15            # [STD EN 300 429 cl. 9] square-root raised cosine, roll-off 0.15 (SYS-006)
RRC_SPAN = 152                # [DERIVED EN 300 429 Annex A] shortest span with > 43 dB rejection from 1.15 fN incl. 16-bit coefficients (DSP-016, Maksym 2026-11-28)


# ============================================================
# 4. FPGA FIXED-POINT PARAMETERS (02 bit-true FPGA)
# ============================================================
# Word widths of the FPGA design. Artix-7 DSP48E1 multiplies 25 x 18 bit,
# so widths up to 18 (one operand) and 25 (other operand) cost one slice.
# The FPGA output width is DAC_BITS (section 5).

# 4.1 FPGA board (fixed): Digilent Nexys A7-100T
FPGA_BOARD = "Digilent Nexys A7-100T"   # [DESIGN, Maksym 2026-11-17] FPGA board of the thesis
FPGA_PART = "XC7A100T-1CSG324C"     # [DS Nexys A7 reference manual] Artix-7, speed grade -1
FPGA_CLOCK_HZ = 100_000_000         # [DS Nexys A7 reference manual] on-board 100 MHz oscillator; DAC clock = FPGA_CLOCK_HZ / 2
FPGA_DSP48_SLICES = 240             # [DS Xilinx DS180, XC7A100T] DSP48E1 slices (25 x 18 multiplier)
FPGA_BRAM_KBIT = 4_860              # [DS Xilinx DS180, XC7A100T] block RAM, kbit (135 x 36 kbit)
FPGA_LOGIC_CELLS = 101_440          # [DS Xilinx DS180, XC7A100T] logic cells
FPGA_IO_STANDARD = "LVCMOS33"       # [DS Nexys A7 reference manual] Pmod I/O, 3.3 V CMOS
FPGA_IO_VOLTAGE = 3.3               # [DS Nexys A7 reference manual] V
FPGA_PMOD_PORTS = 4                 # [DS Nexys A7 reference manual] JA ... JD, 8 signals each; DAC board connects here
FPGA_DAC_INTERFACE_PINS = 15        # [DERIVED] AD9744 14 data bits + 1 clock = 15 lines on 2 Pmod ports (IFC-003)

# 4.2 Word widths
FPGA_COEF_BITS = 16                # [DESIGN] RRC coefficient width (FIR Compiler .coe), fits the 18-bit DSP48E1 port
FPGA_FIR_OUT_BITS = 16             # [DESIGN] I and Q width after the FIR (after rounding)
FPGA_NCO_PHASE_BITS = 32           # [DESIGN] DDS phase accumulator width P
FPGA_NCO_LUT_ADDR_BITS = 12        # [DESIGN] DDS lookup table address width A (2^A entries); limits FPGA SNR to 61 dB
FPGA_NCO_AMP_BITS = 16             # [DESIGN] DDS cos/sin amplitude width B
FPGA_GAIN_BITS = 18                # [DESIGN] output scaling constant width (DSP48E1 18-bit port)
FPGA_ROUNDING = "round"            # [DESIGN] "round" or "truncate" when LSBs are dropped


# ============================================================
# 5. DAC PARAMETERS (03 physical DAC)
# ============================================================
# None = effect switched off.

NOISE_SEED = 1                     # [SIM] same random effects on every run

# 5.0 DAC profile: AD9744ARUZ, datasheet Rev. C, typ. at 3.3 V, I_FS 20 mA.
# SFDR 90 dBc (2 MHz window, 50 MSa/s, 5.02 MHz), INL / DNL 5 / 3 LSB, NSD -155 dBm/Hz, gain +-0.1 % FSR,
# offset 0.02 % FSR, settling 11 ns (0.1 %), glitch 5 pV*s, t_S / t_H 2.0 / 1.5 ns, Fs max 210 MSa/s.
DAC_PROFILES = {                   # [DS AD9744 Rev. C] values of the board DAC
    "AD9744": dict(bits=14, inl_lsb=5.0, dnl_lsb=3.0, nsd_dbm_hz=-155.0, sfdr_dbc=90.0, gain_pct_fsr=0.1,
                   offset_pct_fsr=0.02, settling_s=11e-9, glitch_vs=5e-12, setup_hold_ns=(2.0, 1.5), fs_max=210e6),
}
DAC_PROFILE = "AD9744"             # [DESIGN DAC-002, Maksym 2026-11-28] board DAC U1
DAC_FS_SINE_POWER_DBM = 4.0        # [ASSUMPTION] 0 dBFS = 0.5 V peak sine into 50 ohm; converts the datasheet NSD dBm/Hz to dBFS/Hz
_DAC = DAC_PROFILES[DAC_PROFILE]

# 5.1 DAC resolution and scaling
DAC_BITS = _DAC["bits"]            # [DS AD9744] resolution N = 14 bit
DAC_BACKOFF_DB = 0.0               # [DESIGN] signal peak below DAC full scale, dB

# 5.2 DAC nonlinearity (static, from harmonic distortion)
DAC_HD2_DBC = -_DAC["sfdr_dbc"]    # [DERIVED DS AD9744] = -SFDR: the datasheet gives no HD2, worst case = all spur power in HD2
DAC_HD3_DBC = -_DAC["sfdr_dbc"]    # [DERIVED DS AD9744] = -SFDR: the datasheet gives no HD3, same worst case
DAC_HD_TEST_LEVEL_DBFS = 0.0       # [ASSUMPTION] sine level of the SFDR spec, dBFS

# 5.3 DAC offset and gain error (static)
DAC_OFFSET_ERROR_PCT_FSR = _DAC["offset_pct_fsr"]   # [DS AD9744] offset error, % FSR
DAC_GAIN_ERROR_PCT_FSR = _DAC["gain_pct_fsr"]       # [DS AD9744] gain error with internal reference, % FSR

# 5.4 DAC output noise
DAC_NSD_DBFS_HZ = _DAC["nsd_dbm_hz"] - DAC_FS_SINE_POWER_DBM   # [DERIVED DS AD9744] NSD dBm/Hz - full-scale power = -159 dBFS/Hz

# 5.5 Clock (DAC clock = FPGA clock / 2, no external oscillator on the DAC board, Maksym 2026-11-28)
CLOCK_PHASE_NOISE_OFFSETS_HZ = [100, 1e3, 1e4, 1e5, 1e6, 1e7]   # [ASSUMPTION] offsets of the L(f) mask, Hz
CLOCK_PHASE_NOISE_DBC_HZ = [-90, -120, -140, -150, -155, -155]  # [ASSUMPTION] L(f) of a good 100 MHz XO, dBc/Hz (no L(f) in the DSC1033 datasheet)
CLOCK_JITTER_RMS = 95e-12          # [DS DSC1033, Nexys A7 oscillator] cycle-to-cycle jitter, used as white RMS jitter (pessimistic, DSP-011); FPGA output path not added
DAC_JITTER_RMS = None              # [DS AD9744] no aperture jitter in the datasheet: off

# 5.6 DAC output dynamics (on the analog time grid)
ANALOG_OVERSAMPLING = 16           # [SIM] analog grid Fs_a = M * Fs = 800 MHz (scope 200 MHz < Fs_a / 2)
DAC_FULL_SCALE_VOLTAGE = 32 * 1.20 / 1910.0 * 24.9   # [DERIVED] I_FS * R2 = 20.1 mA * 24.9 ohm = 0.50 V, level where the glitch impulse applies
DAC_GLITCH_IMPULSE_VS = _DAC["glitch_vs"]   # [DS AD9744] glitch impulse, V*s
DAC_GLITCH_DURATION_S = 2e-9       # [ASSUMPTION] glitch duration, s (not in the datasheet)
DAC_SETTLING_TIME_S = _DAC["settling_s"]    # [DS AD9744] settling time to 0.1 %, s
DAC_SETTLING_ACCURACY = 1e-3       # [DS AD9744] accuracy the settling time refers to (0.1 %)

# 5.7 DAC electrical output (03-08): model units -> V or A at the DAC pins
DAC_OUTPUT_TYPE = "current"        # [DS AD9744] complementary current outputs IOUTA / IOUTB
# Voltage DAC only (else None)
DAC_OUTPUT_FULL_SCALE_V = None     # [DS AD9744] not used: current DAC
DAC_OUTPUT_MIDSCALE_V = None       # [DS AD9744] not used: current DAC
# Current DAC only (else None)
DAC_CURRENT_MODE = "differential"  # [SCH T1] IOUTA - IOUTB through the 1:1 transformer
DAC_RSET_OHM = 1910.0              # [SCH R1] RSET on FS_ADJ, 1.91 kohm 0.1 % (RT0603BRD071K91L)
DAC_VREF_V = 1.20                  # [DS AD9744] internal reference, V (1.14 / 1.20 / 1.26 min / typ / max)
DAC_FULL_SCALE_CURRENT_A = 32 * DAC_VREF_V / DAC_RSET_OHM   # [DERIVED DS AD9744] I_FS = 32 * V_REF / R_SET = 20.1 mA
DAC_IV_TRANSIMPEDANCE_OHM = 24.9   # [SCH R2, R3] 24.9 ohm 0.1 % from IOUTA / IOUTB to GND (BOM refs R4, R5)
DAC_OUTPUT_COMPLIANCE_V = (-1.0, 1.25)   # [DS AD9744] IOUTA / IOUTB compliance range, V; pin peak = I_FS * R = 0.50 V
DAC_OUTPUT_RESISTANCE_OHM = 100e3  # [DS AD9744] output resistance typ.; not modelled: || 24.9 ohm changes the level by 0.02 %
DAC_OUTPUT_CAPACITANCE_F = 5e-12   # [DS AD9744] output capacitance typ.; not modelled: pole with 24.9 ohm at 1.3 GHz
DAC_IV_BIAS_V = 0.0                # [SCH R2, R3] resistors go to GND: no DC bias added
DAC_INPUT_FORMAT = "straight binary"  # [SCH R4 / DS AD9744] MODE to GND = straight binary: FPGA sends an unsigned code

# 5.8 DAC board supply (CABLE_IN + POWER blocks): 3.3 V from the Nexys Pmod through FFC J1, no own regulator.
# Model 03-09: AVDD DC check and +3V3 ripple -> FB1 + C1 + C2 -> AVDD -> output via PSRR.
SUPPLY_V = 3.3                     # [DS Nexys A7 reference manual] Pmod VCC pins 6, 12 = 3.3 V
SUPPLY_AVDD_A = 33e-3              # [DS AD9744] AVDD current typ. at I_FS 20 mA
SUPPLY_DVDD_A = 8e-3               # [ASSUMPTION] DVDD current at 50 MSa/s (datasheet gives it at other clock rates)
SUPPLY_PSRR_AVDD_PCT_FSR_V = 1.0   # [DS AD9744] AVDD PSRR, max, % FSR / V
SUPPLY_PSRR_DVDD_PCT_FSR_V = 0.04  # [DS AD9744] DVDD PSRR, max, % FSR / V
SUPPLY_RIPPLE_V = None             # [ASSUMPTION] ripple on +3V3, V peak; None = off (Nexys rail ripple is in no document we hold)
SUPPLY_RIPPLE_HZ = None            # [ASSUMPTION] ripple frequency, Hz; None with no ripple
SUPPLY_FERRITE_DCR_OHM = 0.10      # [DS Murata BLM18PG221SN1D] FB1 DC resistance max (distributor data sheet listing)
SUPPLY_FERRITE_Z100_OHM = 220.0    # [DS Murata BLM18PG221SN1D] FB1 |Z| at 100 MHz
SUPPLY_FERRITE_L_H = 1e-6          # [ASSUMPTION] FB1 low-frequency inductance (no Z(f) curve in the project files)
SUPPLY_AVDD_CAPACITORS = [         # [SCH C1, C2] (C, ESR, ESL) at AVDD: 10 uF X5R 0805 + 100 nF X7R 0603; ESR / ESL [ASSUMPTION]
    (10e-6, 5e-3, 0.5e-9),         # X5R DC-bias derating not included
    (100e-9, 20e-3, 0.5e-9),
]
DAC_SUPPLY = dict(supply_v=SUPPLY_V, load_a=SUPPLY_AVDD_A, ripple_v=SUPPLY_RIPPLE_V, ripple_hz=SUPPLY_RIPPLE_HZ,
                  psrr_pct_fsr_per_v=SUPPLY_PSRR_AVDD_PCT_FSR_V, ferrite_dcr_ohm=SUPPLY_FERRITE_DCR_OHM,
                  ferrite_l_h=SUPPLY_FERRITE_L_H, ferrite_z100_ohm=SUPPLY_FERRITE_Z100_OHM,
                  capacitors=SUPPLY_AVDD_CAPACITORS)   # [DERIVED] 03-09 keywords from 5.8; None = ideal supply


# ============================================================
# 6. ANALOG OUTPUT PARAMETERS (04 analog output)
# ============================================================

# 6.1 Ideal prototype filter (04-01 apply_reconstruction_filter), only for the design-study pages;
#     the chain uses the board ladder 6.1b when RECON_LC_VARIANT is set.
RECON_FILTER_TYPE = "butter"       # [DESIGN] prototype family for the studies: "butter", "bessel", "cheby1", "ellip"
RECON_FILTER_ORDER = 5             # [DESIGN, Maksym 2026-11-28] 5th order, as the board filter
RECON_FILTER_CUTOFF_HZ = 15e6      # [DESIGN] -3 dB (butter / bessel) or passband edge (cheby1 / ellip) of the prototype
RECON_FILTER_RIPPLE_DB = None      # [DESIGN] passband ripple, cheby1 / ellip only
RECON_FILTER_STOPBAND_DB = None    # [DESIGN] stopband attenuation, ellip only

# 6.1b Board LC ladder (04-01 apply_lc_ladder_filter): C1 - L2//Cp2 - C3 - L4//Cp4 - C5
_pF, _nH = 1e-12, 1e-9
RECON_LC_VARIANTS = {   # [SCH C11..C15, L12, L14; BOM sheet Filter_Variants] values designed in 06_Notes/Reconstruction_Filter_Candidates.md
    "Butterworth":      dict(C1=130 * _pF, L2=820 * _nH, Cp2=None, C3=430 * _pF, L4=820 * _nH, Cp4=None, C5=130 * _pF),
    "Chebyshev 0.1 dB": dict(C1=240 * _pF, L2=680 * _nH, Cp2=None, C3=430 * _pF, L4=680 * _nH, Cp4=None, C5=240 * _pF),
    "Bessel":           dict(C1=56 * _pF, L2=470 * _nH, Cp2=None, C3=560 * _pF, L4=390 * _nH, Cp4=None, C5=82 * _pF),
    "Elliptic 0.1/50":  dict(C1=220 * _pF, L2=680 * _nH, Cp2=24 * _pF, C3=360 * _pF, L4=560 * _nH, Cp4=68 * _pF,
                             C5=200 * _pF),
}
RECON_LC_VARIANT = "Butterworth"        # [DESIGN, open] variant in the chain: placeholder until Maksym chooses; None = 6.1 prototype
RECON_LC_SOURCE_OHM = 2 * 24.9 + 2 * 0.32   # [DERIVED SCH R2, R3 + DS SWB1010 DCR] 24.9 + 24.9 + 0.32 + 0.32 = 50.44 ohm
RECON_LC_LOAD_OHM = 50.0                # [LAB] BNC -> RG-58 -> 50 ohm instrument input
RECON_LC_INDUCTOR_DATA = {              # [DS Coilcraft 1008CS, Doc. 101-1] nH -> (DCR max ohm, SRF min Hz)
    390: (1.12, 500e6), 470: (1.19, 450e6), 560: (1.33, 415e6), 680: (1.47, 375e6), 820: (1.61, 350e6),
}                                       # Q min 45 @ 100 MHz: AC loss (skin effect) not modelled, DCR only
RECON_LC_CAPACITOR_ESL_H = 0.5e-9       # [ASSUMPTION] 0603 C0G ESL (no Murata GRM datasheet in the project)
RECON_LC_TOLERANCE = 0.05               # [DS Coilcraft 1008CS "J", Murata GRM...J] +-5 % on every C and L (Monte Carlo)


def recon_lc_settings(values):
    """04-01 apply_lc_ladder_filter keywords for one variant: part values + datasheet parasitics by nominal L."""
    data = {k: RECON_LC_INDUCTOR_DATA[round(values[k] * 1e9)] for k in ("L2", "L4")}
    return dict(values=values, source_ohm=RECON_LC_SOURCE_OHM, load_ohm=RECON_LC_LOAD_OHM,
                inductor_dcr_ohm={k: v[0] for k, v in data.items()},
                inductor_srf_hz={k: v[1] for k, v in data.items()}, capacitor_esl_h=RECON_LC_CAPACITOR_ESL_H)


RECON_LC = None if RECON_LC_VARIANT is None else recon_lc_settings(RECON_LC_VARIANTS[RECON_LC_VARIANT])   # [DERIVED] 04-01 keywords of the chosen variant

# 6.2 Output stage (04-02)
OUTPUT_BUFFER_ENABLED = False      # [DESIGN DSP-014] passive board, no op-amp
OUTPUT_VOLTAGE_GAIN = None         # [DESIGN DSP-014] no amplifier: the transformer does differential -> single-ended
OUTPUT_VOLTAGE_MIN_V = None        # [DESIGN DSP-014] no op-amp, no clipping
OUTPUT_VOLTAGE_MAX_V = None        # [DESIGN DSP-014] no op-amp, no clipping
OUTPUT_IMPEDANCE_OHM = 2 * 24.9 + 2 * 0.32   # [DERIVED SCH R2, R3 + DS SWB1010 DCR] source seen by filter / cable = 50.44 ohm
LOAD_IMPEDANCE_OHM = 50.0          # [LAB] spectrum analyzer / VSA input, ohm; None = high-Z scope

# 6.2b Transformer (04-06): Coilcraft SWB1010-PCL (T1) after R2 / R3; TRANSFORMER_TURNS_RATIO None = no transformer.
TRANSFORMER_TURNS_RATIO = 1.0             # [DS Coilcraft SWB1010] 1:1
TRANSFORMER_DCR_OHM = 0.32                # [DS Coilcraft SWB1010] DC resistance per winding, max; in OUTPUT_IMPEDANCE_OHM
TRANSFORMER_INSERTION_LOSS_DB = None      # [DS Coilcraft SWB1010] no IL in the datasheet; the DCR loss (0.06 dB) is in OUTPUT_IMPEDANCE_OHM
TRANSFORMER_LOW_CORNER_HZ = 5e3           # [DS Coilcraft SWB1010] 3 dB bandwidth 0.005 - 100 MHz: low corner
TRANSFORMER_HIGH_CORNER_HZ = 100e6        # [DS Coilcraft SWB1010] 3 dB bandwidth 0.005 - 100 MHz: high corner

# 6.3 Analog noise (04-03): inactive on the passive board (no op-amp, DSP-014); kept for the op-amp study pages
OUTPUT_OPAMP_VOLTAGE_NOISE_V_RTHZ = 4e-9     # [ASSUMPTION] e_n of a typical high-speed op-amp, V/sqrt(Hz); inactive
OUTPUT_OPAMP_CURRENT_NOISE_A_RTHZ = 2.5e-12  # [ASSUMPTION] i_n, A/sqrt(Hz); inactive
OUTPUT_SOURCE_RESISTANCE_OHM = 25.0          # [ASSUMPTION] resistance at the op-amp input, ohm; inactive
ANALOG_TEMPERATURE_K = 290.0                 # [STD reference noise temperature T0 = 290 K (ITU-R / IEEE)] resistor temperature

# 6.4 Amplifier limits (04-04): inactive (no op-amp); None = off
OUTPUT_AMP_BANDWIDTH_HZ = None      # [DESIGN DSP-014] no op-amp
OUTPUT_AMP_SLEW_RATE_V_PER_S = None # [DESIGN DSP-014] no op-amp
OUTPUT_AMP_CURRENT_LIMIT_A = None   # [DESIGN DSP-014] no op-amp

# 6.5 Coaxial cable to the instrument (04-05); None length = no cable (direct divider)
CABLE_LENGTH_M = 1.0                # [SCH W2 / DS MH Connectors BNCL1.0MRG58] 1.0 m BNC-BNC RG-58 lead
CABLE_IMPEDANCE_OHM = 50.0          # [DS MH Connectors BNCL1.0MRG58] 50 ohm characteristic impedance
CABLE_VELOCITY_FACTOR = 0.66        # [ASSUMPTION] typical RG-58 solid PE (not in the MH drawing)
CABLE_LOSS_DB_100M_SQRT_MHZ = 1.39  # [ASSUMPTION] conductor loss a, dB/100 m/sqrt(MHz); fit to typical RG-58: 4.6 dB @ 10 MHz, 16 dB @ 100 MHz
CABLE_LOSS_DB_100M_PER_MHZ = 0.021  # [ASSUMPTION] dielectric loss b, dB/100 m/MHz; same fit


# ============================================================
# 7. MEASUREMENT INSTRUMENT SETTINGS (05 virtual instruments)
# ============================================================
# Settings of the lab instruments, the same values are used in the lab.

SPECTRUM_RBW_HZ = 10e3             # [LAB] spectrum analyzer resolution bandwidth, Hz
VSA_RRC_ROLLOFF = RRC_ROLLOFF      # [STD EN 300 429 cl. 9] receive filter = matched SRRC, roll-off 0.15
VSA_RRC_SPAN = RRC_SPAN            # [DERIVED] same span as the transmit RRC, symbols

# 05-03 RF metrics
RF_CHANNEL_BW_HZ = (1 + RRC_ROLLOFF) * SYMBOL_RATE   # [STD TR 101 290] signal power measured in (1 + a) Rs = 1.15 MHz
RF_CHANNEL_SPACING_HZ = (1 + RRC_ROLLOFF) * SYMBOL_RATE   # [DESIGN DSP-007, from EN 300 429 Annex B] edge to edge = 1.15 MHz
RF_HARMONIC_ORDERS = [2, 3]                          # [DESIGN] harmonics of fc reported in dBc
RF_SPURIOUS_START_HZ = 1e6                           # [ASSUMPTION] spur search starts 1 MHz above DC

# Quality targets (register SYS-012 / DSP-002, 2026-11-28). EVM calculation unchanged.
MER_TARGET_DB = 28.2                                 # [DERIVED EN 300 429 cl. 1 + DESIGN SYS-012] BER 1e-4 at the FEC input -> 16-QAM Es/N0 18.2 dB, + 10 dB margin (ours)
EVM_TARGET_PCT = 100 * 10 ** (-MER_TARGET_DB / 20)   # [DERIVED] 3.89 %, normalised to mean symbol power (model EVM)
EVM_TR_TARGET_PCT = EVM_TARGET_PCT / 1.8 ** 0.5      # [STD TR 101 290 Annex C] 2.90 %, peak-normalised EVM for 16-QAM
HW_MER_TARGET_DB = 38.2                              # [DESIGN DSP-002] hardware share (DAC + analog + cable) 10 dB better than the total
ACLR_TARGET_DB = MER_TARGET_DB + 10                  # [DESIGN DSP-008] adjacent channel 10 dB below the MER target = 38.2 dB

# 05-04 Oscilloscope (typical 8-bit lab scope until the lab scope is known)
SCOPE_BANDWIDTH_HZ = 200e6          # [ASSUMPTION] -3 dB bandwidth, Hz (must be < Fs_a / 2); None = no scope
SCOPE_SAMPLE_RATE = 800e6           # [ASSUMPTION] Sa/s, Fs_a must be an integer multiple
SCOPE_VERTICAL_RANGE_V = 0.8        # [ASSUMPTION] 8 div * 100 mV/div, V
SCOPE_ADC_BITS = 8                  # [ASSUMPTION] vertical resolution, bits
SCOPE_NOISE_RMS_V = 1e-3            # [ASSUMPTION] front-end noise at 100 mV/div, V RMS
SCOPE_RECORD_LENGTH = 100_000       # [LAB] points; None = whole signal


# ============================================================
# 8. SIGNAL GENERATION (03_Signal_Generation, AWG files)
# ============================================================

AWG_RECORD_SYMBOLS = 30_080         # [DESIGN SYS-003, 2026-11-30] AWG file = 10 framing groups (3008 symbols each), loops without a jump (was 32 767 = 4 PRBS15 periods)
