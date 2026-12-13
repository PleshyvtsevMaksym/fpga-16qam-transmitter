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

import math


# ============================================================
# 1. MODULATION PARAMETERS (01 ideal reference)
# ============================================================

QAM_ORDER = 16                      # [STD EN 300 429 cl. 9, Fig. 7] 16-QAM, M = 16
BITS_PER_SYMBOL = 4                 # [DERIVED] m = log2(M), eq. (2.8)

# 1.1 Transport packet framing (01-02), no Reed-Solomon, no interleaver
PACKET_BYTES = 188                  # [STD EN 300 429 cl. 6, Fig. 2b] MPEG-2 transport packet: 1 sync byte + 187 bytes
PACKETS_PER_GROUP = 8               # [STD EN 300 429 cl. 7.1, Fig. 2b] randomizer reloaded every 8 packets
SYNC_BYTE = 0x47                    # [STD EN 300 429 cl. 6, Fig. 2b] MPEG-2 sync byte
SYNC_BYTE_INVERTED = 0xB8           # [STD EN 300 429 cl. 7.1, Fig. 2b] first sync byte of a group, inverted 0x47
PRBS_BYTES_PER_GROUP = PACKETS_PER_GROUP * (PACKET_BYTES - 1) + PACKETS_PER_GROUP - 1   # [DERIVED] 8 * 187 + 7 = 1503 bytes, eq. (2.7)
GROUP_BYTES = PACKETS_PER_GROUP * PACKET_BYTES   # [DERIVED] 8 * 188 = 1504 bytes, eq. (2.6)
NUM_GROUPS = 3                      # [DESIGN, Maksym 2026-11-30] 3 packet groups = 4512 bytes

NUM_SYMBOLS = NUM_GROUPS * GROUP_BYTES * 8 // BITS_PER_SYMBOL   # [DERIVED] 3 * 1504 * 2 = 9024 symbols, eq. (2.8)
NUM_BITS = NUM_SYMBOLS * BITS_PER_SYMBOL   # [DERIVED] NUM_SYMBOLS * BITS_PER_SYMBOL

QAM_AVG_ENERGY = 2 * (QAM_ORDER - 1) / 3   # [DERIVED] E_const = 2(M - 1) / 3 = 10, eq. (2.16)


# ============================================================
# 2. SIGNAL PARAMETERS (01 ideal reference)
# ============================================================

SYMBOL_RATE = 1_000_000       # [DESIGN SYS-010, 2026-11-28] 1 MBd
SAMPLE_RATE = 50_000_000      # [DESIGN DSP-013, 2026-11-28] 50 MSa/s = Nexys 100 MHz / 2: Pmod timing window ~14 ns
IF_FREQUENCY = 5_000_000      # [DESIGN SYS-013, 2026-11-28] 5 MHz: 1st Nyquist zone, images at 45 / 55 MHz

SAMPLES_PER_SYMBOL = SAMPLE_RATE // SYMBOL_RATE   # [DERIVED] L = Fs / Rs = 50, eq. (2.21)
if SAMPLE_RATE % SYMBOL_RATE != 0:
    raise ValueError("Fs / Rs must be an integer (eq. 2.21).")


# ============================================================
# 3. RRC FILTER PARAMETERS (01 ideal reference)
# ============================================================

RRC_ROLLOFF = 0.15            # [STD EN 300 429 cl. 9] square-root raised cosine, roll-off 0.15 (SYS-006)
RRC_SPAN = 152                # [DERIVED EN 300 429 Annex A] shortest span with > 43 dB rejection from 1.15 fN incl. 16-bit coefficients (DSP-016, Maksym 2026-11-28)
BASEBAND_BANDWIDTH = (1 + RRC_ROLLOFF) * SYMBOL_RATE / 2   # [DERIVED] B_BB = (1 + a) Rs / 2 = 575 kHz, eq. (2.25)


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

# 5.0 DAC: AD9744ARUZ (board U1, DAC-002, Maksym 2026-11-28), datasheet Rev. C pp. 3-4, typ. at 3.3 V, I_FS 20 mA
DAC_SFDR_DBC = 90.0                # [DS AD9744] SFDR in a 2 MHz window at 50 MSa/s, 5.02 MHz
DAC_NSD_DBM_HZ = -155.0            # [DS AD9744] noise spectral density, transformer-coupled, 50 ohm doubly terminated

# 5.1 DAC resolution and scaling
DAC_BITS = 14                      # [DS AD9744] resolution N = 14 bit
DAC_BACKOFF_DB = 0.0               # [DESIGN] 02 bit-true FPGA output gain: signal peak below DAC full scale, dB

# 5.2 DAC nonlinearity (static, from harmonic distortion)
DAC_HD2_DBC = -DAC_SFDR_DBC        # [DERIVED DS AD9744] = -SFDR: the datasheet gives no HD2, worst case = all spur power in HD2
DAC_HD3_DBC = -DAC_SFDR_DBC        # [DERIVED DS AD9744] = -SFDR: the datasheet gives no HD3, same worst case
DAC_HD_TEST_LEVEL_DBFS = 0.0       # [DS AD9744] SFDR is given for a 0 dBFS sine

# 5.3 Clock (DAC clock = FPGA clock / 2, no oscillator on the DAC board, Maksym 2026-11-28)
CLOCK_JITTER_RMS = 95e-12          # [DS DSC1033, Nexys A7 oscillator] cycle-to-cycle jitter, used as white RMS jitter (pessimistic, DSP-011)

# 5.4 Zero-order hold on the analog time grid
ANALOG_OVERSAMPLING = 16           # [SIM] analog grid Fs_a = M * Fs = 800 MHz

# 5.5 DAC output pins (03-06): complementary currents IOUTA / IOUTB into R2 / R3, read differentially by T1
DAC_RSET_OHM = 1910.0              # [SCH R1] RSET on FS_ADJ, 1.91 kohm 0.1 % (RT0603BRD071K91L)
DAC_VREF_V = 1.20                  # [DS AD9744] internal reference, V (1.14 / 1.20 / 1.26 min / typ / max)
DAC_FULL_SCALE_CURRENT_A = 32 * DAC_VREF_V / DAC_RSET_OHM   # [DERIVED DS AD9744] I_FS = 32 * V_REF / R_SET = 20.1 mA
DAC_IV_TRANSIMPEDANCE_OHM = 24.9   # [SCH R2, R3] 24.9 ohm 0.1 % from IOUTA / IOUTB to GND
DAC_OUTPUT_COMPLIANCE_V = (-1.0, 1.25)   # [DS AD9744] IOUTA / IOUTB compliance range, V; pin peak = I_FS * R = 0.50 V
DAC_INPUT_FORMAT = "straight binary"  # [SCH R4 / DS AD9744] MODE to GND = straight binary: FPGA sends an unsigned code


# ============================================================
# 6. ANALOG OUTPUT PARAMETERS (04 analog output)
# ============================================================

# 6.1 Board LC ladder (04-02 apply_lc_ladder_filter): C1 - L2//Cp2 - C3 - L4//Cp4 - C5
_pF, _nH = 1e-12, 1e-9
RECON_LC_VARIANTS = {   # [SCH C11..C15, L12, L14; BOM sheet Filter_Variants] values designed in 06_Notes/Reconstruction_Filter_Candidates.md
    "Butterworth":      dict(C1=130 * _pF, L2=820 * _nH, Cp2=None, C3=430 * _pF, L4=820 * _nH, Cp4=None, C5=130 * _pF),
    "Chebyshev 0.1 dB": dict(C1=240 * _pF, L2=680 * _nH, Cp2=None, C3=430 * _pF, L4=680 * _nH, Cp4=None, C5=240 * _pF),
    "Bessel":           dict(C1=56 * _pF, L2=470 * _nH, Cp2=None, C3=560 * _pF, L4=390 * _nH, Cp4=None, C5=82 * _pF),
    "Elliptic 0.1/50":  dict(C1=220 * _pF, L2=680 * _nH, Cp2=24 * _pF, C3=360 * _pF, L4=560 * _nH, Cp4=68 * _pF,
                             C5=200 * _pF),
}
RECON_LC_VARIANT = "Butterworth"        # [DESIGN, open] variant in the chain: placeholder until Maksym chooses; None = no filter
RECON_LC_SOURCE_OHM = 2 * 24.9 + 2 * 0.32   # [DERIVED SCH R2, R3 + DS SWB1010 DCR] 24.9 + 24.9 + 0.32 + 0.32 = 50.44 ohm
RECON_LC_LOAD_OHM = 50.0                # [LAB] BNC -> RG-58 -> 50 ohm instrument input
RECON_LC_INDUCTOR_DATA = {              # [DS Coilcraft 1008CS, Doc. 101-1] nH -> (DCR max ohm, SRF min Hz)
    390: (1.12, 500e6), 470: (1.19, 450e6), 560: (1.33, 415e6), 680: (1.47, 375e6), 820: (1.61, 350e6),
}                                       # Q min 45 @ 100 MHz: AC loss (skin effect) not modelled, DCR only
RECON_LC_CAPACITOR_ESL_H = 0.5e-9       # [ASSUMPTION] 0603 C0G ESL (no Murata GRM datasheet in the project)
RECON_LC_TOLERANCE = 0.05               # [DS Coilcraft 1008CS "J", Murata GRM...J] +-5 % on every C and L (Monte Carlo)


# 04-02 apply_lc_ladder_filter keywords for one variant: part values + datasheet parasitics by nominal L
def recon_lc_settings(values):
    dcr_l2, srf_l2 = RECON_LC_INDUCTOR_DATA[round(values["L2"] * 1e9)]
    dcr_l4, srf_l4 = RECON_LC_INDUCTOR_DATA[round(values["L4"] * 1e9)]
    return dict(
        values=values,
        source_ohm=RECON_LC_SOURCE_OHM,
        load_ohm=RECON_LC_LOAD_OHM,
        inductor_dcr_ohm={"L2": dcr_l2, "L4": dcr_l4},
        inductor_srf_hz={"L2": srf_l2, "L4": srf_l4},
        capacitor_esl_h=RECON_LC_CAPACITOR_ESL_H,
    )


# [DERIVED] 04-02 keywords of the chosen variant; None = no filter
if RECON_LC_VARIANT is None:
    RECON_LC = None
else:
    RECON_LC = recon_lc_settings(RECON_LC_VARIANTS[RECON_LC_VARIANT])


# 6.2 Load (pipeline 04, step 3)
OUTPUT_IMPEDANCE_OHM = 2 * 24.9 + 2 * 0.32   # [DERIVED SCH R2, R3 + DS SWB1010 DCR] source seen by the load = 50.44 ohm
LOAD_IMPEDANCE_OHM = 50.0          # [LAB] instrument input, ohm; None = high-Z scope

# 6.3 Transformer (04-01): Coilcraft SWB1010-PCL (T1) after R2 / R3; TRANSFORMER_TURNS_RATIO None = no transformer.
TRANSFORMER_TURNS_RATIO = 1.0             # [DS Coilcraft SWB1010] 1:1
TRANSFORMER_DCR_OHM = 0.32                # [DS Coilcraft SWB1010] DC resistance per winding, max; in OUTPUT_IMPEDANCE_OHM
TRANSFORMER_LOW_CORNER_HZ = 5e3           # [DS Coilcraft SWB1010] 3 dB bandwidth 0.005 - 100 MHz: low corner
TRANSFORMER_HIGH_CORNER_HZ = 100e6        # [DS Coilcraft SWB1010] 3 dB bandwidth 0.005 - 100 MHz: high corner

# 6.4 DAC noise floor (03-05) in model units: datasheet NSD minus the full-scale sine power on a 50 ohm load
DAC_FS_LOAD_PEAK_V = (DAC_FULL_SCALE_CURRENT_A * DAC_IV_TRANSIMPEDANCE_OHM * TRANSFORMER_TURNS_RATIO
                      * 50.0 / (50.0 + OUTPUT_IMPEDANCE_OHM))   # [DERIVED] 20.1 mA * 24.9 ohm * 1 * 0.498 = 0.249 V
DAC_FS_SINE_POWER_DBM = 10 * math.log10(DAC_FS_LOAD_PEAK_V ** 2 / 2 / 50.0 / 1e-3)   # [DERIVED] -2.1 dBm
DAC_NSD_DBFS_HZ = DAC_NSD_DBM_HZ - DAC_FS_SINE_POWER_DBM   # [DERIVED DS AD9744] -155 dBm/Hz -> -152.9 dBFS/Hz


# ============================================================
# 7. QUALITY TARGETS (checked in 04_Measurement_Setup)
# ============================================================

# Quality targets (register SYS-012 / DSP-002, 2026-11-28). EVM calculation unchanged.
MER_TARGET_DB = 28.2                                 # [DERIVED EN 300 429 cl. 1 + DESIGN SYS-012] BER 1e-4 at the FEC input -> 16-QAM Es/N0 18.2 dB, + 10 dB margin (ours)
EVM_TARGET_PCT = 100 * 10 ** (-MER_TARGET_DB / 20)   # [DERIVED] 3.89 %, normalised to mean symbol power (model EVM)
EVM_TR_TARGET_PCT = EVM_TARGET_PCT / 1.8 ** 0.5      # [STD TR 101 290 Annex C] 2.90 %, peak-normalised EVM for 16-QAM
HW_MER_TARGET_DB = 38.2                              # [DESIGN DSP-002] hardware share (DAC + analog + cable) 10 dB better than the total
ACLR_TARGET_DB = MER_TARGET_DB + 10                  # [DESIGN DSP-008] adjacent channel 10 dB below the MER target = 38.2 dB


# ============================================================
# 8. SIGNAL GENERATION (03_Signal_Generation, AWG files)
# ============================================================

AWG_RECORD_SYMBOLS = 32_767         # [DESIGN SYS-003] AWG file = 4 PRBS15 bit periods, loops without a jump
