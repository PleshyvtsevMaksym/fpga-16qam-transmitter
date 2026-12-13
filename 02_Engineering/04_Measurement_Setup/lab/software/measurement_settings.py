"""Settings of the virtual instruments; the same values are set on the lab instruments."""

import params

SPECTRUM_RBW_HZ = 10e3                     # [LAB] spectrum analyzer resolution bandwidth, Hz
VSA_RRC_ROLLOFF = params.RRC_ROLLOFF       # [STD EN 300 429 cl. 9] receive filter = matched SRRC, roll-off 0.15
VSA_RRC_SPAN = params.RRC_SPAN             # [DERIVED] same span as the transmit RRC, symbols

RF_CHANNEL_BW_HZ = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE        # [STD TR 101 290] signal power in (1 + a) Rs = 1.15 MHz
RF_CHANNEL_SPACING_HZ = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE   # [DESIGN DSP-007, from EN 300 429 Annex B] edge to edge = 1.15 MHz
RF_HARMONIC_ORDERS = [2, 3]                # [DESIGN] harmonics of fc reported in dBc
RF_SPURIOUS_START_HZ = 1e6                 # [ASSUMPTION] spur search starts 1 MHz above DC

# Analysis settings of the measurement groups
SPECTRUM_PLOT_MAX_HZ = 60e6                # [DESIGN] wideband plots up to 60 MHz: DAC images at 45 / 55 MHz visible
SPECTRUM_ZOOM_HZ = 3e6                     # [DESIGN] channel plot: carrier +- 3 MHz
OBW_FRACTION = 0.99                        # [ASSUMPTION] occupied bandwidth = band holding 99 % of the power
OBW_SEARCH_HZ = 3 * RF_CHANNEL_BW_HZ       # [DESIGN] band around the carrier searched for the 99 %
EYE_TRACES = 300                           # [DESIGN] symbols drawn per eye diagram
EYE_POINTS_PER_SYMBOL = 32                 # [DESIGN] eye time resolution
AWGN_ES_N0_DB = [4, 6, 8, 10, 12, 14, 16, 18, 20]   # [DESIGN] BER sweep, Es/N0 in dB
AWGN_REPEATS = 20                          # [DESIGN] noise draws per Es/N0 point (8192 symbols each)
AWGN_SEED = 7                              # [SIM] same noise on every run
MONTE_CARLO_RUNS = 500                     # [DESIGN] LC filter tolerance runs per candidate
MONTE_CARLO_SEED = 11                      # [SIM] same draws on every run
