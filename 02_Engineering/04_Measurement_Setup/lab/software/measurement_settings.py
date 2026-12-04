"""Settings of the virtual instruments; the same values are set on the lab instruments."""

import params

SPECTRUM_RBW_HZ = 10e3                     # [LAB] spectrum analyzer resolution bandwidth, Hz
VSA_RRC_ROLLOFF = params.RRC_ROLLOFF       # [STD EN 300 429 cl. 9] receive filter = matched SRRC, roll-off 0.15
VSA_RRC_SPAN = params.RRC_SPAN             # [DERIVED] same span as the transmit RRC, symbols

RF_CHANNEL_BW_HZ = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE        # [STD TR 101 290] signal power in (1 + a) Rs = 1.15 MHz
RF_CHANNEL_SPACING_HZ = (1 + params.RRC_ROLLOFF) * params.SYMBOL_RATE   # [DESIGN DSP-007, from EN 300 429 Annex B] edge to edge = 1.15 MHz
RF_HARMONIC_ORDERS = [2, 3]                # [DESIGN] harmonics of fc reported in dBc
RF_SPURIOUS_START_HZ = 1e6                 # [ASSUMPTION] spur search starts 1 MHz above DC
