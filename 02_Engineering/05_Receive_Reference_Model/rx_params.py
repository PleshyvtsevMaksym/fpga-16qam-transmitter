"""Receiver settings of the GNU Radio receive reference model (values only).

Signal values (symbol rate, IF, roll-off, sync bytes, ...) are NOT repeated here:
the receiver imports them from 01_Transmit_Reference_Model/params.py.
Only settings that exist in the receiver alone are listed below.
The first bracket of each comment says where the value comes from (same tags as params.py).
"""

import math


# ============================================================
# 1. DIGITAL DOWN-CONVERSION (Frequency Xlating FIR Filter)
# ============================================================

RX_MIN_SAMPLES_PER_SYMBOL = 4      # [DESIGN] DDC decimates as far as possible but keeps >= 4 samples per symbol for Symbol Sync
DDC_FILTER_GAIN = 2.0              # [DERIVED] real IF -> complex baseband halves the amplitude, gain 2 restores it (Proakis eq. 2.1-12)


# ============================================================
# 2. GAIN CONTROL (AGC2)
# ============================================================

AGC_RATE = 1e-3                    # [DESIGN, tuned on the ideal reference 2026-12-13] attack = decay rate; settles in ~3000 symbols
AGC_REFERENCE = 0.91               # [DESIGN, calibrated on the ideal reference 2026-12-13] mean |sample| after AGC that gives E{|z|^2} = 1 at the symbol instants (RC pulse, a = 0.15)


# ============================================================
# 3. SYMBOL SYNCHRONIZATION (Symbol Sync)
# ============================================================

TIMING_LOOP_BANDWIDTH = 0.002      # [DESIGN, tuned 2026-12-13] normalized loop bandwidth of the timing PLL; settles in ~4000 symbols, residual EVM ~0.5 %
TIMING_DAMPING = 1.0               # [DESIGN] critically damped loop (GNU Radio Symbol Sync default)
TIMING_MAX_DEVIATION = 1.5         # [DESIGN] max. deviation from the nominal samples per symbol (GNU Radio Symbol Sync default)


# ============================================================
# 4. CARRIER RECOVERY AND DEMAPPING (Constellation Receiver)
# ============================================================

CARRIER_LOOP_BANDWIDTH = 2 * math.pi / 400   # [DESIGN, tuned 2026-12-13] carrier loop bandwidth, rad per symbol; lower than the GNU Radio tutorial 2 pi / 100 for 16-QAM
CARRIER_MAX_FREQUENCY = 0.05       # [DESIGN] +-0.05 rad per symbol = +-8 kHz at 1 MBd, covers instrument clock offsets


# ============================================================
# 5. FRAME SYNCHRONIZATION
# ============================================================

SYNC_LOCK_PACKETS = 5              # [STD TR 101 290 Table 5.1, 1.1 TS_sync_loss] sync acquired after 5 correct sync bytes in a row (hysteresis; check note in 03_References)
