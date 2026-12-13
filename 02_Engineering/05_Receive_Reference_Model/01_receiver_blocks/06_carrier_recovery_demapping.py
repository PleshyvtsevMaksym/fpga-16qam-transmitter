"""R6 Carrier recovery and demapping: EN 300 429 constellation object + Constellation Receiver."""

from importlib import import_module

import numpy as np
from gnuradio import digital

from params import QAM_ORDER
from rx_params import CARRIER_LOOP_BANDWIDTH, CARRIER_MAX_FREQUENCY

# The receiver uses exactly the transmitter mapping (EN 300 429 Fig. 7, Table 1), not the GNU Radio default 16-QAM
qam_constellation_mapping = import_module("01_ideal_reference").qam_constellation_mapping
symbol_normalization = import_module("01_ideal_reference").symbol_normalization


# Constellation object: point number k = transmitter symbol Ik Qk b1 b0, points at E{|z|^2} = 1
# Source: [STD] EN 300 429 cl. 9, Fig. 7 | [GR] gnuradio.digital.constellation_calcdist
def en300429_constellation():
    # 1. Points of all 16 symbols in symbol-number order, normalized like the transmitter (eq. 2.18)
    points = symbol_normalization(qam_constellation_mapping(list(range(QAM_ORDER))), QAM_ORDER)

    # 2. Empty pre-diff code: the decision is the symbol number itself;
    #    rotational symmetry 4 (90 degree steps), 1 complex dimension
    return digital.constellation_calcdist(
        np.asarray(points).tolist(), [], 4, 1, digital.constellation.POWER_NORMALIZATION)


# Constellation Receiver: decision-directed carrier phase / frequency loop and hard decisions
# Outputs: 0 = symbol number (byte), 1 = phase error, 2 = phase, 3 = frequency, 4 = derotated symbols
# Source: [GR] gnuradio.digital.constellation_receiver_cb
def carrier_recovery_demapping(constellation):
    return digital.constellation_receiver_cb(
        constellation, CARRIER_LOOP_BANDWIDTH, -CARRIER_MAX_FREQUENCY, CARRIER_MAX_FREQUENCY)
