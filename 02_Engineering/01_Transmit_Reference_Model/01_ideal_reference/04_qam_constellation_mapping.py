"""2.5 QAM and constellation mapping: EN 300 429 16-QAM, quadrant from the MSBs, point from the LSBs."""

import numpy as np

# Point in the first quadrant for the two LSBs b1 b0 (EN 300 429 Fig. 7, quadrant Ik Qk = 00)
FIRST_QUADRANT = {0b00: (1, 1), 0b01: (3, 1), 0b10: (1, 3), 0b11: (3, 3)}

# Number of +90 degree turns for the two MSBs Ik Qk (EN 300 429 Table 1): 00 -> 0, 10 -> pi/2, 11 -> pi, 01 -> 3pi/2
QUADRANT_TURNS = {0b00: 0, 0b10: 1, 0b11: 2, 0b01: 3}


# Map encoded symbols Ik Qk b1 b0 to 16-QAM points a_k = i_k + j q_k
# Source: [STD] EN 300 429 cl. 9, Table 1, Fig. 7 | [BOOK] Proakis Sec. 3.2-3
def qam_constellation_mapping(symbols: list[int]) -> np.ndarray:
    # 1. Input validation
    if symbols is None or len(symbols) == 0:
        raise ValueError("Input symbols cannot be None or empty.")
    if not all(type(symbol) is int and 0 <= symbol <= 15 for symbol in symbols):
        raise ValueError("Symbols must be integers from 0 to 15.")

    points = []
    for symbol in symbols:

        # 2. Two LSBs: point in the first quadrant, levels +1, +3 of eq. (2.12)
        i_k, q_k = FIRST_QUADRANT[symbol & 0b11]

        # 3. Two MSBs: rotate the point into its quadrant, one +90 degree turn = (i, q) -> (-q, i)
        for _ in range(QUADRANT_TURNS[symbol >> 2]):
            i_k, q_k = -q_k, i_k

        # 4. Complex symbol, eq. (2.11)
        points.append(complex(i_k, q_k))

    return np.array(points)
