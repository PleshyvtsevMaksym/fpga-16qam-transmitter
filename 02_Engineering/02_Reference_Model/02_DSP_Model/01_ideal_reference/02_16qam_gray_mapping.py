"""01-02 16-QAM mapping: EN 300 429 map with differential coding (baseline) and per-axis Gray map (comparison)."""


# Gray code per axis: neighbouring levels differ in exactly one bit
AMPLITUDE_TABLE = {
    (0, 0): -3,
    (0, 1): -1,
    (1, 1):  1,
    (1, 0):  3,
}

REVERSE_AMPLITUDE_TABLE = {
    -3: (0, 0),
    -1: (0, 1),
     1: (1, 1),
     3: (1, 0),
}


# Source: [DESIGN] per-axis Gray map, comparison only (baseline uses EN 300 429 Fig. 7) | Book: Proakis
def qam16_gray_mapping(bits):
    """
    Map a bitstream to integer 16-QAM I/Q symbols with Gray coding.

    Every 4 bits form one symbol: the first two pick the I level, the next two
    the Q level, each from {-3, -1, +1, +3}. Neighbouring levels differ in one bit.

    Parameters
    ----------
    bits : sequence of int
        Bits (0 or 1); the length must be a multiple of 4.

    Returns
    -------
    i_symbols : list of int
        In-phase levels from {-3, -1, +1, +3}.
    q_symbols : list of int
        Quadrature levels from {-3, -1, +1, +3}.
    """

    # 1. Input validation
    if bits is None:
        raise ValueError("Input bits cannot be None.")

    if len(bits) % 4 != 0:
        raise ValueError("Number of bits must be a multiple of 4.")

    if not all(bit in (0, 1) for bit in bits):
        raise ValueError("Bits must be binary (0 or 1).")

    # 2. Map every 4-bit group to one I level and one Q level
    i_symbols = []
    q_symbols = []

    for index in range(0, len(bits), 4):
        chunk = bits[index:index + 4]

        i_symbols.append(AMPLITUDE_TABLE[tuple(chunk[:2])])
        q_symbols.append(AMPLITUDE_TABLE[tuple(chunk[2:])])

    return i_symbols, q_symbols


# Source: [DESIGN] inverse of qam16_gray_mapping (comparison only)
def qam16_gray_demapping(i_symbols, q_symbols):
    """
    Recover bits from ideal integer I/Q symbols (inverse of the mapping).

    Exact table lookup, not a decision device: noisy or scaled samples
    must be rounded to the nearest valid level first.

    Parameters
    ----------
    i_symbols : sequence of int
        In-phase levels from {-3, -1, +1, +3}.
    q_symbols : sequence of int
        Quadrature levels from {-3, -1, +1, +3}.

    Returns
    -------
    list of int
        Recovered bits, 4 per symbol (2 from I, then 2 from Q).
    """

    # 1. Input validation
    if i_symbols is None or q_symbols is None:
        raise ValueError("I and Q symbols cannot be None.")

    if len(i_symbols) != len(q_symbols):
        raise ValueError("I and Q symbols must have the same length.")

    if not all(
        symbol in REVERSE_AMPLITUDE_TABLE
        for symbols in (i_symbols, q_symbols)
        for symbol in symbols
    ):
        raise ValueError("Invalid I/Q amplitude detected.")

    # 2. Look up the bit pairs of every I/Q level
    recovered_bits = []

    for i, q in zip(i_symbols, q_symbols):
        recovered_bits.extend(REVERSE_AMPLITUDE_TABLE[i])
        recovered_bits.extend(REVERSE_AMPLITUDE_TABLE[q])

    return recovered_bits


# ------------------------------------------------------------------ EN 300 429 (baseline)

# EN 300 429 Fig. 7, 16-QAM: symbol bits (Ik, Qk, b1, b0) -> (I, Q).
# Quadrant 1 (Ik Qk = 00); quadrants 2, 3, 4 (MSBs 10, 11, 01) are quadrant 1
# rotated by +pi/2, +pi, +3pi/2 with the LSBs rotated along (Table 1).
EN300429_TABLE = {}
for _q, _row in zip((3, 1, -1, -3), ("1011 1001 0010 0011", "1010 1000 0000 0001",
                                     "1101 1100 0100 0110", "1111 1110 0101 0111")):
    for _i, _label in zip((-3, -1, 1, 3), _row.split()):
        EN300429_TABLE[tuple(int(b) for b in _label)] = (_i, _q)
REVERSE_EN300429_TABLE = {point: label for label, point in EN300429_TABLE.items()}

# Quadrant index of the two MSBs (Ik, Qk) in +pi/2 steps (Table 1)
_QUADRANT = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
_ROTATION_BITS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}


# Source: [DESIGN] input check (own)
def _check_bits(bits):
    if bits is None:
        raise ValueError("Input bits cannot be None.")
    if len(bits) % 4 != 0:
        raise ValueError("Number of bits must be a multiple of 4.")
    if not all(bit in (0, 1) for bit in bits):
        raise ValueError("Bits must be binary (0 or 1).")


# Source: [STD] EN 300 429 cl. 8 (differential coding of the 2 MSBs) | Req: SYS-005, FPGA-002
def differential_encode(bits):
    """
    Differentially encode the two MSBs of every 4-bit symbol (EN 300 429 cl. 8).

    The first two bits of a symbol (A_k, B_k) do not pick the quadrant
    directly. They pick a rotation relative to the previous quadrant, so a
    receiver that is off by a multiple of 90 degrees still gets the bits:
        I_k = not(A_k xor B_k) . (A_k xor I_k-1) + (A_k xor B_k) . (A_k xor Q_k-1)
        Q_k = not(A_k xor B_k) . (B_k xor Q_k-1) + (A_k xor B_k) . (B_k xor I_k-1)
    This is the same as rotating the quadrant by A_k B_k = 00: 0, 10: +pi/2,
    11: +pi, 01: +3pi/2. The two LSBs pass unchanged. The encoder starts
    from I_-1 = Q_-1 = 0 (the standard does not fix it).

    Parameters
    ----------
    bits : sequence of int
        Bits (0 or 1), 4 per symbol, first bit = A_k (MSB).

    Returns
    -------
    list of int
        Encoded bits Ik Qk b1 b0 per symbol, same length.
    """

    # 1. Input validation
    _check_bits(bits)

    # 2. Boolean expression of cl. 8 for every symbol
    encoded = []
    i_prev, q_prev = 0, 0
    for index in range(0, len(bits), 4):
        a, b, b1, b0 = bits[index:index + 4]
        x = a ^ b
        i_k = ((1 - x) & (a ^ i_prev)) | (x & (a ^ q_prev))
        q_k = ((1 - x) & (b ^ q_prev)) | (x & (b ^ i_prev))
        encoded.extend((i_k, q_k, b1, b0))
        i_prev, q_prev = i_k, q_k

    return encoded


# Source: [STD] EN 300 429 cl. 8 (receiver side) | Req: SYS-005
def differential_decode(bits):
    """
    Undo the differential coding of the two MSBs (receiver side of EN 300 429 cl. 8).

    The rotation from the previous quadrant to the current one gives the
    original MSBs back; a constant 90-degree error of the receiver cancels:
        rotation = (quadrant_k - quadrant_k-1) mod 4,  0 -> 00, 1 -> 10, 2 -> 11, 3 -> 01
    The decoder starts from I_-1 = Q_-1 = 0 like the encoder.

    Parameters
    ----------
    bits : sequence of int
        Received bits Ik Qk b1 b0 per symbol.

    Returns
    -------
    list of int
        Decoded bits A_k B_k b1 b0 per symbol, same length.
    """

    # 1. Input validation
    _check_bits(bits)

    # 2. Rotation between consecutive quadrants
    decoded = []
    previous = 0
    for index in range(0, len(bits), 4):
        i_k, q_k, b1, b0 = bits[index:index + 4]
        quadrant = _QUADRANT[(i_k, q_k)]
        decoded.extend((*_ROTATION_BITS[(quadrant - previous) % 4], b1, b0))
        previous = quadrant

    return decoded


# Source: [STD] EN 300 429 cl. 9, Fig. 7 / Table 1 | Req: SYS-005, FPGA-002
def qam16_en300429_mapping(bits):
    """
    Map 4-bit symbols to integer 16-QAM I/Q levels with the EN 300 429 constellation (Fig. 7).

    The two MSBs Ik Qk pick the quadrant (00 = 1, 10 = 2, 11 = 3, 01 = 4), the
    two LSBs pick the point inside it; quadrants 2 ... 4 are quadrant 1
    rotated by +pi/2, +pi, +3pi/2 (Table 1). The input must already be
    differentially encoded (differential_encode).

    Parameters
    ----------
    bits : sequence of int
        Bits Ik Qk b1 b0 per symbol; the length must be a multiple of 4.

    Returns
    -------
    i_symbols : list of int
        In-phase levels from {-3, -1, +1, +3}.
    q_symbols : list of int
        Quadrature levels from {-3, -1, +1, +3}.
    """

    # 1. Input validation
    _check_bits(bits)

    # 2. Table lookup per symbol
    i_symbols, q_symbols = [], []
    for index in range(0, len(bits), 4):
        i, q = EN300429_TABLE[tuple(bits[index:index + 4])]
        i_symbols.append(i)
        q_symbols.append(q)

    return i_symbols, q_symbols


# Source: [STD] EN 300 429 Fig. 7 (inverse map) | Req: SYS-005
def qam16_en300429_demapping(i_symbols, q_symbols):
    """
    Recover the bits Ik Qk b1 b0 from ideal integer I/Q levels (inverse of the EN 300 429 map).

    Exact table lookup, not a decision device: noisy or scaled samples must be
    rounded to the nearest valid level first. Apply differential_decode
    afterwards to get the original bits.

    Parameters
    ----------
    i_symbols : sequence of int
        In-phase levels from {-3, -1, +1, +3}.
    q_symbols : sequence of int
        Quadrature levels from {-3, -1, +1, +3}.

    Returns
    -------
    list of int
        Bits, 4 per symbol (Ik, Qk, b1, b0).
    """

    # 1. Input validation
    if i_symbols is None or q_symbols is None:
        raise ValueError("I and Q symbols cannot be None.")
    if len(i_symbols) != len(q_symbols):
        raise ValueError("I and Q symbols must have the same length.")
    if not all((i, q) in REVERSE_EN300429_TABLE for i, q in zip(i_symbols, q_symbols)):
        raise ValueError("Invalid I/Q amplitude detected.")

    # 2. Look up the 4 bits of every point
    recovered_bits = []
    for i, q in zip(i_symbols, q_symbols):
        recovered_bits.extend(REVERSE_EN300429_TABLE[(i, q)])

    return recovered_bits
