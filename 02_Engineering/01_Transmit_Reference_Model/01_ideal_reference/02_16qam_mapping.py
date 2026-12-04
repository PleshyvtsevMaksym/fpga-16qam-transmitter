"""01-02 16-QAM mapping: EN 300 429 Fig. 7 with differential coding of the 2 MSBs (cl. 8)."""


# EN 300 429 Fig. 7: symbol bits (Ik, Qk, b1, b0) -> integer point (I, Q)
EN300429_TABLE = {
    # Q = +3
    (1, 0, 1, 1): (-3, 3), (1, 0, 0, 1): (-1, 3), (0, 0, 1, 0): (1, 3), (0, 0, 1, 1): (3, 3),
    # Q = +1
    (1, 0, 1, 0): (-3, 1), (1, 0, 0, 0): (-1, 1), (0, 0, 0, 0): (1, 1), (0, 0, 0, 1): (3, 1),
    # Q = -1
    (1, 1, 0, 1): (-3, -1), (1, 1, 0, 0): (-1, -1), (0, 1, 0, 0): (1, -1), (0, 1, 1, 0): (3, -1),
    # Q = -3
    (1, 1, 1, 1): (-3, -3), (1, 1, 1, 0): (-1, -3), (0, 1, 0, 1): (1, -3), (0, 1, 1, 1): (3, -3),
}


# Input check: whole 4-bit symbols, only 0 and 1
def _check_bits(bits):
    if bits is None:
        raise ValueError("Input bits cannot be None.")
    if len(bits) % 4 != 0:
        raise ValueError("Number of bits must be a multiple of 4.")
    if not all(bit in (0, 1) for bit in bits):
        raise ValueError("Bits must be binary (0 or 1).")


# EN 300 429 cl. 8: the 2 MSBs pick a quadrant rotation relative to the previous symbol
def differential_encode(bits):

    # 1. Input validation
    _check_bits(bits)

    # 2. Boolean expression of cl. 8 for every symbol (start I_-1 = Q_-1 = 0):
    #    I_k = not(A xor B) . (A xor I_k-1) + (A xor B) . (A xor Q_k-1)
    #    Q_k = not(A xor B) . (B xor Q_k-1) + (A xor B) . (B xor I_k-1)
    #    The 2 LSBs pass unchanged.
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


# Encoded bits Ik Qk b1 b0 -> integer I/Q levels from {-3, -1, +1, +3} (Fig. 7 lookup)
def qam16_en300429_mapping(bits):

    # 1. Input validation
    _check_bits(bits)

    # 2. Table lookup per symbol
    i_symbols, q_symbols = [], []
    for index in range(0, len(bits), 4):
        i, q = EN300429_TABLE[tuple(bits[index:index + 4])]
        i_symbols.append(i)
        q_symbols.append(q)

    return i_symbols, q_symbols
