"""2.4 Byte-to-symbol conversion and differential encoding of the two MSBs."""


# Split bytes into 4-bit symbols (MSBs first) and differentially encode the two MSBs Ak, Bk
# Source: [STD] EN 300 429 cl. 8, Fig. 5, Fig. 6 | start state I = Q = 0: own choice
def byte_to_symbol_differential(data_bytes: list[int]) -> list[int]:
    # 1. Input validation
    if data_bytes is None or len(data_bytes) == 0:
        raise ValueError("Input bytes cannot be None or empty.")
    if not all(type(byte) is int and 0 <= byte <= 255 for byte in data_bytes):
        raise ValueError("Bytes must be integers from 0 to 255.")

    # 2. Byte-to-symbol conversion for 16-QAM (m = 4): four MSBs first, then four LSBs
    symbols = []
    for byte in data_bytes:
        symbols.append(byte >> 4)
        symbols.append(byte & 0x0F)

    # 3. Check eq. (2.8): 8 k = n m
    if 8 * len(data_bytes) != len(symbols) * 4:
        raise RuntimeError("Byte-to-symbol conversion does not satisfy 8k = nm.")

    # 4. Differential encoding of Ak, Bk; the two LSBs pass unchanged.
    #    Result per symbol: bits Ik Qk b1 b0 as an integer 0 ... 15
    encoded = []
    i_prev, q_prev = 0, 0
    for symbol in symbols:
        a_k = (symbol >> 3) & 1
        b_k = (symbol >> 2) & 1
        a_xor_b = a_k ^ b_k

        i_k = ((1 - a_xor_b) & (a_k ^ i_prev)) | (a_xor_b & (a_k ^ q_prev))   # eq. (2.9)
        q_k = ((1 - a_xor_b) & (b_k ^ q_prev)) | (a_xor_b & (b_k ^ i_prev))   # eq. (2.10)

        encoded.append((i_k << 3) | (q_k << 2) | (symbol & 0b11))
        i_prev, q_prev = i_k, q_k

    return encoded
