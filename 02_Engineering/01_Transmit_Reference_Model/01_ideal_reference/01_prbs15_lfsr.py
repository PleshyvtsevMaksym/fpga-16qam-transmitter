"""2.2 PRBS15 and LFSR: test bits from a 15-stage linear feedback shift register."""

EN300429_INIT = 0x00A9      # "100101010000000" loaded into stages 1 ... 15 (stage k = bit k - 1)


# Generate PRBS15 bits with a 15-stage LFSR, G(x) = 1 + x^14 + x^15
# Source: [STD] EN 300 429 cl. 7.1, Fig. 3 | [BOOK] Proakis Sec. 12.2-5, Fig. 12.2-19
def prbs15_lfsr(num_bits: int, initial_state: int = EN300429_INIT) -> list[int]:
    # 1. Input validation
    if type(num_bits) is not int or num_bits <= 0:
        raise ValueError("Number of bits must be a positive integer.")

    if type(initial_state) is not int or not (1 <= initial_state < (1 << 15)):
        raise ValueError("Initial state must be an integer from 1 to 32767 (not all zeros).")

    # 2. Load the register
    register = initial_state
    bits = []

    for _ in range(num_bits):

        # 3. Feedback = stage 14 XOR stage 15, eq. (2.5)
        stage_14 = (register >> 13) & 1
        stage_15 = (register >> 14) & 1
        feedback = stage_14 ^ stage_15

        # 4. The feedback bit is also the output bit (EN 300 429 Fig. 3, not inverted)
        bits.append(feedback)

        # 5. Shift by one stage and put the feedback into stage 1
        register = ((register << 1) & 0x7FFF) | feedback

    # Period N = 2^15 - 1 = 32 767 bits, eq. (2.1)
    return bits
