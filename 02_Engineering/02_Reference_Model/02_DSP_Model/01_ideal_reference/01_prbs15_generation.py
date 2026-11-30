"""01-01 PRBS15 generation: bit source as the EN 300 429 randomizer (Xilinx XAPP884 LFSR architecture)."""

EN300429_INIT = 0x00A9      # "100101010000000" loaded into stages 1 ... 15 (stage k = bit k - 1)


# Source: [STD] EN 300 429 cl. 7.1, Fig. 3 | Req: SYS-001, SYS-002, DEV-002, FPGA-001 | Impl: Xilinx XAPP884 (LFSR)
def prbs15_generator(num_bits: int, seed: int = EN300429_INIT) -> list[int]:
    """
    Generate PRBS15 bits with a 15-bit Fibonacci LFSR, as in EN 300 429 cl. 7.1, Fig. 3.

    Each clock the feedback is stage 15 XOR stage 14, i.e. the polynomial:
        P(x) = 1 + x^14 + x^15
    The feedback goes into stage 1 and is also the output bit (not inverted).
    The register starts from the EN 300 429 load sequence "100101010000000"
    in stages 1 ... 15; stage k is bit k - 1 of the register, so:
        seed = 0b000000010101001 = 0x00A9
    The first output bytes are then 0x03, 0xF6, 0x08, 0x34 (the DVB randomizer
    sequence). The sequence repeats after 2^15 - 1 = 32767 bits.

    Parameters
    ----------
    num_bits : int
        Number of output bits.
    seed : int, optional
        Initial non-zero register state, 1 to 32767 (stage k = bit k - 1);
        default EN 300 429 load sequence 0x00A9.

    Returns
    -------
    list of int
        Generated bits (0 or 1).
    """

    # 1. Input validation
    if type(num_bits) is not int or num_bits <= 0:
        raise ValueError("Number of bits must be a positive integer.")

    if type(seed) is not int or not (1 <= seed < (1 << 15)):
        raise ValueError("Seed must be an integer from 1 to 32767.")

    # 2. LFSR initialization
    register = seed
    output_bits = []

    for _ in range(num_bits):

        # 3. Read feedback taps (stages 14 and 15)
        bit_14 = (register >> 13) & 1
        bit_15 = (register >> 14) & 1

        # 4. Calculate feedback using XOR
        feedback = bit_14 ^ bit_15

        # 5. Output bit = feedback (EN 300 429, not inverted)
        output_bits.append(feedback)

        # 6. Shift left and insert feedback into stage 1
        register = ((register << 1) & 0x7FFF) | feedback

    return output_bits
