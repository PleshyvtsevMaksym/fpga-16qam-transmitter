"""02-02 NCO: numerically controlled oscillator (DDS) for the IF carrier."""


import numpy as np

from validation import check_below_nyquist, check_integer, check_number


# Generate integer cos/sin carrier samples like the Vivado DDS Compiler
def generate_nco(
    num_samples: int,
    sampling_rate: float,
    frequency: float,
    phase_bits: int,
    lut_address_bits: int,
    amplitude_bits: int
) -> tuple[np.ndarray, np.ndarray, float]:
    # 1. Input validation
    check_integer("Number of samples", num_samples, 1)
    check_integer("Phase bits", phase_bits, 1)
    check_integer("LUT address bits", lut_address_bits, 1)
    check_integer("Amplitude bits", amplitude_bits, 1)

    if lut_address_bits > phase_bits:
        raise ValueError("LUT address width cannot exceed the phase accumulator width.")

    if amplitude_bits < 2:
        raise ValueError("Amplitude width must be at least 2 bits.")

    check_number("Sampling rate", sampling_rate, "positive")

    check_below_nyquist("Frequency", frequency, sampling_rate)

    # 2. Phase increment (tuning word) and the real output frequency
    phase_modulus = 1 << phase_bits
    phase_increment = int(round(frequency / sampling_rate * phase_modulus))
    actual_frequency = phase_increment * sampling_rate / phase_modulus

    # 3. Phase accumulator (wraps around like a P-bit register)
    n = np.arange(num_samples, dtype=np.int64)
    phase = (n * phase_increment) % phase_modulus

    # 4. Phase truncation: only the top A bits address the table
    address = phase >> (phase_bits - lut_address_bits)

    # 5. Lookup tables with B-bit amplitude
    max_code = 2 ** (amplitude_bits - 1) - 1
    table_phase = 2 * np.pi * np.arange(1 << lut_address_bits) / (1 << lut_address_bits)
    cos_table = np.round(np.cos(table_phase) * max_code).astype(np.int64)
    sin_table = np.round(np.sin(table_phase) * max_code).astype(np.int64)

    return cos_table[address], sin_table[address], float(actual_frequency)
