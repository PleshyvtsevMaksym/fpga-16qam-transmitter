"""2.3 Transport packet framing: 8 packets of 188 bytes, sync byte + 187 PRBS bytes, no data randomization."""

from importlib import import_module

from params import PACKET_BYTES, PACKETS_PER_GROUP, PRBS_BYTES_PER_GROUP, SYNC_BYTE, SYNC_BYTE_INVERTED

prbs15_lfsr = import_module("01_ideal_reference.01_prbs15_lfsr").prbs15_lfsr


# Build packet groups: 0xB8 / 0x47 sync byte + 187 PRBS bytes, the LFSR restarts every group
# Source: [STD] EN 300 429 cl. 6, cl. 7.1, Fig. 2b, Fig. 3 | PRBS used as data, no external stream: own choice
def transport_packet_framing(num_groups: int) -> list[int]:
    # 1. Input validation
    if type(num_groups) is not int or num_groups <= 0:
        raise ValueError("Number of packet groups must be a positive integer.")

    stream = []
    for _ in range(num_groups):

        # 2. LFSR from the initial state 100101010000000, runs 1503 bytes, eq. (2.7)
        prbs_bits = prbs15_lfsr(PRBS_BYTES_PER_GROUP * 8)

        # 3. PRBS bits -> bytes, MSB first
        prbs_bytes = []
        for index in range(PRBS_BYTES_PER_GROUP):
            byte = 0
            for bit in prbs_bits[8 * index:8 * index + 8]:
                byte = (byte << 1) | bit
            prbs_bytes.append(byte)

        # 4. Packets: first sync byte inverted (0xB8), the other seven 0x47.
        #    While a 0x47 is sent the LFSR keeps running but its output is not used:
        #    packet p takes PRBS bytes p * 188 ... p * 188 + 186, byte p * 188 + 187 is skipped
        for packet in range(PACKETS_PER_GROUP):
            if packet == 0:
                stream.append(SYNC_BYTE_INVERTED)
            else:
                stream.append(SYNC_BYTE)
            start = packet * PACKET_BYTES
            stream.extend(prbs_bytes[start:start + PACKET_BYTES - 1])

    # N_group = 8 * 188 = 1504 bytes per group, eq. (2.6)
    return stream
