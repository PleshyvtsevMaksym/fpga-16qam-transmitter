"""01-01b EN 300 429 framing: 188-byte packets with sync bytes around the PRBS15 randomizer (cl. 7.1, Fig. 2b, Fig. 3)."""

from importlib import import_module

prbs15_generator = import_module("01_ideal_reference.01_prbs15_generation").prbs15_generator

PACKET_BYTES = 188          # MPEG-2 transport packet: 1 sync byte + 187 data bytes
GROUP_PACKETS = 8           # the randomizer is reloaded every 8 packets
SYNC_BYTE = 0x47            # sync byte of packets 2 ... 8 of a group
SYNC_BYTE_INVERTED = 0xB8   # inverted sync byte of packet 1 of a group


# Source: [STD] EN 300 429 cl. 7.1, Fig. 2b, Fig. 3 | Req: DEV-001, DEV-002, SYS-003 | Impl: own (no RS(204,188), no interleaver: DESIGN)
def frame_en300429(num_packets: int) -> list[int]:
    """
    Build the EN 300 429 randomized transport stream (cl. 7.1, Fig. 2b, Fig. 3) with an all-zero payload.

    The stream is cut into packets of 188 bytes. Each packet starts with a sync byte, the other 187 bytes carry data.
    Our payload is all zeros, so after randomization every data byte equals the PRBS byte.
    Eight packets form one group. At the start of each group the PRBS register is loaded again with 100101010000000:
        PRBS bits for one group = prbs15_generator(1503 * 8)
    The first packet of a group gets the inverted sync byte B8h, the other seven get 47h.
    During the seven 47h bytes the PRBS keeps running but its output is not used, so 8 PRBS bits are skipped there:
        1503 bytes = 8 * 187 data bytes + 7 skipped sync bytes
    Bytes are sent MSB first. The stream repeats every 8 * 188 = 1504 bytes = 12 032 bits.

    Parameters
    ----------
    num_packets : int
        Number of 188-byte packets, positive; a multiple of 8 gives whole groups.

    Returns
    -------
    list of int
        Stream bits (0 or 1), length num_packets * 188 * 8.
    """

    # 1. Input validation
    if type(num_packets) is not int or num_packets <= 0:
        raise ValueError("Number of packets must be a positive integer.")

    # 2. PRBS of one group (same for every group: the register is reloaded)
    data_bytes = PACKET_BYTES - 1
    group_prbs = prbs15_generator((GROUP_PACKETS * PACKET_BYTES - 1) * 8)

    # 3. Packets: sync byte, then 187 PRBS bytes; the PRBS runs through the 47h sync bytes unused
    stream = []
    position = 0                                  # PRBS bit index inside the group
    for packet in range(num_packets):
        index = packet % GROUP_PACKETS
        if index == 0:
            sync, position = SYNC_BYTE_INVERTED, 0
        else:
            sync = SYNC_BYTE
            position += 8                         # 8 PRBS bits gated off during this sync byte
        stream += [(sync >> (7 - k)) & 1 for k in range(8)]       # MSB first
        stream += group_prbs[position:position + data_bytes * 8]
        position += data_bytes * 8

    return stream
