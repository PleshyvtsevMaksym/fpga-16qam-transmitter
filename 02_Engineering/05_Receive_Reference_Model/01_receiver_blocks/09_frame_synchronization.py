"""R9 Frame synchronization: find the EN 300 429 sync bytes and cut the bit stream into packets and groups."""

import numpy as np
from gnuradio import digital

from params import PACKET_BYTES, PACKETS_PER_GROUP, SYNC_BYTE, SYNC_BYTE_INVERTED
from rx_params import SYNC_LOCK_PACKETS

PACKET_BITS = 8 * PACKET_BYTES


# Two Correlate Access Code - Tag blocks: tag "packet_sync" after 0x47 and "group_sync" after 0xB8 (exact match)
# Source: [GR] gnuradio.digital.correlate_access_code_tag_bb | [STD] EN 300 429 cl. 6, Fig. 2b
def sync_byte_correlators():
    packet = digital.correlate_access_code_tag_bb(format(SYNC_BYTE, "08b"), 0, "packet_sync")
    group = digital.correlate_access_code_tag_bb(format(SYNC_BYTE_INVERTED, "08b"), 0, "group_sync")
    return packet, group


# Lock on the sync tags and split the bits into packets of 188 bytes (minimal adapter, see note)
# Note: a single 8-bit sync byte also appears in random data (1 of 256 positions);
#       GNU Radio has no block that checks the 188-byte period, so it is done here on the tag positions.
# Source: [STD] EN 300 429 cl. 6, Fig. 2b (188-byte packets, 0xB8 every 8th) | TR 101 290 Table 5.1 1.1 (5 sync bytes to lock)
def frame_synchronization(bits: np.ndarray, sync_tag_offsets: list[int]) -> dict:
    # 1. Tag offset = first bit after the sync byte -> start bit of the sync byte
    starts = set()
    for offset in sync_tag_offsets:
        starts.add(int(offset) - 8)

    # 2. Lock: first start with SYNC_LOCK_PACKETS sync bytes in a row, one packet apart
    lock_bit = None
    for start in sorted(starts):
        in_a_row = 0
        while start + in_a_row * PACKET_BITS in starts:
            in_a_row += 1
            if in_a_row == SYNC_LOCK_PACKETS:
                break
        if in_a_row == SYNC_LOCK_PACKETS:
            lock_bit = start
            break

    result = {
        "locked": lock_bit is not None,
        "lock_bit": -1 if lock_bit is None else lock_bit,
        "packets": np.zeros((0, PACKET_BYTES), dtype=np.uint8),
        "packet_start_bits": np.zeros(0, dtype=int),
        "packet_sync_ok": np.zeros(0, dtype=bool),
        "group_start_bits": np.zeros(0, dtype=int),
    }
    if lock_bit is None:
        return result

    # 3. From the lock on, one packet every 1504 bits; bits -> bytes, MSB first
    packets = []
    packet_starts = []
    sync_ok = []
    group_starts = []
    start = lock_bit
    while start + PACKET_BITS <= len(bits):
        packet_bits = np.asarray(bits[start:start + PACKET_BITS], dtype=np.uint8)
        packet = np.packbits(packet_bits)
        packets.append(packet)
        packet_starts.append(start)
        sync_ok.append(packet[0] == SYNC_BYTE or packet[0] == SYNC_BYTE_INVERTED)
        if packet[0] == SYNC_BYTE_INVERTED:
            group_starts.append(start)
        start += PACKET_BITS

    result["packets"] = np.array(packets, dtype=np.uint8).reshape(-1, PACKET_BYTES)
    result["packet_start_bits"] = np.array(packet_starts, dtype=int)
    result["packet_sync_ok"] = np.array(sync_ok, dtype=bool)
    result["group_start_bits"] = np.array(group_starts, dtype=int)
    return result
