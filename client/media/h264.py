"""Optional adapter for native encoders returning length-prefixed H.264 NALs."""

_START = b"\0\0\0\1"
_LIMIT = 12 * 1024 * 1024


def annex_b(sample: bytes, *, length_size=4, parameter_sets=(), restart=False) -> bytes:
    """Convert ONE access unit. Pass the active raw SPS/PPS from the same encoder."""
    if type(length_size) is not int or length_size not in (1, 2, 4) or not 0 < len(sample) <= _LIMIT:
        raise ValueError("invalid length-prefixed sample")
    pos, units, kinds = 0, [], set()
    while pos < len(sample):
        if pos + length_size > len(sample):
            raise ValueError("truncated NAL length")
        size = int.from_bytes(sample[pos:pos + length_size], "big")
        pos += length_size
        if not size or pos + size > len(sample) or len(units) >= 4096:
            raise ValueError("invalid NAL size or count")
        unit = memoryview(sample)[pos:pos + size]
        kind = unit[0] & 31
        if unit[0] & 128 or not 0 < kind < 24:
            raise ValueError("expected a single H.264 NAL")
        kinds.add(kind)
        units.append(unit)
        pos += size
    if not kinds & {1, 5} or restart and 5 not in kinds:
        raise ValueError("expected a picture, IDR required on restart")
    if 5 in kinds and not {7, 8} <= kinds:
        # Never splice one stale parameter set into a different configuration.
        if kinds & {7, 8} or len(parameter_sets) != 2 or any(
                not u or u[0] & 128 or u[0] & 31 != expected
                for u, expected in zip(parameter_sets, (7, 8))):
            raise ValueError("IDR requires matching SPS and PPS")
        first = int(units[0][0] & 31 == 9)  # Preserve a leading access unit delimiter.
        units[first:first] = parameter_sets
    if sum(len(unit) + 4 for unit in units) > _LIMIT:
        raise ValueError("access unit exceeds transport limit")
    return _START + _START.join(units)
