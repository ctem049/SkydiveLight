"""Lossless wire representations. Each reference lives on a single ordered link."""
import zlib

BLOCK = 8192


def encode(data, previous=None):
    """Use unchanged byte ranges even on high-entropy desktop backgrounds."""
    # Sample a few distributed blocks before scanning a whole high-motion frame.
    checkpoints = range(0, len(data) - BLOCK, max(BLOCK, len(data) // 12))
    if (previous is not None and len(data) == len(previous)
            and any(data[i:i+BLOCK] == previous[i:i+BLOCK] for i in checkpoints)):
        spans = []
        raw = bytearray()
        for start in range(0, len(data), BLOCK):
            chunk = data[start:start + BLOCK]
            if chunk != previous[start:start + BLOCK]:
                spans.append(start // BLOCK)
                raw.extend(chunk)
                if len(raw) > len(data) // 3:
                    break
        else:
            if spans:
                return {"blocks": spans, "length": len(raw)}, raw
    # Avoid compressing every byte of noise or already dense images.
    sample = b"".join(data[i:i+512] for i in checkpoints)
    if len(zlib.compress(sample, 1)) < len(sample) * .75:
        packed = zlib.compress(data, 1)
        if len(packed) < len(data) * .9:
            return {"zlib": len(packed)}, packed
    return None, data


def payload_size(ref, size):
    if type(ref) is not dict:
        raise ConnectionError("unknown RGB encoding")
    if ref.keys() == {"zlib"}:
        n = ref["zlib"]
    elif ref.keys() == {"blocks", "length"}:
        blocks = ref["blocks"]
        if (type(blocks) is not list or not blocks or len(blocks) > (size + BLOCK - 1) // BLOCK
                or any(type(i) is not int or i < 0 or i * BLOCK >= size for i in blocks)
                or sorted(set(blocks)) != blocks):
            raise ConnectionError("invalid RGB block order")
        n = ref["length"]
        if n != sum(min(BLOCK, size - i * BLOCK) for i in blocks):
            raise ConnectionError("invalid RGB block size")
    else:
        raise ConnectionError("unknown RGB encoding")
    if type(n) is not int or not 0 < n < size:
        raise ConnectionError("invalid RGB byte count")
    return n


def decode(ref, data, size, previous):
    if "zlib" in ref:
        stream = zlib.decompressobj()
        try:
            output = stream.decompress(data, size + 1)
        except zlib.error as exc:
            raise ConnectionError("invalid compressed RGB") from exc
        if not stream.eof or stream.unused_data or len(output) != size:
            raise ConnectionError("invalid RGB expansion")
        return output
    if previous is None or len(previous) != size:
        raise ConnectionError("missing RGB base")
    output = bytearray(previous)
    for offset, index in enumerate(ref["blocks"]):
        output[index * BLOCK:(index + 1) * BLOCK] = data[offset * BLOCK:(offset + 1) * BLOCK]
    return bytes(output)
