# Sparse bitplane stream

CUDA, HIP and CPU use the same little-endian format. A transform archive
has a 32-byte header. Byte zero has tag `0x98` in bits 7–3. Bits 2, 1 and 0
select FP64, packed pointwise repairs and dyadic lifting respectively. Bytes
1–3 contain the XY and Z level counts and the reorder depth. The header
also contains the repair byte count (offset 4), binary64 quantum (8),
lossless stream length (16), repair count (24) and outlier count (28).
See [Blob.hpp](../common/format/Blob.hpp) for exact field types. Constant records
have a separate tag and no additional sections.

## Directory and chunk payloads

The magnitude/sign stream begins at byte 32. It partitions the Morton-ordered
sequence into chunks of 8,192 unsigned 16-bit magnitudes, then into groups
of 16 chunks. The last chunk or group can be partial.

1. A directory holds one little-endian 32-bit offset per group, relative to
   the end of the directory. An empty group uses `UINT32_MAX` and has no body.
2. Each nonempty group starts with a 16-bit chunk mask. One 24-bit record
   follows per set bit, in increasing chunk order. The low 14 bits give
   the magnitude byte count. Code `0x3fff` means raw magnitudes. The upper
   10 bits give the sign byte count, with zero representing 1,024 bytes.
3. The records are followed by the active chunks in order. Each chunk
   contains its magnitudes followed by one sign bit per nonzero value, in
   sample order, least significant bit first. A set bit indicates negative.
   Unused high bits in the last sign byte are zero.

## Coded magnitudes

A 32-bit mask identifies active 256-sample tiles. A four-bit width minus
one follows for each active tile, packed low nibble first and padded to
a byte. Each tile contributes that many bitplanes in ascending order.
Values outside a partial tile are zero. A plane consists of 32 bytes,
one bit per magnitude. Each byte covers eight consecutive samples.

The next part contains two-bit tags for all planes followed immediately
by one two-bit side code per tag 2. This combined sequence is padded to
a byte. All descriptors follow in order, then all literals.

| Tag | Descriptor | Literals |
|---|---|---|
| 0 | None | None, all zero |
| 1 | None | 32 original bytes |
| 2 | 16-bit short descriptor | Selected bytes or a repeated-bit mask |
| 3 | 32-bit byte occupancy mask | Selected bytes |

For tag 2, side codes 0 and 1 place the 16-bit descriptor in the low
or high half of the byte mask. Code 3 repeats it in both halves.
Code 2 stores two byte positions in the descriptor. Its reserved value
`0x8000` consumes a 32-bit literal mask whose set bits each expand to
`0xff`. Ordinary selected bytes appear in ascending position order.

Encoding uses fixed rules. A nonzero plane with at least 28 occupied
bytes is stored verbatim. The repeated-bit form covers 5–27 occupied bytes
when all are `0xff`. Other planes use a short descriptor when possible
and the full byte mask otherwise. A chunk whose coded magnitudes would
reach the raw length or the reserved length code uses raw storage.

## Pointwise repairs

Native repairs form one eight-byte-aligned section. The 32-bit indices
are followed by the original residuals. FP32 needs no padding. For FP64,
an odd index count requires four zero bytes before the first residual.
The header counts only the residual bytes in native mode.

Packed repairs start with one little-endian 32-bit offset per group of
up to 128 repairs. Offsets are relative to the beginning of the repair
section. Each group starts on a four-byte boundary and contains

- the first sample index (four bytes), followed by one byte each for
  gap width, residual width, shift and a reserved zero
- the bitwise AND of all unsigned residual magnitudes (four or eight bytes)
- the successive index differences minus one, packed at the group gap width
- one token per residual, packed at the group residual width

Both streams start at byte boundaries and use least-significant bits first.
A token contains the sign in bit zero and the magnitude XOR the group base,
shifted right by the number of shared low bits, in the remaining bits. The
decoder restores the original floating-point bit pattern before subtraction.
Group padding is zero. There is no residual quantization step.

## Reader contract

The outer archive aligns each section to eight bytes. The lossless
stream is followed by the repair section and the quantization outlier
section. The latter contains two contiguous arrays of 32-bit words,
indices first and values second, with no padding between them.

The header tag remains `0x98`. Earlier writers padded each array to eight
bytes. A file with that extra padding (an odd native FP32 repair count or
an odd outlier count) needs its matching reader. Readers check the total
archive size before decoding.

The caller supplies the shape and sample type. The CLI checks the
directory, descriptors, literal extents, sign counts and repair/outlier
bounds before device decode. See [Archive.hpp](../common/format/Archive.hpp)
and [Bitplanes.hpp](../common/format/Bitplanes.hpp).
