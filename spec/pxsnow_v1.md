# PXSNOW v1 — Binary Format Specification

## Overview
PXSNOW is a compact container for pixel-art snow animation.
Pipeline: encoder (Python desktop) → `.pxsnow` → decoder (ESP32 C++) or browser (JS).

**Endian:** All fixed-width integers are **little-endian**.

**Coordinate system:** `(0,0)` is top-left. `x` increases right, `y` increases вниз.

**Palette:** `palette_size` is `u8`, so maximum 256 colors (0–255). `color_index` is `u8`.

**Palette entry format (v1):** RGB565 only.

---

## File Layout

```
+--------------------+
| Header             |
+--------------------+
| Palette            |
+--------------------+
| Background Block   |
+--------------------+
| Blinking Records   |
+--------------------+
| Frame Stream       |
+--------------------+
```

---

## Header

| Offset | Size | Type | Name            | Description |
|--------|------|------|-----------------|-------------|
| 0x00   | 8    | bytes| magic           | ASCII `"PXSNOW1"` + 1 zero byte (`0x00`) to make 8 bytes total. Required. |
| 0x08   | 2    | u16  | width           | Frame width in pixels. |
| 0x0A   | 2    | u16  | height          | Frame height in pixels. |
| 0x0C   | 1    | u8   | fps             | Frames per second. |
| 0x0D   | 1    | u8   | palette_size    | Number of palette entries. |
| 0x0E   | 4    | u32  | background_size | Byte length of encoded `background_data`. |
| 0x12   | 2    | u16  | blinking_count  | Number of blinking records. |

**Note:** Header is fixed-size: 0x14 bytes.

---

## Palette

`palette_size` entries, each entry is:

- **RGB565:** `u16` packed as `rrrrrggggggbbbbb`.

Palette block length:

```
palette_size * 2 bytes   (RGB565)
```

---

## Background Block

Background is encoded with RLE (Run-Length Encoding) over palette indices.
`background_size` is the exact byte length of the encoded stream.

**Encoded stream layout:** repeat until full background is reconstructed:

| Field        | Type   | Description |
|--------------|--------|-------------|
| run_length   | varint | Number of pixels in the run. Must be > 0. |
| color_index  | u8     | Palette index for the run. |

Pixels are stored in row-major order: `y` from 0..H-1, for each row `x` from 0..W-1.
Decoder must consume exactly `background_size` bytes and must reconstruct exactly `width * height` pixels.

---

## Blinking Records

There are `blinking_count` records. Each record describes a pixel that cycles through colors.
No phase/offset is stored; the cycle starts at frame 0.

**Record layout:**

| Field        | Type   | Description |
|--------------|--------|-------------|
| x            | varint | X coordinate. |
| y            | varint | Y coordinate. |
| period       | u8     | Cycle length in frames (e.g. 2, 3, 4). |
| color_count  | u8     | Number of colors in cycle (2–3 typical). |
| colors[]     | u8[]   | `color_count` palette indices. |

Decoders must apply blinking **on top of background**, and must ignore these pixels in snow layer updates.
Blinked colors may include the background color.

---

## Frame Stream

Frames are stored sequentially until EOF. There is no explicit end marker. Each frame begins with `frame_size` to allow skipping.

**Frame block layout:**

| Field      | Type   | Description |
|------------|--------|-------------|
| frame_size | varint | Byte length of the remaining frame payload (from `flags` to end). Must be > 0. |
| flags      | u8     | Frame flags. |
| payload    | bytes  | See below. |

### Flags

| Bit | Name   | Meaning |
|-----|--------|---------|
| 0   | SHIFT  | If set, payload begins with `dx`, `dy` to shift previous snow mask. |
| 1-7 | —      | Reserved, must be 0. |

### Payload

If `flags & SHIFT`:

| Field | Type | Description |
|-------|------|-------------|
| dx    | i8   | X shift applied to previous snow mask. |
| dy    | i8   | Y shift applied to previous snow mask. |

Then, apply `removed` and `added` operations relative to the (shifted) previous snow mask.

After optional SHIFT:

| Field         | Type   | Description |
|---------------|--------|-------------|
| removed_count | varint | Number of removed pixels. |
| removed[]     | coords | `removed_count` coordinate pairs (x,y). |
| added_count   | varint | Number of added pixels. |
| added[]       | coords + color | `added_count` tuples (x,y,color_index). |

### Coords Encoding

`coords` is a pair of unsigned varints:

| Field | Type   | Description |
|-------|--------|-------------|
| x     | varint | X coordinate, 0..width-1. |
| y     | varint | Y coordinate, 0..height-1. |

`added[]` tuple:

| Field       | Type | Description |
|-------------|------|-------------|
| x           | varint | X coordinate. |
| y           | varint | Y coordinate. |
| color_index | u8     | Palette index. |

---

## Varint Encoding (7-bit continuation)

Varint is **unsigned** and uses 7-bit groups with MSB as continuation (protobuf-style).

Each byte: `0b0xxxxxxx` is last byte, `0b1xxxxxxx` means more bytes follow.
Least significant 7 bits come first.

### Python reference implementation

```python
# pxsnow varint (unsigned)

def read_varint(buf, offset=0):
    value = 0
    shift = 0
    i = offset
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return value, i
        shift += 7
        if shift > 35:
            raise ValueError("varint too long")


def write_varint(value):
    if value < 0:
        raise ValueError("varint is unsigned")
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)
```

### C reference implementation

```c
// pxsnow varint (unsigned)

uint32_t read_varint(const uint8_t *buf, size_t *io_offset) {
    uint32_t value = 0;
    uint8_t shift = 0;
    size_t i = *io_offset;
    while (1) {
        uint8_t b = buf[i++];
        value |= (uint32_t)(b & 0x7F) << shift;
        if ((b & 0x80) == 0) break;
        shift += 7;
        if (shift > 28) {
            // error: too long
            break;
        }
    }
    *io_offset = i;
    return value;
}

size_t write_varint(uint32_t value, uint8_t *out) {
    size_t n = 0;
    while (1) {
        uint8_t b = (uint8_t)(value & 0x7F);
        value >>= 7;
        if (value) {
            out[n++] = b | 0x80;
        } else {
            out[n++] = b;
            break;
        }
    }
    return n;
}
```

---

## Validation Rules (v1)

- `magic` must be `PXSNOW1\0`.
- `width`, `height` > 0.
- `palette_size` in 1..256.
- `background_size` must match the encoded background length.
- `frame_size` must match the actual payload length for each frame.
- All coordinates must be within bounds.
- `removed` and `added` coords may be arbitrary order; duplicates are allowed but should be avoided by encoder.
- If `flags & SHIFT`, shifting outside bounds is clipped (out-of-bounds pixels are discarded).
