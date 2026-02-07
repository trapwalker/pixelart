# PXSNOW Varint (v1)

## Definition
PXSNOW uses **unsigned 7-bit continuation varints** (protobuf-style).

Each byte encodes 7 data bits. MSB indicates continuation:
- `0b0xxxxxxx` = last byte
- `0b1xxxxxxx` = more bytes follow

Least-significant 7-bit group comes first (little-endian within the varint).

## Constraints
- Only **unsigned** values are supported.
- Encoders must reject negative values.
- Decoders must reject overlong values (more than 5 bytes for 32-bit).

## Examples

| Value | Bytes (hex) |
|------:|-------------|
| 0     | 00          |
| 1     | 01          |
| 127   | 7F          |
| 128   | 80 01       |
| 300   | AC 02       |
| 16384 | 80 80 01    |

## Python Reference Implementation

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

## C Reference Implementation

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
