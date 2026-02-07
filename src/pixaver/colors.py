"""Color analysis for pixel art videos."""

import numpy as np
from dataclasses import dataclass


def build_palette(frames: list[np.ndarray], max_colors: int = 256) -> list[tuple[int, int, int]]:
    """Build a color palette from RGB frames.

    If the total number of unique colors is <= max_colors, the palette is exact.
    Otherwise, a median-cut quantization is used.

    Args:
        frames: List of RGB frames (H, W, 3) uint8.
        max_colors: Maximum palette size (1..256).

    Returns:
        Palette as list of (r, g, b) tuples.
    """
    if not frames:
        raise ValueError("frames is empty")
    if max_colors < 1 or max_colors > 256:
        raise ValueError("max_colors must be in 1..256")

    pixels = _collect_pixels(frames)
    unique = np.unique(pixels, axis=0)

    if len(unique) <= max_colors:
        return [tuple(map(int, c)) for c in unique]

    palette = _median_cut_quantize(pixels, max_colors)
    return [tuple(map(int, c)) for c in palette]


def apply_palette(
    frames: list[np.ndarray],
    palette: list[tuple[int, int, int]],
) -> list[np.ndarray]:
    """Map RGB frames to palette indices.

    Args:
        frames: List of RGB frames (H, W, 3) uint8.
        palette: List of (r, g, b) tuples.

    Returns:
        List of indexed frames (H, W) uint8.
    """
    if not frames:
        raise ValueError("frames is empty")
    if not palette:
        raise ValueError("palette is empty")

    pal = np.asarray(palette, dtype=np.int32)
    if pal.shape[0] > 256:
        raise ValueError("palette size must be <= 256")

    indexed_frames: list[np.ndarray] = []
    for frame in frames:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be HxWx3 RGB")

        pixels = frame.reshape(-1, 3).astype(np.int32)
        # Compute squared distances to palette
        # (N, 1, 3) - (1, K, 3) => (N, K, 3)
        diffs = pixels[:, None, :] - pal[None, :, :]
        dists = np.sum(diffs * diffs, axis=2)
        indices = np.argmin(dists, axis=1).astype(np.uint8)
        indexed_frames.append(indices.reshape(frame.shape[0], frame.shape[1]))

    return indexed_frames


def _collect_pixels(frames: list[np.ndarray]) -> np.ndarray:
    pixels = np.concatenate([f.reshape(-1, 3) for f in frames], axis=0)
    if pixels.dtype != np.uint8:
        pixels = pixels.astype(np.uint8, copy=False)
    return pixels


def _median_cut_quantize(pixels: np.ndarray, max_colors: int) -> np.ndarray:
    # Use a deterministic sample if extremely large to keep memory sane.
    if pixels.shape[0] > 1_000_000:
        rng = np.random.default_rng(0)
        idx = rng.choice(pixels.shape[0], size=1_000_000, replace=False)
        pixels = pixels[idx]

    # Each box is a slice of pixels
    boxes = [pixels]

    while len(boxes) < max_colors:
        # Choose box with largest color range
        ranges = [np.ptp(b, axis=0) for b in boxes]
        box_index = int(np.argmax([r.max() for r in ranges]))
        box = boxes.pop(box_index)

        if len(box) == 0:
            break

        # Split along channel with largest range
        channel = int(np.argmax(np.ptp(box, axis=0)))
        box_sorted = box[box[:, channel].argsort()]
        mid = len(box_sorted) // 2

        if mid == 0:
            boxes.append(box_sorted)
            break

        boxes.append(box_sorted[:mid])
        boxes.append(box_sorted[mid:])

    # Compute palette colors as mean of each box
    palette = []
    for box in boxes[:max_colors]:
        if len(box) == 0:
            continue
        color = np.mean(box, axis=0)
        palette.append(np.clip(np.round(color), 0, 255).astype(np.uint8))

    if not palette:
        # Fallback to black if something went wrong
        palette = [np.array([0, 0, 0], dtype=np.uint8)]

    return np.stack(palette, axis=0)


def extract_background(frames_indexed: list[np.ndarray]) -> np.ndarray:
    """Extract background as per-pixel mode from indexed frames.

    Args:
        frames_indexed: List of frames (H, W) uint8 palette indices.

    Returns:
        Background frame (H, W) uint8.
    """
    if not frames_indexed:
        raise ValueError("frames_indexed is empty")

    stack = np.stack(frames_indexed, axis=0)
    if stack.ndim != 3:
        raise ValueError("frames_indexed must be list of HxW arrays")

    # Compute per-pixel mode across time.
    # For each pixel, build histogram of indices and take argmax.
    # Uses bincount on flattened spatial dimension for efficiency.
    t, h, w = stack.shape
    pixels = stack.reshape(t, -1)

    max_index = int(stack.max())
    if max_index < 0 or max_index > 255:
        raise ValueError("palette indices must be in 0..255")

    counts = np.zeros((pixels.shape[1], max_index + 1), dtype=np.int32)
    for i in range(t):
        counts += np.eye(max_index + 1, dtype=np.int32)[pixels[i]]

    background_flat = np.argmax(counts, axis=1).astype(np.uint8)
    return background_flat.reshape(h, w)


@dataclass(frozen=True)
class BlinkingRecord:
    x: int
    y: int
    period: int
    colors: list[int]


def detect_blinking(
    frames_indexed: list[np.ndarray],
    background: np.ndarray,
    min_switches: int = 2,
    max_unique: int = 3,
) -> tuple[np.ndarray, list[BlinkingRecord]]:
    """Detect blinking pixels.

    A blinking pixel is defined as having 2-3 repeating values and
    changing frequently.

    Args:
        frames_indexed: List of frames (H, W) uint8 palette indices.
        background: Background frame (H, W) uint8.
        min_switches: Minimum number of value changes across frames.
        max_unique: Maximum number of unique values (2-3 typical).

    Returns:
        (blinking_mask, records)
    """
    if not frames_indexed:
        raise ValueError("frames_indexed is empty")
    stack = np.stack(frames_indexed, axis=0)
    if stack.ndim != 3:
        raise ValueError("frames_indexed must be list of HxW arrays")
    if background.shape != stack.shape[1:]:
        raise ValueError("background shape mismatch")

    t, h, w = stack.shape
    mask = np.zeros((h, w), dtype=bool)
    records: list[BlinkingRecord] = []

    # Flatten spatial dimensions for iteration
    series = stack.reshape(t, -1)

    for idx in range(series.shape[1]):
        seq = series[:, idx]
        unique_vals = np.unique(seq)
        if len(unique_vals) < 2 or len(unique_vals) > max_unique:
            continue

        switches = int(np.count_nonzero(seq[1:] != seq[:-1]))
        if switches < min_switches:
            continue

        period = _find_repeating_period(seq)
        if period is None:
            # Fallback to unique count as a simple period
            period = len(unique_vals)

        cycle = _extract_cycle(seq, period)

        y = idx // w
        x = idx % w
        mask[y, x] = True
        records.append(
            BlinkingRecord(
                x=int(x),
                y=int(y),
                period=int(period),
                colors=[int(c) for c in cycle],
            )
        )

    return mask, records


def _find_repeating_period(seq: np.ndarray) -> int | None:
    n = len(seq)
    for p in range(2, min(10, n) + 1):
        if n % p != 0:
            continue
        if np.all(seq == np.tile(seq[:p], n // p)):
            return p
    return None


def _extract_cycle(seq: np.ndarray, period: int) -> list[int]:
    cycle = []
    for v in seq[:period]:
        if not cycle or v != cycle[-1]:
            cycle.append(int(v))
    # Remove duplicates while preserving order
    seen = set()
    ordered = []
    for v in cycle:
        if v not in seen:
            ordered.append(v)
            seen.add(v)
    return ordered


def count_unique_colors_in_frame(frame: np.ndarray) -> int:
    """Count unique colors in a single frame.

    Args:
        frame: Frame as numpy array (H, W, C) where C is color channels

    Returns:
        Number of unique colors in the frame
    """
    # Reshape to (num_pixels, num_channels)
    pixels = frame.reshape(-1, frame.shape[-1])

    # Convert to tuples for unique counting
    # Use a view to treat each row as a single item for np.unique
    pixels_view = np.ascontiguousarray(pixels).view(
        np.dtype((np.void, pixels.dtype.itemsize * pixels.shape[1]))
    )

    unique_colors = np.unique(pixels_view)
    return len(unique_colors)


def count_unique_colors_in_video(frames: list[np.ndarray]) -> int:
    """Count unique colors across all frames in video.

    Args:
        frames: List of frames as numpy arrays

    Returns:
        Total number of unique colors in the entire video
    """
    # Collect all unique colors more efficiently
    unique_colors_set = set()

    for frame in frames:
        # Reshape to (num_pixels, num_channels)
        pixels = frame.reshape(-1, frame.shape[-1])

        # Use numpy's unique to get unique colors in this frame first
        pixels_view = np.ascontiguousarray(pixels).view(
            np.dtype((np.void, pixels.dtype.itemsize * pixels.shape[1]))
        )
        unique_in_frame = np.unique(pixels_view)

        # Add to set
        for color in unique_in_frame:
            unique_colors_set.add(bytes(color))

    return len(unique_colors_set)


def find_max_colors_per_frame(frames: list[np.ndarray]) -> int:
    """Find maximum number of unique colors in any single frame.

    Args:
        frames: List of frames as numpy arrays

    Returns:
        Maximum number of unique colors found in one frame
    """
    if not frames:
        return 0

    max_colors = 0
    for frame in frames:
        num_colors = count_unique_colors_in_frame(frame)
        max_colors = max(max_colors, num_colors)

    return max_colors


def get_unique_colors_in_frame(frame: np.ndarray) -> set[bytes]:
    """Get set of unique colors in a frame (for palette-style merging).

    Args:
        frame: Frame as numpy array (H, W, C)

    Returns:
        Set of color bytes (one item per unique color)
    """
    pixels = frame.reshape(-1, frame.shape[-1])
    pixels_view = np.ascontiguousarray(pixels).view(
        np.dtype((np.void, pixels.dtype.itemsize * pixels.shape[1]))
    )
    unique_in_frame = np.unique(pixels_view)
    return {bytes(c) for c in unique_in_frame}
