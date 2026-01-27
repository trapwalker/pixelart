"""Color analysis for pixel art videos."""

import numpy as np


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
