"""Real resolution detection for pixel art videos."""

import numpy as np


def find_grid_cell_size(frame: np.ndarray) -> int:
    """Find the minimum grid cell size where each cell contains only one color.

    This detects the 'pixel size' in upscaled pixel art by finding the smallest
    grid where each cell is uniformly colored.

    Args:
        frame: Frame as numpy array (H, W, C)

    Returns:
        Size of one cell in pixels (e.g., 10 means 10x10 pixel cells)
    """
    height, width = frame.shape[:2]

    # Get common divisors of both width and height
    candidate_sizes = _get_common_divisors(width, height)

    # Test each candidate size
    for cell_size in candidate_sizes:
        if _is_valid_grid_size(frame, cell_size):
            return cell_size

    # If no grid found, the image is already at native resolution
    return 1


def _get_common_divisors(width: int, height: int) -> list[int]:
    """Get common divisors of width and height, sorted ascending.

    Prioritizes powers of 2 and common scaling factors.

    Args:
        width: Image width
        height: Image height

    Returns:
        Sorted list of common divisors
    """
    import math

    gcd = math.gcd(width, height)

    # Find all divisors of GCD
    divisors = []
    for i in range(1, int(math.sqrt(gcd)) + 1):
        if gcd % i == 0:
            divisors.append(i)
            if i != gcd // i:
                divisors.append(gcd // i)

    divisors.sort()
    return divisors


def _is_valid_grid_size(frame: np.ndarray, cell_size: int) -> bool:
    """Check if a frame can be represented as a grid with given cell size.

    Args:
        frame: Frame as numpy array (H, W, C)
        cell_size: Size of cells to test

    Returns:
        True if all cells are uniformly colored
    """
    height, width = frame.shape[:2]

    # Grid must divide evenly
    if height % cell_size != 0 or width % cell_size != 0:
        return False

    grid_height = height // cell_size
    grid_width = width // cell_size

    # Check each cell
    for row in range(grid_height):
        for col in range(grid_width):
            # Extract cell
            y_start = row * cell_size
            y_end = y_start + cell_size
            x_start = col * cell_size
            x_end = x_start + cell_size

            cell = frame[y_start:y_end, x_start:x_end]

            # Check if all pixels in cell are the same color
            if not _is_uniform_color(cell):
                return False

    return True


def _is_uniform_color(cell: np.ndarray) -> bool:
    """Check if all pixels in a cell have the same color.

    Args:
        cell: Cell as numpy array (H, W, C)

    Returns:
        True if all pixels are identical
    """
    # Get first pixel as reference
    first_pixel = cell[0, 0]

    # Compare all pixels to first pixel
    return np.all(cell == first_pixel)


def calculate_real_resolution(
    width: int, height: int, cell_size: int
) -> tuple[int, int]:
    """Calculate the real resolution given pixel dimensions and cell size.

    Args:
        width: Frame width in pixels
        height: Frame height in pixels
        cell_size: Size of each pixel art cell

    Returns:
        Tuple of (real_width, real_height)
    """
    real_width = width // cell_size
    real_height = height // cell_size
    return (real_width, real_height)
