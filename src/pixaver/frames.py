"""Frame extraction and analysis for videos."""

import os
import typing
import glob
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence


def load_frames(path: str) -> list[np.ndarray]:
    """Load frames from PNG sequence, GIF, or video file.

    Args:
        path: Directory, glob pattern, or file path.

    Returns:
        List of frames as numpy arrays (H, W, 3) in RGB format.

    Raises:
        ValueError: If no frames can be loaded or the path is invalid.
    """
    p = Path(path)

    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".png")
        if not files:
            raise ValueError(f"No PNG files found in directory: {path}")
        return [_load_png_file(f) for f in files]

    if any(ch in path for ch in ["*", "?", "["]):
        files = sorted(Path(f) for f in glob.glob(path) if Path(f).suffix.lower() == ".png")
        if not files:
            raise ValueError(f"No PNG files matched glob: {path}")
        return [_load_png_file(f) for f in files]

    if p.is_file() and p.suffix.lower() == ".gif":
        return _load_gif_file(p)

    if p.is_file():
        return _load_video_file(p)

    raise ValueError(f"Unsupported path: {path}")


def _load_png_file(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _load_gif_file(path: Path) -> list[np.ndarray]:
    frames = []
    with Image.open(path) as img:
        for frame in ImageSequence.Iterator(img):
            frames.append(np.asarray(frame.convert("RGB"), dtype=np.uint8))
    if not frames:
        raise ValueError(f"No frames found in GIF: {path}")
    return frames


def _load_video_file(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {path}")

    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames found in video: {path}")
    return frames


def extract_all_frames(video_path: str) -> list[np.ndarray]:
    """Extract all frames from a video file.

    DEPRECATED: Use frame_iterator() for memory efficiency.

    Args:
        video_path: Path to video file

    Returns:
        List of frames as numpy arrays (H, W, C) in BGR format

    Raises:
        ValueError: If video file cannot be opened
    """
    return list(frame_iterator(video_path))


def frame_iterator(video_path: str):
    """Iterate over frames without loading all into memory.

    Args:
        video_path: Path to video file

    Yields:
        Frames as numpy arrays (H, W, C) in BGR format

    Raises:
        ValueError: If video file cannot be opened
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
    finally:
        cap.release()


def compare_frames(frame1: np.ndarray, frame2: np.ndarray) -> int:
    """Count the number of pixels that differ between two frames.

    Args:
        frame1: First frame
        frame2: Second frame

    Returns:
        Number of pixels with different colors
    """
    # Compare frames element-wise
    diff = frame1 != frame2

    # Count pixels where any channel differs
    # diff has shape (H, W, C), we want to count pixels where any channel differs
    diff_pixels = np.any(diff, axis=-1)

    return np.sum(diff_pixels)


def find_unique_frames(frames: list[np.ndarray]) -> int:
    """Count unique frames, removing sequential duplicates.

    Args:
        frames: List of frames

    Returns:
        Number of unique frames (consecutive duplicates removed)
    """
    if not frames:
        return 0

    unique_count = 1  # First frame is always unique

    for i in range(1, len(frames)):
        if not np.array_equal(frames[i], frames[i - 1]):
            unique_count += 1

    return unique_count


def find_loop_period(frames: list[np.ndarray]) -> int | None:
    """Find the minimum loop period in the frame sequence.

    Tries to find the smallest period P such that the sequence repeats
    with period P (like an animation loop).

    Args:
        frames: List of frames

    Returns:
        Minimum loop period if found, None otherwise
    """
    if not frames or len(frames) < 2:
        return None

    num_frames = len(frames)

    # Try periods from 1 to num_frames/2
    for period in range(1, num_frames // 2 + 1):
        if _is_valid_loop_period(frames, period):
            return period

    return None


def _is_valid_loop_period(frames: list[np.ndarray], period: int) -> bool:
    """Check if frames repeat with given period.

    Args:
        frames: List of frames
        period: Period to test

    Returns:
        True if frames repeat with this period
    """
    num_frames = len(frames)

    # Check if all frames match their counterparts at distance 'period'
    for i in range(period, num_frames):
        if not np.array_equal(frames[i], frames[i % period]):
            return False

    return True


def find_max_pixel_changes(frames: list[np.ndarray]) -> int:
    """Find maximum number of pixel changes between consecutive frames.

    Args:
        frames: List of frames

    Returns:
        Maximum number of changed pixels between any two consecutive frames
    """
    if len(frames) < 2:
        return 0

    max_changes = 0

    for i in range(1, len(frames)):
        changes = compare_frames(frames[i - 1], frames[i])
        max_changes = max(max_changes, changes)

    return max_changes


def save_frames_as_bmp(frames: typing.Iterable[np.ndarray], output_dir: str) -> None:
    """Save frames as BMP files with sequential numbering.

    Args:
        frames: frames in BGR format (OpenCV format)
        output_dir: Directory to save frames to

    Raises:
        OSError: If directory cannot be created
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Determine number of digits needed for numbering
    num_digits = 10

    for i, frame in enumerate(frames, start=1):
        # Convert BGR to RGB for PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create PIL Image
        img = Image.fromarray(frame_rgb)

        # Format filename with leading zeros
        filename = f"{i:0{num_digits}d}.bmp"
        filepath = os.path.join(output_dir, filename)

        # Save as BMP
        img.save(filepath, "BMP")


def get_video_info(video_path: str) -> dict:
    """Get basic video information.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video properties (fps, frame_count, width, height, codec)

    Raises:
        ValueError: If video file cannot be opened
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }

    cap.release()
    return info
