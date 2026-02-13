"""Main video analyzer coordinating all analysis modules."""

import hashlib
import os
from dataclasses import dataclass

import numpy as np

from . import colors, frames, resolution


@dataclass
class VideoStats:
    """Statistics about a pixel art video."""

    pixel_resolution: tuple[int, int]
    real_resolution: tuple[int, int]
    cell_size: int
    total_frames: int
    unique_frames: int
    loop_period: int | None
    total_unique_colors: int  # палитра всего видео
    min_colors_per_frame: int  # минимум уникальных цветов в кадре
    max_colors_per_frame: int  # максимум уникальных цветов в кадре
    max_pixel_changes: int


@dataclass
class FileInfo:
    """Basic file information."""

    filename: str
    size_bytes: int
    format: str
    fps: float


class VideoAnalyzer:
    """Memory-efficient analyzer for pixel art videos."""

    def __init__(self, video_path: str):
        """Initialize analyzer with video path.

        Args:
            video_path: Path to video file

        Raises:
            FileNotFoundError: If video file doesn't exist
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self.video_path = video_path
        self._video_info = None

    def get_file_info(self) -> FileInfo:
        """Get basic file information.

        Returns:
            FileInfo object with file metadata
        """
        # Get file size
        size_bytes = os.path.getsize(self.video_path)

        # Get filename
        filename = os.path.basename(self.video_path)

        # Get video format info
        if self._video_info is None:
            self._video_info = frames.get_video_info(self.video_path)

        # Determine format from extension
        ext = os.path.splitext(filename)[1].lower()
        format_map = {
            ".mp4": "MP4",
            ".webm": "WebM",
            ".avi": "AVI",
            ".mov": "MOV",
            ".mkv": "MKV",
        }
        format_name = format_map.get(ext, ext.upper().lstrip("."))

        return FileInfo(
            filename=filename,
            size_bytes=size_bytes,
            format=format_name,
            fps=self._video_info["fps"],
        )

    def analyze(self) -> VideoStats:
        """Perform full analysis of the video with memory efficiency.

        Returns:
            VideoStats object with all computed statistics
        """
        # Get video info
        if self._video_info is None:
            self._video_info = frames.get_video_info(self.video_path)

        # Variables for streaming analysis
        first_frame = None
        prev_frame = None
        total_frames = 0
        unique_frames = 0
        max_changes = 0
        min_colors = 0
        max_colors = 0
        all_colors: set[bytes] = set()
        frame_hashes = []  # Store hashes instead of frames for loop detection

        # Process frames one by one
        for frame in frames.frame_iterator(self.video_path):
            total_frames += 1

            # Get first frame for resolution analysis
            if first_frame is None:
                first_frame = frame.copy()

            # Count unique frames (consecutive duplicates)
            if prev_frame is None or not np.array_equal(frame, prev_frame):
                unique_frames += 1

            # Calculate pixel changes
            if prev_frame is not None:
                changes = frames.compare_frames(prev_frame, frame)
                max_changes = max(max_changes, changes)

            # Палитровый режим: точное число цветов в кадре и общая палитра видео
            frame_color_count = colors.count_unique_colors_in_frame(frame)
            max_colors = max(max_colors, frame_color_count)
            min_colors = frame_color_count if min_colors == 0 else min(min_colors, frame_color_count)
            all_colors.update(colors.get_unique_colors_in_frame(frame))

            # Store frame hash for loop detection
            frame_hash = hashlib.md5(frame.tobytes()).hexdigest()
            frame_hashes.append(frame_hash)

            # Update previous frame
            prev_frame = frame

        # Calculate resolutions
        height, width = first_frame.shape[:2]
        pixel_resolution = (width, height)
        cell_size = resolution.find_grid_cell_size(first_frame)
        real_resolution = resolution.calculate_real_resolution(
            width, height, cell_size
        )

        # Find loop period using hashes
        loop_period = self._find_loop_from_hashes(frame_hashes)

        return VideoStats(
            pixel_resolution=pixel_resolution,
            real_resolution=real_resolution,
            cell_size=cell_size,
            total_frames=total_frames,
            unique_frames=unique_frames,
            loop_period=loop_period,
            total_unique_colors=len(all_colors),
            min_colors_per_frame=min_colors,
            max_colors_per_frame=max_colors,
            max_pixel_changes=max_changes,
        )

    def _find_loop_from_hashes(self, hashes: list[str]) -> int | None:
        """Find loop period using frame hashes instead of frames.

        Args:
            hashes: List of frame hashes

        Returns:
            Minimum loop period if found, None otherwise
        """
        if not hashes or len(hashes) < 2:
            return None

        num_frames = len(hashes)

        # Try periods from 1 to num_frames/2
        for period in range(1, num_frames // 2 + 1):
            # Check if all frames match their counterparts at distance 'period'
            is_loop = True
            for i in range(period, num_frames):
                if hashes[i] != hashes[i % period]:
                    is_loop = False
                    break

            if is_loop:
                return period

        return None

    def iter_frames(self) -> list:
        """Extract all frames (for unpack operation).

        WARNING: Loads all frames into memory.

        Returns:
            List of frames as numpy arrays
        """
        return frames.frame_iterator(self.video_path)
