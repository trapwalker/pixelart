# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**pixaver** is a Python CLI tool for analyzing pixel art videos. It detects the real resolution of upscaled pixel art, analyzes frame sequences, and provides color statistics.

## Development Setup

This project uses `uv` for Python package management.

### Install dependencies
```bash
uv sync
```

### Run the tool
```bash
uv run pixaver <video_file> --info
uv run pixaver <video_file> --unpack-to=<directory>
```

### Reinstall after code changes
```bash
uv sync
```

## Architecture

### Module Structure

```
src/pixaver/
├── __init__.py       # Package exports
├── cli.py            # CLI interface (Click-based)
├── analyzer.py       # Main analysis coordinator
├── resolution.py     # Pixel art resolution detection
├── frames.py         # Video frame extraction and processing
└── colors.py         # Color analysis
```

### Key Design Patterns

**Memory Efficiency:**
- Use `frames.frame_iterator()` instead of `extract_all_frames()` for large videos
- Process frames one-by-one in streaming fashion
- Store frame hashes instead of full frames for loop detection
- Sample frames and pixels for color analysis to reduce memory usage

**Resolution Detection Algorithm:**
- Finds minimum grid cell size where each cell is uniformly colored
- Tests only common divisors of width/height (optimized via GCD)
- Uses first frame only to determine real resolution

**Frame Analysis:**
- Compares consecutive frames to detect duplicates
- Uses MD5 hashes to find loop periods without storing all frames
- Tracks maximum pixel changes between frames

### Core Components

**VideoAnalyzer (analyzer.py)**
- Coordinates all analysis modules
- Implements streaming analysis to minimize memory usage
- Returns VideoStats dataclass with all metrics

**Resolution Detection (resolution.py)**
- `find_grid_cell_size(frame)` - finds the upscaling factor
- `calculate_real_resolution()` - computes actual pixel art dimensions
- Only tests divisors of GCD(width, height) for efficiency

**Frame Processing (frames.py)**
- `frame_iterator(video_path)` - memory-efficient frame iteration
- `compare_frames()` - counts differing pixels
- `save_frames_as_bmp()` - exports frames with sequential numbering

**Color Analysis (colors.py)**
- `count_unique_colors_in_frame()` - counts colors per frame
- `count_unique_colors_in_video()` - total unique colors (uses sampling)
- Optimized using numpy's unique() before converting to sets

## Command-Line Interface

```bash
pixaver <video_file> [OPTIONS]

Options:
  --info              Display analysis information
  --unpack-to PATH    Extract frames to directory as BMP files
```

At least one option (--info or --unpack-to) must be specified.

## Performance Considerations

- Large videos (1800+ frames at high resolution) are handled via streaming
- Color analysis samples every ~100th frame and every 10th pixel
- Frame loop detection uses hashes (32 bytes each) instead of full frames
- Peak memory usage should be ~100MB regardless of video size

## Testing

Test on real videos in the repository:

```bash
uv run pixaver 1732258880125299387.webm --info
uv run pixaver gf2sjnty_s0f0d30m0_1280x1600.mp4 --info
uv run pixaver <video> --unpack-to=frames/
```

## Jupyter Notebook

`experiments.ipynb` provides interactive analysis of extracted frames:

```bash
# Launch Jupyter Lab
uv run jupyter lab
```

The notebook includes:
- Frame loading and visualization from `frames/` directory
- Creating pixel comparison masks between consecutive frames (white = same pixels, black = different)
- Statistics on pixel changes between frames
- Visualization of changed regions
- Batch analysis of frame sequences

## Output Format

The --info flag displays:
- File metadata (name, size, format, FPS)
- Pixel resolution vs real resolution
- Upscaling coefficient
- Total frames vs unique frames
- Loop period (if detected)
- Color statistics (total colors, max per frame)
- Maximum pixel changes between frames
