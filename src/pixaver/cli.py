"""Command-line interface for pixaver."""

import os
import sys

import click

from . import frames
from .analyzer import VideoAnalyzer


@click.command()
@click.argument("video_file", type=click.Path(exists=True))
@click.option("--info", is_flag=True, help="Display video analysis information")
@click.option(
    "--unpack-to",
    type=click.Path(),
    help="Directory to save unpacked frames as BMP files",
)
def main(video_file, info, unpack_to):
    """Pixel art video analyzer.

    Analyzes VIDEO_FILE to determine real resolution, frame statistics,
    and color usage in pixel art videos.
    """
    # Check that at least one option is provided
    if not info and not unpack_to:
        click.echo("Error: Must specify --info or --unpack-to or both", err=True)
        click.echo("Use --help for usage information", err=True)
        sys.exit(1)

    try:
        analyzer = VideoAnalyzer(video_file)

        if info:
            display_info(analyzer)

        if unpack_to:
            unpack_frames(analyzer, unpack_to)

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


def display_info(analyzer: VideoAnalyzer) -> None:
    """Display video analysis information.

    Args:
        analyzer: VideoAnalyzer instance
    """
    click.echo("Извлечение кадров...")

    # Get file info
    file_info = analyzer.get_file_info()

    # Perform analysis
    click.echo("Анализ разрешения, цветов и кадров...")
    stats = analyzer.analyze()

    # Display file information
    click.echo()
    click.echo(f"Файл: {file_info.filename}")
    click.echo(f"Размер: {format_size(file_info.size_bytes)}")
    click.echo(f"Формат: {file_info.format}")
    click.echo(f"FPS: {file_info.fps:.2f}")

    # Display resolution information
    click.echo()
    click.echo(
        f"Разрешение (пиксельное): {stats.pixel_resolution[0]}x{stats.pixel_resolution[1]}"
    )
    click.echo(
        f"Разрешение (реальное): {stats.real_resolution[0]}x{stats.real_resolution[1]}"
    )
    click.echo(f"Коэффициент масштабирования: {stats.cell_size}x{stats.cell_size}")

    # Display frame information
    click.echo()
    click.echo(f"Кадров (всего): {stats.total_frames}")
    click.echo(f"Кадров (уникальных): {stats.unique_frames}")

    if stats.loop_period is not None:
        click.echo(f"Кадров (минимальный цикл): {stats.loop_period}")
    else:
        click.echo("Кадров (минимальный цикл): не обнаружен")

    # Display color information (палитровый режим)
    click.echo()
    click.echo("Цвета (как в палитровом режиме):")
    click.echo(f"  всего в видео (общая палитра): {stats.total_unique_colors}")
    click.echo(f"  в кадре: мин {stats.min_colors_per_frame}, макс {stats.max_colors_per_frame}")
    click.echo(f"Изменений пикселей (максимум): {stats.max_pixel_changes}")
    click.echo()


def unpack_frames(analyzer: VideoAnalyzer, output_dir: str) -> None:
    """Unpack video frames to BMP files.

    Args:
        analyzer: VideoAnalyzer instance
        output_dir: Directory to save frames
    """
    click.echo(f"Extracting frames to {output_dir}...")

    # Get frames
    video_frames = analyzer.iter_frames()

    # Save frames
    frames.save_frames_as_bmp(video_frames, output_dir)

    click.echo(f"Extracted {len(video_frames)} frames successfully")


def format_size(size_bytes: int) -> str:
    """Format file size in human-readable form.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted size string (e.g., "1.5 MB")
    """
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


if __name__ == "__main__":
    main()
