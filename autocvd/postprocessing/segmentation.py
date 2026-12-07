from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import (
    default_output_directory,
    h5_video_attribute,
    load_frame_timeline,
    materialized_video,
    prepare_output_directory,
)


DEFAULT_PIXELS_PER_UM = 9.1631


@dataclass(frozen=True)
class SegmentationSettings:
    pixels_per_um: float = DEFAULT_PIXELS_PER_UM
    minimum_feature_area_um2: float = 1.0
    delta_e_threshold: float = 5.5
    dark_local_threshold: float = 0.6
    saturation_threshold: float = 5.0
    maximum_aspect_ratio: float = 8.0
    median_kernel_size: int = 151
    overlay_alpha: float = 0.45
    monotonic_coverage: bool = False


@dataclass(frozen=True)
class SegmentationResult:
    output_dir: Path
    measurements_csv: Path
    contact_sheet: Path
    coverage_plot: Path
    rate_plot: Path
    metadata_path: Path
    selected_frame_count: int
    first_frame_index: int
    last_frame_index: int
    start_s: float
    end_s: float
    timeline_source: str
    pixels_per_um: float
    pixel_scale_source: str


def _resolve_pixel_scale(source: Path, requested: float | None) -> tuple[float, str]:
    if requested is not None:
        if requested <= 0:
            raise ValueError("pixels_per_um must be positive.")
        return float(requested), "caller override"
    embedded = h5_video_attribute(source, "objective_pixels_per_micron")
    try:
        value = float(embedded)
    except (TypeError, ValueError):
        value = np.nan
    if np.isfinite(value) and value > 0:
        return value, "HDF5 video/objective_pixels_per_micron"
    return DEFAULT_PIXELS_PER_UM, "default WS2 method scale"


def _effective_kernel(requested: int, shape: tuple[int, ...]) -> int:
    limit = min(int(shape[0]), int(shape[1]))
    kernel = min(int(requested), limit if limit % 2 else limit - 1)
    kernel = max(3, kernel)
    return kernel if kernel % 2 else kernel - 1


def segment_frame(frame_bgr: np.ndarray, settings: SegmentationSettings) -> np.ndarray:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.int16)
    kernel = _effective_kernel(settings.median_kernel_size, frame_bgr.shape)
    background = cv2.medianBlur(lab, kernel)
    difference = lab.astype(np.int16) - background.astype(np.int16)
    delta_e = np.sqrt(np.sum(difference.astype(np.float32) ** 2, axis=2))
    dark_vs_local = background[:, :, 0].astype(np.int16) - l_channel
    saturation = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask = (
        (delta_e > settings.delta_e_threshold)
        & (dark_vs_local > settings.dark_local_threshold)
        & (saturation > settings.saturation_threshold)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def measure_mask(mask: np.ndarray, settings: SegmentationSettings) -> dict[str, object]:
    pixel_area_um2 = 1.0 / (settings.pixels_per_um**2)
    minimum_area_px = settings.minimum_feature_area_um2 / pixel_area_um2
    fov_area_um2 = mask.shape[0] * mask.shape[1] * pixel_area_um2
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(count, dtype=bool)
    feature_areas_um2: list[float] = []
    for label in range(1, count):
        area_px = float(stats[label, cv2.CC_STAT_AREA])
        width = float(stats[label, cv2.CC_STAT_WIDTH])
        height = float(stats[label, cv2.CC_STAT_HEIGHT])
        aspect_ratio = max(width, height) / max(1.0, min(width, height))
        if area_px >= minimum_area_px and aspect_ratio <= settings.maximum_aspect_ratio:
            keep[label] = True
            feature_areas_um2.append(area_px * pixel_area_um2)
    clean_mask = keep[labels].astype(np.uint8) * 255
    total_area_um2 = float(np.sum(feature_areas_um2)) if feature_areas_um2 else 0.0
    return {
        "mask": clean_mask,
        "feature_count": len(feature_areas_um2),
        "total_segmented_area_um2": total_area_um2,
        "mean_feature_area_um2": (
            float(np.mean(feature_areas_um2)) if feature_areas_um2 else 0.0
        ),
        "median_feature_area_um2": (
            float(np.median(feature_areas_um2)) if feature_areas_um2 else 0.0
        ),
        "raw_area_coverage_percent": 100.0 * total_area_um2 / fov_area_um2,
        "feature_density_per_um2": len(feature_areas_um2) / fov_area_um2,
        "fov_area_um2": fov_area_um2,
    }


def _overlay(frame: np.ndarray, mask: np.ndarray, time_s: float) -> np.ndarray:
    output = frame.copy()
    color = np.zeros_like(output)
    color[mask > 0] = (0, 255, 255)
    output = cv2.addWeighted(output, 1.0, color, 0.45, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (0, 255, 0), 1)
    cv2.putText(
        output,
        f"{time_s:.1f} s",
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    return output


def _save_contact_sheet(paths: list[Path], output_path: Path) -> None:
    images = [cv2.imread(str(path)) for path in paths]
    images = [image for image in images if image is not None]
    if not images:
        raise RuntimeError("No segmentation images were available for a contact sheet.")
    columns = min(5, len(images))
    thumb_width = 420
    gap = 12
    thumbnails: list[np.ndarray] = []
    for image in images:
        scale = thumb_width / image.shape[1]
        thumbnails.append(
            cv2.resize(
                image,
                (thumb_width, int(round(image.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        )
    rows: list[np.ndarray] = []
    for start in range(0, len(thumbnails), columns):
        items = thumbnails[start : start + columns]
        height = max(item.shape[0] for item in items)
        row = np.full(
            (height, columns * thumb_width + (columns - 1) * gap, 3),
            255,
            dtype=np.uint8,
        )
        for index, image in enumerate(items):
            x = index * (thumb_width + gap)
            row[: image.shape[0], x : x + image.shape[1]] = image
        rows.append(row)
    sheet_height = sum(row.shape[0] for row in rows) + gap * (len(rows) - 1)
    sheet_width = max(row.shape[1] for row in rows)
    sheet = np.full((sheet_height, sheet_width, 3), 255, dtype=np.uint8)
    y = 0
    for row in rows:
        sheet[y : y + row.shape[0], : row.shape[1]] = row
        y += row.shape[0] + gap
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Could not save contact sheet: {output_path}")


def _save_plot(x: np.ndarray, y: np.ndarray, ylabel: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(x, y, marker="o", linewidth=2.2, markersize=4.5)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(output_path, dpi=240)
    plt.close(figure)


def _nearest_frame_positions(elapsed_s: np.ndarray, targets: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(elapsed_s, targets, side="left")
    positions = np.clip(positions, 0, len(elapsed_s) - 1)
    previous = np.clip(positions - 1, 0, len(elapsed_s) - 1)
    use_previous = np.abs(elapsed_s[previous] - targets) <= np.abs(elapsed_s[positions] - targets)
    return np.where(use_previous, previous, positions).astype(int)


def run_segmentation(
    source: str | Path,
    start_s: float,
    end_s: float,
    *,
    output_dir: str | Path | None = None,
    points: int = 30,
    frame_times_csv: str | Path | None = None,
    pixels_per_um: float | None = None,
    monotonic_coverage: bool = False,
    overwrite: bool = False,
) -> SegmentationResult:
    """Segment evenly spaced frames from a video-relative time range."""

    source_path = Path(source).resolve()
    if not np.isfinite(start_s) or not np.isfinite(end_s) or end_s <= start_s:
        raise ValueError("The time range must satisfy 0 <= start_s < end_s.")
    if start_s < 0:
        raise ValueError("start_s must be nonnegative.")
    if points < 2:
        raise ValueError("points must be at least 2.")
    destination = (
        Path(output_dir)
        if output_dir is not None
        else default_output_directory(source_path, f"segmentation_{start_s:g}_{end_s:g}s")
    )
    destination = prepare_output_directory(destination, overwrite=overwrite)
    image_dir = destination / "segmented_frames"
    image_dir.mkdir(parents=True, exist_ok=True)

    scale, scale_source = _resolve_pixel_scale(source_path, pixels_per_um)
    settings = SegmentationSettings(
        pixels_per_um=scale,
        monotonic_coverage=bool(monotonic_coverage),
    )

    with materialized_video(source_path, temp_dir=destination) as video_path:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        container_fps = float(capture.get(cv2.CAP_PROP_FPS))
        timeline = load_frame_timeline(
            source_path,
            video_path=video_path,
            frame_count=frame_count,
            container_fps=container_fps,
            frame_times_csv=frame_times_csv,
        )
        if end_s > timeline.duration_s + 1e-9:
            capture.release()
            raise ValueError(
                f"Requested end time {end_s:.3f} s exceeds video duration "
                f"{timeline.duration_s:.3f} s."
            )

        target_times = np.linspace(float(start_s), float(end_s), int(points))
        positions = _nearest_frame_positions(timeline.elapsed_s, target_times)
        measurements: list[dict[str, float | int]] = []
        overlay_paths: list[Path] = []
        for point, (target, position) in enumerate(zip(target_times, positions), start=1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok:
                capture.release()
                raise RuntimeError(f"Could not read source frame {position + 1}.")
            mask = segment_frame(frame, settings)
            measured = measure_mask(mask, settings)
            actual_time = float(timeline.elapsed_s[position])
            row = {
                "point": point,
                "target_time_s": float(target),
                "actual_time_s": actual_time,
                "time_error_s": actual_time - float(target),
                "source_frame_index": int(position + 1),
                "feature_count": int(measured["feature_count"]),
                "feature_density_per_um2": float(measured["feature_density_per_um2"]),
                "raw_area_coverage_percent": float(measured["raw_area_coverage_percent"]),
                "total_segmented_area_um2": float(measured["total_segmented_area_um2"]),
                "mean_feature_area_um2": float(measured["mean_feature_area_um2"]),
                "median_feature_area_um2": float(measured["median_feature_area_um2"]),
                "fov_area_um2": float(measured["fov_area_um2"]),
            }
            measurements.append(row)
            output_path = image_dir / f"point_{point:03d}_{actual_time:.3f}s_frame_{position + 1}.png"
            if not cv2.imwrite(str(output_path), _overlay(frame, measured["mask"], actual_time)):
                capture.release()
                raise RuntimeError(f"Could not save segmented frame: {output_path}")
            overlay_paths.append(output_path)
        capture.release()

    actual_times = np.asarray([row["actual_time_s"] for row in measurements], dtype=float)
    raw_coverage = np.asarray(
        [row["raw_area_coverage_percent"] for row in measurements], dtype=float
    )
    analysis_coverage = np.maximum.accumulate(raw_coverage) if monotonic_coverage else raw_coverage
    coverage_rate = np.gradient(analysis_coverage, actual_times)
    for index, row in enumerate(measurements):
        row["analysis_area_coverage_percent"] = float(analysis_coverage[index])
        row["coverage_rate_percent_per_s"] = float(coverage_rate[index])

    measurements_csv = destination / "segmentation_measurements.csv"
    with measurements_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)

    contact_sheet = destination / "segmentation_contact_sheet.png"
    coverage_plot = destination / "area_coverage_vs_time.png"
    rate_plot = destination / "coverage_rate_vs_time.png"
    _save_contact_sheet(overlay_paths, contact_sheet)
    _save_plot(actual_times, analysis_coverage, "Area coverage (%)", coverage_plot)
    _save_plot(actual_times, coverage_rate, "Coverage rate (%/s)", rate_plot)

    metadata_path = destination / "segmentation_metadata.json"
    result = SegmentationResult(
        output_dir=destination,
        measurements_csv=measurements_csv,
        contact_sheet=contact_sheet,
        coverage_plot=coverage_plot,
        rate_plot=rate_plot,
        metadata_path=metadata_path,
        selected_frame_count=len(measurements),
        first_frame_index=int(positions[0] + 1),
        last_frame_index=int(positions[-1] + 1),
        start_s=float(start_s),
        end_s=float(end_s),
        timeline_source=timeline.source,
        pixels_per_um=scale,
        pixel_scale_source=scale_source,
    )
    metadata = asdict(result)
    for name in (
        "output_dir",
        "measurements_csv",
        "contact_sheet",
        "coverage_plot",
        "rate_plot",
        "metadata_path",
    ):
        metadata[name] = str(metadata[name])
    metadata["source"] = str(source_path)
    metadata["settings"] = asdict(settings)
    metadata["maximum_absolute_time_error_s"] = float(
        max(abs(float(row["time_error_s"])) for row in measurements)
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment an AutoCVD video or embedded HDF5 video over a time range."
    )
    parser.add_argument("source", help="Video file or AutoCVD H5/HDF5 archive.")
    parser.add_argument("start_s", type=float, help="Start time in seconds from video frame 1.")
    parser.add_argument("end_s", type=float, help="End time in seconds from video frame 1.")
    parser.add_argument("-o", "--output-dir")
    parser.add_argument("--points", type=int, default=30)
    parser.add_argument("--frame-times", help="Optional frame timestamp CSV override.")
    parser.add_argument("--pixels-per-um", type=float)
    parser.add_argument(
        "--monotonic-coverage",
        action="store_true",
        help="Use a cumulative maximum for plotted coverage/rate; raw values remain in the CSV.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_segmentation(
        args.source,
        args.start_s,
        args.end_s,
        output_dir=args.output_dir,
        points=args.points,
        frame_times_csv=args.frame_times,
        pixels_per_um=args.pixels_per_um,
        monotonic_coverage=args.monotonic_coverage,
        overwrite=args.overwrite,
    )
    print(f"Output: {result.output_dir}")
    print(f"Measurements: {result.measurements_csv}")
    print(f"Frames: {result.first_frame_index}-{result.last_frame_index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
