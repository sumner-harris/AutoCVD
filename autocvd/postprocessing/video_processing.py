from __future__ import annotations

import argparse
import json
import shutil
import struct
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .common import (
    _decode_value,
    _numeric_column,
    default_output_directory,
    h5_encoded_video_extension,
    h5_video_attribute,
    is_h5_path,
    load_frame_timeline,
    load_schedule_table,
    materialized_video,
    read_h5_table,
    stream_h5_video_to_file,
)


ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class VideoProcessingResult:
    output_path: Path
    metadata_path: Path
    frame_count: int
    source_fps: float
    output_fps: float
    duration_s: float
    method: str
    timeline_source: str
    telemetry_source: str | None


def _default_output_path(source: Path) -> Path:
    directory = default_output_directory(source, "realtime_video")
    return directory / f"{source.stem}_realtime.avi"


def _patch_avi_playback_rate(path: Path, fps: float) -> None:
    """Patch AVI timing headers without decoding or re-encoding any frames."""

    if fps <= 0 or not np.isfinite(fps):
        raise ValueError(f"Invalid target FPS: {fps}")
    with path.open("r+b") as handle:
        header = bytearray(handle.read(2 * 1024 * 1024))
        if header[:4] != b"RIFF" or header[8:12] != b"AVI ":
            raise ValueError(f"Fast timing correction requires an AVI file: {path}")

        avih = header.find(b"avih")
        if avih < 0 or avih + 12 > len(header):
            raise ValueError("AVI main header was not found.")
        struct.pack_into("<I", header, avih + 8, int(round(1_000_000.0 / fps)))

        ratio = Fraction(float(fps)).limit_denominator(1_000_000)
        stream_header = -1
        search_from = 0
        while True:
            candidate = header.find(b"strh", search_from)
            if candidate < 0:
                break
            if candidate + 36 <= len(header) and header[candidate + 8 : candidate + 12] == b"vids":
                stream_header = candidate
                break
            search_from = candidate + 4
        if stream_header < 0:
            raise ValueError("AVI video stream header was not found.")
        struct.pack_into("<I", header, stream_header + 28, int(ratio.denominator))
        struct.pack_into("<I", header, stream_header + 32, int(ratio.numerator))

        handle.seek(0)
        handle.write(header)


def _copy_encoded_source(source: Path, video_path: Path, output_path: Path) -> None:
    if output_path.resolve() == video_path.resolve() and not is_h5_path(source):
        raise ValueError("Output video must differ from the source video.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if is_h5_path(source):
        stream_h5_video_to_file(source, output_path)
    else:
        shutil.copyfile(video_path, output_path)


def _event_values(table: dict[str, np.ndarray], name: str) -> np.ndarray:
    if name not in table:
        return np.asarray([], dtype=str)
    return np.asarray([str(_decode_value(value)).strip().lower() for value in table[name]])


def _telemetry_by_frame(
    table: dict[str, np.ndarray] | None,
    frame_times_s: np.ndarray,
) -> dict[str, np.ndarray] | None:
    if table is None or "t_perf_s" not in table:
        return None
    event = _event_values(table, "event")
    times = _numeric_column(table, "t_perf_s")
    query = frame_times_s
    finite_times = times[np.isfinite(times)]
    if len(finite_times) and len(query):
        absolute_scale = abs(float(query[0])) > 10_000 and abs(float(finite_times[0])) > 10_000
        if not absolute_scale:
            query = query - query[0]

    result: dict[str, np.ndarray] = {}
    yudian = event == "yudian" if len(event) == len(times) else np.ones(len(times), dtype=bool)
    for source_name, output_name in (("PV_1", "z1"), ("PV_2", "z2")):
        if source_name not in table:
            continue
        values = _numeric_column(table, source_name)
        valid = yudian & np.isfinite(times) & np.isfinite(values)
        if np.any(valid):
            result[output_name] = np.interp(query, times[valid], values[valid])

    alicat = event == "alicat" if len(event) == len(times) else np.ones(len(times), dtype=bool)
    if "Ar_mass_flow" in table:
        values = _numeric_column(table, "Ar_mass_flow")
        valid = alicat & np.isfinite(times) & np.isfinite(values)
        if np.any(valid):
            step_times = times[valid]
            step_values = values[valid]
            positions = np.searchsorted(step_times, query, side="right") - 1
            positions = np.clip(positions, 0, len(step_values) - 1)
            result["ar"] = step_values[positions]

    if "ar" not in result and "Ar_setpoint" in table:
        values = _numeric_column(table, "Ar_setpoint")
        valid = alicat & np.isfinite(times) & np.isfinite(values)
        if np.any(valid):
            step_times = times[valid]
            step_values = values[valid]
            positions = np.searchsorted(step_times, query, side="right") - 1
            positions = np.clip(positions, 0, len(step_values) - 1)
            result["ar_setpoint"] = step_values[positions]
    return result or None


def _add_overlay(
    frame: np.ndarray,
    elapsed_s: float,
    telemetry: dict[str, np.ndarray] | None,
    frame_index: int,
) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    lines = [f"Real time: {elapsed_s:7.1f} s"]
    if telemetry is not None:
        if "z1" in telemetry:
            lines.append(f"Zone 1: {telemetry['z1'][frame_index]:7.1f} C")
        if "z2" in telemetry:
            lines.append(f"Zone 2: {telemetry['z2'][frame_index]:7.1f} C")
        if "ar" in telemetry:
            lines.append(f"Ar flow: {telemetry['ar'][frame_index]:7.1f} sccm")
        if "ar_setpoint" in telemetry:
            lines.append(f"Ar setpoint: {telemetry['ar_setpoint'][frame_index]:7.1f} sccm")

    font_scale = max(0.55, width / 3200.0)
    thickness = max(1, int(round(font_scale * 2)))
    line_height = max(26, int(round(48 * font_scale)))
    panel_width = min(width - 20, max(330, int(round(width * 0.31))))
    panel_height = min(height - 20, 24 + line_height * len(lines))
    margin = max(10, int(round(width * 0.015)))
    x1 = max(0, width - margin - panel_width)
    y1 = margin
    x2 = min(width, x1 + panel_width)
    y2 = min(height, y1 + panel_height)
    panel = output[y1:y2, x1:x2]
    dark = np.zeros_like(panel)
    output[y1:y2, x1:x2] = cv2.addWeighted(panel, 0.42, dark, 0.58, 0)
    for index, text in enumerate(lines):
        cv2.putText(
            output,
            text,
            (x1 + 18, y1 + 30 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return output


def _reencode_video(
    video_path: Path,
    output_path: Path,
    *,
    fps: float,
    frame_count: int,
    elapsed_s: np.ndarray,
    telemetry: dict[str, np.ndarray] | None,
    overlay: bool,
    progress_callback: ProgressCallback | None,
) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    codec = "mp4v" if output_path.suffix.lower() == ".mp4" else "XVID"
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create video: {output_path}")
    written = 0
    try:
        while written < frame_count:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read source frame {written + 1}.")
            if overlay:
                frame = _add_overlay(frame, float(elapsed_s[written]), telemetry, written)
            writer.write(frame)
            written += 1
            if progress_callback is not None:
                progress_callback(written, frame_count)
    finally:
        writer.release()
        capture.release()


def process_realtime_video(
    source: str | Path,
    output_path: str | Path | None = None,
    *,
    frame_times_csv: str | Path | None = None,
    schedule_log_csv: str | Path | None = None,
    overlay: bool = False,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> VideoProcessingResult:
    """Correct encoded playback timing, preserving every captured frame once.

    AVI inputs use an encoded-stream copy plus header correction by default,
    which is much faster and avoids generation loss. Setting ``overlay=True``
    switches to a decoded/re-encoded path and adds real-time/telemetry text.
    """

    source_path = Path(source).resolve()
    output = Path(output_path).resolve() if output_path else _default_output_path(source_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output video already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    h5_fast_path = (
        is_h5_path(source_path)
        and not overlay
        and output.suffix.lower() == ".avi"
        and h5_encoded_video_extension(source_path) == ".avi"
    )
    if h5_fast_path:
        timestamp_table = read_h5_table(source_path, "logs/frame_timestamps")
        frame_count = len(timestamp_table.get("t_capture_s", ()))
        embedded_fps = h5_video_attribute(source_path, "recorded_fps")
        try:
            source_fps = float(embedded_fps)
        except (TypeError, ValueError):
            source_fps = 0.0
        if frame_count < 2:
            raise ValueError("Real-time correction requires at least two frames.")
        timeline = load_frame_timeline(
            source_path,
            video_path=source_path,
            frame_count=frame_count,
            container_fps=source_fps,
            frame_times_csv=frame_times_csv,
        )
        if timeline.duration_s <= 0:
            raise ValueError("Frame timestamps do not span a positive duration.")
        output_fps = (frame_count - 1) / timeline.duration_s
        telemetry_source = None
        _copy_encoded_source(source_path, source_path, output)
        _patch_avi_playback_rate(output, output_fps)
        method = "HDF5 AVI encoded-stream extraction with timing-header correction"
    else:
        with materialized_video(source_path, temp_dir=output.parent) as video_path:
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            source_fps = float(capture.get(cv2.CAP_PROP_FPS))
            capture.release()
            if frame_count < 2:
                raise ValueError("Real-time correction requires at least two frames.")

            timeline = load_frame_timeline(
                source_path,
                video_path=video_path,
                frame_count=frame_count,
                container_fps=source_fps,
                frame_times_csv=frame_times_csv,
            )
            if timeline.duration_s <= 0:
                raise ValueError("Frame timestamps do not span a positive duration.")
            output_fps = (frame_count - 1) / timeline.duration_s

            table, telemetry_source = load_schedule_table(
                source_path,
                video_path=video_path,
                schedule_log_csv=schedule_log_csv,
            )
            telemetry = _telemetry_by_frame(table, timeline.frame_times_s) if overlay else None

            fast_path = (
                not overlay
                and video_path.suffix.lower() == ".avi"
                and output.suffix.lower() == ".avi"
            )
            if fast_path:
                _copy_encoded_source(source_path, video_path, output)
                _patch_avi_playback_rate(output, output_fps)
                method = "AVI encoded-stream copy with timing-header correction"
            else:
                _reencode_video(
                    video_path,
                    output,
                    fps=output_fps,
                    frame_count=frame_count,
                    elapsed_s=timeline.elapsed_s,
                    telemetry=telemetry,
                    overlay=overlay,
                    progress_callback=progress_callback,
                )
                method = "OpenCV re-encode with overlay" if overlay else "OpenCV re-encode"

    verification = cv2.VideoCapture(str(output))
    if not verification.isOpened():
        raise RuntimeError(f"Generated video cannot be reopened: {output}")
    verified_frames = int(verification.get(cv2.CAP_PROP_FRAME_COUNT))
    verified_fps = float(verification.get(cv2.CAP_PROP_FPS))
    verification.release()
    if verified_frames != frame_count:
        raise RuntimeError(
            f"Generated video has {verified_frames} frames; expected {frame_count}."
        )

    metadata_path = output.with_suffix(".postprocessing.json")
    result = VideoProcessingResult(
        output_path=output,
        metadata_path=metadata_path,
        frame_count=frame_count,
        source_fps=source_fps,
        output_fps=verified_fps,
        duration_s=timeline.duration_s,
        method=method,
        timeline_source=timeline.source,
        telemetry_source=telemetry_source if overlay else None,
    )
    metadata = asdict(result)
    metadata["output_path"] = str(output)
    metadata["metadata_path"] = str(metadata_path)
    metadata["requested_output_fps"] = output_fps
    metadata["overlay"] = overlay
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Correct AutoCVD video playback timing from captured-frame timestamps."
    )
    parser.add_argument("source", help="AVI/video file or AutoCVD H5/HDF5 archive.")
    parser.add_argument("-o", "--output", help="Output video path (default: unique postprocessing folder).")
    parser.add_argument("--frame-times", help="Optional frame timestamp CSV override.")
    parser.add_argument("--schedule-log", help="Optional schedule CSV for telemetry overlays.")
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Add time/Z1/Z2/Ar text. This requires slower re-encoding.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)

    def progress(done: int, total: int) -> None:
        if done == total or done % 1000 == 0:
            print(f"Processed {done}/{total} frames", flush=True)

    result = process_realtime_video(
        args.source,
        args.output,
        frame_times_csv=args.frame_times,
        schedule_log_csv=args.schedule_log,
        overlay=args.overlay,
        overwrite=args.overwrite,
        progress_callback=progress,
    )
    print(f"Output: {result.output_path}")
    print(f"Frames: {result.frame_count}")
    print(f"FPS: {result.output_fps:.6f}")
    print(f"Duration: {result.duration_s:.3f} s")
    print(f"Method: {result.method}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
