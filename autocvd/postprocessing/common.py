from __future__ import annotations

import csv
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Mapping

import h5py
import numpy as np


H5_SUFFIXES = {".h5", ".hdf5"}
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".mpg", ".mpeg"}


@dataclass(frozen=True)
class FrameTimeline:
    frame_times_s: np.ndarray
    elapsed_s: np.ndarray
    source: str

    @property
    def duration_s(self) -> float:
        return float(self.elapsed_s[-1]) if len(self.elapsed_s) else 0.0


def is_h5_path(path: Path) -> bool:
    return path.suffix.lower() in H5_SUFFIXES


def _decode_value(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return value


def read_h5_table(h5_path: Path, group_path: str) -> dict[str, np.ndarray]:
    with h5py.File(h5_path, "r") as h5:
        if group_path not in h5:
            raise ValueError(f"HDF5 archive has no '{group_path}' table: {h5_path}")
        node = h5[group_path]
        if isinstance(node, h5py.Dataset):
            values = node[()]
            if values.dtype.names:
                return {name: np.asarray(values[name]) for name in values.dtype.names}
            raise ValueError(f"HDF5 node '{group_path}' is not a column table.")
        return {str(name): np.asarray(dataset[()]) for name, dataset in node.items()}


def _read_csv_table(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV file is empty: {path}")
    return {
        name: np.asarray([row.get(name, "") for row in rows])
        for name in rows[0]
    }


def _numeric_column(table: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    if name not in table:
        raise ValueError(f"Required column '{name}' is missing.")
    values = []
    for value in table[name]:
        try:
            values.append(float(_decode_value(value)))
        except (TypeError, ValueError):
            values.append(np.nan)
    return np.asarray(values, dtype=float)


def _discover_single(parent: Path, patterns: tuple[str, ...], *, label: str) -> Path | None:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(path for path in parent.glob(pattern) if path.is_file())
    unique = sorted(set(matches))
    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        raise ValueError(
            f"Multiple {label} files were found beside the video; pass one explicitly: "
            + ", ".join(str(path) for path in unique)
        )
    return None


def discover_frame_times_csv(video_path: Path) -> Path | None:
    exact = video_path.with_name(f"{video_path.stem}_frames.csv")
    if exact.exists():
        return exact
    return _discover_single(video_path.parent, ("*_frames.csv",), label="frame timestamp")


def discover_schedule_log_csv(video_path: Path) -> Path | None:
    return _discover_single(video_path.parent, ("schedule_log_*.csv",), label="schedule log")


def load_frame_timeline(
    source: str | Path,
    *,
    video_path: Path,
    frame_count: int,
    container_fps: float,
    frame_times_csv: str | Path | None = None,
) -> FrameTimeline:
    source_path = Path(source)
    table: dict[str, np.ndarray] | None = None
    description = ""

    if frame_times_csv is not None:
        csv_path = Path(frame_times_csv)
        table = _read_csv_table(csv_path)
        description = str(csv_path)
    elif is_h5_path(source_path):
        table = read_h5_table(source_path, "logs/frame_timestamps")
        description = f"{source_path}:logs/frame_timestamps"
    else:
        csv_path = discover_frame_times_csv(video_path)
        if csv_path is not None:
            table = _read_csv_table(csv_path)
            description = str(csv_path)

    if table is not None:
        column_name = "t_capture_s" if "t_capture_s" in table else "time_s"
        frame_times = _numeric_column(table, column_name)
        frame_times = frame_times[np.isfinite(frame_times)]
        if len(frame_times) != frame_count:
            raise ValueError(
                f"Video has {frame_count} frames but its timestamp table has "
                f"{len(frame_times)} valid rows."
            )
        if len(frame_times) > 1 and np.any(np.diff(frame_times) < 0):
            raise ValueError("Frame timestamps must be monotonically nondecreasing.")
        return FrameTimeline(
            frame_times_s=frame_times,
            elapsed_s=frame_times - frame_times[0],
            source=description,
        )

    if not np.isfinite(container_fps) or container_fps <= 0:
        raise ValueError("No frame timestamps were found and the video FPS is invalid.")
    elapsed = np.arange(frame_count, dtype=float) / float(container_fps)
    return FrameTimeline(
        frame_times_s=elapsed.copy(),
        elapsed_s=elapsed,
        source=f"container FPS ({container_fps:.9g})",
    )


def load_schedule_table(
    source: str | Path,
    *,
    video_path: Path,
    schedule_log_csv: str | Path | None = None,
) -> tuple[dict[str, np.ndarray] | None, str | None]:
    source_path = Path(source)
    if schedule_log_csv is not None:
        path = Path(schedule_log_csv)
        return _read_csv_table(path), str(path)
    if is_h5_path(source_path):
        try:
            return read_h5_table(source_path, "logs/schedule_log"), (
                f"{source_path}:logs/schedule_log"
            )
        except ValueError:
            return None, None
    path = discover_schedule_log_csv(video_path)
    if path is None:
        return None, None
    return _read_csv_table(path), str(path)


def h5_video_attribute(source: str | Path, name: str):
    path = Path(source)
    if not is_h5_path(path):
        return None
    with h5py.File(path, "r") as h5:
        if "video" not in h5:
            return None
        return _decode_value(h5["video"].attrs.get(name))


def guess_video_extension(header: bytes) -> str:
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return ".avi"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return ".mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return ".mkv"
    if header.startswith(b"OggS"):
        return ".ogv"
    return ".avi"


def h5_encoded_video_extension(source: str | Path) -> str:
    path = Path(source)
    with h5py.File(path, "r") as h5:
        if "video/raw_video_binary" not in h5:
            raise ValueError(f"No encoded video was found in {path}.")
        dataset = h5["video/raw_video_binary"]
        sample = np.asarray(
            dataset[: min(4096, int(dataset.shape[0]))], dtype=np.uint8
        ).tobytes()
    return guess_video_extension(sample)


def stream_h5_video_to_file(source: str | Path, destination: str | Path) -> Path:
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source_path, "r") as h5:
        if "video/raw_video_binary" not in h5:
            raise ValueError(f"No encoded video was found in {source_path}.")
        dataset = h5["video/raw_video_binary"]
        chunk_size = 8 * 1024 * 1024
        with destination_path.open("wb") as handle:
            for start in range(0, int(dataset.shape[0]), chunk_size):
                end = min(int(dataset.shape[0]), start + chunk_size)
                handle.write(np.asarray(dataset[start:end], dtype=np.uint8).tobytes())
    return destination_path


@contextmanager
def materialized_video(
    source: str | Path,
    *,
    temp_dir: str | Path | None = None,
) -> Iterator[Path]:
    source_path = Path(source).resolve()
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if not is_h5_path(source_path):
        if source_path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"Unsupported video file type: {source_path.suffix}")
        yield source_path
        return

    temp_path: Path | None = None
    try:
        with h5py.File(source_path, "r") as h5:
            if "video/raw_video_binary" not in h5:
                raise ValueError(f"No encoded video was found in {source_path}.")
            dataset = h5["video/raw_video_binary"]
            sample = np.asarray(
                dataset[: min(4096, int(dataset.shape[0]))], dtype=np.uint8
            ).tobytes()
            suffix = guess_video_extension(sample)
            temporary_directory = Path(temp_dir).resolve() if temp_dir is not None else None
            if temporary_directory is not None:
                temporary_directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
                dir=temporary_directory,
            ) as handle:
                temp_path = Path(handle.name)
                chunk_size = 8 * 1024 * 1024
                for start in range(0, int(dataset.shape[0]), chunk_size):
                    end = min(int(dataset.shape[0]), start + chunk_size)
                    handle.write(np.asarray(dataset[start:end], dtype=np.uint8).tobytes())
        yield temp_path
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def default_output_directory(source: str | Path, workflow_name: str) -> Path:
    source_path = Path(source).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return source_path.parent / "postprocessing" / f"{source_path.stem}_{workflow_name}_{stamp}"


def prepare_output_directory(path: Path, *, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {path}. Choose another directory or use overwrite=True."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "FrameTimeline",
    "_decode_value",
    "_numeric_column",
    "default_output_directory",
    "h5_video_attribute",
    "h5_encoded_video_extension",
    "is_h5_path",
    "load_frame_timeline",
    "load_schedule_table",
    "materialized_video",
    "prepare_output_directory",
    "read_h5_table",
    "stream_h5_video_to_file",
]
