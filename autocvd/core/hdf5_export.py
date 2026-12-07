"""Build an HDF5 archive from a single AutoCVD recipe run folder."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

AI_READY_VIDEO_DATASET_NAME = "video_frames_224x224_rgb"
AI_READY_VIDEO_TARGET_SIZE = (224, 224)
AI_READY_VIDEO_CHUNK_FRAMES = 16


def _require_h5py():
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "HDF5 export requires the 'h5py' package. Install AutoCVD with h5py available."
        ) from exc
    return h5py


def _string_dataset(group, name: str, values, *, h5py):
    dtype = h5py.string_dtype(encoding="utf-8")
    cleaned = ["" if value is None else str(value) for value in values]
    group.create_dataset(name, data=cleaned, dtype=dtype)


def _set_string_list_attr(h5_obj, name: str, values, *, h5py):
    dtype = h5py.string_dtype(encoding="utf-8")
    cleaned = ["" if value is None else str(value) for value in values]
    h5_obj.attrs.create(name, np.array(cleaned, dtype=dtype))


def _set_scalar_attr(h5_obj, name: str, value):
    if value is None:
        return

    if isinstance(value, (str, bytes, np.bytes_)):
        h5_obj.attrs[name] = _decode_h5_text(value)
        return

    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        h5_obj.attrs[name] = value
        return

    h5_obj.attrs[name] = _json_string(value)


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "AI-ready video export requires the 'opencv-python' package."
        ) from exc
    return cv2


def save_dataframe_as_group(parent_group, group_name: str, df: pd.DataFrame, *, h5py):
    """Save each DataFrame column as one dataset inside an HDF5 group."""

    group = parent_group.create_group(group_name)

    for column in df.columns:
        series = df[column]

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            _string_dataset(group, str(column), series.tolist(), h5py=h5py)
            continue

        values = series.to_numpy()
        if values.dtype == object:
            _string_dataset(group, str(column), series.tolist(), h5py=h5py)
        else:
            group.create_dataset(str(column), data=values)


def save_metadata_table_to_hdf5(h5, metadata_table: Iterable[Mapping[str, object]], *, h5py):
    """Save GUI metadata rows into the archive."""

    metadata_rows = list(metadata_table)
    metadata_group = h5.create_group("metadata_table")

    _string_dataset(
        metadata_group,
        "key",
        [row.get("key", "") for row in metadata_rows],
        h5py=h5py,
    )
    _string_dataset(
        metadata_group,
        "value",
        [row.get("value", "") for row in metadata_rows],
        h5py=h5py,
    )
    _string_dataset(
        metadata_group,
        "unit_or_notes",
        [row.get("unit_or_notes", "") for row in metadata_rows],
        h5py=h5py,
    )


def _first_existing_file(run_dir: Path, *patterns: str) -> Path | None:
    for pattern in patterns:
        matches = sorted(run_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _json_string(value) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value)
    return str(value)


def _decode_h5_text(value) -> str:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        else:
            raise ValueError("Expected scalar HDF5 string value.")

    if isinstance(value, memoryview):
        value = value.tobytes()

    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")

    return str(value)


def _decode_h5_string_list(values) -> list[str]:
    array = np.asarray(values)
    if array.ndim == 0:
        return [_decode_h5_text(array.item())]
    return [_decode_h5_text(item) for item in array.tolist()]


def guess_video_extension(video_bytes: bytes) -> str:
    if video_bytes.startswith(b"RIFF") and video_bytes[8:12] == b"AVI ":
        return ".avi"
    if len(video_bytes) >= 8 and video_bytes[4:8] == b"ftyp":
        return ".mp4"
    if video_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return ".mkv"
    if video_bytes.startswith(b"OggS"):
        return ".ogv"
    if video_bytes.startswith(b"\x00\x00\x01\xba") or video_bytes.startswith(b"\x00\x00\x01\xb3"):
        return ".mpg"
    return ".bin"


def _stream_h5_byte_dataset_to_file(dataset, destination_path: Path, *, chunk_size: int = 8 * 1024 * 1024):
    total_bytes = int(dataset.shape[0])
    with open(destination_path, "wb") as f:
        for start in range(0, total_bytes, chunk_size):
            end = min(total_bytes, start + chunk_size)
            f.write(np.asarray(dataset[start:end], dtype=np.uint8).tobytes())


def _stream_video_file_to_h5_dataset(
    video_group,
    video_path: Path,
    *,
    dataset_name: str = "raw_video_binary",
    chunk_size: int = 8 * 1024 * 1024,
):
    """Store encoded video bytes without loading the complete file into RAM."""

    video_size = int(video_path.stat().st_size)
    if video_size <= 0:
        raise ValueError(f"Video file is empty: {video_path}")
    dataset = video_group.create_dataset(
        dataset_name,
        shape=(video_size,),
        dtype=np.uint8,
        chunks=(min(chunk_size, video_size),),
    )
    with video_path.open("rb") as source:
        offset = 0
        while offset < video_size:
            block = source.read(min(chunk_size, video_size - offset))
            if not block:
                raise RuntimeError(
                    f"Unexpected end of video at byte {offset} of {video_size}: {video_path}"
                )
            dataset[offset : offset + len(block)] = np.frombuffer(block, dtype=np.uint8)
            offset += len(block)
    return dataset


def _flush_frame_batch(dataset, frames_batch: list[np.ndarray], frame_offset: int):
    if not frames_batch:
        return frame_offset

    batch = np.stack(frames_batch, axis=0).astype(np.uint8, copy=False)
    next_offset = frame_offset + batch.shape[0]
    dataset.resize((next_offset,) + dataset.shape[1:])
    dataset[frame_offset:next_offset] = batch
    return next_offset


def _write_ai_ready_video_dataset(
    video_group,
    *,
    video_path: Path,
    h5py,
    dataset_name: str = AI_READY_VIDEO_DATASET_NAME,
    target_size: tuple[int, int] = AI_READY_VIDEO_TARGET_SIZE,
    overwrite: bool = True,
) -> int:
    cv2 = _require_cv2()

    if dataset_name in video_group:
        if overwrite:
            del video_group[dataset_name]
        else:
            return int(video_group[dataset_name].shape[0])

    target_height, target_width = int(target_size[0]), int(target_size[1])
    dataset = video_group.create_dataset(
        dataset_name,
        shape=(0, target_height, target_width, 3),
        maxshape=(None, target_height, target_width, 3),
        chunks=(1, target_height, target_width, 3),
        compression="gzip",
        compression_opts=1,
        dtype=np.uint8,
    )
    dataset.attrs["layout"] = "N,H,W,C"
    dataset.attrs["color_space"] = "RGB"
    dataset.attrs["frame_height"] = target_height
    dataset.attrs["frame_width"] = target_width
    dataset.attrs["channels"] = 3
    dataset.attrs["source"] = "decoded_from_encoded_video"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        del video_group[dataset_name]
        raise RuntimeError(f"Unable to decode video for AI-ready dataset: {video_path}")

    frames_batch: list[np.ndarray] = []
    frame_offset = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            resized = cv2.resize(
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            frames_batch.append(resized.astype(np.uint8, copy=False))

            if len(frames_batch) >= AI_READY_VIDEO_CHUNK_FRAMES:
                frame_offset = _flush_frame_batch(dataset, frames_batch, frame_offset)
                frames_batch.clear()

        frame_offset = _flush_frame_batch(dataset, frames_batch, frame_offset)
    finally:
        capture.release()

    dataset.attrs["frame_count"] = int(frame_offset)
    return int(frame_offset)


def add_ai_ready_video_dataset_to_h5(
    h5_path,
    *,
    overwrite: bool = False,
    dataset_name: str = AI_READY_VIDEO_DATASET_NAME,
    target_size: tuple[int, int] = AI_READY_VIDEO_TARGET_SIZE,
) -> int:
    """
    Add or refresh the AI-ready resized frame dataset inside an existing HDF5 archive.
    """

    h5py = _require_h5py()
    h5_path = Path(h5_path)

    with h5py.File(h5_path, "r+") as h5:
        if "video" not in h5:
            raise ValueError(f"No 'video' group found in {h5_path}.")

        video_group = h5["video"]
        if "raw_video_binary" not in video_group:
            raise ValueError(f"No encoded video dataset found in {h5_path}.")

        suffix = ".avi"
        temp_path = None
        try:
            sample = np.asarray(
                video_group["raw_video_binary"][: min(4096, int(video_group["raw_video_binary"].shape[0]))],
                dtype=np.uint8,
            ).tobytes()
            suffix = guess_video_extension(sample)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_path = Path(temp_file.name)
            _stream_h5_byte_dataset_to_file(video_group["raw_video_binary"], temp_path)
            frame_count = _write_ai_ready_video_dataset(
                video_group,
                video_path=temp_path,
                h5py=h5py,
                dataset_name=dataset_name,
                target_size=target_size,
                overwrite=overwrite,
            )
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return frame_count


def load_recipe_payload_from_h5(h5_path) -> dict:
    """Read the embedded recipe JSON payload from an AutoCVD HDF5 archive."""

    h5py = _require_h5py()

    with h5py.File(h5_path, "r") as h5:
        if "recipe" not in h5:
            raise ValueError("HDF5 file does not contain a 'recipe' group.")

        recipe_group = h5["recipe"]
        if "recipe_json_text" not in recipe_group:
            raise ValueError("HDF5 file does not contain embedded recipe JSON text.")

        payload_text = _decode_h5_text(recipe_group["recipe_json_text"][()])
        payload = json.loads(payload_text)
        if not isinstance(payload, dict):
            raise ValueError("Embedded recipe payload is not a JSON object.")
        return payload


def load_metadata_rows_from_h5(h5_path) -> list[dict[str, str]]:
    """Read metadata rows from an AutoCVD HDF5 archive."""

    h5py = _require_h5py()

    with h5py.File(h5_path, "r") as h5:
        if "metadata_table" not in h5:
            return []

        metadata_group = h5["metadata_table"]
        if "key" not in metadata_group or "value" not in metadata_group:
            return []

        keys = _decode_h5_string_list(metadata_group["key"][()])
        values = _decode_h5_string_list(metadata_group["value"][()])

        if "unit_or_notes" in metadata_group:
            notes = _decode_h5_string_list(metadata_group["unit_or_notes"][()])
        elif "unit" in metadata_group:
            notes = _decode_h5_string_list(metadata_group["unit"][()])
        else:
            notes = [""] * len(keys)

        row_count = max(len(keys), len(values), len(notes))
        rows = []
        for index in range(row_count):
            rows.append(
                {
                    "key": keys[index] if index < len(keys) else "",
                    "value": values[index] if index < len(values) else "",
                    "unit_or_notes": notes[index] if index < len(notes) else "",
                }
            )
        return rows


def create_h5_from_saved_files(
    run_folder,
    metadata_table: Iterable[Mapping[str, object]],
    *,
    output_name: str = "experiment_archive.h5",
    output_path=None,
    recipe_payload: Mapping[str, object] | None = None,
    recipe_filename: str | None = None,
    video_metadata: Mapping[str, object] | None = None,
) -> Path:
    """
    Convert one recipe run folder into a single HDF5 archive.

    The folder is expected to contain the raw run outputs generated by the GUI:
    recipe JSON, schedule log CSV, optional frame timestamp CSV, and optional
    video.
    """

    h5py = _require_h5py()

    run_dir = Path(run_folder)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_h5_path = Path(output_path) if output_path is not None else run_dir / output_name
    output_h5_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_rows = list(metadata_table)

    with h5py.File(output_h5_path, "w") as h5:
        h5.attrs["created_at"] = datetime.now().isoformat(timespec="seconds")

        metadata_keys = [row.get("key", "") for row in metadata_rows]
        metadata_values = [row.get("value", "") for row in metadata_rows]
        metadata_unit_or_notes = [row.get("unit_or_notes", "") for row in metadata_rows]

        _set_string_list_attr(h5, "metadata_keys", metadata_keys, h5py=h5py)
        _set_string_list_attr(h5, "metadata_values", metadata_values, h5py=h5py)
        _set_string_list_attr(
            h5,
            "metadata_unit_or_notes",
            metadata_unit_or_notes,
            h5py=h5py,
        )

        for item in metadata_rows:
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            unit_or_notes = str(item.get("unit_or_notes", "")).strip()
            if key:
                _set_string_list_attr(h5, key, [value, unit_or_notes], h5py=h5py)

        save_metadata_table_to_hdf5(h5, metadata_rows, h5py=h5py)

        recipe_group = h5.create_group("recipe")
        recipe_path = _first_existing_file(run_dir, "recipe_*.json", "*.json")
        recipe_data = None
        recipe_load_error = None

        if recipe_path is not None:
            try:
                recipe_data = json.loads(recipe_path.read_text(encoding="utf-8"))
                recipe_group.attrs["recipe_filename"] = recipe_path.name
                recipe_group.attrs["recipe_source"] = "file"
            except Exception as exc:
                recipe_load_error = str(exc)

        if recipe_data is None and recipe_payload is not None:
            recipe_data = dict(recipe_payload)
            recipe_group.attrs["recipe_filename"] = recipe_filename or "recipe_from_memory.json"
            recipe_group.attrs["recipe_source"] = "memory"

        if recipe_data is not None:
            recipe_text_dtype = h5py.string_dtype(encoding="utf-8")
            recipe_group.create_dataset(
                "recipe_json_text",
                data=json.dumps(recipe_data, indent=2),
                dtype=recipe_text_dtype,
            )
            for key, value in recipe_data.items():
                recipe_group.attrs[str(key)] = _json_string(value)
        else:
            recipe_group.attrs["note"] = "No recipe JSON file found"
            if recipe_load_error:
                recipe_group.attrs["recipe_load_error"] = recipe_load_error

        logs_group = h5.create_group("logs")

        schedule_path = _first_existing_file(run_dir, "schedule_log_*.csv")
        if schedule_path is not None:
            logs_group.attrs["schedule_log_filename"] = schedule_path.name
            save_dataframe_as_group(
                logs_group,
                "schedule_log",
                pd.read_csv(schedule_path),
                h5py=h5py,
            )
        else:
            logs_group.attrs["schedule_log_note"] = "No schedule log CSV file found"

        frame_path = _first_existing_file(run_dir, "*_frames.csv")
        if frame_path is not None:
            logs_group.attrs["frame_timestamp_filename"] = frame_path.name
            save_dataframe_as_group(
                logs_group,
                "frame_timestamps",
                pd.read_csv(frame_path),
                h5py=h5py,
            )
        else:
            logs_group.attrs["frame_timestamp_note"] = "No frame timestamp CSV file found"

        video_group = h5.create_group("video")
        for attr_name, attr_value in dict(video_metadata or {}).items():
            _set_scalar_attr(video_group, str(attr_name), attr_value)

        video_path = _first_existing_file(run_dir, "*.avi", "*.mp4", "*.mov")
        if video_path is not None:
            _stream_video_file_to_h5_dataset(video_group, video_path)
            video_group.attrs["video_size_bytes"] = int(video_path.stat().st_size)
            _write_ai_ready_video_dataset(
                video_group,
                video_path=video_path,
                h5py=h5py,
                dataset_name=AI_READY_VIDEO_DATASET_NAME,
                target_size=AI_READY_VIDEO_TARGET_SIZE,
                overwrite=True,
            )

    return output_h5_path
