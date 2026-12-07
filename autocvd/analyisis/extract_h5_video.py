from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def _decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, list):
            return [_decode_attr(item) for item in converted]
        return _decode_attr(converted)
    return value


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


def read_video_metadata(h5_path) -> dict:
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as h5:
        if "video" not in h5:
            raise ValueError(f"No 'video' group found in {h5_path}.")
        return {
            str(key): _decode_attr(value)
            for key, value in h5["video"].attrs.items()
        }


def extract_video_from_h5(h5_path, output_path=None, *, overwrite: bool = False) -> Path:
    h5_path = Path(h5_path)

    with h5py.File(h5_path, "r") as h5:
        if "video" not in h5 or "raw_video_binary" not in h5["video"]:
            raise ValueError(f"No embedded video dataset found in {h5_path}.")
        video_bytes = memoryview(h5["video"]["raw_video_binary"][()]).tobytes()

    extension = guess_video_extension(video_bytes)
    if output_path is None:
        output_path = h5_path.with_suffix(extension)
    else:
        output_path = Path(output_path)
        if output_path.suffix == "":
            output_path = output_path.with_suffix(extension)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {output_path}. Use overwrite=True or --overwrite."
        )

    output_path.write_bytes(video_bytes)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract the embedded video from an AutoCVD HDF5 archive."
    )
    parser.add_argument("h5_path", help="Path to the AutoCVD HDF5 file.")
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        help="Optional output video path. If omitted, uses the HDF5 filename with the detected video extension.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output video file if it already exists.",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Print video metadata without extracting the video.",
    )
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    metadata = read_video_metadata(args.h5_path)
    print("Video metadata:")
    for key in sorted(metadata):
        print(f"  {key}: {metadata[key]}")

    if args.metadata_only:
        return 0

    output_path = extract_video_from_h5(
        args.h5_path,
        output_path=args.output_path,
        overwrite=args.overwrite,
    )
    print(f"Extracted video: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
