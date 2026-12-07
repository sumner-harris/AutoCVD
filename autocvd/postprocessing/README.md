# AutoCVD post-processing

These workflows are offline and do not connect to furnace hardware.

## Real-time video workflow

`process_realtime_video()` uses the captured-frame timestamps to correct a
video whose container FPS does not reflect acquisition time. Every encoded
frame is retained once. With `overlay=True`, the Ar line shows measured mass
flow when it is logged; if only a commanded value is available, the overlay
labels it as an Ar setpoint.

The default is a fast AVI encoded-stream copy with a small timing-header edit.
It does not decode or re-encode frames, so it is substantially faster and does
not introduce compression changes. Use `overlay=True` only when a human-viewed
copy with real-time/Z1/Z2/Ar text is needed; overlays require a slower OpenCV
re-encode and should not be used as segmentation input.

```python
from autocvd.postprocessing import process_realtime_video

result = process_realtime_video(
    r"C:\data\run\video_20260819_171626.avi",
)
print(result.output_path)
```

For a standalone video, the workflow automatically looks for a matching
`<video_stem>_frames.csv`. An explicit timestamp CSV can be supplied with
`frame_times_csv=`. For an AutoCVD H5/HDF5 archive it reads
`logs/frame_timestamps` and streams `video/raw_video_binary`.

Command line:

```powershell
uv run autocvd-video-process "C:\data\run\video.avi"
uv run autocvd-video-process "C:\data\run.h5"
uv run autocvd-video-process "C:\data\run.h5" --overlay
```

## Segmentation workflow

`run_segmentation()` requires only a video or AutoCVD H5 archive and a
video-relative time range. It samples 30 evenly spaced frames by default,
segments visible WS2 features, and saves measurements, frame overlays, a
contact sheet, and coverage/rate plots.

```python
from autocvd.postprocessing import run_segmentation

result = run_segmentation(
    r"C:\data\run.h5",
    start_s=960,
    end_s=1030,
)
print(result.measurements_csv)
```

Standalone videos use a matching sibling frame-timestamp CSV when present and
otherwise fall back to container FPS. H5 archives use embedded timestamps.
The H5 objective pixel scale is used when available; otherwise the current WS2
method default of 9.1631 pixels/µm is recorded explicitly in metadata. Override
it with `pixels_per_um=` for another objective or resolution.

Raw coverage and raw gradient-based rate are the default. The earlier
nondecreasing curve behavior is available only when explicitly requested with
`monotonic_coverage=True` or `--monotonic-coverage`; raw coverage is always
preserved in the CSV.

Command line:

```powershell
uv run autocvd-segment "C:\data\run\video.avi" 960 1030
uv run autocvd-segment "C:\data\run.h5" 960 1030 --points 30
```
