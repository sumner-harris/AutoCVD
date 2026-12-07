"""Offline, hardware-independent AutoCVD video post-processing workflows."""

from .segmentation import SegmentationResult, SegmentationSettings, run_segmentation
from .video_processing import VideoProcessingResult, process_realtime_video

__all__ = [
    "SegmentationResult",
    "SegmentationSettings",
    "VideoProcessingResult",
    "process_realtime_video",
    "run_segmentation",
]
