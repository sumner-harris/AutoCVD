from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np

from autocvd.postprocessing import process_realtime_video, run_segmentation


class PostprocessingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.video_path = self.root / "synthetic.avi"
        writer = cv2.VideoWriter(
            str(self.video_path), cv2.VideoWriter_fourcc(*"XVID"), 60.0, (320, 240)
        )
        self.assertTrue(writer.isOpened())
        for index in range(12):
            frame = np.full((240, 320, 3), (190, 80, 210), dtype=np.uint8)
            cv2.circle(frame, (40 + index * 15, 120), 8 + index, (30, 30, 80), -1)
            writer.write(frame)
        writer.release()

        self.frame_times_path = self.root / "synthetic_frames.csv"
        with self.frame_times_path.open("w", newline="") as handle:
            output = csv.writer(handle)
            output.writerow(["frame_index", "t_capture_s"])
            for index in range(12):
                output.writerow([index + 1, 1000.0 + index * 0.2])

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_fast_avi_timing_correction_preserves_frames(self):
        result = process_realtime_video(
            self.video_path,
            self.root / "corrected.avi",
            frame_times_csv=self.frame_times_path,
        )
        self.assertEqual(result.frame_count, 12)
        self.assertAlmostEqual(result.output_fps, 5.0, places=2)
        self.assertIn("encoded-stream copy", result.method)

    def test_segmentation_accepts_embedded_h5_video(self):
        h5_path = self.root / "synthetic.h5"
        with h5py.File(h5_path, "w") as h5:
            video = h5.create_group("video")
            video.create_dataset(
                "raw_video_binary",
                data=np.fromfile(self.video_path, dtype=np.uint8),
                dtype=np.uint8,
            )
            video.attrs["objective_pixels_per_micron"] = 9.1631
            stamps = h5.create_group("logs").create_group("frame_timestamps")
            stamps.create_dataset("frame_index", data=np.arange(1, 13))
            stamps.create_dataset("t_capture_s", data=1000.0 + np.arange(12) * 0.2)

        result = run_segmentation(
            h5_path,
            0.0,
            2.0,
            output_dir=self.root / "segmentation",
            points=3,
        )
        self.assertEqual(result.selected_frame_count, 3)
        self.assertTrue(result.measurements_csv.exists())
        self.assertTrue(result.pixel_scale_source.startswith("HDF5"))

        video_result = process_realtime_video(h5_path, self.root / "h5_corrected.avi")
        self.assertEqual(video_result.frame_count, 12)
        self.assertAlmostEqual(video_result.output_fps, 5.0, places=2)
        self.assertIn("HDF5 AVI encoded-stream extraction", video_result.method)


if __name__ == "__main__":
    unittest.main()
