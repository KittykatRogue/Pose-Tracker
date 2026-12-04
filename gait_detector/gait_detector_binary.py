#!/usr/bin/env python3
"""Run one Raspberry Pi 5 gait trial and show its result on three LEDs."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from gpiozero import LEDBoard


# Left to right: binary weights 4, 2, 1. GPIO numbers use BCM numbering.
LED_GPIOS = (17, 27, 22)
PERSON_IDS = {
    "Ace": 1,
    "Alia": 2,
    "Brooke": 3,
    "Edgar": 4,
    "Henry": 5,
    "Nick": 6,
}
UNKNOWN_ID = 7

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CALIBRATION_SECONDS = 15.0
DETECTION_SECONDS = 45.0
WINDOW_SECONDS = 5.0
CAMERA_FRAME_RATE = 30.0
MODEL_FILE = Path(__file__).resolve().parent / "model" / "gait_model.joblib"


def show_number(leds: LEDBoard, number: int) -> None:
    """Write the three binary digits in left-to-right LED order."""
    leds.value = tuple(int(bit) for bit in f"{number:03b}")


def test_leds(leds: LEDBoard) -> None:
    for label, number in (("Left", 4), ("Middle", 2), ("Right", 1), ("All", 7)):
        print(f"{label}: {number:03b}", flush=True)
        show_number(leds, number)
        time.sleep(1)


class PoseTracker:
    """Convert each frame into the eight landmarks used by the model."""

    LANDMARK_INDICES = (23, 24, 25, 26, 27, 28, 11, 12)

    def __init__(self) -> None:
        import mediapipe as mp

        pose_module = getattr(getattr(mp, "solutions", None), "pose", None)
        if pose_module is None:
            try:
                from mediapipe.python.solutions import pose as pose_module
            except ImportError as exc:
                raise RuntimeError(
                    "MediaPipe's legacy Pose API is required. See the README for Pi setup."
                ) from exc

        self.pose = pose_module.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame: np.ndarray) -> np.ndarray | None:
        import cv2
        import numpy as np

        result = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks.landmark
        height, width = frame.shape[:2]
        points = []
        for index in self.LANDMARK_INDICES:
            landmark = landmarks[index]
            if landmark.visibility < 0.50:
                return None
            points.extend((landmark.x * width, landmark.y * height))
        return np.asarray(points, dtype=float)

    def close(self) -> None:
        self.pose.close()


class CameraSource:
    """Read mirrored frames from the USB camera using OpenCV."""

    def __init__(self) -> None:
        self.camera = None

    def start(self) -> None:
        import cv2

        self.camera = cv2.VideoCapture(CAMERA_INDEX)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        if not self.camera.isOpened():
            raise RuntimeError(
                f"Could not open USB camera index {CAMERA_INDEX}. Check the USB connection."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        for _ in range(3):
            self.camera.read()
        height, width = self.read().shape[:2]
        print(f"Camera frame size: {width}×{height}", flush=True)

    def read(self) -> np.ndarray:
        import cv2

        success, frame = self.camera.read()
        if not success or frame is None:
            raise RuntimeError("Could not read a frame from the USB camera.")
        return cv2.flip(frame, 1)

    def close(self) -> None:
        if self.camera is not None:
            self.camera.release()


def extract_features(points: list[np.ndarray]) -> list[np.ndarray]:
    """Apply the v2 live detector's feature extraction to complete windows."""
    import numpy as np
    from scipy.ndimage import median_filter

    from gait_model import window_features

    samples_per_window = int(WINDOW_SECONDS * CAMERA_FRAME_RATE)
    features = []
    for start in range(0, len(points) - samples_per_window + 1, samples_per_window):
        window = np.asarray(points[start:start + samples_per_window], dtype=float)
        if not np.all(np.isfinite(window)):
            continue
        window = median_filter(window, size=(3, 1), mode="nearest")
        try:
            features.append(window_features(window, CAMERA_FRAME_RATE))
        except ValueError:
            continue
    return features


def capture_trial(leds: LEDBoard) -> list[np.ndarray]:
    points = []
    with ExitStack() as resources:
        tracker = PoseTracker()
        resources.callback(tracker.close)
        camera = CameraSource()
        resources.callback(camera.close)
        camera.start()

        print("Calibrating for 15 seconds. Please stand still.", flush=True)
        leds.blink(on_time=0.25, off_time=0.25)
        calibration_end = time.monotonic() + CALIBRATION_SECONDS
        while time.monotonic() < calibration_end:
            camera.read()
        leds.off()

        print("Detecting for 45 seconds. Start walking.", flush=True)
        detection_end = time.monotonic() + DETECTION_SECONDS
        while time.monotonic() < detection_end:
            frame = camera.read()
            if time.monotonic() >= detection_end:
                break
            pose_points = tracker.process(frame)
            if pose_points is not None:
                points.append(pose_points)
    return points


def run_trial(leds: LEDBoard) -> None:
    from gait_model import TrainedGaitModel

    print("Loading the trained gait model.", flush=True)
    if not MODEL_FILE.is_file():
        raise RuntimeError(f"Missing model file: {MODEL_FILE}. Extract the whole ZIP.")
    model = TrainedGaitModel.load(MODEL_FILE)
    missing_ids = set(model.users) - PERSON_IDS.keys()
    if missing_ids:
        names = ", ".join(sorted(missing_ids))
        raise RuntimeError(f"Assign LED IDs in PERSON_IDS for these model labels: {names}")

    points = capture_trial(leds)
    features = extract_features(points)
    if features:
        name, _ = model.predict(features)
    else:
        name = "UNKNOWN"
        print(f"No complete usable gait window ({len(points)} usable pose frames).", flush=True)

    number = PERSON_IDS.get(name, UNKNOWN_ID)
    show_number(leds, number)
    print(f"Final result: {name} | ID {number} | LEDs {number:03b}", flush=True)
    print("Press Ctrl+C to clear the LEDs and exit.", flush=True)
    while True:
        time.sleep(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-leds", action="store_true",
        help="light each LED in turn without starting the camera or model",
    )
    args = parser.parse_args()

    try:
        from gpiozero import LEDBoard

        with LEDBoard(*LED_GPIOS, initial_value=False) as leds:
            try:
                if args.test_leds:
                    test_leds(leds)
                else:
                    run_trial(leds)
            finally:
                leds.off()
    except KeyboardInterrupt:
        print("\nLEDs off. Exiting.", flush=True)
    except Exception as exc:
        print(f"Detector error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
