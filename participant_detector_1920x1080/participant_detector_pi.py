#!/usr/bin/env python3
"""
Standalone Raspberry Pi participant detector.

This file is ready for the trained model to be added later.  It starts without
command-line inputs, flashes an external calibration LED, and writes status to
an I2C text display.

Hardware defaults:
  - External LED: GPIO17 (physical pin 11), with a 220-1k ohm resistor
  - I2C text display: 16x2 LCD at address 0x27

Change the constants below after confirming the actual display and wiring.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from scipy.ndimage import median_filter

from gait_model import TrainedGaitModel, window_features

# ----------------------------- Configuration -----------------------------

LED_GPIO = 17
DISPLAY_I2C_ADDRESS = 0x27
DISPLAY_COLUMNS = 16
DISPLAY_ROWS = 2

# Keep the same OpenCV camera settings used by the working pose tracker.
CAMERA_INDEX = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080

CALIBRATION_SECONDS = 15.0
DETECTION_SECONDS = 45.0
WINDOW_SECONDS = 5.0
CAMERA_FRAME_RATE = 30.0
LAPTOP_MODE = True
WINDOW_TITLE = "Gait Participant Detector"

# Created by train_gait_model.py.  Keep the model beside this script.
MODEL_DIRECTORY = Path(__file__).resolve().parent / "model"


# ------------------------------ LED control -------------------------------

class CalibrationLED:
    """External GPIO LED.  Falls back safely when tested off the Pi."""

    def __init__(self, gpio: int):
        self._led = None
        try:
            from gpiozero import LED
            self._led = LED(gpio)
        except Exception as exc:
            print(f"LED unavailable; continuing without LED: {exc}")

    def on(self) -> None:
        if self._led:
            self._led.on()

    def off(self) -> None:
        if self._led:
            self._led.off()

    def close(self) -> None:
        self.off()
        if self._led:
            self._led.close()


# ----------------------------- Text display -------------------------------

class TextDisplay:
    """16x2 I2C LCD wrapper with a console fallback.

    The LCD must be confirmed before deployment.  This uses the common
    RPLCD/I2C configuration for PCF8574-based 1602 displays.
    """

    def __init__(self, address: int):
        self._lcd = None
        try:
            from RPLCD.i2c import CharLCD
            self._lcd = CharLCD(
                i2c_expander="PCF8574",
                address=address,
                port=1,
                cols=DISPLAY_COLUMNS,
                rows=DISPLAY_ROWS,
                charmap="A00",
                auto_linebreaks=False,
            )
            self.clear()
        except Exception as exc:
            print(f"Display unavailable; using console output: {exc}")

    def show(self, line1: str, line2: str = "") -> None:
        line1 = str(line1)[:DISPLAY_COLUMNS].ljust(DISPLAY_COLUMNS)
        line2 = str(line2)[:DISPLAY_COLUMNS].ljust(DISPLAY_COLUMNS)
        print(f"DISPLAY: {line1.strip()} | {line2.strip()}")
        if self._lcd:
            self._lcd.clear()
            self._lcd.write_string(line1)
            self._lcd.crlf()
            self._lcd.write_string(line2)

    def clear(self) -> None:
        if self._lcd:
            self._lcd.clear()

    def close(self) -> None:
        if self._lcd:
            self._lcd.clear()
            self._lcd.close(clear=True)


# -------------------------- Camera/model hooks ----------------------------

class ParticipantModel:
    """Python version of the MATLAB gait feature/SVM model."""

    def __init__(self) -> None:
        self.ready = False
        self.model: Optional[TrainedGaitModel] = None

    def load(self) -> None:
        """Load the model produced by train_gait_model.py."""
        model_file = MODEL_DIRECTORY / "gait_model.joblib"
        if not model_file.exists():
            print(f"No converted Python model found: {model_file}")
            self.ready = False
            return

        self.model = TrainedGaitModel.load(model_file)
        self.ready = True

    def extract_features(self, points: list[np.ndarray]) -> np.ndarray:
        """Extract one MATLAB feature vector from every complete 5-second window."""
        samples_per_window = int(WINDOW_SECONDS * CAMERA_FRAME_RATE)
        if len(points) < samples_per_window:
            raise ValueError("Not enough usable pose frames")

        features: list[np.ndarray] = []
        complete_windows = len(points) // samples_per_window
        for index in range(complete_windows):
            start = index * samples_per_window
            stop = start + samples_per_window
            window = np.asarray(points[start:stop], dtype=float)
            if not np.all(np.isfinite(window)):
                continue
            # Match MATLAB smoothdata(X, 1, 'movmedian', 3).
            window = median_filter(window, size=(3, 1), mode="nearest")
            try:
                features.append(window_features(window, CAMERA_FRAME_RATE))
            except ValueError:
                continue

        if not features:
            raise ValueError("No complete usable gait windows were found")
        return np.asarray(features, dtype=float)

    def predict(self, points: list[np.ndarray]) -> tuple[str, float]:
        if not self.ready or self.model is None:
            return "MODEL PENDING", float("-inf")
        features = self.extract_features(points)
        return self.model.predict(features)


class PoseTracker:
    """Convert camera frames into the eight landmarks used by MATLAB."""

    LANDMARK_INDEX = {
        "left_hip": 23, "right_hip": 24,
        "left_knee": 25, "right_knee": 26,
        "left_ankle": 27, "right_ankle": 28,
        "left_shoulder": 11, "right_shoulder": 12,
    }

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is required for live pose tracking. "
                "Install it with: pip install mediapipe"
            ) from exc
        # MediaPipe's newer releases no longer expose the legacy module as
        # mp.solutions. Try the legacy public path first, then its retained
        # compatibility module path.
        pose_module = getattr(getattr(mp, "solutions", None), "pose", None)
        if pose_module is None:
            try:
                from mediapipe.python.solutions import pose as pose_module
            except ImportError as exc:
                raise RuntimeError(
                    "This MediaPipe installation does not include the legacy "
                    "Pose API. Install a MediaPipe release with Pose support."
                ) from exc

        self.pose = pose_module.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame: Any) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks.landmark
        points = []
        for index in self.LANDMARK_INDEX.values():
            landmark = landmarks[index]
            if landmark.visibility < 0.50:
                return None
            points.extend([landmark.x * frame.shape[1], landmark.y * frame.shape[0]])
        return np.asarray(points, dtype=float)

    def close(self) -> None:
        self.pose.close()


class CameraSource:
    """OpenCV camera wrapper matching the original working recorder."""

    def __init__(self) -> None:
        self.camera = None

    def start(self) -> None:
        # This is the same capture path used by pose_tracker_5/6.py.
        # Try the default OpenCV backend first, then V4L2 for Raspberry Pi.
        self.camera = cv2.VideoCapture(CAMERA_INDEX)
        if not self.camera.isOpened():
            self.camera.release()
            v4l2 = getattr(cv2, "CAP_V4L2", None)
            self.camera = (cv2.VideoCapture(CAMERA_INDEX, v4l2)
                           if v4l2 is not None
                           else cv2.VideoCapture(CAMERA_INDEX))

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(
                f"Could not open camera index {CAMERA_INDEX}. "
                "Check the camera connection or change CAMERA_INDEX."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        # Let the camera settle before the first frame is consumed.
        for _ in range(3):
            self.camera.read()

    def read(self) -> Any:
        if self.camera is None:
            raise RuntimeError("Camera has not been started")

        success, frame = self.camera.read()
        if not success or frame is None:
            raise RuntimeError("Could not read a frame from the camera")

        # Preserve the mirrored view used by the original pose tracker.
        return cv2.flip(frame, 1)

    def close(self) -> None:
        if self.camera:
            self.camera.release()
            self.camera = None


# ------------------------------ Main program ------------------------------

def collect_calibration(camera: CameraSource, display: TextDisplay,
                        led: CalibrationLED,
                        preview: Optional[Callable[[Any], bool]] = None) -> list[Any]:
    """Collect startup frames while flashing the calibration LED."""
    display.show("Calibrating...", "Please stand still")
    frames: list[Any] = []
    end_time = time.monotonic() + CALIBRATION_SECONDS
    led_on = False
    next_toggle = 0.0

    while time.monotonic() < end_time:
        now = time.monotonic()
        if now >= next_toggle:
            led_on = not led_on
            (led.on if led_on else led.off)()
            next_toggle = now + 0.25
        frame = camera.read()
        frames.append(frame)
        if preview is not None and not preview(frame):
            raise KeyboardInterrupt
        time.sleep(0.01)

    led.off()
    return frames


def laptop_preview(frame: Any, line1: str, line2: str = "") -> bool:
    """Show status text over the live USB-camera image.

    Returns False when the user presses Q or Escape.
    """
    view = frame.copy()
    cv2.rectangle(view, (0, 0), (view.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(view, line1, (18, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2, cv2.LINE_AA)
    if line2:
        cv2.putText(view, line2, (18, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW_TITLE, view)
    key = cv2.waitKey(1) & 0xFF
    return key not in (ord("q"), 27)


def run() -> None:
    led = CalibrationLED(LED_GPIO)
    display = TextDisplay(DISPLAY_I2C_ADDRESS)
    camera = CameraSource()
    model = ParticipantModel()
    tracker: Optional[PoseTracker] = None
    points: list[np.ndarray] = []
    last_prediction = "Waiting..."

    try:
        if LAPTOP_MODE:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        display.show("Starting...", "Loading model")
        model.load()
        tracker = PoseTracker()
        camera.start()
        # Calibration is a 15-second settling/calibration period.
        if LAPTOP_MODE:
            collect_calibration(
                camera, display, led,
                lambda frame: laptop_preview(
                    frame, "CALIBRATING...", "Stand still; press Q to quit"))
        else:
            collect_calibration(camera, display, led)
        display.show("Ready", "Detecting...")

        detection_end = time.monotonic() + DETECTION_SECONDS
        last_frame = None
        while time.monotonic() < detection_end:
            frame = camera.read()
            last_frame = frame
            remaining = max(0.0, detection_end - time.monotonic())
            if LAPTOP_MODE:
                if not laptop_preview(
                    frame, "DETECTING...",
                    f"Keep walking | {remaining:04.1f} seconds remaining"):
                    break
            pose_points = tracker.process(frame)
            if pose_points is not None:
                points.append(pose_points)

        if len(points) < int(WINDOW_SECONDS * CAMERA_FRAME_RATE):
            raise RuntimeError("The trial ended before a complete gait window was captured")

        # Make exactly one recording-level decision using all complete windows.
        name, score = model.predict(points)
        last_prediction = name
        if name == "UNKNOWN":
            display.show("Result:", "UNKNOWN")
        else:
            display.show("Detected:", name)

        if LAPTOP_MODE and last_frame is not None:
            while laptop_preview(last_frame, "FINAL RESULT: " + name,
                                 "Press Q or Esc to finish"):
                pass

    except KeyboardInterrupt:
        display.show("Stopping...", "Goodbye")
    finally:
        led.close()
        camera.close()
        if tracker is not None:
            tracker.close()
        display.close()
        if LAPTOP_MODE:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
