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
from typing import Any, Optional

import cv2

# ----------------------------- Configuration -----------------------------

LED_GPIO = 17
DISPLAY_I2C_ADDRESS = 0x27
DISPLAY_COLUMNS = 16
DISPLAY_ROWS = 2

# Keep the same OpenCV camera settings used by the working pose tracker.
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CALIBRATION_SECONDS = 5.0
WINDOW_SECONDS = 3.0
PREDICTION_PERIOD_SECONDS = 0.25
MINIMUM_CONFIDENCE = 0.60

# The model will be copied here later.  Keep the model and scaler together.
MODEL_DIRECTORY = Path(__file__).resolve().parent / "model"

# Replace these with the names used by your friend’s model.
PARTICIPANT_NAMES = {
    0: "Participant 1",
    1: "Participant 2",
}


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
    """Temporary model adapter.

    Replace only load(), extract_features(), and predict() when the trained
    model is available.  The rest of the application can remain unchanged.
    """

    def __init__(self) -> None:
        self.ready = False
        self.model: Any = None
        self.scaler: Any = None

    def load(self) -> None:
        """Load model artifacts from MODEL_DIRECTORY.

        Expected future files could be model/model.joblib and
        model/scaler.joblib.  The exact format depends on the training code.
        """
        model_file = MODEL_DIRECTORY / "model.joblib"
        if not model_file.exists():
            print(f"No trained model found yet: {model_file}")
            self.ready = False
            return

        import joblib
        self.model = joblib.load(model_file)
        scaler_file = MODEL_DIRECTORY / "scaler.joblib"
        self.scaler = joblib.load(scaler_file) if scaler_file.exists() else None
        self.ready = True

    def extract_features(self, frames: list[Any]) -> Any:
        """Convert a 3-second frame window into the trained feature vector.

        This is intentionally a placeholder.  It must match the training
        pipeline exactly, including feature names, order, scaling, and units.
        """
        raise NotImplementedError("Add the same feature extraction used in training")

    def predict(self, frames: list[Any]) -> tuple[str, float]:
        if not self.ready:
            return "MODEL PENDING", 0.0

        features = self.extract_features(frames)
        if self.scaler is not None:
            features = self.scaler.transform(features)

        predicted_id = self.model.predict(features)[0]
        confidence = 1.0
        if hasattr(self.model, "predict_proba"):
            confidence = float(max(self.model.predict_proba(features)[0]))
        name = PARTICIPANT_NAMES.get(predicted_id, str(predicted_id))
        return name, confidence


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
            self.camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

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
                        led: CalibrationLED) -> list[Any]:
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
        frames.append(camera.read())
        time.sleep(0.01)

    led.off()
    return frames


def run() -> None:
    led = CalibrationLED(LED_GPIO)
    display = TextDisplay(DISPLAY_I2C_ADDRESS)
    camera = CameraSource()
    model = ParticipantModel()
    frames: list[Any] = []
    last_prediction = "Waiting..."

    try:
        display.show("Starting...", "Loading model")
        model.load()
        camera.start()
        collect_calibration(camera, display, led)
        display.show("Ready", "Detecting...")

        next_prediction = 0.0
        while True:
            frames.append(camera.read())
            # Keep approximately WINDOW_SECONDS of frames.  The exact frame
            # rate should be taken from the working recorder configuration.
            if len(frames) > 180:
                frames.pop(0)

            now = time.monotonic()
            if now >= next_prediction and len(frames) > 30:
                try:
                    name, confidence = model.predict(frames)
                    if confidence >= MINIMUM_CONFIDENCE:
                        last_prediction = name
                        display.show("Detected:", name)
                    else:
                        display.show("Uncertain", last_prediction)
                except NotImplementedError:
                    display.show("Model pending", "Awaiting model")
                next_prediction = now + PREDICTION_PERIOD_SECONDS

    except KeyboardInterrupt:
        display.show("Stopping...", "Goodbye")
    finally:
        led.close()
        camera.close()
        display.close()


if __name__ == "__main__":
    run()
