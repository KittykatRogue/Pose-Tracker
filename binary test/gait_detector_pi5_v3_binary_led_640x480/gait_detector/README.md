# Raspberry Pi 5 gait detector v3 — binary LEDs

This package includes the trained Python gait model built from the updated
MATLAB project. The detector uses a USB camera, requests 640×480, and shows
one result per trial using three LEDs.

## Wire the LEDs

With the Pi powered off, connect each GPIO through its own 330 Ω resistor to
the LED's anode (long leg). Connect each cathode (short leg) to a common
breadboard ground rail, and connect that rail to physical pin **6 (GND)**.
Disconnect the old LCD wiring.

| Breadboard position | Binary weight | BCM GPIO | Physical header pin |
| --- | ---: | ---: | ---: |
| Left | 4 | GPIO17 | 11 |
| Middle | 2 | GPIO27 | 13 |
| Right | 1 | GPIO22 | 15 |

## Run on the Pi

Copy the ZIP to the Pi and extract the whole folder so that
`model/gait_model.joblib` stays in place. Open the Pi Terminal in the
extracted folder.

If your existing detector environment already imports legacy MediaPipe Pose,
OpenCV, and GPIO Zero with lgpio, and uses scikit-learn 1.8.0, you can reuse it.
For a fresh setup on **64-bit Raspberry Pi OS Bookworm with Python 3.11**, run
the commands below. The pinned MediaPipe release also has a Python 3.12
ARM64 wheel. The pinned stack requires a compatible Python 3.11 or 3.12
environment, including an lgpio backend built for that interpreter.

```sh
sudo apt update
sudo apt install -y python3-venv python3-lgpio libgl1 libglib2.0-0 libportaudio2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-rpi.txt
```

Run the wiring check, then start a trial:

```sh
python gait_detector_pi5_v3_binary_led.py --test-leds
python gait_detector_pi5_v3_binary_led.py
```

The wiring check lights the left, middle, and right LEDs one at a time, then
all three together. During the trial, all three flash for the 15-second
calibration. Stand still while they flash. When they go dark, walk for the
45-second detection period. The final pattern stays lit until you press
**Ctrl+C**. Run the detector again to start another trial. The detector
reports the actual camera frame size and the result in the terminal.

## Read the result

Read left to right. `1` means lit and `0` means off.

| Number | LED pattern | Meaning |
| ---: | :---: | --- |
| 0 | `000` | LEDs off |
| 1 | `001` | Ace |
| 2 | `010` | Alia |
| 3 | `011` | Brooke |
| 4 | `100` | Edgar |
| 5 | `101` | Henry |
| 6 | `110` | Nick (includes Nikolas) |
| 7 | `111` | Unknown or insufficient usable pose data |

The live detector saves no video, images, or gait CSV files.

## Retrain

The packaged model is ready to use. To incorporate future approved recordings,
keep `feedback/corrections.csv` with the updated MATLAB project's `data` folder
and run this command from the extracted package:

```sh
python train_gait_model.py --matlab-folder "/path/to/GaitAuthentication_v3"
```

This writes `model/gait_model.joblib`. Check the `PERSON_IDS` mapping in the
detector if the model's enrolled names change.

[Raspberry Pi GPIO pinout](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#gpio-pinout-map) ·
[Raspberry Pi OS Python setup](https://www.raspberrypi.com/documentation/computers/os.html) ·
[MediaPipe ARM64 wheels](https://pypi.org/project/mediapipe/0.10.18/#files)
