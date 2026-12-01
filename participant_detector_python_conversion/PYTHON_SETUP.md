# Python gait detector setup

This is the Python conversion of the MATLAB `GaitAuthentication_v3` feature
pipeline. The MATLAB package itself is still useful as the source of the CSV
training data and the reference implementation.

## 1. Install packages

```bash
python -m pip install -r requirements.txt
```

On a Raspberry Pi, use the Pi's normal OpenCV/MediaPipe installation method if
`opencv-python` or `mediapipe` cannot be installed from pip.

## 2. Unzip the MATLAB folder

Keep the extracted folder containing `data/known` and `data/additional`.

## 3. Train the converted Python model once

```bash
python train_gait_model.py \
  --matlab-folder "/path/to/GaitAuthentication_v3 - Copy"
```

This creates:

```text
model/gait_model.joblib
```

The trained model uses the same 5-second, 30-Hz windows and the same 17
motion-only features as the supplied MATLAB source.

## 4. Start live detection

```bash
python participant_detector_pi.py
```

The USB camera is opened at camera index 0. Change `CAMERA_INDEX` to 1 if the
webcam is assigned a different index. The trial lasts 60 seconds: 15 seconds
of calibration followed by 45 seconds of walking data. The script makes one
final participant decision after the 45-second detection period, using all
complete 5-second gait windows.

This Python conversion has no saved MATLAB `.mat` bundle to import; it trains
an equivalent Python linear-SVM model from the supplied labeled CSV files.
