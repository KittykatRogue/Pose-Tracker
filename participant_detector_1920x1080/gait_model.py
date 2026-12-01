"""Python implementation of the MATLAB GaitAuthentication_v3 feature pipeline.

The MATLAB project uses 5-second, 30-Hz windows and 17 motion-only features.
This module extracts those same features from the exported CSV files and from
live MediaPipe landmark frames, then trains one linear SVM verifier per user.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FEATURE_NAMES = [
    "LeftKneeIQRDeg", "RightKneeIQRDeg",
    "LeftThighIQRDeg", "RightThighIQRDeg",
    "LeftShankIQRDeg", "RightShankIQRDeg",
    "PelvicObliquityIQRDeg", "TrunkLeanIQRDeg",
    "LeftAnkleHorizontalRange", "RightAnkleHorizontalRange",
    "LeftAnkleVerticalRange", "RightAnkleVerticalRange",
    "PelvisHorizontalRange", "PelvisVerticalRange",
    "AnkleVerticalCorrelation", "AnkleAmplitudeAsymmetry",
    "AnkleDifferenceFrequencyHz",
]


def canonical_user_name(name: str) -> str:
    """Normalize known duplicate participant labels from the MATLAB data."""
    cleaned = str(name).strip()
    if cleaned.casefold() == "alia":
        return "Alia"
    if cleaned.casefold() in {"nick", "nikolas"}:
        return "Nick"
    return cleaned

LANDMARKS = [
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_shoulder", "right_shoulder",
]


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u = a - b
    v = c - b
    denominator = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.sum(u * v, axis=1) / denominator
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _segment_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    return np.degrees(np.unwrap(np.arctan2(-d[:, 1], d[:, 0])))


def _iqr(x: np.ndarray) -> float:
    return float(np.percentile(x, 75) - np.percentile(x, 25))


def _robust_range(x: np.ndarray) -> float:
    return float(np.percentile(x, 90) - np.percentile(x, 10))


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = x - np.mean(x)
    y = y - np.mean(y)
    denominator = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return 0.0 if denominator <= 1e-12 else float(np.clip(np.sum(x * y) / denominator, -1, 1))


def _dominant_frequency(x: np.ndarray, fs: float) -> float:
    """Match the MATLAB 0.4--3 Hz FFT-band feature."""
    x = x - np.mean(x)
    n = len(x)
    if n < 4 or np.sum(x * x) <= 1e-12:
        return 0.0
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
    power = np.abs(np.fft.fft(x * window)) ** 2
    frequencies = np.arange(n) * fs / n
    band = np.flatnonzero((frequencies >= 0.4) & (frequencies <= 3.0))
    return 0.0 if len(band) == 0 else float(frequencies[band[np.argmax(power[band])]])


def window_features(points: np.ndarray, fs: float = 30.0) -> np.ndarray:
    """Extract the MATLAB windowFeatures.m 17-element feature vector.

    points shape: (samples, 16), ordered as x,y for the eight landmarks in
    LANDMARKS.
    """
    lh, rh, lk, rk, la, ra, ls, rs = [points[:, 2*i:2*i+2] for i in range(8)]
    pelvis = (lh + rh) / 2.0
    shoulder = (ls + rs) / 2.0
    torso = shoulder - pelvis
    scale = float(np.median(np.linalg.norm(torso, axis=1)))
    if not np.isfinite(scale) or scale <= 1:
        raise ValueError("degenerate body geometry")

    left_knee = _angle(lh, lk, la)
    right_knee = _angle(rh, rk, ra)
    left_thigh = _segment_angle(lh, lk)
    right_thigh = _segment_angle(rh, rk)
    left_shank = _segment_angle(lk, la)
    right_shank = _segment_angle(rk, ra)
    hip_line = rh - lh
    obliquity = np.degrees(np.unwrap(2 * np.arctan2(-hip_line[:, 1], hip_line[:, 0]))) / 2.0
    trunk_lean = np.degrees(np.unwrap(np.arctan2(torso[:, 0], -torso[:, 1])))

    if np.any(np.linalg.norm(hip_line, axis=1) <= 1):
        raise ValueError("degenerate hip geometry")

    left_ankle = (la - pelvis) / scale
    right_ankle = (ra - pelvis) / scale
    pelvis_motion = (pelvis - np.median(pelvis, axis=0)) / scale
    left_y = _robust_range(left_ankle[:, 1])
    right_y = _robust_range(right_ankle[:, 1])
    amplitude_sum = left_y + right_y
    asymmetry = 0.0 if amplitude_sum <= 1e-12 else abs(left_y - right_y) / amplitude_sum

    values = np.array([
        _iqr(left_knee), _iqr(right_knee), _iqr(left_thigh), _iqr(right_thigh),
        _iqr(left_shank), _iqr(right_shank), _iqr(obliquity), _iqr(trunk_lean),
        _robust_range(left_ankle[:, 0]), _robust_range(right_ankle[:, 0]),
        left_y, right_y, _robust_range(pelvis_motion[:, 0]),
        _robust_range(pelvis_motion[:, 1]), _correlation(left_ankle[:, 1], right_ankle[:, 1]),
        asymmetry, _dominant_frequency(left_ankle[:, 1] - right_ankle[:, 1], fs),
    ], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite feature")
    return values


def _csv_points(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    time = pd.to_numeric(frame["time_seconds"], errors="coerce").to_numpy(float)
    points = np.full((len(frame), 16), np.nan, dtype=float)
    for i, name in enumerate(LANDMARKS):
        x = pd.to_numeric(frame[f"{name}_x_pixels"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(frame[f"{name}_y_pixels"], errors="coerce").to_numpy(float)
        visibility = pd.to_numeric(frame[f"{name}_visibility"], errors="coerce").to_numpy(float)
        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(visibility) & (visibility >= 0.50)
        points[good, 2*i] = x[good]
        points[good, 2*i+1] = y[good]
    return time, points


def extract_csv_windows(path: str | Path) -> list[np.ndarray]:
    """Extract accepted MATLAB-compatible windows from one exported CSV."""
    table = pd.read_csv(path)
    time, points = _csv_points(table)
    good_time = np.isfinite(time)
    time, points = time[good_time], points[good_time]
    order = np.argsort(time, kind="stable")
    time, points = time[order], points[order]
    unique = np.r_[True, np.diff(time) > 0]
    time, points = time[unique], points[unique]
    keep = (time >= 15.0) & (time <= 60.0)
    time, points = time[keep], points[keep]
    if len(time) < 2:
        return []

    windows: list[np.ndarray] = []
    fs = 30.0
    for start in np.arange(15.0, 60.0 - 5.0 + 1e-8, 5.0):
        query = start + np.arange(150) / fs
        resampled = np.full((150, 16), np.nan)
        for col in range(16):
            valid = np.isfinite(points[:, col])
            if valid.sum() < 2:
                continue
            # np.interp matches MATLAB's linear interpolation on the interior.
            resampled[:, col] = np.interp(query, time[valid], points[valid, col], left=np.nan, right=np.nan)
        if np.mean(np.all(np.isfinite(resampled), axis=1)) < 0.90 or not np.all(np.isfinite(resampled)):
            continue
        smoothed = median_filter(resampled, size=(3, 1), mode="nearest")
        try:
            if max(_robust_range(smoothed[:, 8]), _robust_range(smoothed[:, 10])) < 0.01:
                continue
            windows.append(window_features(smoothed, fs))
        except ValueError:
            continue
    return windows


@dataclass
class TrainedGaitModel:
    users: list[str]
    verifiers: dict[str, Pipeline]
    thresholds: dict[str, float]

    def predict(self, feature_windows: Iterable[np.ndarray]) -> tuple[str, float]:
        windows = np.asarray(list(feature_windows), dtype=float)
        if windows.ndim != 2 or len(windows) == 0:
            return "MODEL PENDING", float("-inf")
        scores = {}
        for user in self.users:
            raw = self.verifiers[user].decision_function(windows)
            scores[user] = float(np.median(np.asarray(raw).reshape(-1)))
        name = max(scores, key=scores.get)
        score = scores[name]
        if score < self.thresholds[name] or score < 0:
            return "UNKNOWN", score
        return name, score

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TrainedGaitModel":
        return joblib.load(path)


def train_from_directory(data_root: str | Path) -> TrainedGaitModel:
    """Train one linear SVM per participant from known/additional CSV files."""
    root = Path(data_root)
    paths = sorted(list((root / "data" / "known").glob("*.csv")) +
                   list((root / "data" / "additional").glob("*.csv")))
    recordings: list[tuple[str, str, list[np.ndarray]]] = []
    for path in paths:
        try:
            table = pd.read_csv(path, usecols=["participant_id"])
            labels = table["participant_id"].dropna().astype(str).str.strip().unique()
            if len(labels) != 1:
                continue
            windows = extract_csv_windows(path)
            if windows:
                recordings.append((canonical_user_name(str(labels[0])), path.name, windows))
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
    users = sorted({r[0] for r in recordings})
    if len(users) < 2:
        raise RuntimeError("Need at least two labeled participants with usable gait windows")

    all_x = np.vstack([np.asarray(w) for _, _, w in recordings])
    verifiers: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    for user in users:
        x_parts, y_parts, weights = [], [], []
        for subject, recording, windows in recordings:
            x = np.asarray(windows)
            x_parts.append(x)
            y_parts.append(np.full(len(x), int(subject == user)))
            weights.extend([1.0 / len(x)] * len(x))
        x = np.vstack(x_parts)
        y = np.concatenate(y_parts)
        model = Pipeline([
            ("scale", StandardScaler()),
            ("svm", SVC(kernel="linear", C=1.0, class_weight=None)),
        ])
        model.fit(x, y, svm__sample_weight=np.asarray(weights))
        # MATLAB's v3 policy floors the effective decision threshold at zero.
        verifiers[user] = model
        thresholds[user] = 0.0
    return TrainedGaitModel(users, verifiers, thresholds)
