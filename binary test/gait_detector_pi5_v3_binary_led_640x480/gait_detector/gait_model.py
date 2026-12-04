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

# The updated MATLAB project fixes the original pilot recordings and assigns
# Train/Validate/Test roles at the recording level. Keep the same fixed split
# when rebuilding the Python model.
ORIGINAL_RECORDING_ROLES = {
    "Ace_trial_03_20261112_164848.csv": ("Ace", "Train"),
    "Ace_trial_02_20261112_165319.csv": ("Ace", "Validate"),
    "Ace_trial_01_20261112_165552.csv": ("Ace", "Test"),
    "Brooke_trial_01_20261112_172239.csv": ("Brooke", "Train"),
    "Brooke_trial_01_20261112_172543.csv": ("Brooke", "Validate"),
    "Brooke_trial_01_20261112_172752.csv": ("Brooke", "Test"),
    "Edgar_trial_01_20261112_170850.csv": ("Edgar", "Train"),
    "Edgar_trial_01_20261112_171417.csv": ("Edgar", "Validate"),
    "Edgar_trial_01_20261112_171629.csv": ("Edgar", "Test"),
    "Henry_trial_02_20261112_173233.csv": ("Henry", "Train"),
    "Henry_trial_02_20261112_173455.csv": ("Henry", "Validate"),
    "Henry_trial_02_20261112_173708.csv": ("Henry", "Test"),
    "Nick_trial_02_20261112_170048.csv": ("Nick", "Train"),
    "Nick_trial_03_20261112_170313.csv": ("Nick", "Validate"),
    "Nick_trial_02_20261112_170534.csv": ("Nick", "Test"),
}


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


def _approved_recordings(root: Path) -> tuple[list[dict], set[str]]:
    """Load the updated MATLAB manifest and its approved correction allowlist."""
    records: list[dict] = []
    enrolled = {"Ace", "Brooke", "Edgar", "Henry", "Nick"}
    registry = root / "feedback" / "enrolled_users.csv"
    if registry.exists():
        try:
            table = pd.read_csv(registry)
            if "UserID" in table.columns:
                enrolled.update(canonical_user_name(x) for x in table["UserID"].dropna().astype(str))
        except Exception as exc:
            print(f"Could not read enrolled_users.csv: {exc}")

    known = root / "data" / "known"
    for filename, (subject, role) in ORIGINAL_RECORDING_ROLES.items():
        path = known / filename
        if path.exists():
            records.append({"subject": canonical_user_name(subject), "recording": filename,
                            "role": role, "enrolled": True, "path": path})

    corrections = root / "feedback" / "corrections.csv"
    if corrections.exists():
        table = pd.read_csv(corrections)
        required = {"SubjectID", "Role", "RelativePath", "RecordingID", "IsEnrolled"}
        missing = required - set(table.columns)
        if missing:
            raise RuntimeError(f"corrections.csv is missing columns: {sorted(missing)}")
        for row in table.to_dict("records"):
            relative = str(row["RelativePath"]).replace("\\", "/")
            path = root / relative
            if not path.exists():
                print(f"Skipping approved recording that is missing: {relative}")
                continue
            flag = str(row["IsEnrolled"]).strip().lower() in {"true", "1", "yes"}
            subject = canonical_user_name(str(row["SubjectID"]).strip())
            if flag:
                enrolled.add(subject)
            records.append({"subject": subject, "recording": str(row["RecordingID"]),
                            "role": str(row["Role"]), "enrolled": flag, "path": path})
    return records, enrolled


def _recording_windows(records: list[dict]) -> list[dict]:
    usable = []
    for record in records:
        try:
            windows = extract_csv_windows(record["path"])
            if windows:
                record = dict(record)
                record["windows"] = np.asarray(windows)
                usable.append(record)
        except Exception as exc:
            print(f"Skipping {record['recording']}: {exc}")
    return usable


def _choose_nonnegative_threshold(scores: np.ndarray, is_target: np.ndarray) -> float:
    """Choose the MATLAB-style balanced validation cutoff with floor zero."""
    if len(scores) == 0 or not np.any(is_target) or not np.any(~is_target):
        return 0.0
    values = np.sort(np.unique(scores))
    pad = max(1.0, float(np.max(np.abs(values)))) * 1e-6
    candidates = np.r_[0.0, values - pad, (values[:-1] + values[1:]) / 2.0, values[-1] + pad]
    candidates = np.unique(candidates[candidates >= 0.0])
    best = (float("inf"), float("inf"), 0.0)
    for threshold in candidates:
        accepted = scores >= threshold
        far = float(np.mean(accepted[~is_target]))
        frr = float(np.mean(~accepted[is_target]))
        key = ((far + frr) / 2.0, far, -float(threshold))
        if key < best:
            best = key
            selected = float(threshold)
    return selected


def train_from_directory(data_root: str | Path) -> TrainedGaitModel:
    """Train the updated MATLAB-style model from approved recording splits."""
    root = Path(data_root)
    manifest, enrolled = _approved_recordings(root)
    records = _recording_windows(manifest)
    users = sorted({r["subject"] for r in records if r["enrolled"] and r["subject"] in enrolled})
    train_records = [r for r in records if r["role"] == "Train"]
    validation_records = [r for r in records if r["role"] == "Validate"]
    if len(users) < 2 or not train_records:
        raise RuntimeError("Need at least two enrolled participants with approved training windows")

    print(f"Training approved model with {len(train_records)} training recordings and {len(users)} users")
    verifiers: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    for user in users:
        x_parts, y_parts, weights = [], [], []
        for record in train_records:
            x = record["windows"]
            x_parts.append(x)
            y_parts.append(np.full(len(x), int(record["enrolled"] and record["subject"] == user)))
            weights.extend([1.0 / len(x)] * len(x))
        x = np.vstack(x_parts)
        y = np.concatenate(y_parts)
        if not np.any(y == 1) or not np.any(y == 0):
            raise RuntimeError(f"Insufficient positive/negative training data for {user}")
        model = Pipeline([
            ("scale", StandardScaler()),
            ("svm", SVC(kernel="linear", C=1.0, class_weight=None)),
        ])
        model.fit(x, y, svm__sample_weight=np.asarray(weights))
        verifiers[user] = model

        validation_scores = []
        validation_labels = []
        for record in validation_records:
            raw = model.decision_function(record["windows"])
            validation_scores.append(float(np.median(np.asarray(raw).reshape(-1))))
            validation_labels.append(bool(record["enrolled"] and record["subject"] == user))
        thresholds[user] = _choose_nonnegative_threshold(
            np.asarray(validation_scores, dtype=float), np.asarray(validation_labels, dtype=bool))
    return TrainedGaitModel(users, verifiers, thresholds)
