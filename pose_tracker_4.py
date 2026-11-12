import cv2
import mediapipe as mp
import math
import time
import numpy as np
import csv
import os
import re
from collections import deque

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# ============================================================
# SETTINGS
# ============================================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Sway box physical size as a percentage of participant height
BOX_WIDTH_PERCENT_OF_HEIGHT = 0.05
BOX_HEIGHT_PERCENT_OF_HEIGHT = 0.18

# These are calculated after the participant enters their height.
BOX_WIDTH_METERS = 0.0
BOX_HEIGHT_METERS = 0.0

# Pixel equivalents are calculated after height calibration.
BOX_WIDTH_PIXELS = 100
BOX_HEIGHT_PIXELS = 100

# Save one movement sample every processed camera frame.
DATA_RECORD_EVERY_FRAME = True
DATA_RECORD_INTERVAL_SECONDS = 0.1

# Trial timing
# The first 5 seconds are ignored, followed by 10 seconds
# of actual calibration measurements.
CALIBRATION_SETTLING_SECONDS = 5
CALIBRATION_MEASUREMENT_SECONDS = 10
CALIBRATION_DURATION_SECONDS = (
    CALIBRATION_SETTLING_SECONDS +
    CALIBRATION_MEASUREMENT_SECONDS
)
COUNTDOWN_DURATION_SECONDS = 3
RECORDING_DURATION_SECONDS = 60

# Activity thresholds based on leg speed in meters per second
LEG_STANDING_MAX_SPEED_MPS = 0.20
LEG_RUNNING_MIN_SPEED_MPS = 0.80

# Displacement legend
LEGEND_VISIBLE_EVENTS = 4
LEGEND_SCROLL_DELAY_SECONDS = 0.0

MIN_VISIBILITY = 0.50


# ============================================================
# BODY LANDMARKS
# ============================================================

# Arms, hands, and head are excluded.
TRACKED_LANDMARKS = {
    11, 12,        # shoulders
    23, 24,        # hips
    25, 26,        # knees
    27, 28,        # ankles
    29, 30, 31, 32 # feet
}

TRACKED_CONNECTIONS = {
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (27, 31),
    (28, 32)
}

LEG_SPEED_LANDMARKS = [25, 26, 27, 28]


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_point(landmarks, index, width, height):
    landmark = landmarks[index]

    x = int(landmark.x * width)
    y = int(landmark.y * height)

    return x, y, landmark.visibility


def visible(landmarks, index):
    return landmarks[index].visibility >= MIN_VISIBILITY


def distance(point_a, point_b):
    return math.sqrt(
        (point_b[0] - point_a[0]) ** 2 +
        (point_b[1] - point_a[1]) ** 2
    )


EXPORT_LANDMARKS = {
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_toe": 31,
    "right_toe": 32,
    "left_shoulder": 11,
    "right_shoulder": 12
}


def landmark_export_values(landmarks, index, width, height):
    """Return x, y, normalized z, and visibility for one landmark."""

    if landmarks is None:
        return "", "", "", ""

    landmark = landmarks[index]

    return (
        int(landmark.x * width),
        int(landmark.y * height),
        float(landmark.z),
        float(landmark.visibility)
    )


def pose_point(landmarks, index, width, height):
    """Return a point only when the landmark is sufficiently visible."""

    if landmarks is None or not visible(landmarks, index):
        return None

    point = landmark_export_values(
        landmarks,
        index,
        width,
        height
    )

    return point[0], point[1]


def angle_at_joint(point_a, joint, point_c):
    """Calculate the interior angle at a joint in degrees."""

    if point_a is None or joint is None or point_c is None:
        return ""

    vector_a = np.array([
        point_a[0] - joint[0],
        point_a[1] - joint[1]
    ], dtype=float)

    vector_c = np.array([
        point_c[0] - joint[0],
        point_c[1] - joint[1]
    ], dtype=float)

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_c)
    )

    if denominator == 0:
        return ""

    cosine_value = np.dot(vector_a, vector_c) / denominator
    cosine_value = np.clip(cosine_value, -1.0, 1.0)

    return math.degrees(math.acos(cosine_value))


def segment_angle(point_a, point_b):
    """Return a segment's angle relative to the horizontal axis."""

    if point_a is None or point_b is None:
        return ""

    dx = point_b[0] - point_a[0]
    dy = point_b[1] - point_a[1]

    return math.degrees(math.atan2(-dy, dx))


def build_pose_export_features(
    landmarks,
    width,
    height,
    pelvic_tilt,
    sway_displacement,
    leg_speed
):
    """Build all per-frame pose features for the CSV export."""

    features = {}

    for name, index in EXPORT_LANDMARKS.items():
        values = landmark_export_values(
            landmarks,
            index,
            width,
            height
        )

        features[name + "_x_pixels"] = values[0]
        features[name + "_y_pixels"] = values[1]
        features[name + "_z_normalized"] = values[2]
        features[name + "_visibility"] = values[3]

    left_hip = pose_point(landmarks, 23, width, height)
    right_hip = pose_point(landmarks, 24, width, height)
    left_knee = pose_point(landmarks, 25, width, height)
    right_knee = pose_point(landmarks, 26, width, height)
    left_ankle = pose_point(landmarks, 27, width, height)
    right_ankle = pose_point(landmarks, 28, width, height)
    left_heel = pose_point(landmarks, 29, width, height)
    right_heel = pose_point(landmarks, 30, width, height)
    left_toe = pose_point(landmarks, 31, width, height)
    right_toe = pose_point(landmarks, 32, width, height)
    left_shoulder = pose_point(landmarks, 11, width, height)
    right_shoulder = pose_point(landmarks, 12, width, height)

    pelvis_center = midpoint(left_hip, right_hip) \
        if left_hip is not None and right_hip is not None else None

    shoulder_center = midpoint(left_shoulder, right_shoulder) \
        if left_shoulder is not None and right_shoulder is not None else None

    features["pelvis_center_x_pixels"] = (
        pelvis_center[0] if pelvis_center is not None else ""
    )
    features["pelvis_center_y_pixels"] = (
        pelvis_center[1] if pelvis_center is not None else ""
    )

    features["shoulder_center_x_pixels"] = (
        shoulder_center[0] if shoulder_center is not None else ""
    )
    features["shoulder_center_y_pixels"] = (
        shoulder_center[1] if shoulder_center is not None else ""
    )

    features["left_hip_angle_degrees"] = angle_at_joint(
        shoulder_center,
        left_hip,
        left_knee
    )

    features["right_hip_angle_degrees"] = angle_at_joint(
        shoulder_center,
        right_hip,
        right_knee
    )

    features["left_knee_angle_degrees"] = angle_at_joint(
        left_hip,
        left_knee,
        left_ankle
    )

    features["right_knee_angle_degrees"] = angle_at_joint(
        right_hip,
        right_knee,
        right_ankle
    )

    features["left_ankle_foot_angle_degrees"] = angle_at_joint(
        left_knee,
        left_ankle,
        left_toe
    )

    features["right_ankle_foot_angle_degrees"] = angle_at_joint(
        right_knee,
        right_ankle,
        right_toe
    )

    features["left_thigh_angle_degrees"] = segment_angle(
        left_hip,
        left_knee
    )

    features["right_thigh_angle_degrees"] = segment_angle(
        right_hip,
        right_knee
    )

    features["left_shank_angle_degrees"] = segment_angle(
        left_knee,
        left_ankle
    )

    features["right_shank_angle_degrees"] = segment_angle(
        right_knee,
        right_ankle
    )

    features["pelvic_tilt_degrees"] = pelvic_tilt \
        if pelvic_tilt is not None else ""
    features["pelvic_displacement_meters"] = sway_displacement
    features["leg_speed_meters_per_second"] = leg_speed

    return features


def pose_export_column_names():
    columns = []

    for name in EXPORT_LANDMARKS:
        columns.extend([
            name + "_x_pixels",
            name + "_y_pixels",
            name + "_z_normalized",
            name + "_visibility"
        ])

    columns.extend([
        "pelvis_center_x_pixels",
        "pelvis_center_y_pixels",
        "shoulder_center_x_pixels",
        "shoulder_center_y_pixels",
        "left_hip_angle_degrees",
        "right_hip_angle_degrees",
        "left_knee_angle_degrees",
        "right_knee_angle_degrees",
        "left_ankle_foot_angle_degrees",
        "right_ankle_foot_angle_degrees",
        "left_thigh_angle_degrees",
        "right_thigh_angle_degrees",
        "left_shank_angle_degrees",
        "right_shank_angle_degrees",
        "pelvic_displacement_meters",
        "pelvic_tilt_degrees",
        "leg_speed_meters_per_second"
    ])

    return columns


def midpoint(point_a, point_b):
    return (
        int((point_a[0] + point_b[0]) / 2),
        int((point_a[1] + point_b[1]) / 2)
    )


def calculate_pelvic_tilt(left_hip, right_hip):
    """
    Level hips = 0 degrees.
    """

    dx = right_hip[0] - left_hip[0]
    dy = right_hip[1] - left_hip[1]

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None

    angle = math.degrees(math.atan2(-dy, dx))

    # Convert 180 degrees to 0 degrees
    angle = ((angle + 90) % 180) - 90

    if abs(angle) < 0.5:
        angle = 0.0

    return angle


def determine_activity(leg_speed_mps):
    if leg_speed_mps < LEG_STANDING_MAX_SPEED_MPS:
        return "STANDING"

    elif leg_speed_mps <= LEG_RUNNING_MIN_SPEED_MPS:
        return "WALKING"

    else:
        return "RUNNING"


def activity_color(activity):
    if activity == "STANDING":
        return (255, 150, 0)

    elif activity == "WALKING":
        return (0, 255, 0)

    elif activity == "RUNNING":
        return (0, 165, 255)

    else:
        return (150, 150, 150)


def sidebar_text(sidebar, text, y, color=(255, 255, 255), size=0.43):
    cv2.putText(
        sidebar,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        1,
        cv2.LINE_AA
    )


def draw_name_input_screen(frame, name_buffer, error_message):
    """Display the participant-name prompt inside the camera window."""

    overlay = frame.copy()
    dark_layer = np.zeros_like(overlay)
    overlay = cv2.addWeighted(overlay, 0.25, dark_layer, 0.75, 0)

    frame_height, frame_width = overlay.shape[:2]

    box_width = 540
    box_height = 250
    box_left = (frame_width - box_width) // 2
    box_top = (frame_height - box_height) // 2

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (35, 35, 35),
        -1
    )

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (255, 255, 255),
        2
    )

    cv2.putText(
        overlay,
        "PARTICIPANT SETUP",
        (box_left + 125, box_top + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Name?",
        (box_left + 55, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        name_buffer if name_buffer else "_",
        (box_left + 175, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Type the participant name, then press ENTER",
        (box_left + 55, box_top + 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Backspace = erase     Q = quit",
        (box_left + 55, box_top + 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    if error_message:
        cv2.putText(
            overlay,
            error_message,
            (box_left + 55, box_top + 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 100, 255),
            1,
            cv2.LINE_AA
        )

    return overlay


def draw_speed_input_screen(frame, speed_buffer, error_message):
    """Display the treadmill-speed prompt inside the camera window."""

    overlay = frame.copy()
    dark_layer = np.zeros_like(overlay)
    overlay = cv2.addWeighted(overlay, 0.25, dark_layer, 0.75, 0)

    frame_height, frame_width = overlay.shape[:2]
    box_width = 540
    box_height = 250
    box_left = (frame_width - box_width) // 2
    box_top = (frame_height - box_height) // 2

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (35, 35, 35),
        -1
    )

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (255, 255, 255),
        2
    )

    cv2.putText(
        overlay,
        "TREADMILL SETUP",
        (box_left + 135, box_top + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Speed (mph)?",
        (box_left + 55, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        speed_buffer if speed_buffer else "_",
        (box_left + 285, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Type a number, then press ENTER",
        (box_left + 55, box_top + 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Example: 6.5     Backspace = erase     Q = quit",
        (box_left + 55, box_top + 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    if error_message:
        cv2.putText(
            overlay,
            error_message,
            (box_left + 55, box_top + 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 100, 255),
            1,
            cv2.LINE_AA
        )

    return overlay


def safe_filename(text):
    """Make a participant name safe for use in a Windows filename."""

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())
    return cleaned if cleaned else "Unknown_Participant"


def open_trial_csv(participant_name, trial_number):
    """Create a CSV file and return its file, writer, and path."""

    data_folder = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "gait_data"
    )

    os.makedirs(data_folder, exist_ok=True)

    filename = "%s_trial_%02d_%s.csv" % (
        safe_filename(participant_name),
        trial_number,
        time.strftime("%Y%m%d_%H%M%S")
    )

    filepath = os.path.join(data_folder, filename)

    file = open(
        filepath,
        "w",
        newline="",
        encoding="utf-8"
    )

    writer = csv.writer(file)

    writer.writerow([
        "participant_id",
        "session_id",
        "trial_id",
        "trial_number",
        "height_meters",
        "box_width_meters",
        "box_height_meters",
        "frame_number",
        "time_seconds",
        "camera_frame_rate_hz",
        "treadmill_speed_mph",
        "treadmill_speed_meters_per_second"
    ] + pose_export_column_names() + [
        "activity",
        "sway_status"
    ])

    file.flush()

    print("Saving movement data to:")
    print(filepath)

    return file, writer, filepath


def save_trial_graph(
    graph_samples,
    displacement_events,
    csv_filepath
):
    """Save sway, pelvic-tilt, and leg-speed graphs for a trial."""

    if plt is None:
        print(
            "Graphs were not generated because matplotlib is not installed."
        )
        print("Install it with: py -3.12 -m pip install matplotlib")
        return

    if len(graph_samples) < 2 or not csv_filepath:
        return

    times = [sample[0] for sample in graph_samples]
    sway_values = [sample[1] for sample in graph_samples]
    tilt_values = [sample[2] for sample in graph_samples]
    leg_speeds = [sample[3] for sample in graph_samples]
    activities = [sample[4] for sample in graph_samples]
    inside_box_values = [sample[5] for sample in graph_samples]

    graph_filepath = os.path.splitext(csv_filepath)[0] + ".png"

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
        sharex=True
    )

    activity_colors = {
        "STANDING": "#4C78A8",
        "WALKING": "#59A14F",
        "RUNNING": "#F28E2B"
    }

    # Add activity background regions to each graph.
    start_index = 0

    for index in range(1, len(activities) + 1):
        activity_changed = (
            index == len(activities) or
            activities[index] != activities[start_index]
        )

        if activity_changed:
            start_time = times[start_index]
            end_time = times[index - 1]
            color = activity_colors.get(
                activities[start_index],
                "#BBBBBB"
            )

            for axis in axes:
                axis.axvspan(
                    start_time,
                    end_time,
                    color=color,
                    alpha=0.10
                )

            start_index = index

    # Graph 1: sway displacement
    axes[0].plot(
        times,
        sway_values,
        color="#7B2CBF",
        linewidth=1.8,
        label="Sway displacement"
    )

    outside_times = [
        times[index]
        for index, inside in enumerate(inside_box_values)
        if not inside
    ]

    outside_values = [
        sway_values[index]
        for index, inside in enumerate(inside_box_values)
        if not inside
    ]

    axes[0].scatter(
        outside_times,
        outside_values,
        color="red",
        s=22,
        label="Outside sway box",
        zorder=3
    )

    axes[0].set_ylabel("Displacement (m)")
    axes[0].set_title("Sway displacement")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # Graph 2: pelvic tilt
    axes[1].plot(
        times,
        tilt_values,
        color="#E15759",
        linewidth=1.8,
        label="Pelvic tilt"
    )

    axes[1].axhline(
        0,
        color="black",
        linewidth=1,
        linestyle="--"
    )

    axes[1].set_ylabel("Tilt (degrees)")
    axes[1].set_title(
        "Pelvic tilt   |   Range: %.1f to %.1f degrees"
        % (min(tilt_values), max(tilt_values))
    )
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # Graph 3: leg speed and activity thresholds
    axes[2].plot(
        times,
        leg_speeds,
        color="#2F4B7C",
        linewidth=1.8,
        label="Leg speed"
    )

    axes[2].axhline(
        LEG_STANDING_MAX_SPEED_MPS,
        color="#4C78A8",
        linestyle="--",
        linewidth=1.2,
        label="Standing/walking threshold"
    )

    axes[2].axhline(
        LEG_RUNNING_MIN_SPEED_MPS,
        color="#F28E2B",
        linestyle="--",
        linewidth=1.2,
        label="Walking/running threshold"
    )

    axes[2].set_ylabel("Speed (m/s)")
    axes[2].set_xlabel("Trial time (seconds)")
    axes[2].set_title("Leg speed and activity")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    maximum_displacement = max(sway_values)

    figure.suptitle(
        "%s - Trial %02d\n"
        "Maximum displacement: %.3f m | Displacement events: %d"
        % (
            participant_name,
            trial_number,
            maximum_displacement,
            len(displacement_events)
        ),
        fontsize=14,
        fontweight="bold"
    )

    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(graph_filepath, dpi=160)
    plt.close(figure)

    print("Saved trial graph to:")
    print(graph_filepath)


def draw_height_input_screen(frame, input_stage, input_buffer, error_message):
    """Display the height prompt inside the camera window."""

    overlay = frame.copy()
    dark_layer = np.zeros_like(overlay)
    overlay = cv2.addWeighted(overlay, 0.25, dark_layer, 0.75, 0)

    frame_height, frame_width = overlay.shape[:2]

    box_width = 520
    box_height = 250
    box_left = (frame_width - box_width) // 2
    box_top = (frame_height - box_height) // 2

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (35, 35, 35),
        -1
    )

    cv2.rectangle(
        overlay,
        (box_left, box_top),
        (box_left + box_width, box_top + box_height),
        (255, 255, 255),
        2
    )

    cv2.putText(
        overlay,
        "HEIGHT SETUP",
        (box_left + 145, box_top + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    prompt = "Feet?" if input_stage == "feet" else "Inches?"

    cv2.putText(
        overlay,
        prompt,
        (box_left + 55, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        input_buffer if input_buffer else "_",
        (box_left + 245, box_top + 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Type a number, then press ENTER",
        (box_left + 55, box_top + 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Backspace = erase     Q = quit",
        (box_left + 55, box_top + 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )

    if error_message:
        cv2.putText(
            overlay,
            error_message,
            (box_left + 55, box_top + 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 100, 255),
            1,
            cv2.LINE_AA
        )

    return overlay


def estimate_body_height_pixels(landmarks, frame_height):
    """Estimate visible body height for the height-based scale."""

    visible_y_values = [
        landmark.y * frame_height
        for landmark in landmarks
        if landmark.visibility >= MIN_VISIBILITY
        and 0.0 <= landmark.y <= 1.0
    ]

    if len(visible_y_values) < 5:
        return None

    body_height = max(visible_y_values) - min(visible_y_values)

    return body_height if body_height > 0 else None


# ============================================================
# PELVIC TRACKER
# ============================================================

def draw_pelvic_tracker(canvas, center, tilt_degrees):
    """
    Draws a hip-like line with a center circle.
    """

    center_x, center_y = center

    angle = math.radians(-tilt_degrees)
    half_length = 65

    def rotate_point(point):
        x, y = point

        rotated_x = (
            x * math.cos(angle) -
            y * math.sin(angle)
        )

        rotated_y = (
            x * math.sin(angle) +
            y * math.cos(angle)
        )

        return (
            int(center_x + rotated_x),
            int(center_y + rotated_y)
        )

    left_point = rotate_point((-half_length, 0))
    right_point = rotate_point((half_length, 0))

    # Hip line
    cv2.line(
        canvas,
        left_point,
        right_point,
        (255, 100, 255),
        7,
        cv2.LINE_AA
    )

    # Hip endpoints
    cv2.circle(
        canvas,
        left_point,
        9,
        (255, 180, 255),
        -1
    )

    cv2.circle(
        canvas,
        right_point,
        9,
        (255, 180, 255),
        -1
    )

    # Waist-center circle
    cv2.circle(
        canvas,
        (center_x, center_y),
        14,
        (255, 0, 255),
        -1
    )

    cv2.circle(
        canvas,
        (center_x, center_y),
        14,
        (255, 255, 255),
        2
    )


# ============================================================
# DISPLACEMENT MARKERS
# ============================================================

DISPLACEMENT_COLORS = [
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Yellow
    (255, 150, 0),   # Blue
    (0, 165, 255),   # Orange
    (255, 255, 0),   # Cyan
    (0, 255, 0)      # Green
]


def draw_displacement_events(
    frame,
    events,
    box_center,
    convert_point,
    current_playback_time
):
    """
    Displays clean markers for completed
    out-and-return sway events.
    """

    if box_center is None:
        return

    box_center_display = convert_point(
        box_center[0],
        box_center[1]
    )

    for event in events:

        if event["time"] > current_playback_time:
            continue

        color = DISPLACEMENT_COLORS[
            (event["number"] - 1) %
            len(DISPLACEMENT_COLORS)
        ]

        event_point = convert_point(
            event["x"],
            event["y"]
        )

        # Displacement measurement line
        cv2.line(
            frame,
            box_center_display,
            event_point,
            color,
            2
        )

        # Colored event marker
        cv2.circle(
            frame,
            event_point,
            12,
            color,
            -1
        )

        # White outline
        cv2.circle(
            frame,
            event_point,
            12,
            (255, 255, 255),
            2
        )

        # Event number
        cv2.putText(
            frame,
            "D%d" % event["number"],
            (event_point[0] - 10, event_point[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )


def draw_displacement_legend(
    frame,
    events,
    current_playback_time,
    maximum_displacement=None,
    measurement_unit="m"
):
    """
    Shows four displacement events at a time.
    The legend scrolls immediately as new events appear.
    """

    panel_left = 650
    panel_top = 300
    panel_right = 880
    panel_bottom = 535

    cv2.rectangle(
        frame,
        (panel_left, panel_top),
        (panel_right, panel_bottom),
        (25, 25, 25),
        -1
    )

    cv2.rectangle(
        frame,
        (panel_left, panel_top),
        (panel_right, panel_bottom),
        (100, 100, 100),
        2
    )

    cv2.putText(
        frame,
        "SWAY EVENTS: %d" % len(events),
        (panel_left + 25, panel_top + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    if maximum_displacement is not None:
        cv2.putText(
            frame,
            "Max displacement: %.3f %s"
            % (maximum_displacement, measurement_unit),
            (panel_left + 25, panel_top + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 220, 150),
            1,
            cv2.LINE_AA
        )

    visible_events = [
        event
        for event in events
        if event["time"] <= current_playback_time
    ]

    if len(visible_events) == 0:

        cv2.putText(
            frame,
            "No events yet",
            (panel_left + 45, panel_top + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

        return

    maximum_start = max(
        0,
        len(visible_events) - LEGEND_VISIBLE_EVENTS
    )

    scroll_start = 0

    for possible_start in range(
        1,
        maximum_start + 1
    ):

        event_that_triggers_scroll = visible_events[
            possible_start + LEGEND_VISIBLE_EVENTS - 1
        ]

        if current_playback_time >= (
            event_that_triggers_scroll["time"] +
            LEGEND_SCROLL_DELAY_SECONDS
        ):

            scroll_start = possible_start

    events_to_show = visible_events[
        scroll_start:
        scroll_start + LEGEND_VISIBLE_EVENTS
    ]

    y = panel_top + 88

    for event in events_to_show:

        color = DISPLACEMENT_COLORS[
            (event["number"] - 1) %
            len(DISPLACEMENT_COLORS)
        ]

        cv2.circle(
            frame,
            (panel_left + 25, y - 5),
            9,
            color,
            -1
        )

        cv2.putText(
            frame,
            "D%d: %.3f %s"
            % (
                event["number"],
                event["distance"],
                event.get("unit", "px")
            ),
            (panel_left + 45, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            event["activity"],
            (panel_left + 45, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            activity_color(event["activity"]),
            1,
            cv2.LINE_AA
        )

        y += 42

    if len(visible_events) > LEGEND_VISIBLE_EVENTS:

        list_status = "%d-%d of %d" % (
            scroll_start + 1,
            min(
                scroll_start + LEGEND_VISIBLE_EVENTS,
                len(visible_events)
            ),
            len(visible_events)
        )

        cv2.putText(
            frame,
            list_status,
            (panel_left + 155, panel_bottom - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 180, 180),
            1,
            cv2.LINE_AA
        )


# ============================================================
# ACTIVITY TIMELINE
# ============================================================

def draw_activity_timeline(playback, history, playback_time):

    if len(history) < 2:
        return

    timeline_left = 30
    timeline_right = 530
    timeline_y = 565

    total_time = history[-1][0]

    if total_time <= 0:
        return

    cv2.putText(
        playback,
        "Activity history",
        (timeline_left, timeline_y - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    for i in range(1, len(history)):

        previous_record = history[i - 1]
        current_record = history[i]

        previous_time = previous_record[0]
        current_time = current_record[0]

        x1 = int(
            timeline_left +
            (previous_time / total_time) *
            (timeline_right - timeline_left)
        )

        x2 = int(
            timeline_left +
            (current_time / total_time) *
            (timeline_right - timeline_left)
        )

        color = activity_color(
            current_record[6]
        )

        cv2.line(
            playback,
            (x1, timeline_y),
            (x2, timeline_y),
            color,
            12
        )

    current_x = int(
        timeline_left +
        (playback_time / total_time) *
        (timeline_right - timeline_left)
    )

    cv2.line(
        playback,
        (current_x, timeline_y - 15),
        (current_x, timeline_y + 15),
        (255, 255, 255),
        2
    )

    cv2.putText(
        playback,
        "Blue = standing",
        (550, 550),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 150, 0),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        playback,
        "Green = walking",
        (550, 570),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 0),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        playback,
        "Orange = running",
        (550, 590),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 165, 255),
        1,
        cv2.LINE_AA
    )


# ============================================================
# PLAYBACK WINDOW
# ============================================================

def interpolate_history_record(history, playback_time):
    """Interpolate between saved samples for smooth playback."""

    if len(history) == 0:
        return None

    if playback_time <= history[0][0]:
        return history[0]

    for index in range(1, len(history)):
        previous = history[index - 1]
        current = history[index]

        if playback_time <= current[0]:
            time_span = current[0] - previous[0]

            if time_span <= 0:
                return current

            fraction = (
                playback_time - previous[0]
            ) / time_span

            return (
                playback_time,
                previous[1] + fraction * (current[1] - previous[1]),
                previous[2] + fraction * (current[2] - previous[2]),
                current[3],
                previous[4] + fraction * (current[4] - previous[4]),
                previous[5] + fraction * (current[5] - previous[5]),
                current[6]
            )

    return history[-1]

def make_playback_frame(
    history,
    events,
    box_center,
    playback_time,
    measurement_unit="px"
):
    playback_width = 900
    playback_height = 650

    playback = np.zeros(
        (playback_height, playback_width, 3),
        dtype=np.uint8
    )

    if box_center is None:
        return playback

    # Reserve the left side for the sway box.
    # Reserve the right side for the information panels.
    playback_camera_right = 610
    playback_camera_bottom = 500
    margin = 45

    available_width = (
        playback_camera_right - 2 * margin
    )

    available_height = (
        playback_camera_bottom - 2 * margin
    )

    scale_x = available_width / CAMERA_WIDTH
    scale_y = available_height / CAMERA_HEIGHT

    scale = min(scale_x, scale_y)

    # Zoom the sway area so small displacements are easier to see.
    PLAYBACK_SWAY_ZOOM = 3.0
    playback_view_center_x = (
        playback_camera_right // 2
    )
    playback_view_center_y = (
        playback_camera_bottom // 2
    )

    def convert_point(point_x, point_y):
        return (
            int(
                playback_view_center_x +
                (point_x - box_center[0]) *
                scale * PLAYBACK_SWAY_ZOOM
            ),
            int(
                playback_view_center_y +
                (point_y - box_center[1]) *
                scale * PLAYBACK_SWAY_ZOOM
            )
        )

    # Border for the enlarged sway view
    cv2.rectangle(
        playback,
        (margin, margin),
        (playback_camera_right - margin,
         playback_camera_bottom - margin),
        (100, 100, 100),
        2
    )

    # Sway box
    box_left = box_center[0] - BOX_WIDTH_PIXELS / 2
    box_right = box_center[0] + BOX_WIDTH_PIXELS / 2
    box_top = box_center[1] - BOX_HEIGHT_PIXELS / 2
    box_bottom = box_center[1] + BOX_HEIGHT_PIXELS / 2

    cv2.rectangle(
        playback,
        convert_point(box_left, box_top),
        convert_point(box_right, box_bottom),
        (255, 255, 255),
        3
    )

    # Box center
    cv2.circle(
        playback,
        convert_point(box_center[0], box_center[1]),
        6,
        (255, 255, 255),
        -1
    )

    current_playback_time = playback_time
    maximum_displacement = max(
        record[4]
        for record in history
    ) if len(history) > 0 else None

    tilt_values = [
        record[5]
        for record in history
    ]

    pelvic_tilt_min = min(tilt_values) if tilt_values else 0.0
    pelvic_tilt_max = max(tilt_values) if tilt_values else 0.0

    current_record = interpolate_history_record(
        history,
        playback_time
    )

    if current_record is not None:

        current_x = current_record[1]
        current_y = current_record[2]
        current_displacement = current_record[4]
        current_tilt = current_record[5]
        current_activity = current_record[6]
        current_playback_time = current_record[0]

        current_point = convert_point(
            current_x,
            current_y
        )

        # Purple waist dot
        cv2.circle(
            playback,
            current_point,
            10,
            (255, 0, 255),
            -1
        )

        cv2.circle(
            playback,
            current_point,
            10,
            (255, 255, 255),
            2
        )

        # Displacement markers
        draw_displacement_events(
            playback,
            events,
            box_center,
            convert_point,
            current_playback_time
        )

        # Pelvic tracker panel
        tracker_left = 650
        tracker_top = 35
        tracker_right = 880
        tracker_bottom = 270

        cv2.rectangle(
            playback,
            (tracker_left, tracker_top),
            (tracker_right, tracker_bottom),
            (25, 25, 25),
            -1
        )

        cv2.rectangle(
            playback,
            (tracker_left, tracker_top),
            (tracker_right, tracker_bottom),
            (100, 100, 100),
            2
        )

        cv2.putText(
            playback,
            "PELVIC TRACKER",
            (tracker_left + 28, tracker_top + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        pelvic_center = (
            int((tracker_left + tracker_right) / 2),
            tracker_top + 105
        )

        draw_pelvic_tracker(
            playback,
            pelvic_center,
            current_tilt
        )

        cv2.putText(
            playback,
            "Tilt: %.1f deg" % current_tilt,
            (tracker_left + 48, tracker_top + 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            playback,
            "Range: %.1f to %.1f deg"
            % (pelvic_tilt_min, pelvic_tilt_max),
            (tracker_left + 28, tracker_top + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            (255, 210, 130),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            playback,
            "Activity: %s" % current_activity,
            (tracker_left + 25, tracker_top + 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            activity_color(current_activity),
            2,
            cv2.LINE_AA
        )

    # Scrolling legend
    draw_displacement_legend(
        playback,
        events,
        current_playback_time,
        maximum_displacement,
        measurement_unit
    )

    # Activity timeline
    draw_activity_timeline(
        playback,
        history,
        current_playback_time
    )

    # Title
    cv2.putText(
        playback,
        "SWAY BOX PLAYBACK",
        (30, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Timing and maximum displacement
    if len(history) > 0:

        total_time = history[-1][0]

        cv2.putText(
            playback,
            "Playback: %.1f / %.1f sec"
            % (current_playback_time, total_time),
            (30, 625),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        maximum_displacement = max(
            record[4]
            for record in history
        )

        cv2.putText(
            playback,
            "Maximum displacement: %.3f %s"
            % (maximum_displacement, measurement_unit),
            (300, 625),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return playback


def close_displacement_event(
    events,
    event_active,
    event_time,
    event_x,
    event_y,
    event_distance,
    event_activity
):
    if event_active and event_x is not None:

        events.append(
            {
                "number": len(events) + 1,
                "time": event_time,
                "x": event_x,
                "y": event_y,
                "distance": event_distance,
                "activity": event_activity,
                "unit": "m" if meters_per_pixel is not None else "px"
            }
        )

    return (
        False,
        None,
        None,
        None,
        0.0,
        ""
    )


# ============================================================
# CAMERA SETUP
# ============================================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    print("Could not open the camera.")
    print("Try changing CAMERA_INDEX from 0 to 1.")
    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)


# ============================================================
# WINDOW SETUP
# ============================================================

WINDOW_NAME = "Windows Pose and Pelvic Motion Tracker"
PLAYBACK_WINDOW_NAME = "Sway Box Playback"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# ============================================================
# TRIAL VARIABLES
# ============================================================

trial_state = "NAME_INPUT"

participant_name = ""
name_input_buffer = ""
name_input_error = ""
trial_number = 1
session_id = time.strftime("%Y%m%d_%H%M%S")
trial_id = ""

height_input_stage = "feet"
height_input_buffer = ""
height_input_error = ""
height_feet = None
height_inches = None
user_height_meters = None
treadmill_speed_input_buffer = ""
treadmill_speed_input_error = ""
treadmill_speed_mph = 0.0
treadmill_speed_mps = 0.0
body_height_samples = []
meters_per_pixel = None

calibration_start = None
calibration_samples = []

box_center = None
box_ready = False

countdown_start = None
recording_start = None

# Each record contains:
# time, waist_x, waist_y, inside_box,
# displacement, pelvic_tilt, activity
session_history = []
graph_samples = []

# Completed out-and-return displacement events
displacement_events = []

# Current displacement event
event_active = False
event_time = None
event_x = None
event_y = None
event_distance = 0.0
event_activity = ""

playback_active = False
playback_index = 0
playback_start_time = None

previous_leg_points = {}
previous_leg_time = None
leg_speed_history = deque(maxlen=8)

activity = "WAITING"
pelvic_tilt_value = None
leg_speed = 0
sway_displacement = 0
sway_status = "CALIBRATING"
measurement_unit = "px"

fullscreen = True

csv_file = None
csv_writer = None
csv_filepath = ""
csv_last_time = -1.0
last_recorded_time = -1.0
trial_frame_number = 0

camera_frame_rate = camera.get(cv2.CAP_PROP_FPS)

if camera_frame_rate is None or camera_frame_rate <= 0:
    camera_frame_rate = 30.0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read from the camera.")
        break

    frame = cv2.flip(frame, 1)

    frame_height, frame_width = frame.shape[:2]

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    current_time = time.time()
    landmarks = None

    pelvic_tilt_value = None
    leg_speed = 0
    sway_displacement = 0
    measurement_unit = "px"

    thigh_left = None
    thigh_right = None
    shin_left = None
    shin_right = None


    # Finish after one minute
    if (
        trial_state == "RECORDING" and
        recording_start is not None and
        current_time - recording_start >=
        RECORDING_DURATION_SECONDS
    ):

        trial_state = "FINISHED"

        (
            event_active,
            event_time,
            event_x,
            event_y,
            event_distance,
            event_activity
        ) = close_displacement_event(
            displacement_events,
            event_active,
            event_time,
            event_x,
            event_y,
            event_distance,
            event_activity
        )

        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
            csv_file = None
            csv_writer = None

        save_trial_graph(
            graph_samples,
            displacement_events,
            csv_filepath
        )


    # ========================================================
    # POSE DETECTION
    # ========================================================

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark


        # ----------------------------------------------------
        # LEG MOVEMENT SPEED
        # ----------------------------------------------------

        current_leg_points = {}
        current_leg_speeds = []

        for index in LEG_SPEED_LANDMARKS:

            if visible(landmarks, index):

                point_data = get_point(
                    landmarks,
                    index,
                    frame_width,
                    frame_height
                )

                current_point = (
                    point_data[0],
                    point_data[1]
                )

                current_leg_points[index] = current_point

                if (
                    index in previous_leg_points and
                    previous_leg_time is not None
                ):

                    elapsed_time = (
                        current_time - previous_leg_time
                    )

                    if elapsed_time > 0:

                        movement = distance(
                            previous_leg_points[index],
                            current_point
                        )

                        point_speed = movement / elapsed_time
                        current_leg_speeds.append(point_speed)

        if len(current_leg_speeds) > 0:

            leg_speed_pixels = sum(
                current_leg_speeds
            ) / len(current_leg_speeds)

            if meters_per_pixel is not None:
                leg_speed = (
                    leg_speed_pixels * meters_per_pixel
                )
                leg_speed_history.append(leg_speed)
            else:
                leg_speed = 0

        previous_leg_points = current_leg_points
        previous_leg_time = current_time

        if len(leg_speed_history) > 0:

            average_leg_speed_mps = sum(
                leg_speed_history
            ) / len(leg_speed_history)

            activity = determine_activity(
                average_leg_speed_mps
            )

        else:
            activity = "DETECTING LEGS"


        # ----------------------------------------------------
        # DRAW TORSO, HIPS, LEGS, AND FEET
        # ----------------------------------------------------

        for connection in TRACKED_CONNECTIONS:

            start_index, end_index = connection

            if not visible(landmarks, start_index):
                continue

            if not visible(landmarks, end_index):
                continue

            start = get_point(
                landmarks,
                start_index,
                frame_width,
                frame_height
            )

            end = get_point(
                landmarks,
                end_index,
                frame_width,
                frame_height
            )

            cv2.line(
                frame,
                (start[0], start[1]),
                (end[0], end[1]),
                (0, 255, 0),
                3
            )

        for index in TRACKED_LANDMARKS:

            if not visible(landmarks, index):
                continue

            point = get_point(
                landmarks,
                index,
                frame_width,
                frame_height
            )

            cv2.circle(
                frame,
                (point[0], point[1]),
                5,
                (0, 255, 0),
                -1
            )


        # ----------------------------------------------------
        # WAIST AND PELVIC TRACKING
        # ----------------------------------------------------

        hips_visible = (
            visible(landmarks, 23) and
            visible(landmarks, 24)
        )

        if hips_visible:

            left_hip_data = get_point(
                landmarks,
                23,
                frame_width,
                frame_height
            )

            right_hip_data = get_point(
                landmarks,
                24,
                frame_width,
                frame_height
            )

            left_hip = (
                left_hip_data[0],
                left_hip_data[1]
            )

            right_hip = (
                right_hip_data[0],
                right_hip_data[1]
            )

            waist = midpoint(
                left_hip,
                right_hip
            )

            pelvic_tilt_value = calculate_pelvic_tilt(
                left_hip,
                right_hip
            )

            # Purple waist dot
            cv2.circle(
                frame,
                waist,
                10,
                (255, 0, 255),
                -1
            )

            # Cyan hip line
            cv2.line(
                frame,
                left_hip,
                right_hip,
                (255, 255, 0),
                3
            )


            # ------------------------------------------------
            # CALIBRATION
            # ------------------------------------------------

            if trial_state == "CALIBRATING":

                if calibration_start is None:
                    calibration_start = current_time

                calibration_elapsed = (
                    current_time - calibration_start
                )

                # Ignore the first couple of seconds so the participant
                # has time to become still before samples are collected.
                if calibration_elapsed >= CALIBRATION_SETTLING_SECONDS:
                    calibration_samples.append(waist)

                body_height_pixels = estimate_body_height_pixels(
                    landmarks,
                    frame_height
                )

                if body_height_pixels is not None:
                    body_height_samples.append(body_height_pixels)

                if calibration_elapsed >= CALIBRATION_DURATION_SECONDS:

                    if len(calibration_samples) > 0:
                        # Median is more resistant than an average to an
                        # occasional MediaPipe tracking jump.
                        median_x = np.median([
                            point[0]
                            for point in calibration_samples
                        ])

                        median_y = np.median([
                            point[1]
                            for point in calibration_samples
                        ])

                        box_center = (
                            int(median_x),
                            int(median_y)
                        )

                    if (
                        user_height_meters is not None and
                        len(body_height_samples) > 0
                    ):
                        average_body_height = (
                            sum(body_height_samples) /
                            len(body_height_samples)
                        )

                        if average_body_height > 0:
                            meters_per_pixel = (
                                user_height_meters /
                                average_body_height
                            )

                            BOX_WIDTH_PIXELS = max(
                                1,
                                int(
                                    BOX_WIDTH_METERS /
                                    meters_per_pixel
                                )
                            )

                            BOX_HEIGHT_PIXELS = max(
                                1,
                                int(
                                    BOX_HEIGHT_METERS /
                                    meters_per_pixel
                                )
                            )

                    box_ready = True
                    trial_state = "COUNTDOWN"
                    countdown_start = current_time


            # ------------------------------------------------
            # COUNTDOWN
            # ------------------------------------------------

            if trial_state == "COUNTDOWN":

                countdown_elapsed = (
                    current_time - countdown_start
                )

                if countdown_elapsed >= COUNTDOWN_DURATION_SECONDS:

                    trial_state = "RECORDING"
                    recording_start = current_time
                    trial_id = "%s_trial_%02d" % (
                        safe_filename(participant_name),
                        trial_number
                    )
                    trial_frame_number = 0

                    session_history = []
                    graph_samples = []
                    displacement_events = []

                    event_active = False
                    event_time = None
                    event_x = None
                    event_y = None
                    event_distance = 0.0
                    event_activity = ""

                    if csv_file is not None:
                        csv_file.close()

                    csv_file, csv_writer, csv_filepath = (
                        open_trial_csv(
                            participant_name,
                            trial_number
                        )
                    )

                    csv_last_time = -1.0
                    last_recorded_time = -1.0


            # ------------------------------------------------
            # SWAY BOX AND RECORDING
            # ------------------------------------------------

            if box_ready and box_center is not None:

                box_left = int(
                    box_center[0] - BOX_WIDTH_PIXELS / 2
                )

                box_right = int(
                    box_center[0] + BOX_WIDTH_PIXELS / 2
                )

                box_top = int(
                    box_center[1] - BOX_HEIGHT_PIXELS / 2
                )

                box_bottom = int(
                    box_center[1] + BOX_HEIGHT_PIXELS / 2
                )

                inside_box = (
                    box_left <= waist[0] <= box_right and
                    box_top <= waist[1] <= box_bottom
                )

                sway_displacement = distance(
                    waist,
                    box_center
                )

                if meters_per_pixel is not None:
                    sway_displacement *= meters_per_pixel
                    measurement_unit = "m"

                if inside_box:

                    sway_status = "LOW SWAY"
                    box_color = (0, 255, 0)

                else:

                    sway_status = "HIGH SWAY"
                    box_color = (0, 0, 255)


                # Record the trial
                if trial_state == "RECORDING":

                    recording_elapsed = (
                        current_time - recording_start
                    )

                    tilt_for_history = (
                        pelvic_tilt_value
                        if pelvic_tilt_value is not None
                        else 0.0
                    )

                    if (
                        DATA_RECORD_EVERY_FRAME or
                        last_recorded_time < 0 or
                        recording_elapsed - last_recorded_time >=
                        DATA_RECORD_INTERVAL_SECONDS
                    ):
                        session_history.append(
                            (
                                recording_elapsed,
                                waist[0],
                                waist[1],
                                inside_box,
                                sway_displacement,
                                tilt_for_history,
                                activity
                            )
                        )

                        last_recorded_time = recording_elapsed

                        graph_samples.append(
                            (
                                recording_elapsed,
                                sway_displacement,
                                tilt_for_history,
                                leg_speed,
                                activity,
                                inside_box
                            )
                        )


                    # Start displacement event
                    if not inside_box and not event_active:

                        event_active = True
                        event_time = recording_elapsed
                        event_x = waist[0]
                        event_y = waist[1]
                        event_distance = sway_displacement
                        event_activity = activity


                    # Track maximum displacement
                    elif not inside_box and event_active:

                        if sway_displacement > event_distance:

                            event_time = recording_elapsed
                            event_x = waist[0]
                            event_y = waist[1]
                            event_distance = sway_displacement
                            event_activity = activity


                    # Finish displacement event once back inside
                    elif inside_box and event_active:

                        (
                            event_active,
                            event_time,
                            event_x,
                            event_y,
                            event_distance,
                            event_activity
                        ) = close_displacement_event(
                            displacement_events,
                            event_active,
                            event_time,
                            event_x,
                            event_y,
                            event_distance,
                            event_activity
                        )


                # Draw live sway box
                cv2.rectangle(
                    frame,
                    (box_left, box_top),
                    (box_right, box_bottom),
                    box_color,
                    3
                )

                # Box center
                cv2.circle(
                    frame,
                    box_center,
                    6,
                    (255, 255, 255),
                    -1
                )

                # Purple waist dot
                cv2.circle(
                    frame,
                    waist,
                    10,
                    (255, 0, 255),
                    -1
                )

        else:

            sway_status = "WAIST NOT VISIBLE"


    else:

        activity = "NO PERSON DETECTED"
        sway_status = "NO POSE"

        previous_leg_points = {}
        previous_leg_time = None
        leg_speed_history.clear()


    # ========================================================
    # LEG SEGMENT LENGTHS
    # ========================================================

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        required_points = [23, 24, 25, 26, 27, 28]

        if all(
            visible(landmarks, index)
            for index in required_points
        ):

            left_hip = get_point(
                landmarks,
                23,
                frame_width,
                frame_height
            )

            right_hip = get_point(
                landmarks,
                24,
                frame_width,
                frame_height
            )

            left_knee = get_point(
                landmarks,
                25,
                frame_width,
                frame_height
            )

            right_knee = get_point(
                landmarks,
                26,
                frame_width,
                frame_height
            )

            left_ankle = get_point(
                landmarks,
                27,
                frame_width,
                frame_height
            )

            right_ankle = get_point(
                landmarks,
                28,
                frame_width,
                frame_height
            )

            thigh_left = distance(
                left_hip,
                left_knee
            )

            thigh_right = distance(
                right_hip,
                right_knee
            )

            shin_left = distance(
                left_knee,
                left_ankle
            )

            shin_right = distance(
                right_knee,
                right_ankle
            )


    # ========================================================
    # SAVE CURRENT RECORDING SAMPLE TO CSV
    # ========================================================

    if (
        trial_state == "RECORDING" and
        csv_writer is not None and
        recording_start is not None
    ):
        record_time = current_time - recording_start

        if record_time > csv_last_time:
            trial_frame_number += 1

            export_features = build_pose_export_features(
                landmarks,
                frame_width,
                frame_height,
                pelvic_tilt_value,
                sway_displacement,
                leg_speed
            )

            csv_writer.writerow([
                participant_name,
                session_id,
                trial_id,
                trial_number,
                "%.5f" % user_height_meters,
                "%.5f" % BOX_WIDTH_METERS,
                "%.5f" % BOX_HEIGHT_METERS,
                trial_frame_number,
                "%.5f" % record_time,
                "%.3f" % camera_frame_rate,
                "%.3f" % treadmill_speed_mph,
                "%.5f" % treadmill_speed_mps
            ] + [
                export_features[column]
                for column in pose_export_column_names()
            ] + [
                activity,
                sway_status
            ])

            csv_file.flush()
            csv_last_time = record_time


    # ========================================================
    # TRIAL MESSAGE
    # ========================================================

    trial_message = ""

    if trial_state == "CALIBRATING":

        if calibration_start is None:

            trial_message = "Stand still to calibrate"

        else:

            calibration_elapsed = (
                current_time - calibration_start
            )

            if calibration_elapsed < CALIBRATION_SETTLING_SECONDS:
                remaining = max(
                    0,
                    CALIBRATION_SETTLING_SECONDS -
                    calibration_elapsed
                )

                trial_message = (
                    "Get still: %.1f sec"
                    % remaining
                )

            else:
                measurement_elapsed = (
                    calibration_elapsed -
                    CALIBRATION_SETTLING_SECONDS
                )

                remaining = max(
                    0,
                    CALIBRATION_MEASUREMENT_SECONDS -
                    measurement_elapsed
                )

                trial_message = (
                    "Calibrating: %.1f sec"
                    % remaining
                )


    elif trial_state == "COUNTDOWN":

        countdown_elapsed = (
            current_time - countdown_start
        )

        countdown_number = max(
            1,
            math.ceil(
                COUNTDOWN_DURATION_SECONDS -
                countdown_elapsed
            )
        )

        trial_message = (
            "STARTING: %d"
            % countdown_number
        )

        cv2.putText(
            frame,
            str(countdown_number),
            (frame_width // 2 - 35, frame_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            3,
            (0, 255, 255),
            5,
            cv2.LINE_AA
        )


    elif trial_state == "RECORDING":

        recording_elapsed = (
            current_time - recording_start
        )

        remaining = max(
            0,
            RECORDING_DURATION_SECONDS -
            recording_elapsed
        )

        minutes = int(remaining // 60)
        seconds = int(remaining % 60)

        trial_message = (
            "RECORDING: %02d:%02d"
            % (minutes, seconds)
        )

        cv2.putText(
            frame,
            "GO",
            (frame_width // 2 - 35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )


    elif trial_state == "FINISHED":

        trial_message = "FINISHED"

        cv2.putText(
            frame,
            "FINISHED",
            (frame_width // 2 - 90, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 255),
            3,
            cv2.LINE_AA
        )


    # ========================================================
    # SIDEBAR
    # ========================================================

    sidebar_width = 380

    sidebar = np.zeros(
        (frame_height, sidebar_width, 3),
        dtype=np.uint8
    )

    y = 24

    sidebar_text(
        sidebar,
        "POSE TRACKER",
        y,
        (0, 255, 255),
        0.62
    )

    y += 27

    sidebar_text(
        sidebar,
        "Trial: " + trial_state,
        y
    )

    y += 21

    sidebar_text(
        sidebar,
        "Participant: " + (participant_name or "not entered"),
        y,
        size=0.40
    )

    y += 21

    sidebar_text(
        sidebar,
        "Activity: " + activity,
        y
    )

    y += 21

    sidebar_text(
        sidebar,
        "Leg speed: %.2f m/s" % leg_speed,
        y
    )

    y += 29

    sidebar_text(
        sidebar,
        "PELVIC MEASUREMENT",
        y,
        (0, 255, 255),
        0.45
    )

    y += 21

    if pelvic_tilt_value is not None:

        sidebar_text(
            sidebar,
            "Pelvic tilt: %.1f deg"
            % pelvic_tilt_value,
            y
        )

    else:

        sidebar_text(
            sidebar,
            "Pelvic tilt: unavailable",
            y
        )

    y += 29

    sidebar_text(
        sidebar,
        "SWAY MEASUREMENT",
        y,
        (0, 255, 255),
        0.45
    )

    y += 21

    sidebar_text(
        sidebar,
        "Status: " + sway_status,
        y
    )

    y += 21

    sidebar_text(
        sidebar,
        "Center distance: %.3f %s"
        % (sway_displacement, measurement_unit),
        y
    )

    y += 21

    sidebar_text(
        sidebar,
        "Box: %.0f x %.0f cm"
        % (
            BOX_WIDTH_METERS * 100,
            BOX_HEIGHT_METERS * 100
        ),
        y
    )

    y += 29

    sidebar_text(
        sidebar,
        trial_message,
        y,
        (0, 165, 255),
        0.42
    )

    y += 29

    sidebar_text(
        sidebar,
        "CONTROLS",
        y,
        (0, 255, 255),
        0.45
    )

    y += 20

    sidebar_text(
        sidebar,
        "R = new trial",
        y,
        size=0.40
    )

    y += 19

    sidebar_text(
        sidebar,
        "S = playback history",
        y,
        size=0.40
    )

    y += 19

    sidebar_text(
        sidebar,
        "F = fullscreen",
        y,
        size=0.40
    )

    y += 19

    sidebar_text(
        sidebar,
        "Q = quit",
        y,
        size=0.40
    )

    if trial_state == "NAME_INPUT":
        frame = draw_name_input_screen(
            frame,
            name_input_buffer,
            name_input_error
        )

    elif trial_state == "HEIGHT_INPUT":
        frame = draw_height_input_screen(
            frame,
            height_input_stage,
            height_input_buffer,
            height_input_error
        )

    elif trial_state == "TREADMILL_INPUT":
        frame = draw_speed_input_screen(
            frame,
            treadmill_speed_input_buffer,
            treadmill_speed_input_error
        )


    # ========================================================
    # LIVE DISPLAY
    # ========================================================

    combined_display = np.hstack(
        (frame, sidebar)
    )

    cv2.imshow(
        WINDOW_NAME,
        combined_display
    )


    # ========================================================
    # PLAYBACK DISPLAY
    # ========================================================

    if playback_active and len(session_history) > 0:

        if playback_start_time is None:
            playback_start_time = time.time()

        playback_time = min(
            time.time() - playback_start_time,
            session_history[-1][0]
        )

        playback_frame = make_playback_frame(
            session_history,
            displacement_events,
            box_center,
            playback_time,
            "m" if meters_per_pixel is not None else "px"
        )

        cv2.imshow(
            PLAYBACK_WINDOW_NAME,
            playback_frame
        )

    elif not playback_active:

        try:
            cv2.destroyWindow(
                PLAYBACK_WINDOW_NAME
            )
        except cv2.error:
            pass


    # ========================================================
    # KEYBOARD CONTROLS
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # On-screen participant-name input at startup
    if trial_state == "NAME_INPUT":

        if key == ord("q"):
            break

        elif key in (8, 127):
            name_input_buffer = name_input_buffer[:-1]
            name_input_error = ""

        elif 32 <= key <= 126:
            name_input_buffer += chr(key)
            name_input_error = ""

        elif key in (10, 13):
            entered_name = name_input_buffer.strip()

            if entered_name == "":
                name_input_error = "Please enter a name."

            else:
                participant_name = entered_name
                name_input_buffer = ""
                name_input_error = ""
                trial_state = "HEIGHT_INPUT"

        continue


    # On-screen height input at startup
    elif trial_state == "HEIGHT_INPUT":

        if key == ord("q"):
            break

        elif key in (8, 127):
            height_input_buffer = height_input_buffer[:-1]
            height_input_error = ""

        elif ord("0") <= key <= ord("9"):
            height_input_buffer += chr(key)
            height_input_error = ""

        elif key in (10, 13):

            if height_input_buffer == "":
                height_input_error = "Please enter a number."

            else:
                entered_value = int(height_input_buffer)

                if height_input_stage == "feet":

                    if entered_value < 1 or entered_value > 8:
                        height_input_error = (
                            "Enter feet from 1 to 8."
                        )

                    else:
                        height_feet = entered_value
                        height_input_stage = "inches"
                        height_input_buffer = ""
                        height_input_error = ""

                else:

                    if entered_value > 11:
                        height_input_error = (
                            "Enter inches from 0 to 11."
                        )

                    else:
                        height_inches = entered_value

                        total_inches = (
                            height_feet * 12 +
                            height_inches
                        )

                        user_height_meters = (
                            total_inches * 0.0254
                        )

                        BOX_WIDTH_METERS = (
                            user_height_meters *
                            BOX_WIDTH_PERCENT_OF_HEIGHT
                        )

                        BOX_HEIGHT_METERS = (
                            user_height_meters *
                            BOX_HEIGHT_PERCENT_OF_HEIGHT
                        )

                        height_input_buffer = ""
                        height_input_error = ""
                        trial_state = "TREADMILL_INPUT"

        continue


    # On-screen treadmill-speed input at startup
    elif trial_state == "TREADMILL_INPUT":

        if key == ord("q"):
            break

        elif key in (8, 127):
            treadmill_speed_input_buffer = (
                treadmill_speed_input_buffer[:-1]
            )
            treadmill_speed_input_error = ""

        elif (
            ord("0") <= key <= ord("9") or
            key == ord(".")
        ):
            treadmill_speed_input_buffer += chr(key)
            treadmill_speed_input_error = ""

        elif key in (10, 13):

            if treadmill_speed_input_buffer == "":
                treadmill_speed_input_error = (
                    "Please enter treadmill speed."
                )

            else:
                try:
                    treadmill_speed_mph = float(
                        treadmill_speed_input_buffer
                    )

                    if treadmill_speed_mph < 0:
                        raise ValueError

                    treadmill_speed_mps = (
                        treadmill_speed_mph * 0.44704
                    )

                    trial_state = "CALIBRATING"
                    calibration_start = None
                    calibration_samples = []
                    body_height_samples = []
                    meters_per_pixel = None

                    treadmill_speed_input_buffer = ""
                    treadmill_speed_input_error = ""

                except ValueError:
                    treadmill_speed_input_error = (
                        "Enter a valid speed in mph."
                    )

        continue


    # Quit
    if key == ord("q"):
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
        break


    # New trial
    elif key == ord("r"):

        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
            csv_file = None
            csv_writer = None

        trial_number += 1

        trial_state = "CALIBRATING"

        calibration_start = None
        calibration_samples = []
        body_height_samples = []
        meters_per_pixel = None

        box_center = None
        box_ready = False

        countdown_start = None
        recording_start = None

        session_history = []
        displacement_events = []

        event_active = False
        event_time = None
        event_x = None
        event_y = None
        event_distance = 0.0
        event_activity = ""

        playback_active = False
        playback_index = 0
        playback_start_time = None

        previous_leg_points = {}
        previous_leg_time = None

        leg_speed_history.clear()

        try:
            cv2.destroyWindow(
                PLAYBACK_WINDOW_NAME
            )
        except cv2.error:
            pass


    # Playback history
    elif key == ord("s"):

        if (
            trial_state == "FINISHED" and
            len(session_history) > 0
        ):

            playback_active = not playback_active

            if playback_active:

                playback_index = 0
                playback_start_time = time.time()

            else:

                playback_start_time = None

                try:
                    cv2.destroyWindow(
                        PLAYBACK_WINDOW_NAME
                    )
                except cv2.error:
                    pass


    # Fullscreen
    elif key == ord("f"):

        if fullscreen:

            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL
            )

            fullscreen = False

        else:

            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

            fullscreen = True


    # Escape closes playback
    elif key == 27:

        playback_active = False
        playback_start_time = None

        try:
            cv2.destroyWindow(
                PLAYBACK_WINDOW_NAME
            )
        except cv2.error:
            pass


# ============================================================
# CLEANUP
# ============================================================

camera.release()
pose.close()

if csv_file is not None:
    csv_file.close()

cv2.destroyAllWindows()
