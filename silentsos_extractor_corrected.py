
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp


# ============================================================
# SILENTSOS - WEBCAM LANDMARK EXTRACTION + CSV DATA COLLECTION
# Uses MediaPipe Tasks HolisticLandmarker API
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "holistic_landmarker.task"
DATA_DIR = PROJECT_DIR / "data"
CSV_PATH = DATA_DIR / "silentsos_dataset.csv"

CAMERA_INDEX = 1
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
VISIBILITY_THRESHOLD = 0.35


# ============================================================
# ACTIVITY LABELS
# ============================================================

LABELS = {
    ord("1"): "standing",
    ord("2"): "walking",
    ord("3"): "sitting",
    ord("4"): "bending",
    ord("5"): "picking_up",
    ord("6"): "lying_down",
    ord("7"): "simulated_fall",
    ord("8"): "floor_immobility",
    ord("9"): "sos_gesture",
}


# ============================================================
# CSV DATASET COLUMNS
# ============================================================

BASE_FIELDS = [
    "participant_id",
    "session_id",
    "sequence_id",
    "label",
    "frame_number",
    "timestamp_ms",
    "pose_detected",
    "left_hand_detected",
    "right_hand_detected",
    "shoulder_mid_x",
    "shoulder_mid_y",
    "hip_mid_x",
    "hip_mid_y",
    "torso_angle_deg",
    "shoulder_hip_distance",
    "body_bbox_ratio",
    "hip_vertical_velocity",
    "shoulder_vertical_velocity",
    "left_wrist_nose_distance",
    "right_wrist_nose_distance",
]

LANDMARK_FIELDS = []

# 33 body landmarks
for i in range(33):
    for axis in ("x", "y", "z", "visibility"):
        LANDMARK_FIELDS.append(f"pose_{i}_{axis}")

# 21 landmarks per hand
for side in ("left", "right"):
    for i in range(21):
        for axis in ("x", "y", "z"):
            LANDMARK_FIELDS.append(
                f"{side}_hand_{i}_{axis}"
            )

FIELDNAMES = BASE_FIELDS + LANDMARK_FIELDS


# ============================================================
# LANDMARK CONNECTIONS FOR DISPLAY
# ============================================================

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ============================================================
# TEMPORAL STATE
# ============================================================

def empty_previous_state():

    # Keep independent histories so a missing hip does not erase
    # a valid shoulder measurement (and vice versa).
    return {
        "hip_y": None,
        "hip_timestamp_ms": None,
        "shoulder_y": None,
        "shoulder_timestamp_ms": None
    }


# ============================================================
# EXTRACT FIRST DETECTED PERSON
# ============================================================

def first_person_landmarks(landmark_sets):

    if not landmark_sets:
        return []

    first = landmark_sets[0]

    if hasattr(first, "x") and hasattr(first, "y"):
        return list(landmark_sets)

    if isinstance(first, (list, tuple)):
        return list(first)

    if hasattr(first, "landmark"):
        return list(first.landmark)

    return []


# ============================================================
# LANDMARK VALIDATION
# ============================================================

def point_coordinates_are_valid(point):

    """Return True when a landmark has finite x and y coordinates."""

    try:
        return (
            math.isfinite(float(point.x))
            and math.isfinite(float(point.y))
        )
    except (AttributeError, TypeError, ValueError):
        return False


def landmark_is_valid(
    points,
    index,
    threshold=VISIBILITY_THRESHOLD
):

    """Check index, visibility and coordinate validity for a pose point."""

    if index < 0 or index >= len(points):
        return False

    point = points[index]

    if not point_coordinates_are_valid(point):
        return False

    try:
        visibility = float(getattr(point, "visibility", 1.0))
    except (TypeError, ValueError):
        return False

    return math.isfinite(visibility) and visibility >= threshold


# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def midpoint(a, b):

    return (
        (a.x + b.x) / 2.0,
        (a.y + b.y) / 2.0
    )


def point_distance(a, b):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_features(
    pose,
    left_hand,
    right_hand,
    previous,
    timestamp_ms
):

    features = {
        field: ""
        for field in BASE_FIELDS[7:]
    }

    features["pose_detected"] = int(bool(pose))
    features["left_hand_detected"] = int(bool(left_hand))
    features["right_hand_detected"] = int(bool(right_hand))

    # 1. Shoulder midpoint: independent of hip visibility.
    shoulder = None
    if (
        landmark_is_valid(pose, 11)
        and landmark_is_valid(pose, 12)
    ):
        shoulder = midpoint(pose[11], pose[12])
        features["shoulder_mid_x"] = shoulder[0]
        features["shoulder_mid_y"] = shoulder[1]

    # 2. Hip midpoint: independent of shoulder visibility.
    hip = None
    if (
        landmark_is_valid(pose, 23)
        and landmark_is_valid(pose, 24)
    ):
        hip = midpoint(pose[23], pose[24])
        features["hip_mid_x"] = hip[0]
        features["hip_mid_y"] = hip[1]

    # 3. Combined torso features require both midpoints.
    if shoulder is not None and hip is not None:
        dx = shoulder[0] - hip[0]
        dy = hip[1] - shoulder[1]

        features["torso_angle_deg"] = math.degrees(
            math.atan2(dx, dy)
        )
        features["shoulder_hip_distance"] = (
            point_distance(shoulder, hip)
        )

    # 4. Bounding box is calculated from all valid pose points,
    # independently of whether shoulder/hip midpoints are available.
    visible = [
        point
        for index, point in enumerate(pose)
        if landmark_is_valid(pose, index)
    ]

    if visible:
        width = (
            max(float(point.x) for point in visible)
            - min(float(point.x) for point in visible)
        )
        height = (
            max(float(point.y) for point in visible)
            - min(float(point.y) for point in visible)
        )

        if height > 0.001:
            features["body_bbox_ratio"] = width / height

    # 5. Independent velocity histories.
    # A missing measurement resets only its own history, preventing
    # velocity calculations across a period where that landmark was lost.
    if hip is not None:
        old_timestamp = previous["hip_timestamp_ms"]
        old_y = previous["hip_y"]

        if old_timestamp is not None and old_y is not None:
            dt = (timestamp_ms - old_timestamp) / 1000.0
            if dt > 0.001:
                features["hip_vertical_velocity"] = (
                    hip[1] - old_y
                ) / dt

        previous["hip_y"] = hip[1]
        previous["hip_timestamp_ms"] = timestamp_ms
    else:
        previous["hip_y"] = None
        previous["hip_timestamp_ms"] = None

    if shoulder is not None:
        old_timestamp = previous["shoulder_timestamp_ms"]
        old_y = previous["shoulder_y"]

        if old_timestamp is not None and old_y is not None:
            dt = (timestamp_ms - old_timestamp) / 1000.0
            if dt > 0.001:
                features["shoulder_vertical_velocity"] = (
                    shoulder[1] - old_y
                ) / dt

        previous["shoulder_y"] = shoulder[1]
        previous["shoulder_timestamp_ms"] = timestamp_ms
    else:
        previous["shoulder_y"] = None
        previous["shoulder_timestamp_ms"] = None

    # 6. Wrist-to-nose distances are independent of torso features.
    if landmark_is_valid(pose, 0):
        nose = (float(pose[0].x), float(pose[0].y))

        if left_hand and point_coordinates_are_valid(left_hand[0]):
            wrist = (float(left_hand[0].x), float(left_hand[0].y))
            features["left_wrist_nose_distance"] = (
                point_distance(wrist, nose)
            )

        if right_hand and point_coordinates_are_valid(right_hand[0]):
            wrist = (float(right_hand[0].x), float(right_hand[0].y))
            features["right_wrist_nose_distance"] = (
                point_distance(wrist, nose)
            )

    return features


def feature_readiness(features):

    """Return READY, PARTIAL or WAITING for the main body features."""

    core_features = (
        "shoulder_mid_x",
        "hip_mid_x",
        "torso_angle_deg",
        "shoulder_hip_distance",
        "body_bbox_ratio"
    )

    available = sum(
        features.get(name, "") != ""
        for name in core_features
    )

    if available == len(core_features):
        return "READY"
    if available > 0:
        return "PARTIAL"
    return "WAITING"


# ============================================================
# SAVE RAW LANDMARKS
# ============================================================

def add_landmarks_to_row(
    row,
    pose,
    left_hand,
    right_hand
):

    for i, point in enumerate(pose[:33]):

        row[f"pose_{i}_x"] = point.x
        row[f"pose_{i}_y"] = point.y
        row[f"pose_{i}_z"] = point.z

        row[f"pose_{i}_visibility"] = getattr(
            point,
            "visibility",
            ""
        )

    for side, points in (
        ("left", left_hand),
        ("right", right_hand)
    ):

        for i, point in enumerate(points[:21]):

            row[f"{side}_hand_{i}_x"] = point.x
            row[f"{side}_hand_{i}_y"] = point.y
            row[f"{side}_hand_{i}_z"] = point.z


# ============================================================
# CAMERA INITIALISATION
# ============================================================

def open_camera():

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_MSMF
    )

    if camera.isOpened():
        return camera

    camera.release()

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if camera.isOpened():
        return camera

    camera.release()

    return None


# ============================================================
# CSV FILE MANAGEMENT
# ============================================================

def prepare_csv_path():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if (
        not CSV_PATH.exists()
        or CSV_PATH.stat().st_size == 0
    ):

        return CSV_PATH, False

    try:

        with CSV_PATH.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as f:

            existing_header = next(
                csv.reader(f),
                []
            )

    except (OSError, csv.Error):

        existing_header = []

    if existing_header == FIELDNAMES:

        return CSV_PATH, True

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    new_path = DATA_DIR / (
        f"silentsos_dataset_{stamp}.csv"
    )

    print(
        "Existing CSV header differs. "
        "Preserving the old dataset."
    )

    return new_path, False


# ============================================================
# DRAW LANDMARKS
# ============================================================

def draw_landmarks(
    frame,
    points,
    connections,
    color
):

    if not points:
        return

    height, width = frame.shape[:2]

    coords = [
        (
            int(p.x * width),
            int(p.y * height)
        )
        for p in points
    ]

    for a, b in connections:

        if a < len(coords) and b < len(coords):

            cv2.line(
                frame,
                coords[a],
                coords[b],
                color,
                2
            )

    for point in coords:

        cv2.circle(
            frame,
            point,
            3,
            color,
            -1
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    if not MODEL_PATH.is_file():

        print(
            f"ERROR: Model file not found: {MODEL_PATH}"
        )

        print(
            "Keep holistic_landmarker.task "
            "inside the main SILENT SOS folder."
        )

        return

    participant_id = input(
        "Enter participant ID (e.g. P01): "
    ).strip() or "P01"

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_csv, append_existing = prepare_csv_path()

    camera = open_camera()

    if camera is None:

        print(
            f"ERROR: Could not open camera index {CAMERA_INDEX}."
        )

        print(
            "Try changing CAMERA_INDEX to 0."
        )

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    current_label = "unlabelled"
    recording = False

    sequence_id = 0
    frame_number = 0

    previous = empty_previous_state()

    start_time = time.perf_counter()
    last_timestamp_ms = -1

    print("\nSILENTSOS DATA COLLECTOR")
    print("-----------------------")

    print(
        "1-9: Select activity"
    )

    print(
        "R: Start/stop recording"
    )

    print(
        "Q: Quit"
    )

    print(
        "\nSelect a label, then press R."
    )

    try:

        mode = (
            "a" if append_existing else "w"
        )

        with output_csv.open(
            mode,
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=FIELDNAMES
            )

            if not append_existing:

                writer.writeheader()
                csv_file.flush()

            # MediaPipe Holistic Tasks configuration

            options = (
                mp.tasks.vision.HolisticLandmarkerOptions(

                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(MODEL_PATH)
                    ),

                    running_mode=(
                        mp.tasks.vision.RunningMode.VIDEO
                    ),

                    output_face_blendshapes=False
                )
            )

            with (
                mp.tasks.vision.HolisticLandmarker
                .create_from_options(options)
            ) as landmarker:

                while True:

                    success, frame = camera.read()

                    if not success:

                        print(
                            "ERROR: Could not read camera frame."
                        )

                        break

                    # Mirror webcam image

                    frame = cv2.flip(frame, 1)

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    # Unique increasing timestamp

                    timestamp_ms = int(
                        (
                            time.perf_counter()
                            - start_time
                        ) * 1000
                    )

                    timestamp_ms = max(
                        timestamp_ms,
                        last_timestamp_ms + 1
                    )

                    last_timestamp_ms = timestamp_ms

                    # MediaPipe detection

                    result = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )

                    pose = first_person_landmarks(
                        result.pose_landmarks
                    )

                    left_hand = first_person_landmarks(
                        result.left_hand_landmarks
                    )

                    right_hand = first_person_landmarks(
                        result.right_hand_landmarks
                    )

                    # Feature extraction

                    features = calculate_features(
                        pose,
                        left_hand,
                        right_hand,
                        previous,
                        timestamp_ms
                    )

                    # Draw body and hands

                    draw_landmarks(
                        frame,
                        pose,
                        POSE_CONNECTIONS,
                        (255, 0, 255)
                    )

                    draw_landmarks(
                        frame,
                        left_hand,
                        HAND_CONNECTIONS,
                        (0, 255, 0)
                    )

                    draw_landmarks(
                        frame,
                        right_hand,
                        HAND_CONNECTIONS,
                        (255, 0, 0)
                    )

                    # Webcam status display

                    status = [

                        "SILENTSOS - DATA COLLECTOR",

                        f"Participant: {participant_id}",

                        f"Activity: {current_label}",

                        f"Recording: {'YES' if recording else 'NO'}",

                        f"Pose detected: {'YES' if pose else 'NO'}",

                        f"Body features: {feature_readiness(features)}",

                        (
                            f"Hands detected: "
                            f"{'YES' if left_hand else 'NO'} / "
                            f"{'YES' if right_hand else 'NO'}"
                        ),

                        "1-9: Label | R: Record | Q: Quit"
                    ]

                    for i, message in enumerate(status):

                        cv2.putText(
                            frame,
                            message,
                            (15, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2
                        )

                    cv2.imshow(
                        "SilentSOS - Dataset Collection",
                        frame
                    )

                    # Save labelled frames

                    if (
                        recording
                        and current_label != "unlabelled"
                    ):

                        row = {
                            field: ""
                            for field in FIELDNAMES
                        }

                        row.update(features)

                        row.update({

                            "participant_id": participant_id,

                            "session_id": session_id,

                            "sequence_id": sequence_id,

                            "label": current_label,

                            "frame_number": frame_number,

                            "timestamp_ms": timestamp_ms
                        })

                        add_landmarks_to_row(
                            row,
                            pose,
                            left_hand,
                            right_hand
                        )

                        writer.writerow(row)
                        csv_file.flush()

                        frame_number += 1

                    # Keyboard controls

                    key = cv2.waitKey(1) & 0xFF

                    if key in (
                        ord("q"),
                        ord("Q")
                    ):

                        break

                    # Select activity

                    if key in LABELS:

                        if recording:

                            recording = False

                            print(
                                "Recording stopped because "
                                "the activity label changed."
                            )

                        current_label = LABELS[key]

                        previous = empty_previous_state()

                        print(
                            f"Selected activity: {current_label}"
                        )

                    # Start/stop recording

                    if key in (
                        ord("r"),
                        ord("R")
                    ):

                        if not recording:

                            if current_label == "unlabelled":

                                print(
                                    "Select an activity first (1-9)."
                                )

                            else:

                                sequence_id += 1

                                previous = empty_previous_state()

                                recording = True

                                print(
                                    f"Recording started: "
                                    f"{current_label} "
                                    f"(sequence {sequence_id})"
                                )

                        else:

                            recording = False

                            previous = empty_previous_state()

                            print(
                                "Recording stopped."
                            )

    except Exception as error:

        print("\nSILENTSOS ERROR")

        print(
            f"{type(error).__name__}: {error}"
        )

        raise

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("\nDataset file:")

        print(output_csv)

        print(
            f"Total recorded frames in this run: {frame_number}"
        )


if __name__ == "__main__":

    main()
