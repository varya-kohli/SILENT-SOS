
import cv2
import mediapipe as mp
import time
import os
import traceback

# ============================================================
# SIGNBRIDGE AI
# HOLISTIC TRACKING SYSTEM
# Face + Hands + Body + Facial Blendshapes
# ============================================================

# ---------------- CAMERA CONFIGURATION ----------------------

CAMERA_INDEX = 1
CAMERA_BACKEND = cv2.CAP_MSMF

MODEL_PATH = "holistic_landmarker.task"

WINDOW_NAME = "SIGNBRIDGE AI - Holistic Tracking"


# ---------------- MEDIAPIPE CONFIGURATION -------------------

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision


# ---------------- HAND CONNECTIONS --------------------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ---------------- BODY CONNECTIONS --------------------------

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31),
    (28, 30), (30, 32)
]


# ============================================================
# LANDMARK EXTRACTION
# ============================================================

def get_points(data):

    if data is None:
        return []

    try:
        items = list(data)
    except (TypeError, ValueError):
        return []

    if not items:
        return []

    first = items[0]

    # Direct list of landmarks
    if hasattr(first, "x") and hasattr(first, "y"):
        return items

    # Nested list of landmarks
    if isinstance(first, (list, tuple)):
        return get_points(first)

    # Container with landmark property
    if hasattr(first, "landmark"):
        return list(first.landmark)

    if hasattr(data, "landmark"):
        return list(data.landmark)

    return []


# ============================================================
# FACIAL BLENDSHAPE COUNT
# ============================================================

def count_blendshapes(data):

    if data is None:
        return 0

    try:
        items = list(data)
    except (TypeError, ValueError):
        return 0

    if not items:
        return 0

    first = items[0]

    # Flat category list
    if hasattr(first, "category_name"):
        return len(items)

    # Nested category list
    if isinstance(first, (list, tuple)):
        return len(first)

    return len(items)


# ============================================================
# DRAW LANDMARKS
# ============================================================

def draw_landmarks(
    frame,
    landmark_data,
    connections=None,
    color=(0, 255, 0),
    radius=3
):

    points_data = get_points(landmark_data)

    if not points_data:
        return False

    height, width = frame.shape[:2]

    points = []

    for landmark in points_data:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))

        points.append((x, y))

    # Draw connecting lines
    if connections:

        for start, end in connections:

            if start < len(points) and end < len(points):

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    color,
                    2,
                    cv2.LINE_AA
                )

    # Draw landmark points
    for point in points:

        cv2.circle(
            frame,
            point,
            radius,
            color,
            -1,
            cv2.LINE_AA
        )

    return True


# ============================================================
# DISPLAY STATUS
# ============================================================

def draw_status(frame, statuses):

    panel_height = 32 * len(statuses) + 12

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (frame.shape[1], panel_height),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.55,
        frame,
        0.45,
        0,
        frame
    )

    for index, message in enumerate(statuses):

        cv2.putText(
            frame,
            message,
            (15, 28 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


# ============================================================
# OPEN EXTERNAL CAMERA
# ============================================================

def open_camera():

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        CAMERA_BACKEND
    )

    if camera.isOpened():
        return camera

    camera.release()

    # Retry using default backend
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if camera.isOpened():
        return camera

    camera.release()

    return None


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    # Check model file
    if not os.path.isfile(MODEL_PATH):

        print("ERROR: Holistic model file not found.")

        print(
            "Expected location:",
            os.path.abspath(MODEL_PATH)
        )

        print(
            "Keep holistic_landmarker.task "
            "in the same folder as this Python file."
        )

        return

    print("=" * 55)
    print("SIGNBRIDGE AI")
    print("HOLISTIC TRACKING SYSTEM")
    print("=" * 55)

    # Open camera
    camera = open_camera()

    if camera is None:

        print("ERROR: External camera could not open.")
        print("Check the USB connection and CAMERA_INDEX.")

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720
    )

    print("External camera connected.")
    print("Loading MediaPipe model...")

    # MediaPipe Holistic options
    options = Vision.HolisticLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),

        running_mode=Vision.RunningMode.VIDEO,

        output_face_blendshapes=True
    )

    start_time = time.perf_counter()

    last_timestamp_ms = -1

    try:

        with Vision.HolisticLandmarker.create_from_options(
            options
        ) as landmarker:

            print("SIGNBRIDGE AI: Tracking started.")
            print("Press Q to exit.")

            while True:

                # Read camera frame
                success, frame = camera.read()

                if not success or frame is None:

                    print("ERROR: Camera frame unavailable.")
                    break

                # =================================================
                # MIRROR CAMERA IMAGE
                # This happens BEFORE tracking and drawing.
                # =================================================

                frame = cv2.flip(frame, 1)

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Create MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Generate increasing timestamps
                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp_ms + 1
                )

                last_timestamp_ms = timestamp_ms

                # Run holistic detection
                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # =================================================
                # FACE DETECTION
                # =================================================

                face_detected = draw_landmarks(
                    frame,
                    result.face_landmarks,
                    color=(255, 180, 0),
                    radius=1
                )

                # =================================================
                # BODY DETECTION
                # =================================================

                body_detected = draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    POSE_CONNECTIONS,
                    color=(255, 0, 255),
                    radius=3
                )

                # =================================================
                # LEFT HAND DETECTION
                # =================================================

                left_detected = draw_landmarks(
                    frame,
                    result.right_hand_landmarks,
                    HAND_CONNECTIONS,
                    color=(0, 255, 0),
                    radius=4
                )

                # =================================================
                # RIGHT HAND DETECTION
                # =================================================

                right_detected = draw_landmarks(
                    frame,
                    result.left_hand_landmarks,
                    HAND_CONNECTIONS,
                    color=(255, 0, 0),
                    radius=4
                )

                # =================================================
                # FACIAL BLENDSHAPES
                # =================================================

                blendshape_count = count_blendshapes(
                    result.face_blendshapes
                )

                # =================================================
                # STATUS DISPLAY
                # =================================================

                statuses = [

                    "SIGNBRIDGE AI | HOLISTIC TRACKING",

                    "FACE: " + (
                        "DETECTED"
                        if face_detected
                        else "NOT DETECTED"
                    ),

                    "BODY: " + (
                        "DETECTED"
                        if body_detected
                        else "NOT DETECTED"
                    ),

                    "LEFT HAND: " + (
                        "DETECTED"
                        if left_detected
                        else "NOT DETECTED"
                    ),

                    "RIGHT HAND: " + (
                        "DETECTED"
                        if right_detected
                        else "NOT DETECTED"
                    ),

                    f"FACIAL BLENDSHAPES: {blendshape_count}",

                    "SIGN TRANSLATION MODEL: NOT TRAINED YET",

                    "PRESS Q TO EXIT"
                ]

                # Draw text AFTER mirroring.
                # This keeps all text readable.
                draw_status(
                    frame,
                    statuses
                )

                # Display final frame.
                # Do NOT flip this frame again.
                cv2.imshow(
                    WINDOW_NAME,
                    frame
                )

                # Exit when Q is pressed
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as error:

        print("\nSIGNBRIDGE AI ERROR:")

        print(
            type(error).__name__,
            ":",
            error
        )

        traceback.print_exc()

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print("\nSIGNBRIDGE AI: Tracking stopped.")


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
