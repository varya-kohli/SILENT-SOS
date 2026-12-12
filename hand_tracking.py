
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# External USB camera
camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# MediaPipe model location
model_path = "hand_landmarker.task"

# Configure hand tracking
base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Hand connections
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

if not camera.isOpened():
    print("ERROR: External webcam not detected.")
else:
    print("SIGNBRIDGE AI: Hand tracking started!")

    with vision.HandLandmarker.create_from_options(options) as landmarker:

        while True:
            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            # Mirror video
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect hands
            timestamp = time.monotonic_ns() // 1_000_000

            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            hand_count = len(result.hand_landmarks)

            # Draw detected hand landmarks
            for hand in result.hand_landmarks:

                points = []

                for landmark in hand:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    points.append((x, y))

                # Draw connections
                for start, end in connections:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                # Draw landmark points
                for point in points:
                    cv2.circle(
                        frame, point, 5,
                        (0, 0, 255), -1
                    )

            # Display hand count
            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "SIGNBRIDGE AI - Hand Tracking",
                frame
            )

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

camera.release()
cv2.destroyAllWindows()

print("SIGNBRIDGE AI: Camera closed.")
