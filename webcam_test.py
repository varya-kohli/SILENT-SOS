import cv2

# Start webcam
camera = cv2.VideoCapture(1)

if not camera.isOpened():
    print("ERROR: Webcam could not be opened.")
else:
    print("SIGNBRIDGE AI: Webcam started!")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    frame = cv2.flip(frame, 1)
    cv2.imshow("SIGNBRIDGE AI - Live Camera", frame)

    # Press Q to close the camera
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()