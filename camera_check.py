
import cv2

print("SIGNBRIDGE AI - CAMERA DETECTOR")
print("--------------------------------")

for index in range(5):

    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if camera.isOpened():
        success, frame = camera.read()

        if success:
            print(f"Camera {index}: WORKING")
        else:
            print(f"Camera {index}: Opens, but no video frame")
    else:
        print(f"Camera {index}: Not available")

    camera.release()

print("--------------------------------")
print("Camera detection completed.")
